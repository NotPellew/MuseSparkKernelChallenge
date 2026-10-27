
# ======== appended: lzk_core.py (dev/r7)
# ================================================================ lzk: lsk on losslessly compressed BF16 weights (CUDA via load_inline)
# Same kernel structure as lsk (W fragments and x go global -> registers directly, 8 K-split warps per CTA, optional
# thread-block-cluster split-K reduced over DSMEM in fixed rank order), but W is streamed as 12 bits per weight:
#  * every BF16 weight = sign | exponent e (8 b) | mantissa (7 b). The exact low byte (e & 1, 7 mantissa bits) goes to
#    an 8-bit plane; sign and e >> 1 go to a 4-bit code sign << 3 | ((e >> 1) - Q), for e in the per-matrix window
#    [2Q, 2Q + 16) (Q chosen in prepare() to cover the most weights). Decode = 6 integer ops per 4 weights (and, add,
#    shift, lop3, 2 prmt) straight into mma.m16n8k16 A-fragment registers: the bits are the original BF16 bits.
#  * weights outside the window (zeros, tiny or huge exponents, ~0.01% of a normal matrix) are stored as code 0 /
#    low byte 0, which decodes to Wa = 2^(2Q - 127), and are listed per 16-row block (column, the weight's BF16 bits,
#    CSR row starts). The patch (modes GM 1/2 used by the frozen table, see the kernel comment) adds x * (-Wa) and then
#    x * W to the FP32 accumulator (each product exact in FP32): the result is the GEMM with the original BF16 weights
#    (a one-hot probe row is reproduced bit-exactly).
#  * per (16-row block, 64-wide K chunk) a lane reads 3 x 16 B (two low-byte words per k16 block, one code word per
#    k16 block) instead of 4 x 16 B: 25% fewer weight bytes, fully coalesced.
# prepare() decodes the planes back on the GPU and compares them bit for bit with the weights; a layer that does not
# compress (non-finite weights, > LZK_CAP exceptions in a 16-row block, window too low) keeps the plain-BF16 path.
_LZK_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace lzk {

constexpr int WK = 8;     // warps per CTA, all splitting K
constexpr int CAP = 64;    // exception slots per 16-row block (2 per lane)
constexpr int RECW = 160; // int32 per record: col | row_local << 16 [64], fp32 value bits [64], CSR row starts [17] + pad
constexpr int CHU = 96;   // uint4 per (16-row block, 64-wide chunk): 2 x 32 low-byte uint4 + 32 code uint4

__device__ __forceinline__ uint4 ldg_w(const uint4* p, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ uint4 ldg_x(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ int ldg_i(const int* p) {
  int v;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ int2 ldg_i2(const int2* p) {
  int2 v;
  asm volatile("ld.global.nc.v2.b32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ unsigned short ldg_h(const void* p) {
  unsigned short v;
  asm volatile("ld.global.nc.b16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void cp4(uint32_t dst, const void* src, int nbytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(dst), "l"(src), "r"(nbytes) : "memory");
}
// exception values are stored as their BF16 bit pattern (low 16 bits of an int32 slot): exact widening in-kernel
__device__ __forceinline__ float bfbits(int v) { return __uint_as_float(((uint32_t)v) << 16); }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
// 8 weights of one k16 block: low bytes sw0 (elements 0..3), sw1 (4..7); codes in c (lo nibbles 0..3, hi 4..7)
__device__ __forceinline__ void dec8(uint32_t sw0, uint32_t sw1, uint32_t c, uint32_t q4, uint32_t (&a)[4]) {
  const uint32_t ra = ((c << 4) & 0x80808080u) | ((c & 0x07070707u) + q4);
  const uint32_t rb = (c & 0x80808080u) | (((c >> 4) & 0x07070707u) + q4);
  a[0] = prmt(sw0, ra, 0x5140);
  a[1] = prmt(sw0, ra, 0x7362);
  a[2] = prmt(sw1, rb, 0x5140);
  a[3] = prmt(sw1, rb, 0x7362);
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int NB, int RBW>
__host__ __device__ constexpr int patch_floats() { return RBW * (2 * CAP + 32 + NB * 8 * CAP); }

// GM = exception patch mode. 0 / 1: the output-writing CTA gathers x at the exception columns (0 = register loads held
// through the main loop, stored to smem in the epilogue; 1 = 4-byte cp.async straight into smem) and patches the final
// sums. 2 = in-loop patch, no gather: every warp keeps its row blocks' records in registers (2 slots per lane); after
// the MMAs of chunk c a ballot finds the exceptions in chunk c, their x values are already in the B-fragment registers
// of lane (token, t = (col % 64) / 16) and two shuffles per n8 block move them to the lanes holding the accumulators
// of (row, token): acc += x * (-Wa), then acc += x * W (exact products), right after that chunk's MMA.
template <int NB, int RBW, int D, int MINB, int GM>
__global__ void __launch_bounds__(WK * 32, MINB)
lzk_kernel(const uint4* __restrict__ wz, const int* __restrict__ rec, const __nv_bfloat16* __restrict__ x,
           __nv_bfloat16* __restrict__ out, int M, int N, int K, int S, int evict, uint32_t q4, float neg_wa,
           int patch) {
  constexpr int MT = NB * 8;
  constexpr int BN = RBW * 16;
  constexpr int E = MT * BN;
  extern __shared__ float smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  int rank = 0;
  if (S > 1) {
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  const int tile = blockIdx.x / S;
  const int m0 = blockIdx.y * MT;
  const int NCH = K >> 6;
  const int c_lo = (rank * NCH) / S, c_hi = ((rank + 1) * NCH) / S;
  const int nj = c_hi - c_lo > warp ? (c_hi - c_lo - warp + WK - 1) / WK : 0;
  const bool dop = GM < 2 && patch && rank == 0;  // GM 0/1: this CTA writes the output and applies the patch
  const bool ilp = GM >= 2 && GM <= 4 && patch;    // GM 2/3/4: every warp patches its own chunks
  // GM 5: per-warp event list built in prepare for this S (rec points at it): lane i holds the warp's i-th exception
  // (iteration << 0 | row block << 10 | row << 12 | column % 64 << 16, BF16 bits of the value), sorted by K iteration
  const bool evp = GM == 5 && patch;
  int evk = 0x3FF, evw = 0, eidx = 0;
  if (evp) {
    const int2 e = ldg_i2(reinterpret_cast<const int2*>(rec) + ((size_t)(tile * S + rank) * WK + warp) * 32 + lane);
    evk = e.x;
    evw = e.y;
  }
  float* rbuf = smem + WK * E;
  // patch area: [RBW][CAP] values, [RBW][32] row starts, [RBW][CAP] columns, [RBW][MT][CAP] x (GM 1: raw bf16 pairs)
  float* pw = rbuf + (S > 1 ? S * E : 0);
  int* prp = reinterpret_cast<int*>(pw + RBW * CAP);
  int* pcol = prp + RBW * 32;
  float* px = reinterpret_cast<float*>(pcol + RBW * CAP);
  uint64_t pol;
  if (evict) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));

  // exception records of this CTA's row blocks (lane = slot); gathered x values follow after the first W loads
  int erc[RBW][2], ew[RBW][2], erp[RBW];
  if (ilp) {
#pragma unroll
    for (int r = 0; r < RBW; ++r) {
      const int* rr = rec + (size_t)(tile * RBW + r) * RECW;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        erc[r][h] = ldg_i(rr + h * 32 + lane);
        ew[r][h] = ldg_i(rr + CAP + h * 32 + lane);
      }
      erp[r] = ldg_i(rr + 2 * CAP + 16);  // exception count of the row block
    }
  }
  if (dop) {
#pragma unroll
    for (int r = 0; r < RBW; ++r) {
      const int* rr = rec + (size_t)(tile * RBW + r) * RECW;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        erc[r][h] = ldg_i(rr + h * 32 + lane);
        ew[r][h] = ldg_i(rr + CAP + h * 32 + lane);
      }
      erp[r] = lane <= 16 ? ldg_i(rr + 2 * CAP + lane) : 0;
    }
  }

  const uint4* wb = wz + (size_t)tile * RBW * NCH * CHU + lane;
  const uint4* xr[NB];
  bool xv[NB];
#pragma unroll
  for (int j = 0; j < NB; ++j) {
    const int row = m0 + 8 * j + g;
    xv[j] = row < M;
    xr[j] = reinterpret_cast<const uint4*>(x + (size_t)(xv[j] ? row : 0) * K + 16 * t);
  }
  float acc[RBW][NB][4];
#pragma unroll
  for (int r = 0; r < RBW; ++r)
#pragma unroll
    for (int j = 0; j < NB; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;

  uint4 wa[D][RBW][3];
  uint4 xb[D][NB][2];
  auto load = [&](int d, int c) {
#pragma unroll
    for (int r = 0; r < RBW; ++r)
#pragma unroll
      for (int q = 0; q < 3; ++q) wa[d][r][q] = ldg_w(wb + ((size_t)r * NCH + c) * CHU + q * 32, pol);
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      if (xv[j]) {
        xb[d][j][0] = ldg_x(xr[j] + c * 8);
        xb[d][j][1] = ldg_x(xr[j] + c * 8 + 1);
      } else {
        xb[d][j][0] = make_uint4(0, 0, 0, 0);
        xb[d][j][1] = make_uint4(0, 0, 0, 0);
      }
    }
  };
  auto compute = [&](int d) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t a[RBW][4];
#pragma unroll
      for (int r = 0; r < RBW; ++r) {
        const uint4& s = wa[d][r][i >> 1];
        const uint4& cc = wa[d][r][2];
        const uint32_t c = i == 0 ? cc.x : i == 1 ? cc.y : i == 2 ? cc.z : cc.w;
        dec8((i & 1) ? s.z : s.x, (i & 1) ? s.w : s.y, c, q4, a[r]);
      }
#pragma unroll
      for (int j = 0; j < NB; ++j) {
        const uint4& xx = xb[d][j][i >> 1];
        const uint32_t b0 = (i & 1) ? xx.z : xx.x, b1 = (i & 1) ? xx.w : xx.y;
#pragma unroll
        for (int r = 0; r < RBW; ++r) mma16816(acc[r][j], a[r], b0, b1);
      }
    }
  };
  // GM 2: chunk index of each record slot (-1: empty slot); GM 3: chunk of each of THIS warp's exceptions not yet
  // applied (INT_MAX otherwise) and nextc = their minimum (warp-uniform), so a chunk without one costs one compare
  int ech[RBW][2];
  int nextc = 0x7fffffff;
  auto warp_min = [](int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = min(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
  };
  auto patchc = [&](int d, int c) {
    int mn = 0x7fffffff;
#pragma unroll
    for (int r = 0; r < RBW; ++r)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int kv = ech[r][h];  // chunk << 16 | row_local << 6 | column % 64 (or a sentinel)
        unsigned msk = __ballot_sync(0xffffffffu, (kv >> 16) == c);
        while (msk) {
          const int src = __ffs(msk) - 1;
          msk &= msk - 1;
          const int rc = __shfl_sync(0xffffffffu, kv, src);
          const float wv = bfbits(__shfl_sync(0xffffffffu, ew[r][h], src));
          const int o = rc & 63, rr = (rc >> 6) & 15;
          const int to = o >> 4, wi = (o & 15) >> 1;
          const bool hih = o & 1;
#pragma unroll
          for (int j = 0; j < NB; ++j) {
            const uint4 xx = (wi & 4) ? xb[d][j][1] : xb[d][j][0];  // by value: selects, no local memory
            const uint32_t sel = (wi & 2) ? ((wi & 1) ? xx.w : xx.z) : ((wi & 1) ? xx.y : xx.x);
#pragma unroll
            for (int q = 0; q < 2; ++q) {
              const uint32_t w32 = __shfl_sync(0xffffffffu, sel, 4 * (2 * t + q) + to);
              const float xe = __uint_as_float(hih ? (w32 & 0xFFFF0000u) : (w32 << 16));
              // both candidate accumulators updated, the right one kept by select (no data-dependent indexing,
              // which would push acc[] to local memory)
#pragma unroll
              for (int hh = 0; hh < 2; ++hh) {
                const float a = acc[r][j][hh * 2 + q];
                // removes x * Wa exactly (the decoded placeholder), then adds x * W (exact product)
                const float u = __fadd_rn(__fadd_rn(a, __fmul_rn(xe, neg_wa)), __fmul_rn(xe, wv));
                acc[r][j][hh * 2 + q] = (g == (rr & 7) && hh == (rr >> 3)) ? u : a;
              }
            }
          }
        }
        if constexpr (GM == 3) {
          ech[r][h] = (kv >> 16) == c ? 0x7fffffff : kv;
          mn = min(mn, ech[r][h]);
        }
      }
    if constexpr (GM == 3) nextc = warp_min(mn) >> 16;
  };
  auto patch5 = [&](int d, int kk) {  // GM 5: apply every event of iteration kk (nextc == kk on entry)
    while (kk == nextc) {
      const int pk = __shfl_sync(0xffffffffu, evk, eidx);
      const float wv = bfbits(__shfl_sync(0xffffffffu, evw, eidx));
      const int rbi = (pk >> 10) & 3, rr = (pk >> 12) & 15, o = (pk >> 16) & 63;
      const int to = o >> 4, wi = (o & 15) >> 1;
      const bool hih = o & 1;
#pragma unroll
      for (int j = 0; j < NB; ++j) {
        const uint4 xx = (wi & 4) ? xb[d][j][1] : xb[d][j][0];  // by value: selects, no local memory
        const uint32_t sel = (wi & 2) ? ((wi & 1) ? xx.w : xx.z) : ((wi & 1) ? xx.y : xx.x);
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const uint32_t w32 = __shfl_sync(0xffffffffu, sel, 4 * (2 * t + q) + to);
          const float xe = __uint_as_float(hih ? (w32 & 0xFFFF0000u) : (w32 << 16));
#pragma unroll
          for (int r = 0; r < RBW; ++r)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const float a = acc[r][j][hh * 2 + q];
              const float u = __fadd_rn(__fadd_rn(a, __fmul_rn(xe, neg_wa)), __fmul_rn(xe, wv));
              acc[r][j][hh * 2 + q] = (r == rbi && g == (rr & 7) && hh == (rr >> 3)) ? u : a;
            }
        }
      }
      ++eidx;
      nextc = eidx < 32 ? (__shfl_sync(0xffffffffu, evk, eidx & 31) & 0x3FF) : 0x7fffffff;
    }
  };
  auto init_keys = [&]() {  // GM 3
    int mn = 0x7fffffff;
#pragma unroll
    for (int r = 0; r < RBW; ++r)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int cc = (h * 32 + lane < erp[r]) ? ((erc[r][h] & 0xFFFF) >> 6) : -1;
        const bool mine = cc >= c_lo && cc < c_hi && ((cc - c_lo) & (WK - 1)) == warp;
        ech[r][h] = mine ? (cc << 16 | ((erc[r][h] >> 16) & 15) << 6 | (erc[r][h] & 63)) : 0x7fffffff;
        mn = min(mn, ech[r][h]);
      }
    nextc = warp_min(mn) >> 16;
  };
  const int c0 = c_lo + warp;
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < nj) load(d, c0 + d * WK);
  if (evp) nextc = __shfl_sync(0xffffffffu, evk, 0) & 0x3FF;
  if (GM == 2 && ilp) {
#pragma unroll
    for (int r = 0; r < RBW; ++r)
#pragma unroll
      for (int h = 0; h < 2; ++h)
        ech[r][h] = (h * 32 + lane < erp[r])
                        ? ((erc[r][h] & 0xFFFF) >> 6) << 16 | ((erc[r][h] >> 16) & 15) << 6 | (erc[r][h] & 63)
                        : -1;
  }
  unsigned short exg[RBW][2][NB];
  if (dop) {  // x at the exception columns: token warp + 8u of this CTA row (zero past M)
    if constexpr (GM == 1) {
#pragma unroll
      for (int r = 0; r < RBW; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int u = 0; u < NB; ++u) {
            const int row = m0 + warp + 8 * u;
            const bool ok = row < M;
            const __nv_bfloat16* src = x + (size_t)(ok ? row : 0) * K + (erc[r][h] & 0xFFFE);  // aligned bf16 pair
            cp4((uint32_t)__cvta_generic_to_shared(px + (r * MT + warp + 8 * u) * CAP + h * 32 + lane), src,
                ok ? 4 : 0);
          }
      asm volatile("cp.async.commit_group;" ::: "memory");
      if (warp == 0) {
#pragma unroll
        for (int r = 0; r < RBW; ++r) {
          pw[r * CAP + lane] = bfbits(ew[r][0]);
          pw[r * CAP + 32 + lane] = bfbits(ew[r][1]);
          pcol[r * CAP + lane] = erc[r][0];
          pcol[r * CAP + 32 + lane] = erc[r][1];
          prp[r * 32 + lane] = erp[r];
        }
      }
    } else {
#pragma unroll
      for (int r = 0; r < RBW; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int u = 0; u < NB; ++u) {
            const int row = m0 + warp + 8 * u;
            exg[r][h][u] = row < M ? ldg_h(x + (size_t)row * K + (erc[r][h] & 0xFFFF)) : (unsigned short)0;
          }
    }
  }
  for (int j0 = 0; j0 < nj; j0 += D) {
#pragma unroll
    for (int d = 0; d < D; ++d) {
      if (j0 + d < nj) {
        compute(d);
        if constexpr (GM == 5) {
          if (evp && j0 + d == nextc) patch5(d, j0 + d);  // before load() overwrites this chunk's x registers
        }
        if (GM <= 3 && ilp) {  // before load() overwrites this chunk's x registers
          const int c = c0 + (j0 + d) * WK;
          if constexpr (GM == 2) {
            patchc(d, c);
          } else {
            if (j0 + d == 0) init_keys();  // after the first chunk's MMAs: the record loads do not gate the start
            if (c == nextc) patchc(d, c);
          }
        }
        if (j0 + d + D < nj) load(d, c0 + (j0 + d + D) * WK);
      }
    }
  }

  if (GM == 4 && ilp) {
    // GM 4: epilogue patch per warp, main loop untouched. Each warp patches the exceptions in ITS chunks (chunk in
    // [c_lo, c_hi), (chunk - c_lo) % 8 == warp) on its own partial accumulators, re-reading x at the exception column
    // (this warp streamed that x chunk; the line is normally still in L1). For a one-hot probe row the partial is
    // exactly x * Wa before and x * W after (all other partials are 0): bit-exact.
#pragma unroll
    for (int r = 0; r < RBW; ++r)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int cc = (erc[r][h] & 0xFFFF) >> 6;
        const bool mine = h * 32 + lane < erp[r] && cc >= c_lo && cc < c_hi && ((cc - c_lo) & (WK - 1)) == warp;
        unsigned msk = __ballot_sync(0xffffffffu, mine);
        while (msk) {  // batches of up to 4 exceptions: all x loads first (one round trip), then the updates
          int srcs[4];
#pragma unroll
          for (int bb = 0; bb < 4; ++bb) {
            srcs[bb] = msk ? __ffs(msk) - 1 : -1;
            msk &= msk ? msk - 1 : 0u;
          }
          int rcs[4];
          float wvs[4], xe[4][NB][2];
#pragma unroll
          for (int bb = 0; bb < 4; ++bb) {
            const int sb = srcs[bb] < 0 ? 0 : srcs[bb];
            rcs[bb] = __shfl_sync(0xffffffffu, erc[r][h], sb);
            wvs[bb] = bfbits(__shfl_sync(0xffffffffu, ew[r][h], sb));
            const int col = rcs[bb] & 0xFFFF;
#pragma unroll
            for (int j = 0; j < NB; ++j)
#pragma unroll
              for (int q = 0; q < 2; ++q) {
                const int row = m0 + 8 * j + 2 * t + q;
                xe[bb][j][q] = (srcs[bb] >= 0 && row < M)
                                   ? __uint_as_float(((uint32_t)ldg_h(x + (size_t)row * K + col)) << 16) : 0.f;
              }
          }
#pragma unroll
          for (int bb = 0; bb < 4; ++bb) {
            if (srcs[bb] < 0) continue;  // warp-uniform
            const int rr = (rcs[bb] >> 16) & 15;
#pragma unroll
            for (int j = 0; j < NB; ++j)
#pragma unroll
              for (int q = 0; q < 2; ++q)
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                  const float a = acc[r][j][hh * 2 + q];
                  const float u = __fadd_rn(__fadd_rn(a, __fmul_rn(xe[bb][j][q], neg_wa)), __fmul_rn(xe[bb][j][q], wvs[bb]));
                  acc[r][j][hh * 2 + q] = (g == (rr & 7) && hh == (rr >> 3)) ? u : a;
                }
          }
        }
      }
  }

  // ---- epilogue: per-warp partials -> smem [warp][tok][n], summed over warps (fixed order)
  float* red = smem;
#pragma unroll
  for (int r = 0; r < RBW; ++r)
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      const int na = r * 16 + g, tk = j * 8 + 2 * t;
      float* p = red + (warp * MT + tk) * BN + na;
      p[0] = acc[r][j][0];
      p[BN] = acc[r][j][1];
      p[8] = acc[r][j][2];
      p[BN + 8] = acc[r][j][3];
    }
  if (dop && GM == 1) asm volatile("cp.async.wait_group 0;" ::: "memory");
  if (dop && GM == 0) {
#pragma unroll
    for (int r = 0; r < RBW; ++r) {
      if (warp == 0) {
        pw[r * CAP + lane] = bfbits(ew[r][0]);
        pw[r * CAP + 32 + lane] = bfbits(ew[r][1]);
        prp[r * 32 + lane] = erp[r];
      }
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int u = 0; u < NB; ++u)
          px[(r * MT + warp + 8 * u) * CAP + h * 32 + lane] = __uint_as_float(((uint32_t)exg[r][h][u]) << 16);
    }
  }
  __syncthreads();
  auto fix = [&](float v, int tok, int nl) {
    const int r = nl >> 4, rl = nl & 15;
    const int e1 = prp[r * 32 + rl + 1];
    for (int e = prp[r * 32 + rl]; e < e1; ++e) {
      float xe = px[(r * MT + tok) * CAP + e];
      if constexpr (GM == 1) {
        const uint32_t xw = __float_as_uint(xe);
        xe = __uint_as_float((pcol[r * CAP + e] & 1) ? (xw & 0xFFFF0000u) : (xw << 16));
      }
      v = __fadd_rn(v, __fmul_rn(xe, neg_wa));  // removes x * Wa exactly (the decoded placeholder)
      v = __fadd_rn(v, __fmul_rn(xe, pw[r * CAP + e]));  // adds x * W (exact product)
    }
    return v;
  };
  const size_t obase = (size_t)m0 * N + (size_t)tile * BN;
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // every CTA of the cluster has started
  for (int q = threadIdx.x; q < E; q += WK * 32) {
    float v = red[q];
#pragma unroll
    for (int w = 1; w < WK; ++w) v += red[w * E + q];
    const int tok = q / BN, nl = q - tok * BN;
    if (S == 1) {
      if (dop) v = fix(v, tok, nl);
      if (m0 + tok < M) out[obase + (size_t)tok * N + nl] = __float2bfloat16_rn(v);
    } else {
      uint32_t loc = (uint32_t)__cvta_generic_to_shared(rbuf + rank * E + q), rem;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(loc), "r"(0));
      asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(rem), "f"(v) : "memory");
    }
  }
  if (S > 1) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (rank == 0) {
      for (int q = threadIdx.x; q < E; q += WK * 32) {
        float v = rbuf[q];
        for (int s = 1; s < S; ++s) v += rbuf[s * E + q];
        const int tok = q / BN, nl = q - tok * BN;
        if (dop) v = fix(v, tok, nl);
        if (m0 + tok < M) out[obase + (size_t)tok * N + nl] = __float2bfloat16_rn(v);
      }
    }
  }
}

template <int NB, int RBW, int D, int MINB, int GM>
int smem_bytes(int S, int patch) {
  constexpr int E = NB * 8 * RBW * 16;
  return ((WK + (S > 1 ? S : 0)) * E + (patch && GM < 2 ? patch_floats<NB, RBW>() : 0)) * 4;  // GM 2/3: none
}

// the kernel's max-dynamic-smem attribute only ever grows (launch and occupancy queries share this)
template <int NB, int RBW, int D, int MINB, int GM>
int ensure_smem(int smem) {
  static int smem_set = 48 * 1024;
  if (smem > smem_set) {
    cudaError_t e = cudaFuncSetAttribute(lzk_kernel<NB, RBW, D, MINB, GM>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) { cudaGetLastError(); return (int)e; }
    smem_set = smem;
  }
  return 0;
}

template <int NB, int RBW, int D, int MINB, int GM>
int launch(const void* wz, const void* rec, const void* x, void* out, int M, int N, int K, int S, int evict,
           int minsmem, uint32_t q4, float neg_wa, int patch, cudaStream_t stream) {
  int smem = smem_bytes<NB, RBW, D, MINB, GM>(S, patch);
  if (smem < minsmem) smem = minsmem;
  auto kern = lzk_kernel<NB, RBW, D, MINB, GM>;
  cudaError_t e;
  int es = ensure_smem<NB, RBW, D, MINB, GM>(smem);
  if (es) return es;
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[1];
  cfg.gridDim = dim3((unsigned)(N / (RBW * 16) * S), (unsigned)((M + NB * 8 - 1) / (NB * 8)), 1);
  cfg.blockDim = dim3(WK * 32, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = stream;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)S;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = S > 1 ? 1 : 0;
  e = cudaLaunchKernelEx(&cfg, kern, (const uint4*)wz, (const int*)rec, (const __nv_bfloat16*)x,
                         (__nv_bfloat16*)out, M, N, K, S, evict, q4, neg_wa, patch);
  if (e != cudaSuccess) cudaGetLastError();
  return (int)e;
}

// planes -> lsk fragment pack [N/16][K/64][4][32] uint4 (bit-exact decode check in prepare)
__global__ void lzk_decode(const uint4* __restrict__ wz, uint4* __restrict__ outp, int nblk, uint32_t q4) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;  // (row block, chunk) * 32 + lane
  if (i >= nblk * 32) return;
  const int bc = i >> 5, lane = i & 31;
  const uint4* p = wz + (size_t)bc * CHU + lane;
  const uint4 s0 = p[0], s1 = p[32], cc = p[64];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint4& s = k < 2 ? s0 : s1;
    const uint32_t c = k == 0 ? cc.x : k == 1 ? cc.y : k == 2 ? cc.z : cc.w;
    uint32_t a[4];
    dec8((k & 1) ? s.z : s.x, (k & 1) ? s.w : s.y, c, q4, a);
    outp[((size_t)bc * 4 + k) * 32 + lane] = make_uint4(a[0], a[1], a[2], a[3]);
  }
}

}  // namespace lzk

// variant id -> (NB, RBW, D, MINB, GM)
#define LZK_VARIANTS(X) \
  X(0, 1, 1, 2, 2, 1) X(1, 1, 1, 3, 2, 1) X(2, 1, 1, 4, 2, 1) X(3, 1, 2, 2, 2, 1) \
  X(4, 2, 1, 2, 2, 1) X(5, 2, 1, 3, 2, 1) X(6, 2, 2, 2, 2, 1) \
  X(7, 4, 1, 1, 2, 1) X(8, 4, 1, 2, 2, 1) X(9, 4, 2, 1, 2, 1) X(10, 4, 2, 2, 1, 1) \
  X(11, 1, 1, 6, 1, 1) X(12, 1, 2, 3, 1, 1) X(13, 4, 4, 1, 1, 1) X(14, 2, 2, 3, 1, 1) X(15, 2, 4, 1, 1, 1) \
  X(16, 1, 1, 3, 3, 1) X(17, 1, 1, 2, 4, 1) \
  X(20, 1, 1, 2, 2, 0) X(21, 1, 1, 4, 2, 0) X(22, 2, 1, 3, 2, 0) X(23, 2, 2, 2, 2, 0) \
  X(30, 1, 1, 2, 2, 2) X(31, 1, 1, 3, 2, 2) X(32, 1, 1, 4, 2, 2) X(33, 1, 2, 2, 2, 2) X(34, 2, 1, 2, 2, 2) \
  X(35, 2, 1, 3, 2, 2) X(36, 2, 2, 2, 2, 2) X(37, 4, 1, 1, 2, 2) X(38, 4, 1, 2, 2, 2) X(39, 4, 2, 1, 2, 2) \
  X(40, 4, 2, 2, 1, 2) X(41, 1, 1, 6, 1, 2) X(42, 2, 2, 3, 1, 2) X(43, 2, 4, 1, 1, 2) X(44, 1, 1, 2, 4, 2) \
  X(45, 4, 4, 1, 1, 2) \
  X(50, 1, 1, 2, 2, 3) X(51, 1, 1, 4, 2, 3) X(52, 1, 1, 2, 4, 3) X(53, 2, 1, 3, 2, 3) X(54, 2, 2, 2, 2, 3) \
  X(55, 4, 2, 1, 2, 3) X(56, 4, 1, 1, 2, 3) X(57, 1, 1, 3, 2, 3) X(58, 2, 1, 2, 2, 3) X(59, 4, 2, 2, 1, 3) \
  X(60, 1, 1, 2, 2, 4) X(61, 1, 1, 4, 2, 4) X(62, 1, 1, 2, 4, 4) X(63, 2, 1, 3, 2, 4) X(64, 2, 2, 2, 2, 4) \
  X(65, 4, 2, 1, 2, 4) X(66, 4, 1, 1, 2, 4) X(67, 1, 1, 3, 2, 4) X(68, 2, 1, 2, 2, 4) X(69, 4, 2, 2, 1, 4) \
  X(70, 4, 1, 2, 2, 4) \
  X(80, 1, 1, 2, 2, 5) X(81, 1, 1, 4, 2, 5) X(82, 1, 1, 2, 4, 5) X(83, 2, 1, 3, 2, 5) X(84, 2, 2, 2, 2, 5) \
  X(85, 4, 2, 1, 2, 5) X(86, 4, 1, 1, 2, 5) X(87, 1, 1, 3, 2, 5) X(88, 2, 1, 2, 2, 5) X(89, 4, 2, 2, 1, 5) \
  X(90, 4, 1, 2, 2, 5)

int64_t lzk_launch(int64_t var, int64_t wz, int64_t rec, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K,
                   int64_t S, int64_t evict, int64_t minsmem, int64_t q4, double neg_wa, int64_t patch,
                   int64_t stream) {
#define X(VID, NB_, RBW_, D_, MB_, GM_) \
  if (var == VID) return lzk::launch<NB_, RBW_, D_, MB_, GM_>((const void*)wz, (const void*)rec, (const void*)x, (void*)out, \
      (int)M, (int)N, (int)K, (int)S, (int)evict, (int)minsmem, (uint32_t)q4, (float)neg_wa, (int)patch, \
      (cudaStream_t)stream);
  LZK_VARIANTS(X)
#undef X
  return -1000;
}

int64_t lzk_occupancy(int64_t var, int64_t S, int64_t smem_extra) {
  // CTAs per SM (S == 1) or max co-resident clusters (S > 1) at this variant's smem (patch area included)
#define X(VID, NB_, RBW_, D_, MB_, GM_)                                                             \
  if (var == VID) {                                                                                  \
    int smem = lzk::smem_bytes<NB_, RBW_, D_, MB_, GM_>((int)S, 1);                                  \
    if (smem < smem_extra) smem = (int)smem_extra;                                                  \
    auto kern = lzk::lzk_kernel<NB_, RBW_, D_, MB_, GM_>;                                            \
    if (lzk::ensure_smem<NB_, RBW_, D_, MB_, GM_>(smem)) return -1;                                  \
    if (S == 1) {                                                                                   \
      int nb_ = 0;                                                                                  \
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb_, kern, lzk::WK * 32, smem) != cudaSuccess) { \
        cudaGetLastError(); return -2; }                                                            \
      return nb_;                                                                                   \
    }                                                                                               \
    cudaLaunchConfig_t cfg = {};                                                                    \
    cudaLaunchAttribute at[1];                                                                      \
    cfg.gridDim = dim3((unsigned)(16 * S), 1, 1);                                                   \
    cfg.blockDim = dim3(lzk::WK * 32, 1, 1);                                                        \
    cfg.dynamicSmemBytes = (size_t)smem;                                                            \
    at[0].id = cudaLaunchAttributeClusterDimension;                                                 \
    at[0].val.clusterDim.x = (unsigned)S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;   \
    cfg.attrs = at; cfg.numAttrs = 1;                                                               \
    int n = 0;                                                                                      \
    if (cudaOccupancyMaxActiveClusters(&n, (void*)kern, &cfg) != cudaSuccess) { cudaGetLastError(); return -3; } \
    return n;                                                                                       \
  }
  LZK_VARIANTS(X)
#undef X
  return -1000;
}

int64_t lzk_decode_launch(int64_t wz, int64_t outp, int64_t nblk, int64_t q4, int64_t stream) {
  lzk::lzk_decode<<<(unsigned)((nblk * 32 + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
      (const uint4*)wz, (uint4*)outp, (int)nblk, (uint32_t)q4);
  cudaError_t e = cudaGetLastError();
  return (int)e;
}
"""
_LZK_CPP = """
int64_t lzk_launch(int64_t var, int64_t wz, int64_t rec, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K,
                   int64_t S, int64_t evict, int64_t minsmem, int64_t q4, double neg_wa, int64_t patch,
                   int64_t stream);
int64_t lzk_occupancy(int64_t var, int64_t S, int64_t smem_extra);
int64_t lzk_decode_launch(int64_t wz, int64_t outp, int64_t nblk, int64_t q4, int64_t stream);
"""
# variant id -> (NB, RBW, D, GM); keep in sync with LZK_VARIANTS above
LZK_VARS = {0: (1, 1, 2, 1), 1: (1, 1, 3, 1), 2: (1, 1, 4, 1), 3: (1, 2, 2, 1), 4: (2, 1, 2, 1), 5: (2, 1, 3, 1),
            6: (2, 2, 2, 1), 7: (4, 1, 1, 1), 8: (4, 1, 2, 1), 9: (4, 2, 1, 1), 10: (4, 2, 2, 1), 11: (1, 1, 6, 1),
            12: (1, 2, 3, 1), 13: (4, 4, 1, 1), 14: (2, 2, 3, 1), 15: (2, 4, 1, 1), 16: (1, 1, 3, 1), 17: (1, 1, 2, 1),
            20: (1, 1, 2, 0), 21: (1, 1, 4, 0), 22: (2, 1, 3, 0), 23: (2, 2, 2, 0),
            30: (1, 1, 2, 2), 31: (1, 1, 3, 2), 32: (1, 1, 4, 2), 33: (1, 2, 2, 2), 34: (2, 1, 2, 2), 35: (2, 1, 3, 2),
            36: (2, 2, 2, 2), 37: (4, 1, 1, 2), 38: (4, 1, 2, 2), 39: (4, 2, 1, 2), 40: (4, 2, 2, 2), 41: (1, 1, 6, 2),
            42: (2, 2, 3, 2), 43: (2, 4, 1, 2), 44: (1, 1, 2, 2), 45: (4, 4, 1, 2),
            50: (1, 1, 2, 3), 51: (1, 1, 4, 3), 52: (1, 1, 2, 3), 53: (2, 1, 3, 3), 54: (2, 2, 2, 3), 55: (4, 2, 1, 3),
            56: (4, 1, 1, 3), 57: (1, 1, 3, 3), 58: (2, 1, 2, 3), 59: (4, 2, 2, 3),
            60: (1, 1, 2, 4), 61: (1, 1, 4, 4), 62: (1, 1, 2, 4), 63: (2, 1, 3, 4), 64: (2, 2, 2, 4), 65: (4, 2, 1, 4),
            66: (4, 1, 1, 4), 67: (1, 1, 3, 4), 68: (2, 1, 2, 4), 69: (4, 2, 2, 4), 70: (4, 1, 2, 4),
            80: (1, 1, 2, 5), 81: (1, 1, 4, 5), 82: (1, 1, 2, 5), 83: (2, 1, 3, 5), 84: (2, 2, 2, 5), 85: (4, 2, 1, 5),
            86: (4, 1, 1, 5), 87: (1, 1, 3, 5), 88: (2, 1, 2, 5), 89: (4, 2, 2, 5), 90: (4, 1, 2, 5)}
LZK_CAP = 64  # exception slots per 16-row block (lzk::CAP)
LZK_RECW = 160  # int32 per exception record (lzk::RECW)
LZK_MAX_RATE = 1e-3  # a layer with more exceptions than this keeps the plain-BF16 path
LZK_MAX_ROWS = 2  # CTA rows of MT = 8*NB tokens (grid.y); W is re-read from L2 by the second row
_LZK = None
_LZK_ERR = ""


def _lzk_build():
    global _LZK, _LZK_ERR
    if _LZK is not None or _LZK_ERR:
        return _LZK
    t0 = time.time()
    try:
        import hashlib
        import tempfile

        from torch.utils.cpp_extension import load_inline

        cc = torch.cuda.get_device_capability()
        arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] >= 9 else "")
        tag = hashlib.md5((_LZK_SRC + _LZK_CPP).encode()).hexdigest()[:10]
        bdir = os.path.join(tempfile.gettempdir(), f"okc_lzk_{arch}_{tag}")
        os.makedirs(bdir, exist_ok=True)
        _LZK = load_inline("okc_lzk", _LZK_CPP, cuda_sources=_LZK_SRC,
                           functions=["lzk_launch", "lzk_occupancy", "lzk_decode_launch"],
                           extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
                           build_directory=bdir, verbose=False)
        print(f"[lzk] built in {time.time() - t0:.1f}s for sm_{arch}", flush=True)
    except Exception as e:  # noqa: BLE001
        _LZK = None
        _LZK_ERR = f"{type(e).__name__}: {str(e)[-300:]}"
        print(f"[lzk] BUILD FAILED after {time.time() - t0:.1f}s: {_LZK_ERR}", flush=True)
    return _LZK


def _lzk_frag(t):
    """[N, K] (any dtype) -> lsk fragment order [N/16, K/64, 4, 32, 8] (same permutation as _lsk_pack)."""
    n, k = t.shape
    v = t.contiguous().view(n // 16, 2, 8, k // 64, 4, 4, 2, 2)  # rb, h, g, c, t, i, p, e
    return v.permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous().view(n // 16, k // 64, 4, 32, 8)


def _lzk_encode(w, q=None, max_rate=LZK_MAX_RATE, planes_only=False):
    """BF16 [N, K] -> (dict(wz planes, rec exception records, q4, neg_wa, ...), None) or (None, reason) if it does not
    compress. The decision depends on the weights only (fixed in prepare). q / max_rate / planes_only: tests only."""
    n, k = w.shape
    if w.dtype != torch.bfloat16 or n % 16 or k % 64 or k > 65535:
        return None, "shape/dtype"
    b = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    if not planes_only and bool(((b >> 7) & 0xFF).eq(255).any()):
        return None, "non-finite weights"
    hi7 = (b >> 8) & 0x7F  # exponent >> 1
    h = torch.bincount(hi7.flatten(), minlength=128).to(torch.int64)
    cs = torch.cat([torch.zeros(1, dtype=torch.int64, device=h.device), h.cumsum(0)])
    win = cs[8:128] - cs[:120]  # win[q] = weights with exponent in [2q, 2q + 16), q = 0..119
    if q is None:
        q = int(win.argmax())
    if 2 * q - 127 < -100 and not planes_only:
        return None, f"window too low (q={q})"
    inw = (hi7 >= q) & (hi7 < q + 8)
    nexc = int((~inw).sum())
    if nexc > max_rate * n * k:
        return None, f"{nexc} exceptions"
    code = torch.where(inw, (hi7 - q) | (((b >> 15) & 1) << 3), torch.zeros_like(b)).to(torch.uint8)
    low = torch.where(inw, b & 0xFF, torch.zeros_like(b)).to(torch.uint8)
    del hi7
    fl = _lzk_frag(low)  # [rb, c, i, lane, 8]
    fc = _lzk_frag(code)
    nrb, nch = n // 16, k // 64
    s = fl.view(nrb, nch, 2, 2, 32, 8).permute(0, 1, 2, 4, 3, 5).reshape(nrb, nch, 2, 32, 16)
    cpl = (fc[..., :4] | (fc[..., 4:] << 4)).permute(0, 1, 3, 2, 4).reshape(nrb, nch, 1, 32, 16)
    wz = torch.cat([s, cpl], dim=2).contiguous().view(-1).view(torch.int32)  # [rb][c][3][32][16 B]
    del fl, fc, s, cpl, code, low
    if planes_only:
        return dict(wz=wz, q=q, q4=q * 0x01010101, nexc=nexc, n=n, k=k), None
    rows, cols = (~inw).nonzero(as_tuple=True)
    rb = rows // 16
    counts = torch.bincount(rb, minlength=nrb)
    if nexc and int(counts.max()) > LZK_CAP:
        return None, f"{int(counts.max())} exceptions in one 16-row block"
    rec = torch.zeros((nrb, LZK_RECW), dtype=torch.int32, device=w.device)
    if nexc:
        starts = torch.cumsum(counts, 0) - counts
        slot = torch.arange(nexc, device=w.device) - starts[rb]  # nonzero() is row-major: sorted by (row, col)
        rl = rows - rb * 16
        rec[rb, slot] = (cols | (rl << 16)).to(torch.int32)
        rec[rb, LZK_CAP + slot] = w[rows, cols].view(torch.int16).to(torch.int32) & 0xFFFF  # BF16 bits
        per = torch.bincount(rows, minlength=n).view(nrb, 16)
        rec[:, 2 * LZK_CAP + 1:2 * LZK_CAP + 17] = per.cumsum(1).to(torch.int32)
    wa = 2.0 ** (2 * q - 127)
    return dict(wz=wz, rec=rec, q=q, q4=q * 0x01010101, neg_wa=-wa, nexc=nexc, n=n, k=k,
                maxblk=int(counts.max()) if nexc else 0, xrows=rows, xcols=cols,
                xbits=(w[rows, cols].view(torch.int16).to(torch.int32) & 0xFFFF).contiguous()), None


def _lzk_verify(w, enc):
    """Bit-exact check of the encoding on this GPU: decoded planes == the lsk pack of W with exceptions replaced by Wa,
    and the records restore every exception's exact BF16 bits."""
    n, k = w.shape
    nblk = (n // 16) * (k // 64)
    dec = torch.empty((n // 16, k // 64, 4, 32, 8), dtype=torch.bfloat16, device=w.device)
    err = _LZK.lzk_decode_launch(enc["wz"].data_ptr(), dec.data_ptr(), nblk, enc["q4"],
                                 torch.cuda.current_stream().cuda_stream)
    if err:
        return f"decode launch error {err}"
    b = w.contiguous().view(torch.int16)
    hi7 = (b.to(torch.int32) >> 8) & 0x7F
    q = enc["q"]
    inw = (hi7 >= q) & (hi7 < q + 8)
    wa_bits = torch.tensor(q << 8, dtype=torch.int16, device=w.device)  # sign 0, exponent 2q, mantissa 0
    exp_pack = _lzk_frag(torch.where(inw, b, wa_bits))
    if not torch.equal(dec.view(torch.int16), exp_pack):
        return "decoded planes differ from the weights"
    # records -> exceptions: rebuild W from (decoded with Wa) + records and compare bitwise
    rec = enc["rec"]
    nrb = n // 16
    rp = rec[:, 2 * LZK_CAP:2 * LZK_CAP + 17].long()
    cnt = rp[:, 16] - rp[:, 0]
    if int(cnt.sum()) != enc["nexc"] or int((~inw).sum()) != enc["nexc"]:
        return "exception count mismatch"
    if enc["nexc"]:
        slot = torch.arange(LZK_CAP, device=w.device)[None, :].expand(nrb, LZK_CAP)
        valid = slot < cnt[:, None]
        # row of each slot from the CSR starts
        rl = (slot[:, :, None] >= rp[:, None, 1:17]).sum(-1)
        rcol = rec[:, :LZK_CAP].long()
        if not torch.equal((rcol >> 16)[valid], rl[valid]):
            return "record rows inconsistent with the CSR starts"
        rows = (torch.arange(nrb, device=w.device)[:, None] * 16 + rl)[valid]
        cols = (rcol & 0xFFFF)[valid]
        vbits = rec[:, LZK_CAP:2 * LZK_CAP][valid]
        if bool((vbits >> 16).any()):
            return "record value slots hold more than 16 bits"
        vals = (vbits << 16).contiguous().view(torch.float32)  # exact BF16 -> FP32 widening
        rebuilt = torch.where(inw, b, wa_bits).clone()
        rebuilt[rows, cols] = vals.to(torch.bfloat16).view(torch.int16)
        if not torch.equal(rebuilt, b) or not torch.equal(vals.to(torch.bfloat16).float(), vals):
            return "records do not restore the weights"
        if bool(inw[rows, cols].any()):
            return "record points at an in-window weight"
    return None


def _lzk_events(w, enc, rbw, s, cap=32):
    """GM 5 event lists for a (RBW, S) geometry: per (tile, cluster rank, warp) up to `cap` exceptions of the chunks that
    warp processes, as int2 (iteration | row block << 10 | row << 12 | column % 64 << 16, BF16 value bits), sorted by
    iteration; empty slots have iteration 0x3FF (never reached). None if a warp would need more than `cap`."""
    n, k = w.shape
    nch, wk = k // 64, 8
    if n % (16 * rbw) or k % 64 or s < 1 or s > nch:
        return None
    tiles = n // (16 * rbw)
    out = torch.zeros((tiles * s * wk * cap, 2), dtype=torch.int32, device=w.device)
    out[:, 0] = 0x3FF
    if enc["nexc"] == 0:
        return out
    rows, cols, vals = enc["xrows"], enc["xcols"], enc["xbits"]
    rb = rows // 16
    tile, rbi, rr = rb // rbw, rb % rbw, rows % 16
    c, o = cols // 64, cols % 64
    lo = torch.tensor([(q * nch) // s for q in range(s)], device=w.device, dtype=torch.int64)
    rank = torch.searchsorted(lo, c, right=True) - 1
    rel = c - lo[rank]
    warp, it = rel % wk, rel // wk
    key = (tile * s + rank) * wk + warp
    order = torch.argsort(key * 4096 + it)
    key, it, rbi, rr, o, vals = key[order], it[order], rbi[order], rr[order], o[order], vals[order]
    counts = torch.bincount(key, minlength=tiles * s * wk)
    if int(counts.max()) > cap:
        return None
    starts = torch.cumsum(counts, 0) - counts
    slot = torch.arange(key.numel(), device=w.device) - starts[key]
    idx = key * cap + slot
    out[idx, 0] = (it | (rbi << 10) | (rr << 12) | (o << 16)).to(torch.int32)
    out[idx, 1] = vals.to(torch.int32)  # BF16 bits
    return out.contiguous()


def _lzk_build_events(w, enc):
    """enc["ev"][(RBW, S)] for every geometry the variants can use (GM 5), skipping ones that overflow."""
    enc["ev"] = {}
    if not any(v[3] == 5 for v in LZK_VARS.values()):
        return enc
    for rbw in sorted({v[1] for v in LZK_VARS.values() if v[3] == 5}):
        for s in (1, 2, 4, 8):
            e = _lzk_events(w, enc, rbw, s)
            if e is not None:
                enc["ev"][(rbw, s)] = e
    return enc


def _lzk_ok(m, n, k, cfg):
    var, s, ev, mins = cfg
    if _LZK is None or var not in LZK_VARS:
        return False
    nb, rbw, d, gm = LZK_VARS[var]
    return m <= LZK_MAX_ROWS * nb * 8 and n % (rbw * 16) == 0 and k % 64 == 0 and 1 <= s <= min(8, k // 64)


def _lzk_run(cfg, x, enc, n):
    var, s, ev, mins = cfg
    m, k = x.shape
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    nb, rbw, d, gm = LZK_VARS[var]
    recp = enc["rec"]
    if gm == 5 and enc["nexc"]:
        recp = enc["ev"].get((rbw, s))
        if recp is None:
            raise RuntimeError(f"lzk {cfg}: no event list for RBW {rbw} S {s}")
    err = _LZK.lzk_launch(var, enc["wz"].data_ptr(), recp.data_ptr(), x.data_ptr(), out.data_ptr(), m, n, k, s,
                          ev, mins, enc["q4"], enc["neg_wa"], 1 if enc["nexc"] else 0,
                          torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"lzk_launch {cfg} m={m} n={n}: cuda error {err}")
    return out


def _lzk_fmt(c):
    var, s, ev, mins = c[1]
    nb, rbw, d, gm = LZK_VARS[var]
    return f"Z{var}:{rbw * 16}x{s}d{d}{('g', '', 'i', 'k', 'p', 'v')[gm]}{'e' if ev else ''}{'P' if mins else ''}"
