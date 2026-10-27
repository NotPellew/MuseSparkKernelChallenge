# ======== appended: lzx_core.py (dev/r9)
# ================================================================ lzx: lzk planes with x staged once per CTA in smem
# Same 12-bit lossless planes as lzk (state["lz"][layer]: exact low byte + 4-bit sign/exponent code, out-of-window
# weights listed per 16-row block and patched exactly), but a different CTA shape for m = 8..32:
#  * lzk/lsk: the 8 warps of a CTA split K and every warp loads its own x fragments from global, so x is re-read from L2
#    once per 16-row block (pooler m32: 128 MB of x through L2 for 50 MB of weights).
#  * lzx: the WN warps of a CTA own different row blocks and share one K range; the CTA's x slice [MT tokens x K/S] is
#    copied once into smem (cp.async: all up front in <= 8 groups, or XS chunks ahead; XOR-swizzled 16-B segments) and
#    every warp reads its B fragments
#    from there; W fragments stream global -> registers as in lzk (D chunks in flight per warp). Split-K across a
#    thread-block cluster of S CTAs; the partials are reduce-scattered over DSMEM (each rank owns BN/S rows, sums the S
#    partials in fixed rank order and writes BF16). Exceptions: after its main loop every warp patches its own FP32
#    partials for the exceptions whose column lies in its CTA's K range: acc += x * (-Wa), then acc += x * W (exact
#    products, x read from the resident smem slice). A one-hot probe row is exact: its partial in the rank owning the
#    column is x * Wa before the patch and x * W after it, the other ranks contribute exact zeros.
_LZX_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace lzx {

constexpr int CAP = 64;    // exception slots per 16-row block (= lzk::CAP)
constexpr int RECW = 160;  // int32 per record (= lzk::RECW)
constexpr int CHU = 96;    // uint4 per (16-row block, 64-wide chunk) (= lzk::CHU)

__device__ __forceinline__ uint4 ldg_w(const uint4* p, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ int ldg_i(const int* p) {
  int v;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, int nbytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(nbytes) : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ float bfbits(int v) { return __uint_as_float(((uint32_t)v) << 16); }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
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

// dynamic smem: rbuf [S][MT][BN/S] fp32 partials (E = MT * BN floats) | xs [nch][MT][64] bf16 (16-B segments swizzled)
template <int NB, int RBW, int WN>
__host__ __device__ constexpr int rbuf_bytes() { return NB * 8 * WN * RBW * 16 * 4; }

template <int NB, int RBW, int D, int WN, int XS, int MINB>
__global__ void __launch_bounds__(WN * 32, MINB)
lzx_kernel(const uint4* __restrict__ wz, const int* __restrict__ rec, const __nv_bfloat16* __restrict__ x,
           __nv_bfloat16* __restrict__ out, int M, int N, int K, int S, int evict, uint32_t q4, float neg_wa,
           int patch) {
  constexpr int MT = NB * 8;
  constexpr int BN = WN * RBW * 16;
  constexpr int NT = WN * 32;
  constexpr bool RING = XS < 0;        // XS = -R: x through a ring of R chunk slots (not resident), in-loop patch
  constexpr int RG = RING ? -XS : 1;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  float* rbuf = reinterpret_cast<float*>(smem_raw);
  const uint32_t xs_base = (uint32_t)__cvta_generic_to_shared(smem_raw + rbuf_bytes<NB, RBW, WN>());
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
  const int nch = c_hi - c_lo;
  uint64_t pol;
  if (evict) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));

  // x chunk cc of this CTA's K range -> xs[cc][tok][64]: segment s of token row tok at (s ^ (tok & 7)) * 16 B
  auto stage_x = [&](int cc) {
    const int c = c_lo + cc;
    const int sl = RING ? cc % RG : cc;
#pragma unroll
    for (int i0 = 0; i0 < MT * 8; i0 += NT) {
      const int i = i0 + threadIdx.x;
      if (MT * 8 % NT == 0 || i < MT * 8) {
        const int tok = i >> 3, s = i & 7;
        const bool ok = m0 + tok < M;
        const __nv_bfloat16* src = x + (size_t)(ok ? m0 + tok : 0) * K + c * 64 + s * 8;
        cp16(xs_base + (uint32_t)(((sl * MT + tok) * 8 + (s ^ (tok & 7))) * 16), src, ok ? 16 : 0);
      }
    }
  };
  const int rb0 = (tile * WN + warp) * RBW;  // this warp's first 16-row block
  const uint4* wb = wz + (size_t)rb0 * NCH * CHU + lane;
  uint4 wa[D][RBW][3];
  auto load = [&](int d, int cc) {
#pragma unroll
    for (int r = 0; r < RBW; ++r)
#pragma unroll
      for (int q = 0; q < 3; ++q) wa[d][r][q] = ldg_w(wb + ((size_t)r * NCH + c_lo + cc) * CHU + q * 32, pol);
  };
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < nch) load(d, d);

  // x: XS == 0 -> the whole slice up front in NG <= 8 commit groups of XB chunks (one barrier per group);
  //    XS >= 2 -> XS - 1 chunks ahead, one commit group and one barrier per chunk
  const int XB = XS == 0 ? (nch + 7) >> 3 : 1;
  const int NG = XS == 0 ? (nch + XB - 1) / XB : 0;
  if (XS == 0) {
    for (int gi = 0; gi < NG; ++gi) {
      const int ce = min(nch, (gi + 1) * XB);
      for (int cc = gi * XB; cc < ce; ++cc) stage_x(cc);
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  } else {
    constexpr int AHEAD = RING ? RG - 1 : XS - 1;
#pragma unroll
    for (int cc = 0; cc < AHEAD; ++cc) {
      if (cc < nch) stage_x(cc);
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  }

  // this warp's exception records (2 slots per lane per row block), consumed after the main loop
  int erc[RBW][2], ew[RBW][2], ecnt[RBW];
  if (patch) {
#pragma unroll
    for (int r = 0; r < RBW; ++r) {
      const int* rr = rec + (size_t)(rb0 + r) * RECW;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        erc[r][h] = ldg_i(rr + h * 32 + lane);
        ew[r][h] = ldg_i(rr + CAP + h * 32 + lane);
      }
      ecnt[r] = ldg_i(rr + 2 * CAP + 16);
    }
  }

  float acc[RBW][NB][4];
#pragma unroll
  for (int r = 0; r < RBW; ++r)
#pragma unroll
    for (int j = 0; j < NB; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;

  auto compute = [&](int d, int sl) {
    uint4 xl[NB], xh[NB];
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      const uint32_t rowa = xs_base + (uint32_t)((sl * MT + 8 * j + g) * 128);
      xl[j] = lds128(rowa + (uint32_t)(((2 * t) ^ g) * 16));
      xh[j] = lds128(rowa + (uint32_t)(((2 * t + 1) ^ g) * 16));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t a[RBW][4];
#pragma unroll
      for (int r = 0; r < RBW; ++r) {
        const uint4& s = wa[d][r][i >> 1];
        const uint4& cw = wa[d][r][2];
        const uint32_t c = i == 0 ? cw.x : i == 1 ? cw.y : i == 2 ? cw.z : cw.w;
        dec8((i & 1) ? s.z : s.x, (i & 1) ? s.w : s.y, c, q4, a[r]);
      }
#pragma unroll
      for (int j = 0; j < NB; ++j) {
        const uint4& xx = (i >> 1) ? xh[j] : xl[j];
        const uint32_t b0 = (i & 1) ? xx.z : xx.x, b1 = (i & 1) ? xx.w : xx.y;
#pragma unroll
        for (int r = 0; r < RBW; ++r) mma16816(acc[r][j], a[r], b0, b1);
      }
    }
  };

  // exception patch of one record slot set (msk = lanes whose record to apply), x of chunk slot sl from smem:
  // acc += x * (-Wa), then acc += x * W (exact products), on this warp's own FP32 partials
  auto patch_msk = [&](int r, int h, unsigned msk, int ring_sl) {
    while (msk) {
      const int src = __ffs(msk) - 1;
      msk &= msk - 1;
      const int rc = __shfl_sync(0xffffffffu, erc[r][h], src);
      const float wv = bfbits(__shfl_sync(0xffffffffu, ew[r][h], src));
      const int col = rc & 0xFFFF, rl = (rc >> 16) & 15;
      const int sl = RING ? ring_sl : (col >> 6) - c_lo, o = col & 63;
#pragma unroll
      for (int j = 0; j < NB; ++j)
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const int tok = 8 * j + 2 * t + q;
          const uint32_t ad = xs_base + (uint32_t)((sl * MT + tok) * 128 + (((o >> 3) ^ (tok & 7)) * 16) + (o & 7) * 2);
          unsigned short hb;
          asm volatile("ld.shared.u16 %0, [%1];" : "=h"(hb) : "r"(ad));
          const float xe = __uint_as_float(((uint32_t)hb) << 16);
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const float a0 = acc[r][j][hh * 2 + q];
            const float u = __fadd_rn(__fadd_rn(a0, __fmul_rn(xe, neg_wa)), __fmul_rn(xe, wv));
            acc[r][j][hh * 2 + q] = (g == (rl & 7) && hh == (rl >> 3)) ? u : a0;
          }
        }
    }
  };

  for (int j0 = 0; j0 < nch; j0 += D) {
#pragma unroll
    for (int d = 0; d < D; ++d) {
      const int cc = j0 + d;
      if (cc < nch) {  // uniform over the CTA (all warps share the K range)
        if (XS == 0) {
          if (cc % XB == 0) {  // group cc / XB: this thread's copies, then everyone's
            const int pend = NG - 1 - cc / XB;  // later groups may stay in flight (0..7)
            switch (pend) {
              case 0: asm volatile("cp.async.wait_group 0;" ::: "memory"); break;
              case 1: asm volatile("cp.async.wait_group 1;" ::: "memory"); break;
              case 2: asm volatile("cp.async.wait_group 2;" ::: "memory"); break;
              case 3: asm volatile("cp.async.wait_group 3;" ::: "memory"); break;
              case 4: asm volatile("cp.async.wait_group 4;" ::: "memory"); break;
              case 5: asm volatile("cp.async.wait_group 5;" ::: "memory"); break;
              case 6: asm volatile("cp.async.wait_group 6;" ::: "memory"); break;
              default: asm volatile("cp.async.wait_group 7;" ::: "memory"); break;
            }
            __syncthreads();
          }
        } else if (RING) {
          // chunk cc landed (own copies, then everyone's) AND every warp is done with chunk cc - 1 (compute + patch),
          // so its slot (cc - 1) % RG = (cc + RG - 1) % RG may be refilled only after this barrier
          asm volatile("cp.async.wait_group %0;" :: "n"(RING ? RG - 2 : 0) : "memory");
          __syncthreads();
          if (cc + RG - 1 < nch) stage_x(cc + RG - 1);
          asm volatile("cp.async.commit_group;" ::: "memory");
        } else {
          if (cc + XS - 1 < nch) stage_x(cc + XS - 1);  // resident: own slot per chunk, never refilled
          asm volatile("cp.async.commit_group;" ::: "memory");
          asm volatile("cp.async.wait_group %0;" :: "n"(XS > 0 ? XS - 1 : 0) : "memory");  // own copies of chunk cc
          __syncthreads();                                                                // everyone's copies
        }
        compute(d, RING ? cc % RG : cc);
        if (RING && patch) {  // exceptions of this chunk, right after its MMAs, while its x slot is still valid
#pragma unroll
          for (int r = 0; r < RBW; ++r)
#pragma unroll
            for (int h = 0; h < 2; ++h)
              patch_msk(r, h, __ballot_sync(0xffffffffu, h * 32 + lane < ecnt[r] &&
                                                           ((erc[r][h] & 0xFFFF) >> 6) == c_lo + cc), cc % RG);
        }
        if (cc + D < nch) load(d, cc + D);
      }
    }
  }
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();  // (no-op for the data: every chunk was waited for above; keeps the exit path simple)

  // resident x: exceptions in this CTA's K range, on this warp's own FP32 partials (x from the resident smem slice)
  if (!RING && patch) {
#pragma unroll
    for (int r = 0; r < RBW; ++r)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int ch = (erc[r][h] & 0xFFFF) >> 6;
        patch_msk(r, h, __ballot_sync(0xffffffffu, h * 32 + lane < ecnt[r] && ch >= c_lo && ch < c_hi), 0);
      }
  }

  // reduce-scatter: rank o owns rows [o * RO, (o + 1) * RO) of the tile; partial of rank s -> owner's rbuf[s][tok][row]
  const int RO = BN / S;
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // every CTA of the cluster has started
#pragma unroll
  for (int r = 0; r < RBW; ++r)
#pragma unroll
    for (int j = 0; j < NB; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int row = (warp * RBW + r) * 16 + g + 8 * (e >> 1);
        const int tok = 8 * j + 2 * t + (e & 1);
        const int own = row / RO;
        float* dst = rbuf + (rank * MT + tok) * RO + (row - own * RO);
        if (S == 1) {
          *dst = acc[r][j][e];
        } else {
          uint32_t loc = (uint32_t)__cvta_generic_to_shared(dst), rem;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(loc), "r"(own));
          asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(rem), "f"(acc[r][j][e]) : "memory");
        }
      }
  if (S > 1) asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  else __syncthreads();
  const size_t obase = (size_t)m0 * N + (size_t)tile * BN + (size_t)rank * RO;
  for (int q = threadIdx.x; q < MT * RO; q += NT) {
    const int tok = q / RO, rl = q - tok * RO;
    float v = rbuf[tok * RO + rl];
    for (int s = 1; s < S; ++s) v += rbuf[(s * MT + tok) * RO + rl];
    if (m0 + tok < M) out[obase + (size_t)tok * N + rl] = __float2bfloat16_rn(v);
  }
}

// the kernel's max-dynamic-smem attribute only ever grows (launch and occupancy queries share this one static)
template <int NB, int RBW, int D, int WN, int XS, int MINB>
int ensure_smem(int smem) {
  static int smem_set = 48 * 1024;
  if (smem > smem_set) {
    cudaError_t e = cudaFuncSetAttribute(lzx_kernel<NB, RBW, D, WN, XS, MINB>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) { cudaGetLastError(); return (int)e; }
    smem_set = smem;
  }
  return 0;
}

template <int NB, int RBW, int D, int WN, int XS, int MINB>
int launch(const void* wz, const void* rec, const void* x, void* out, int M, int N, int K, int S, int evict,
           uint32_t q4, float neg_wa, int patch, int smem, cudaStream_t stream) {
  auto kern = lzx_kernel<NB, RBW, D, WN, XS, MINB>;
  const int es = ensure_smem<NB, RBW, D, WN, XS, MINB>(smem);
  if (es) return es;
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[1];
  cfg.gridDim = dim3((unsigned)(N / (WN * RBW * 16) * S), (unsigned)((M + NB * 8 - 1) / (NB * 8)), 1);
  cfg.blockDim = dim3(WN * 32, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = stream;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)S;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = S > 1 ? 1 : 0;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, (const uint4*)wz, (const int*)rec, (const __nv_bfloat16*)x,
                                     (__nv_bfloat16*)out, M, N, K, S, evict, q4, neg_wa, patch);
  if (e != cudaSuccess) cudaGetLastError();
  return (int)e;
}

template <int NB, int RBW, int D, int WN, int XS, int MINB>
int occupancy(int S, int smem) {
  auto kern = lzx_kernel<NB, RBW, D, WN, XS, MINB>;
  if (ensure_smem<NB, RBW, D, WN, XS, MINB>(smem)) return -1;
  if (S == 1) {
    int nb = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kern, WN * 32, smem) != cudaSuccess) { cudaGetLastError(); return -2; }
    return nb;
  }
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[1];
  cfg.gridDim = dim3((unsigned)(16 * S), 1, 1);
  cfg.blockDim = dim3(WN * 32, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, (void*)kern, &cfg) != cudaSuccess) { cudaGetLastError(); return -3; }
  return n;
}

}  // namespace lzx

// variant id -> (NB, RBW, D, WN, XS, MINB)
#define LZX_VARIANTS(X) \
  X(100, 4, 1, 4, 8, 0, 1) X(101, 4, 1, 2, 8, 0, 2) X(102, 4, 2, 2, 4, 0, 2) X(103, 4, 1, 3, 4, 0, 2) \
  X(104, 4, 1, 4, 8, 4, 1) X(105, 4, 1, 2, 8, 3, 2) \
  X(110, 2, 1, 4, 8, 0, 1) X(111, 2, 1, 2, 8, 0, 2) X(112, 2, 2, 2, 4, 0, 2) X(113, 2, 1, 3, 4, 0, 2) \
  X(114, 2, 1, 4, 8, 4, 1) X(115, 2, 1, 2, 8, 3, 2) \
  X(120, 1, 1, 4, 8, 0, 1) X(122, 1, 2, 2, 4, 0, 2) X(123, 1, 1, 4, 4, 0, 2) X(124, 1, 1, 4, 2, 0, 4) \
  X(130, 8, 1, 2, 8, 0, 1) X(131, 8, 2, 2, 4, 0, 1) \
  X(140, 4, 1, 4, 8, -4, 1) X(141, 4, 1, 2, 8, -4, 2) X(142, 4, 2, 2, 4, -4, 2) X(143, 4, 1, 3, 4, -4, 3) \
  X(150, 2, 1, 4, 8, -4, 1) X(151, 2, 1, 2, 8, -4, 2) X(152, 2, 2, 2, 4, -4, 2) X(153, 2, 1, 3, 4, -4, 3)

int64_t lzx_launch(int64_t var, int64_t wz, int64_t rec, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K,
                   int64_t S, int64_t evict, int64_t q4, double neg_wa, int64_t patch, int64_t smem, int64_t stream) {
#define X(VID, NB_, RBW_, D_, WN_, XS_, MB_) \
  if (var == VID) return lzx::launch<NB_, RBW_, D_, WN_, XS_, MB_>((const void*)wz, (const void*)rec, (const void*)x, \
      (void*)out, (int)M, (int)N, (int)K, (int)S, (int)evict, (uint32_t)q4, (float)neg_wa, (int)patch, (int)smem, \
      (cudaStream_t)stream);
  LZX_VARIANTS(X)
#undef X
  return -1000;
}

int64_t lzx_occupancy(int64_t var, int64_t S, int64_t smem) {
#define X(VID, NB_, RBW_, D_, WN_, XS_, MB_) \
  if (var == VID) return lzx::occupancy<NB_, RBW_, D_, WN_, XS_, MB_>((int)S, (int)smem);
  LZX_VARIANTS(X)
#undef X
  return -1000;
}
"""
_LZX_CPP = """
int64_t lzx_launch(int64_t var, int64_t wz, int64_t rec, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K,
                   int64_t S, int64_t evict, int64_t q4, double neg_wa, int64_t patch, int64_t smem, int64_t stream);
int64_t lzx_occupancy(int64_t var, int64_t S, int64_t smem);
"""
# variant id -> (NB, RBW, D, WN, XS); keep in sync with LZX_VARIANTS above
LZX_VARS = {100: (4, 1, 4, 8, 0), 101: (4, 1, 2, 8, 0), 102: (4, 2, 2, 4, 0), 103: (4, 1, 3, 4, 0),
            104: (4, 1, 4, 8, 4), 105: (4, 1, 2, 8, 3),
            110: (2, 1, 4, 8, 0), 111: (2, 1, 2, 8, 0), 112: (2, 2, 2, 4, 0), 113: (2, 1, 3, 4, 0),
            114: (2, 1, 4, 8, 4), 115: (2, 1, 2, 8, 3),
            120: (1, 1, 4, 8, 0), 122: (1, 2, 2, 4, 0), 123: (1, 1, 4, 4, 0), 124: (1, 1, 4, 2, 0),
            130: (8, 1, 2, 8, 0), 131: (8, 2, 2, 4, 0),
            140: (4, 1, 4, 8, -4), 141: (4, 1, 2, 8, -4), 142: (4, 2, 2, 4, -4), 143: (4, 1, 3, 4, -4),
            150: (2, 1, 4, 8, -4), 151: (2, 1, 2, 8, -4), 152: (2, 2, 2, 4, -4), 153: (2, 1, 3, 4, -4)}
# XS 0: whole x slice resident, loaded up front (<= 8 barriers); XS >= 2: resident, XS - 1 chunks ahead;
# XS = -R: ring of R chunk slots (smem independent of K / S), exceptions patched in the loop
LZX_MAX_ROWS = 2  # CTA rows of MT = 8*NB tokens (grid.y); W is re-read from L2 by the second row
LZX_SMEM_MAX = 227 * 1024
_LZX = None
_LZX_ERR = ""


def _lzx_build():
    global _LZX, _LZX_ERR
    if _LZX is not None or _LZX_ERR:
        return _LZX
    t0 = time.time()
    try:
        import hashlib
        import tempfile

        from torch.utils.cpp_extension import load_inline

        cc = torch.cuda.get_device_capability()
        arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] >= 9 else "")
        tag = hashlib.md5((_LZX_SRC + _LZX_CPP).encode()).hexdigest()[:10]
        bdir = os.path.join(tempfile.gettempdir(), f"okc_lzx_{arch}_{tag}")
        os.makedirs(bdir, exist_ok=True)
        _LZX = load_inline("okc_lzx", _LZX_CPP, cuda_sources=_LZX_SRC, functions=["lzx_launch", "lzx_occupancy"],
                           extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
                           build_directory=bdir, verbose=False)
        print(f"[lzx] built in {time.time() - t0:.1f}s for sm_{arch}", flush=True)
    except Exception as e:  # noqa: BLE001
        _LZX = None
        _LZX_ERR = f"{type(e).__name__}: {str(e)[-300:]}"
        print(f"[lzx] BUILD FAILED after {time.time() - t0:.1f}s: {_LZX_ERR}", flush=True)
    return _LZX


def _lzx_smem(var, m, k, s):
    nb, rbw, d, wn, xs = LZX_VARS[var]
    nch_max = -(-(k // 64) // s)
    return nb * 8 * wn * rbw * 16 * 4 + (-xs if xs < 0 else nch_max) * nb * 8 * 128


def _lzx_ok(m, n, k, cfg):
    var, s, ev, _ = cfg
    if _LZX is None or var not in LZX_VARS:
        return False
    nb, rbw, d, wn, xs = LZX_VARS[var]
    bn = wn * rbw * 16
    return (m <= LZX_MAX_ROWS * nb * 8 and n % bn == 0 and k % 64 == 0 and k <= 65535 and 1 <= s <= 8
            and bn % s == 0 and s <= k // 64 and _lzx_smem(var, m, k, s) <= LZX_SMEM_MAX)


def _lzx_run(cfg, x, enc, n):
    var, s, ev, _ = cfg
    m, k = x.shape
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    err = _LZX.lzx_launch(var, enc["wz"].data_ptr(), enc["rec"].data_ptr(), x.data_ptr(), out.data_ptr(), m, n, k, s,
                          ev, enc["q4"], enc["neg_wa"], 1 if enc["nexc"] else 0, _lzx_smem(var, m, k, s),
                          torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"lzx_launch {cfg} m={m} n={n}: cuda error {err}")
    return out


def _lzx_fmt(c):
    var, s, ev, _ = c[1]
    nb, rbw, d, wn, xs = LZX_VARS[var]
    return f"X{var}:{wn}w{rbw * 16}x{s}d{d}{'e' if ev else ''}"
