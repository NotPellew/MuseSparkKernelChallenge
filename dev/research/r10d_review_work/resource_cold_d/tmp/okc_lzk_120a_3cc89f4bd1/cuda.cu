#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace lzk {

constexpr int WK = 8;     // warps per CTA, all splitting K
constexpr int CAP = 64;    // exception slots per 16-row block (2 per lane)
constexpr int RECW = 160; // int32 per record: col | row_local << 16 [64], BF16 bit pattern in the low 16 bits [64], CSR row starts [17] + pad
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

// GM = exception patch mode (both measured on the H200; the frozen table picks one per shape):
//  1: the output-writing CTA (S == 1, or cluster rank 0) gathers x at its exception columns with 4-byte cp.async
//     straight into smem in the prologue (no register held across the main loop) and patches the final FP32 sums.
//  2: in-loop patch, no gather: every warp keeps its row blocks' records in registers (2 slots per lane); after the
//     MMAs of chunk c a ballot finds the exceptions in chunk c, their x values are already in the B-fragment registers
//     of lane (token, t = (col % 64) / 16) and two shuffles per n8 block move them to the lanes holding the
//     accumulators of (row, token): acc += x * (-Wa), then acc += x * W (exact products), right after that MMA.
// Either way a one-hot probe row is exact: its FP32 value is x * Wa before the patch and x * W after it.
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
  const bool dop = GM == 1 && patch && rank == 0;  // GM 1: this CTA writes the output and applies the patch
  const bool ilp = GM == 2 && patch;                // GM 2: every warp patches its own chunks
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
  // GM 2: per record slot chunk << 16 | row_local << 6 | column % 64 (-1: empty slot)
  int ech[RBW][2];
  auto patchc = [&](int d, int c) {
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
      }
  };
  const int c0 = c_lo + warp;
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < nj) load(d, c0 + d * WK);
  if (ilp) {
#pragma unroll
    for (int r = 0; r < RBW; ++r)
#pragma unroll
      for (int h = 0; h < 2; ++h)
        ech[r][h] = (h * 32 + lane < erp[r])
                        ? ((erc[r][h] & 0xFFFF) >> 6) << 16 | ((erc[r][h] >> 16) & 15) << 6 | (erc[r][h] & 63)
                        : -1;
  }
  if (dop) {  // x at the exception columns: token warp + 8u of this CTA row (zero past M)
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
  }
  for (int j0 = 0; j0 < nj; j0 += D) {
#pragma unroll
    for (int d = 0; d < D; ++d) {
      if (j0 + d < nj) {
        compute(d);
        if (ilp) patchc(d, c0 + (j0 + d) * WK);  // before load() overwrites this chunk's x registers
        if (j0 + d + D < nj) load(d, c0 + (j0 + d + D) * WK);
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
  if (dop) asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  auto fix = [&](float v, int tok, int nl) {
    const int r = nl >> 4, rl = nl & 15;
    const int e1 = prp[r * 32 + rl + 1];
    for (int e = prp[r * 32 + rl]; e < e1; ++e) {
      const uint32_t xw = __float_as_uint(px[(r * MT + tok) * CAP + e]);  // the aligned bf16 pair around col
      const float xe = __uint_as_float((pcol[r * CAP + e] & 1) ? (xw & 0xFFFF0000u) : (xw << 16));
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
  X(0, 1, 1, 2, 2, 1) X(2, 1, 1, 4, 2, 1) X(5, 2, 1, 3, 2, 1) X(17, 1, 1, 2, 4, 1) X(19, 2, 2, 1, 3, 1) \
  X(36, 2, 2, 2, 2, 2) X(39, 4, 2, 1, 2, 2)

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
