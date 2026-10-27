#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace lsk {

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
  asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void mma16816(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ uint32_t u4c(const uint4& v, int k) { return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w; }
// 8 weights of one lane's k16 A fragment: s0 / s1 = low bytes of elements 0-3 / 4-7, cw = their 4-bit codes
// (byte j: low nibble element j, high nibble element 4 + j). High byte = sign << 7 | (code & 7) + Q.
__device__ __forceinline__ uint4 dec8(uint32_t s0, uint32_t s1, uint32_t cw, uint32_t q4) {
  const uint32_t hl = ((cw << 4) & 0x80808080u) | ((cw & 0x07070707u) + q4);
  const uint32_t hh = (cw & 0x80808080u) | (((cw >> 4) & 0x07070707u) + q4);
  uint4 a;
  a.x = prmt(s0, hl, 0x5140);
  a.y = prmt(s0, hl, 0x7362);
  a.z = prmt(s1, hh, 0x5140);
  a.w = prmt(s1, hh, 0x7362);
  return a;
}

constexpr int WK = 8;  // warps per CTA, all splitting K

template <int NB, int RBW, bool COMP>
__host__ __device__ constexpr int smem_bytes(int S, int cap) {
  return (WK + (S > 1 ? S : 0)) * NB * 8 * RBW * 16 * 4 + (COMP && cap > 0 ? cap * NB * 8 * 4 + cap * 4 + (RBW * 16 + 1) * 4 : 0);
}

template <int NB, int RBW, int D, bool HILO, int MINB, bool COMP>
__global__ void __launch_bounds__(WK * 32, MINB)
lsk_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
           int M, int N, int K, int S, int evict,
           const int* __restrict__ xent, const int* __restrict__ xoff, int cap, uint32_t q4, float neg_wa) {
  constexpr int MT = NB * 8;
  constexpr int FR = HILO ? 2 : 1;
  constexpr int BN = RBW * 16;
  constexpr int E = MT * BN;
  constexpr int NQ = COMP ? 3 : 4 * FR;  // uint4 per lane per (row block, 64-wide chunk)
  constexpr int CHU = NQ * 32;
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
  uint64_t pol;
  if (evict) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));

  const uint4* wb = wp + (size_t)tile * RBW * NCH * CHU + lane;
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

  uint4 wa[D][RBW][NQ];
  uint4 xb[D][NB][2];
  auto load = [&](int d, int c) {
#pragma unroll
    for (int r = 0; r < RBW; ++r)
#pragma unroll
      for (int q = 0; q < NQ; ++q) wa[d][r][q] = ldg_w(wb + ((size_t)r * NCH + c) * CHU + q * 32, pol);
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
      if constexpr (COMP) {
        uint4 af[RBW];
#pragma unroll
        for (int r = 0; r < RBW; ++r)
          af[r] = dec8(u4c(wa[d][r][i >> 1], 2 * (i & 1)), u4c(wa[d][r][i >> 1], 2 * (i & 1) + 1),
                       u4c(wa[d][r][2], i), q4);
#pragma unroll
        for (int j = 0; j < NB; ++j) {
          const uint4& xx = xb[d][j][i >> 1];
          const uint32_t b0 = (i & 1) ? xx.z : xx.x, b1 = (i & 1) ? xx.w : xx.y;
#pragma unroll
          for (int r = 0; r < RBW; ++r) mma16816(acc[r][j], af[r], b0, b1);
        }
      } else {
#pragma unroll
        for (int j = 0; j < NB; ++j) {
          const uint4& xx = xb[d][j][i >> 1];
          const uint32_t b0 = (i & 1) ? xx.z : xx.x, b1 = (i & 1) ? xx.w : xx.y;
#pragma unroll
          for (int r = 0; r < RBW; ++r) {
            mma16816(acc[r][j], wa[d][r][i * FR], b0, b1);
            if constexpr (HILO) mma16816(acc[r][j], wa[d][r][i * FR + 1], b0, b1);
          }
        }
      }
    }
  };
  const int c0 = c_lo + warp;
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < nj) load(d, c0 + d * WK);
  // COMP: this CTA's exception list (entry t -> thread t, row offsets -> threads 0..BN), held in registers through
  // the main loop and only consumed in the epilogue, so the loads overlap the weight stream.
  int ent = 0;
  int offv = 0;
  if constexpr (COMP) {
    if (cap > 0) {
      const size_t gi = (size_t)tile * S + rank;
      if ((int)threadIdx.x < cap) ent = ldg_i(xent + gi * cap + threadIdx.x);
      if ((int)threadIdx.x <= BN) offv = ldg_i(xoff + gi * (BN + 1) + threadIdx.x);
    }
  }
  for (int j0 = 0; j0 < nj; j0 += D) {
#pragma unroll
    for (int d = 0; d < D; ++d) {
      if (j0 + d < nj) {
        compute(d);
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
  float* rbuf = smem + WK * E;
  float* xs = smem + (WK + (S > 1 ? S : 0)) * E;    // COMP: x[tok][col] of every exception [cap][MT]
  int* es = reinterpret_cast<int*>(xs + cap * MT);   // COMP: col << 16 | BF16 bits of the exact weight [cap]
  int* os = es + cap;                                // COMP: row offsets [BN + 1]
  if constexpr (COMP) {
    if (cap > 0) {
      if ((int)threadIdx.x < cap) es[threadIdx.x] = ent;
      if ((int)threadIdx.x <= BN) os[threadIdx.x] = offv;
    }
  }
  __syncthreads();
  int cnt = 0;
  if constexpr (COMP) {
    if (cap > 0) {
      cnt = os[BN];  // CTA-uniform
      if (cnt > 0) {
        for (int p = threadIdx.x; p < cnt * MT; p += WK * 32) {
          const int e = p / MT, tok = p - e * MT, row = m0 + tok;
          xs[p] = row < M ? __bfloat162float(x[(size_t)row * K + ((uint32_t)es[e] >> 16)]) : 0.f;
        }
        __syncthreads();
      }
    }
  }
  const size_t obase = (size_t)m0 * N + (size_t)tile * BN;
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // every CTA of the cluster has started
  for (int q = threadIdx.x; q < E; q += WK * 32) {
    float v = red[q];
#pragma unroll
    for (int w = 1; w < WK; ++w) v += red[w * E + q];
    const int tok = q / BN, nl = q - tok * BN;
    if constexpr (COMP) {
      if (cnt > 0) {  // exact patch: v += x * (-Wa); v += x * W (each product exact in FP32), fixed order
        const int e1 = os[nl + 1];
        for (int e = os[nl]; e < e1; ++e) {
          const float xe = xs[e * MT + tok];
          v = fmaf(xe, neg_wa, v);
          v = fmaf(xe, __uint_as_float((uint32_t)es[e] << 16), v);  // the BF16 weight, exact in FP32
        }
      }
    }
    if (S == 1) {
      if (m0 + tok < M) {
        if constexpr (HILO) reinterpret_cast<float*>(out)[obase + (size_t)tok * N + nl] = v;
        else reinterpret_cast<__nv_bfloat16*>(out)[obase + (size_t)tok * N + nl] = __float2bfloat16_rn(v);
      }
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
        if (m0 + tok < M) {
          if constexpr (HILO) reinterpret_cast<float*>(out)[obase + (size_t)tok * N + nl] = v;
          else reinterpret_cast<__nv_bfloat16*>(out)[obase + (size_t)tok * N + nl] = __float2bfloat16_rn(v);
        }
      }
    }
  }
}

template <int NB, int RBW, int D, bool HILO, int MINB, bool COMP>
int launch(const void* wp, const void* x, void* out, int M, int N, int K, int S, int evict, int minsmem,
           const void* xent, const void* xoff, int cap, uint32_t q4, float neg_wa, cudaStream_t stream) {
  int smem = smem_bytes<NB, RBW, COMP>(S, cap);
  if (smem < minsmem) smem = minsmem;
  auto kern = lsk_kernel<NB, RBW, D, HILO, MINB, COMP>;
  static int smem_set = 48 * 1024;
  cudaError_t e;
  if (smem > smem_set) {
    e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) { cudaGetLastError(); return (int)e; }
    smem_set = smem;
  }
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
  e = cudaLaunchKernelEx(&cfg, kern, (const uint4*)wp, (const __nv_bfloat16*)x, out, M, N, K, S, evict,
                         (const int*)xent, (const int*)xoff, cap, q4, neg_wa);
  if (e != cudaSuccess) cudaGetLastError();
  return (int)e;
}

template <int NB, int RBW, int D, bool HILO, int MINB, bool COMP>
int occupancy(int S, int smem_extra, int cap) {
  // CTAs per SM (S == 1) or max co-resident clusters (S > 1) at this variant's smem
  int smem = smem_bytes<NB, RBW, COMP>(S, cap);
  if (smem < smem_extra) smem = smem_extra;
  auto kern = lsk_kernel<NB, RBW, D, HILO, MINB, COMP>;
  if (smem > 48 * 1024 && cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
    cudaGetLastError(); return -1; }
  if (S == 1) {
    int nb_ = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb_, kern, WK * 32, smem) != cudaSuccess) {
      cudaGetLastError(); return -2; }
    return nb_;
  }
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[1];
  cfg.gridDim = dim3((unsigned)(16 * S), 1, 1);
  cfg.blockDim = dim3(WK * 32, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, (void*)kern, &cfg) != cudaSuccess) { cudaGetLastError(); return -3; }
  return n;
}

}  // namespace lsk

// variant id -> (NB, RBW, D, HILO, MINB: min CTAs per SM in __launch_bounds__, i.e. the register cap, COMP)
#define LSK_VARIANTS(X) \
  X(0, 1, 1, 2, false, 2, false) X(1, 1, 1, 4, false, 2, false) X(2, 1, 2, 2, false, 2, false) \
  X(3, 2, 1, 2, false, 2, false) X(4, 2, 2, 2, false, 2, false) X(5, 4, 1, 1, false, 2, false) \
  X(6, 4, 1, 2, false, 2, false) X(7, 2, 1, 4, false, 2, false) X(8, 4, 2, 1, false, 2, false) \
  X(9, 4, 2, 2, false, 1, false) X(15, 4, 4, 1, false, 1, false) X(16, 2, 4, 1, false, 2, false) \
  X(17, 2, 2, 4, false, 1, false) \
  X(10, 1, 1, 2, true, 2, false) X(12, 2, 1, 2, true, 2, false) X(13, 4, 1, 1, true, 2, false) \
  X(14, 2, 1, 1, true, 2, false) X(11, 4, 2, 1, true, 1, false) X(18, 2, 2, 1, true, 2, false) \
  LSKC_VARIANTS(X)
#define LSKC_VARIANTS(X) \
  X(100, 1, 1, 2, false, 2, true) X(101, 1, 1, 4, false, 2, true) X(102, 1, 2, 2, false, 2, true) \
  X(103, 2, 1, 2, false, 2, true) X(104, 2, 2, 2, false, 2, true) X(105, 4, 1, 1, false, 2, true) \
  X(106, 4, 1, 2, false, 2, true) X(107, 2, 1, 4, false, 2, true) X(108, 4, 2, 1, false, 2, true) \
  X(109, 4, 2, 2, false, 1, true) X(115, 4, 4, 1, false, 1, true) X(116, 2, 4, 1, false, 2, true) \
  X(117, 2, 2, 4, false, 1, true) X(120, 1, 1, 3, false, 2, true) X(123, 2, 1, 3, false, 2, true) \
  LSKC_VARIANTS2(X)
// round 2: more CTAs per SM (register caps 85 / 64) and deeper RBW 2 pipelines
#define LSKC_VARIANTS2(X) \
  X(130, 1, 1, 3, false, 3, true) X(132, 1, 1, 2, false, 4, true) X(133, 2, 1, 2, false, 3, true) \
  X(135, 4, 1, 1, false, 3, true) X(137, 1, 2, 3, false, 2, true) X(138, 2, 2, 1, false, 3, true)

int64_t lskc_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, int64_t S,
                    int64_t evict, int64_t minsmem, int64_t xent, int64_t xoff, int64_t cap, int64_t q4,
                    double neg_wa, int64_t stream) {
#define X(VID, NB_, RBW_, D_, HL_, MB_, CP_) \
  if (var == VID) return lsk::launch<NB_, RBW_, D_, HL_, MB_, CP_>((const void*)wp, (const void*)x, (void*)out, (int)M, \
      (int)N, (int)K, (int)S, (int)evict, (int)minsmem, (const void*)xent, (const void*)xoff, (int)cap, (uint32_t)q4, \
      (float)neg_wa, (cudaStream_t)stream);
  LSK_VARIANTS(X)
#undef X
  return -1000;
}

int64_t lsk_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, int64_t S,
                   int64_t evict, int64_t minsmem, int64_t stream) {
  return lskc_launch(var, wp, x, out, M, N, K, S, evict, minsmem, 0, 0, 0, 0, 0.0, stream);
}

int64_t lskc_occupancy(int64_t var, int64_t S, int64_t smem_extra, int64_t cap) {
#define X(VID, NB_, RBW_, D_, HL_, MB_, CP_) \
  if (var == VID) return lsk::occupancy<NB_, RBW_, D_, HL_, MB_, CP_>((int)S, (int)smem_extra, (int)cap);
  LSK_VARIANTS(X)
#undef X
  return -1000;
}

int64_t lsk_occupancy(int64_t var, int64_t S, int64_t smem_extra) { return lskc_occupancy(var, S, smem_extra, 0); }
