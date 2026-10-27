

# ======== appended: lskc.py (dev/cz7, + r10 window-position guard: lossless 12-bit BF16 weight planes inside lsk)
# ================================================================ lskc: lsk on losslessly compressed BF16 weights
# The same kernel as lsk (W fragments and x straight global -> registers, 8 K-split warps, optional cluster split-K),
# with each BF16 weight stored in 12 bits instead of 16, decoded in registers into the exact BF16 value:
#  * s plane: the exact low byte of every weight (exponent bit 0 | 7 mantissa bits);
#  * c plane: a 4-bit code per weight = sign << 3 | (exponent >> 1) - Q for exponents in the window [2Q, 2Q + 16),
#    Q chosen per matrix in prepare() (most weights' exponents fall in a 16-wide window).
#  Decode of 8 weights (one k16 A fragment of a lane) = 2 masks + 2 adds + 2 shifts/ors + 4 prmt: no table, no branch.
#  * Weights outside the window (zeros, tiny or huge values) are stored as code 0 / low byte 0, which decodes to
#    Wa = 2^(2Q - 127), and listed per (row tile, K split) as one 32-bit word col << 16 | the weight's own BF16 bits
#    (BF16 stays BF16; widened to FP32 only in registers), with per-row offsets. After the in-CTA K reduction the
#    epilogue adds x[col] * (-Wa) and x[col] * W[row, col] (both products exact in FP32) to the affected outputs, so
#    every exception is reconstructed exactly (a single-nonzero x row gives exactly its weight column).
#  * Guard (prepare only, depends only on the weights): a matrix with any non-finite weight, more than LSKC_EXC_MAX of
#    its weights outside the window, a placeholder exponent 2Q-127 outside [-100, 0], or a (row tile, K split) with
#    more than 256 exceptions keeps the plain BF16 path.
#    Packing is verified bit-exact in prepare (decode mirror), and every adopted config is checked on device
#    (random rows + probe rows + exception-column probes, bit-exact).
_LSK_SRC = r"""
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
"""
_LSK_CPP = """
int64_t lsk_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, int64_t S,
                   int64_t evict, int64_t minsmem, int64_t stream);
int64_t lsk_occupancy(int64_t var, int64_t S, int64_t smem_extra);
int64_t lskc_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, int64_t S,
                    int64_t evict, int64_t minsmem, int64_t xent, int64_t xoff, int64_t cap, int64_t q4,
                    double neg_wa, int64_t stream);
int64_t lskc_occupancy(int64_t var, int64_t S, int64_t smem_extra, int64_t cap);
"""
# compressed variant id -> (NB, RBW, D); keep in sync with LSKC_VARIANTS above
LSKC_VARS = {100: (1, 1, 2), 101: (1, 1, 4), 102: (1, 2, 2), 103: (2, 1, 2), 104: (2, 2, 2), 105: (4, 1, 1),
             106: (4, 1, 2), 107: (2, 1, 4), 108: (4, 2, 1), 109: (4, 2, 2), 115: (4, 4, 1), 116: (2, 4, 1),
             117: (2, 2, 4), 120: (1, 1, 3), 123: (2, 1, 3),
             130: (1, 1, 3), 132: (1, 1, 2), 133: (2, 1, 2), 135: (4, 1, 1), 137: (1, 2, 3), 138: (2, 2, 1)}
LSKC_EXC_MAX = 1e-3  # a matrix with more weights outside its exponent window keeps the plain BF16 path
LSKC_CAP_MAX = 256  # max exceptions per (row tile, K split): one per thread of the CTA
LSKC_LAYERS = ("qkv_gate", "o", "pooler", "unpooler")
LSKC_WEXP_MIN, LSKC_WEXP_MAX = -100, 0  # window-position guard on the placeholder's exponent 2q-127 (= lzk's)


def _lsk_build():
    global _LSK, _LSK_ERR
    if _LSK is not None or _LSK_ERR:
        return _LSK
    t0 = time.time()
    try:
        import hashlib
        import tempfile

        from torch.utils.cpp_extension import load_inline

        cc = torch.cuda.get_device_capability()
        arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] >= 9 else "")
        tag = hashlib.md5((_LSK_SRC + _LSK_CPP).encode()).hexdigest()[:10]
        bdir = os.path.join(tempfile.gettempdir(), f"okc_lskc_{arch}_{tag}")
        os.makedirs(bdir, exist_ok=True)
        _LSK = load_inline("okc_lskc", _LSK_CPP, cuda_sources=_LSK_SRC,
                           functions=["lsk_launch", "lsk_occupancy", "lskc_launch", "lskc_occupancy"],
                           extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
                           build_directory=bdir, verbose=False)
        print(f"[lsk] built in {time.time() - t0:.1f}s for sm_{arch} (with lskc)", flush=True)
    except Exception as e:  # noqa: BLE001
        _LSK = None
        _LSK_ERR = f"{type(e).__name__}: {str(e)[-300:]}"
        print(f"[lsk] BUILD FAILED after {time.time() - t0:.1f}s: {_LSK_ERR}", flush=True)
    return _LSK


def _lskc_decode_mirror(planes, q, n, k):
    """Python mirror of the kernel's decode: planes -> [N/16, K/64, 4, 32, 8] int32 BF16 bit patterns."""
    nb, nch = n // 16, k // 64
    s = planes[:, :, :2].reshape(nb, nch, 2, 32, 2, 8).permute(0, 1, 2, 4, 3, 5).reshape(nb, nch, 4, 32, 8)
    cw = planes[:, :, 2].reshape(nb, nch, 32, 4, 4).permute(0, 1, 3, 2, 4)  # [nb, nch, i, lane, j]
    code = torch.cat([cw & 15, cw >> 4], dim=-1).to(torch.int32)  # elements 0-3: low nibbles, 4-7: high
    hb = ((code & 8) << 4) | ((code & 7) + q)
    return (hb << 8) | s.to(torch.int32)


def _lskc_pack(w):
    """BF16 W [N, K] -> {'planes': uint8 [N/16, K/64, 3, 32, 16] (s plane: 2 x 16 B, c plane: 16 B per lane),
    'q', exceptions (rows, cols, exact values)} or (None, reason) when W should keep the plain BF16 path."""
    n, k = w.shape
    if w.dtype != torch.bfloat16 or n % 16 or k % 64 or k > 32768:  # col << 16 fits a signed int32
        return None, "shape/dtype"
    b = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e = (b >> 7) & 0xFF
    if bool((e == 0xFF).any()):
        return None, "non-finite"
    hist = torch.bincount(e.flatten(), minlength=256).double()
    cum = torch.cat([hist.new_zeros(1), hist.cumsum(0)])
    qs = torch.arange(1, 120, device=w.device)  # window [2Q, 2Q + 16) inside the normal range
    cover = cum[2 * qs + 16] - cum[2 * qs]
    q = int(qs[int(cover.argmax())])
    # placeholder Wa = 2^(2q-127): keep x * Wa an exact, finite FP32 product for every BF16 x the patch may see
    # (too low -> products near the FP32 subnormal range; too high -> x * Wa can overflow): plain BF16 outside
    if not (LSKC_WEXP_MIN <= 2 * q - 127 <= LSKC_WEXP_MAX):
        return None, f"window position (q={q}, 2q-127={2 * q - 127})"
    inw = (e >= 2 * q) & (e < 2 * q + 16)
    nexc = int((~inw).sum())
    if nexc > LSKC_EXC_MAX * n * k:
        return None, f"exceptions {nexc / (n * k):.2e}"
    low = torch.where(inw, b & 0xFF, 0).to(torch.uint8)
    code = torch.where(inw, ((b >> 12) & 8) | ((e >> 1) - q), 0).to(torch.uint8)
    lp, cp = _lsk_pack(low), _lsk_pack(code)  # the lsk fragment order (lossless permutation)
    nb, nch = n // 16, k // 64
    s = lp.view(nb, nch, 2, 2, 32, 8).permute(0, 1, 2, 4, 3, 5).reshape(nb, nch, 2, 32, 16)
    c = (cp[..., :4] | (cp[..., 4:] << 4)).permute(0, 1, 3, 2, 4).reshape(nb, nch, 1, 32, 16)
    planes = torch.cat([s, c], dim=2).contiguous()
    del lp, cp, s, c, low, code
    # bit-exact self-check: decode mirror == the packed original, with exceptions at Wa's bit pattern
    want = _lsk_pack(torch.where(inw, b, (2 * q) << 7).to(torch.int32))
    ok = bool(torch.equal(_lskc_decode_mirror(planes, q, n, k), want))
    del want
    if not ok:
        return None, "decode mirror mismatch"
    rows, cols = (~inw).nonzero(as_tuple=True)
    vals = w[rows, cols].contiguous()  # the exceptions' own BF16 values (BF16 stays BF16)
    return {"planes": planes, "q": q, "q4": q * 0x01010101, "neg_wa": -(2.0 ** (2 * q - 127)), "rows": rows,
            "cols": cols, "vals": vals, "n": n, "k": k, "exc": {}, "nexc": nexc}, ""


def _lskc_exc(lc, bn, s):
    """Exception lists of one (row tile = bn rows, K split = s) geometry: entries col << 16 | BF16 bits [G, cap] and
    relative row offsets [G, bn + 1], G = tiles * s, group = tile * s + rank (the kernel's K split of 64-wide chunks).
    Returns (ent, off, cap) or None when a group holds more than LSKC_CAP_MAX exceptions."""
    key = (bn, s)
    if key in lc["exc"]:
        return lc["exc"][key]
    n, k = lc["n"], lc["k"]
    nch = k // 64
    dev = lc["planes"].device
    rows, cols, vals = lc["rows"], lc["cols"], lc["vals"]
    ng = (n // bn) * s
    clo = torch.tensor([(r * nch) // s for r in range(s)], device=dev)
    rank = torch.searchsorted(clo, cols // 64, right=True) - 1
    grp = (rows // bn) * s + rank
    rl = rows % bn
    order = torch.argsort((grp * bn + rl) * k + cols)
    grp, rl, cols_s, vals_s = grp[order], rl[order], cols[order], vals[order]
    cnt = torch.bincount(grp, minlength=ng)
    cap = int(cnt.max()) if cnt.numel() and len(rows) else 0
    if cap > LSKC_CAP_MAX:
        lc["exc"][key] = None
        return None
    ent = torch.zeros((ng, max(cap, 1)), dtype=torch.int32, device=dev)
    off = torch.zeros((ng, bn + 1), dtype=torch.int32, device=dev)
    if cap:
        start = torch.cumsum(cnt, 0) - cnt
        idx = torch.arange(len(grp), device=dev) - start[grp]
        ent[grp, idx] = ((cols_s << 16) | (vals_s.view(torch.int16).to(torch.int64) & 0xFFFF)).to(torch.int32)
        per_row = torch.bincount(grp * bn + rl, minlength=ng * bn).view(ng, bn)
        off[:, 1:] = per_row.cumsum(1).to(torch.int32)
    r = (ent.contiguous(), off.contiguous(), cap)
    lc["exc"][key] = r
    return r


def _lskc_ok(m, n, k, cfg):
    var, s, ev, mins = cfg
    if _LSK is None or var not in LSKC_VARS:
        return False
    nb, rbw, d = LSKC_VARS[var]
    return m <= LSK_MAX_ROWS * nb * 8 and n % (rbw * 16) == 0 and k % 64 == 0 and 1 <= s <= min(8, k // 64)


def _lskc_run(cfg, x, lc, n):
    var, s, ev, mins = cfg
    m, k = x.shape
    nb, rbw, d = LSKC_VARS[var]
    ent, off, cap = lc["exc"][(rbw * 16, s)]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    err = _LSK.lskc_launch(var, lc["planes"].data_ptr(), x.data_ptr(), out.data_ptr(), m, n, k, s, ev, mins,
                           ent.data_ptr(), off.data_ptr(), cap, lc["q4"], lc["neg_wa"],
                           torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"lskc_launch {cfg} m={m} n={n}: cuda error {err}")
    return out


_run_lskc_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "lskc":
        m, k = x.shape
        if not (x.is_contiguous() and x.data_ptr() % 16 == 0 and _lskc_ok(m, n, k, choice[1])):
            b = next((bb for bb in M_BUCKETS if m <= bb), M_BUCKETS[-1])
            return _run_lskc_base(TUNED_V2.get((layer, b), _default_choice(layer, m)), layer, x, n, state)
        return _lskc_run(choice[1], x, state["lc"][layer], n)
    return _run_lskc_base(choice, layer, x, n, state, slot)


_fmt_lskc_base = _fmt


def _fmt(c):
    if c[0] == "lskc":
        var, s, ev, mins = c[1]
        nb, rbw, d = LSKC_VARS[var]
        return f"C{var}:{rbw * 16}x{s}d{d}{'e' if ev else ''}{'P' if mins else ''}"
    return _fmt_lskc_base(c)


def _lskc_geom_ok(layer, m, n, cfg, state):
    """Exception lists exist for this geometry and (S > 1) every cluster of the grid is co-resident on this die."""
    var, s, ev, mins = cfg
    nb, rbw, d = LSKC_VARS[var]
    lc = state.get("lc", {}).get(layer)
    if lc is None:
        return False
    ex = _lskc_exc(lc, rbw * 16, s)
    if ex is None:
        return False
    if s > 1:
        rows = -(-m // (nb * 8))
        if _LSK.lskc_occupancy(var, s, mins, ex[2]) < rows * n // (rbw * 16):
            return False
    elif _LSK.lskc_occupancy(var, 1, mins, ex[2]) < 1:
        return False
    return True


def _lskc_check(c, layer, m, n, state, weights, gen):
    """'' if config c computes this (layer, m) correctly here: random rows within 5e-3 of FP64 (plain BF16 GEMM error
    is ~2e-3 vs the unrounded FP64 result), finite, the synthetic probe rows exact, and single-nonzero rows placed on
    exception columns reproduce 8 * W[:, col] bit-exactly (the exact patch path)."""
    w = weights[layer][:n]
    k = w.shape[1]
    dev = w.device
    x = _synthetic_x(m, k, gen, dev)
    out = _run(c, layer, x, n, state)
    ref = x.double() @ w.double().T
    err = float((out.double() - ref).norm() / ref.norm())
    if not err < 5e-3 or not bool(torch.isfinite(out).all()):
        return f"err {err:.1e}"
    pr = torch.arange(0, m, 5, device=dev)
    pe = ((out[pr].double() - ref[pr]).norm(dim=1) / ref[pr].norm(dim=1).clamp(min=1e-30)).max()
    if float(pe) > 1e-6:
        return f"probe {float(pe):.1e}"
    lc = state["lc"][layer]
    rows, cols = lc["rows"], lc["cols"]
    sel = cols[rows < n]
    if sel.numel():
        pick = sel[torch.randperm(sel.numel(), generator=torch.Generator(device="cpu").manual_seed(m), device="cpu")
                   .to(dev)[:m]]
        xp = torch.zeros((m, k), device=dev, dtype=torch.bfloat16)
        rr = torch.arange(m, device=dev) % pick.numel()
        xp[torch.arange(m, device=dev), pick[rr]] = 8.0
        o2 = _run(c, layer, xp, n, state)
        want = (8.0 * w[:, pick[rr]].float().T).to(torch.bfloat16)
        if not torch.equal(o2, want):
            return "exception probes not exact"
    torch.cuda.synchronize()
    return ""


def _lskc_from_lsk(c):
    """The compressed twin of a plain BF16 lsk config (same geometry), or None."""
    if c[0] != "lsk" or c[1][0] + 100 not in LSKC_VARS:
        return None
    return ("lskc", (c[1][0] + 100,) + tuple(c[1][1:]))


def _lskc_cands(layer, m, n, k, state):
    nb_one = 1 if m <= 8 else 2 if m <= 16 else 4
    out = []
    for var, (vnb, rbw, d) in LSKC_VARS.items():
        if vnb not in (nb_one, nb_one // 2):
            continue
        rows = -(-m // (vnb * 8))
        tiles = n // (rbw * 16)
        for s in LSKC_SPLITS:
            ctas = tiles * s * rows
            if ctas < 60 or ctas > 800 or s > k // 64 // 4:
                continue
            for mins in ((0, LSK_ONE_PER_SM) if ctas <= NUM_SMS else (0,)):
                c = ("lskc", (var, s, 1, mins))
                if not _lskc_geom_ok(layer, m, n, c[1], state):
                    continue
                out += [c, ("lskc", (var, s, 0, mins))]
    return out


LSKC_SPLITS = (1, 2, 3, 4, 6, 8)
LSKC_TUNE = True
LSKC_MARGIN = 0.3  # adopt a compressed config only if it beats the incumbent by this much (us, same-run graph replay)
LSKC_BUDGET_S = 235.0
LSKC_SHAPES = [("pooler", 1), ("qkv_gate", 1), ("pooler", 8), ("qkv_gate", 8), ("pooler", 16), ("qkv_gate", 16),
               ("unpooler", 16), ("pooler", 32), ("unpooler", 32), ("qkv_gate", 32), ("o", 1), ("unpooler", 1),
               ("unpooler", 8), ("o", 8), ("o", 16), ("o", 32)]
LSKC_TABLE: dict = {}  # frozen winners: (layer, bucket) -> ("lskc", (var, S, evict, minsmem))


def _lskc_sweep(state, weights, t_start, flush):
    gen = torch.Generator(device=flush.device).manual_seed(8642)
    for layer, m in LSKC_SHAPES:
        if time.time() - t_start > LSKC_BUDGET_S - 15:
            print(f"CZ BUDGET at {layer} m{m}", flush=True)
            break
        if layer not in state.get("lc", {}):
            continue
        try:
            _lskc_sweep_one(state, weights, t_start, flush, gen, layer, m)
        except Exception as ex:  # noqa: BLE001
            print(f"CZ {layer[:3]}{m} FAILED {type(ex).__name__}: {str(ex)[:120]}", flush=True)
            torch.cuda.synchronize()


def _lskc_sweep_one(state, weights, t_start, flush, gen, layer, m):
    table = state["table"]
    if True:
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        x = _synthetic_x(m, k, gen, flush.device)
        inc = table[(layer, m)]
        twin = _lskc_from_lsk(inc)
        cands = ([twin] if twin is not None and _lskc_geom_ok(layer, m, n, twin[1], state) else [])
        cands += [c for c in _lskc_cands(layer, m, n, k, state) if c != twin]
        res, bad = [], []
        try:
            res.append([_graph_time(lambda: _run(inc, layer, x, n, state), flush, 7), inc])
        except Exception as ex:  # noqa: BLE001
            print(f"CZ {layer[:3]}{m} incumbent failed: {type(ex).__name__}", flush=True)
            torch.cuda.synchronize()
            return
        for c in cands:
            if time.time() - t_start > LSKC_BUDGET_S - 10:
                break
            try:
                e = _lskc_check(c, layer, m, n, state, weights, gen)
                if e:
                    bad.append(f"{_fmt(c)}:{e}")
                    continue
                res.append([_graph_time(lambda c=c: _run(c, layer, x, n, state), flush, 7), c])
            except Exception as ex:  # noqa: BLE001
                bad.append(f"{_fmt(c)}:{type(ex).__name__}:{str(ex)[:50]}")
                torch.cuda.synchronize()
        res.sort(key=lambda r: r[0])
        top = res[:4] + [r for r in res[4:] if r[1] == inc]
        for r in top:
            r[0] = _graph_time(lambda c=r[1]: _run(c, layer, x, n, state), flush, 25)
        top.sort(key=lambda r: r[0])
        t_inc = next((t for t, c in top if c == inc), float("nan"))
        win = top[0][1] if top else inc
        if win != inc and not (top[0][0] < t_inc - LSKC_MARGIN):
            win = inc
        # same-geometry plain BF16 control for the best compressed config: the compression gain at equal structure
        ctrl = ""
        bestc = next((c for t, c in top if c[0] == "lskc"), None)
        if bestc is not None:
            plain = ("lsk", (bestc[1][0] - 100,) + tuple(bestc[1][1:]))
            try:
                if layer not in state.setdefault("lp", {}):
                    state["lp"][layer] = _lsk_pack(weights[layer])
                if _lsk_ok(m, n, k, plain[1], False):
                    tp = _graph_time(lambda: _run(plain, layer, x, n, state), flush, 25)
                    tc = next(t for t, c in top if c == bestc)
                    ctrl = f" | plain@{_fmt(plain)} {tp:.2f} (comp {tc:.2f}, d {tc - tp:+.2f})"
            except Exception as ex:  # noqa: BLE001
                ctrl = f" | plain ctrl {type(ex).__name__}"
                torch.cuda.synchronize()
        table[(layer, m)] = win
        if win != inc:
            state["prec_alt"].pop((layer, m), None)  # lskc accumulates and reduces in FP32
        allr = sorted(res, key=lambda r: r[0])
        print(f"CZ {layer[:3]}{m} inc={t_inc:.2f}:{_fmt(inc)} n={len(res)} bad={len(bad)} | "
              + " ".join(f"{t:.2f}:{_fmt(c)}" for t, c in top[:4]) + f" -> {_fmt(win)}{ctrl}"
              + (" | " + " ".join(f"{t:.1f}:{_fmt(c)}" for t, c in allr[4:10]) if len(allr) > 4 else "")
              + (f" | bad {' '.join(bad[:3])}" if bad else ""), flush=True)


def _lskc_apply(state, weights, table):
    """Frozen LSKC_TABLE entries: adopt each only where it runs, co-schedules and is correct here."""
    gen = torch.Generator(device=weights["router"].device).manual_seed(97531)
    for key, c in table.items():
        layer, m = key
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        if c[1][3]:  # minsmem flag: pad to one CTA per SM on this GPU
            c = ("lskc", c[1][:3] + (LSK_ONE_PER_SM,))
        if not (_lskc_ok(m, n, k, c[1]) and _lskc_geom_ok(layer, m, n, c[1], state)):
            print(f"[cz] frozen {key} {_fmt(c)} cannot run here; keeping {_fmt(state['table'][key])}", flush=True)
            continue
        try:
            e = _lskc_check(c, layer, m, n, state, weights, gen)
            i = M_BUCKETS.index(m)
            lo = M_BUCKETS[i - 1] + 1 if i else 1
            e = e or (_lskc_check(c, layer, lo, _n_for(layer, lo, n_full), state, weights, gen) if lo != m else "")
        except Exception as ex:  # noqa: BLE001
            e = f"{type(ex).__name__}: {str(ex)[:80]}"
            torch.cuda.synchronize()
        if e:
            print(f"[cz] frozen {key} {_fmt(c)} wrong here ({e}); keeping {_fmt(state['table'][key])}", flush=True)
            continue
        state["table"][key] = c
        state["prec_alt"].pop(key, None)


_post_prepare_lskc_base = _post_prepare


def _post_prepare(state, weights, t_start):
    _post_prepare_lskc_base(state, weights, t_start)
    if not (LSKC_TUNE or LSKC_TABLE) or _lsk_build() is None:
        return
    t0 = time.time()
    need = {l for l, _ in LSKC_SHAPES} if LSKC_TUNE else {l for l, _ in LSKC_TABLE}
    state["lc"], msg = {}, []
    for l in LSKC_LAYERS:
        if l not in need:
            continue
        try:
            lc, why = _lskc_pack(weights[l])
        except Exception as ex:  # noqa: BLE001
            lc, why = None, f"{type(ex).__name__}: {str(ex)[:80]}"
        if lc is None:
            msg.append(f"{l}: plain ({why})")
            continue
        state["lc"][l] = lc
        msg.append(f"{l}: Q={lc['q']} window 2^{2 * lc['q'] - 127}..2^{2 * lc['q'] - 112} exc {lc['nexc']}"
                   f" ({lc['nexc'] / (lc['n'] * lc['k']):.4%})")
    torch.cuda.synchronize()
    print(f"[cz] packed in {time.time() - t0:.1f}s: " + "; ".join(msg), flush=True)
    try:
        _lskc_apply(state, weights, LSKC_TABLE)
        if LSKC_TUNE:
            flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=weights["router"].device)
            _lskc_sweep(state, weights, t_start, flush)
            del flush
    except Exception as ex:  # noqa: BLE001
        print(f"[cz] FAILED {type(ex).__name__}: {str(ex)[:200]}", flush=True)
        torch.cuda.synchronize()
    used = {l for (l, _), c in state["table"].items() if c[0] == "lskc"}
    state["lc"] = {l: v for l, v in state["lc"].items() if l in used}
    for v in state["lc"].values():  # keep only the geometries the table uses; drop the exception sources
        geo = {(LSKC_VARS[c[1][0]][1] * 16, c[1][1]) for (l, _), c in state["table"].items() if c[0] == "lskc"}
        v["exc"] = {g: e for g, e in v["exc"].items() if g in geo}
    if "lp" in state:
        lused = {l for (l, _), c in state["table"].items() if c[0] == "lsk"}
        state["lp"] = {l: w for l, w in state["lp"].items() if l in lused}
    for (l, m), c in state["table"].items():  # warm the smallest m of each lskc bucket
        if c[0] == "lskc":
            i = M_BUCKETS.index(m)
            lo = M_BUCKETS[i - 1] + 1 if i else 1
            _run(c, l, torch.zeros((lo, weights[l].shape[1]), device=weights[l].device, dtype=torch.bfloat16),
                 _n_for(l, lo, weights[l].shape[0]), state)
    torch.cuda.synchronize()
    print("[cz-table] " + repr({k: c for k, c in sorted(state["table"].items()) if c[0] == "lskc"}), flush=True)
    print("[table+cz] " + "; ".join(f"{l[:3]}{m}:{_fmt(c)}" for (l, m), c in sorted(state["table"].items())),
          flush=True)
