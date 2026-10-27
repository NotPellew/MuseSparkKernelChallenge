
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
// x is written by the previous kernel, which may still be running under PDL: coherent loads (not .nc), issued
// after griddepcontrol.wait (asm volatile keeps the order).
__device__ __forceinline__ uint4 ldg_x(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void mma16816(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

constexpr int WK = 8;  // warps per CTA, all splitting K

template <int NB, int RBW, int D, bool HILO, int MINB>
__global__ void __launch_bounds__(WK * 32, MINB)
lsk_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
           int M, int N, int K, int S, int evict, int pdl) {
  constexpr int MT = NB * 8;
  constexpr int FR = HILO ? 2 : 1;
  constexpr int BN = RBW * 16;
  constexpr int E = MT * BN;
  constexpr int CHU = 4 * FR * 32;  // uint4 per (row block, 64-wide chunk)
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

  uint4 wa[D][RBW][4 * FR];
  uint4 xb[D][NB][2];
  auto loadw = [&](int d, int c) {
#pragma unroll
    for (int r = 0; r < RBW; ++r)
#pragma unroll
      for (int q = 0; q < 4 * FR; ++q) wa[d][r][q] = ldg_w(wb + ((size_t)r * NCH + c) * CHU + q * 32, pol);
  };
  auto loadx = [&](int d, int c) {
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
    for (int i = 0; i < 4; ++i)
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
  };
  const int c0 = c_lo + warp;
  // pdl 1: the weights do not depend on the previous kernel, so their first chunks go out before the PDL wait;
  // pdl 2: wait first (PDL hides only the launch latency), trigger the dependents right after; 3: no early trigger.
  if (pdl >= 2) asm volatile("griddepcontrol.wait;" ::: "memory");
  if (pdl == 2) asm volatile("griddepcontrol.launch_dependents;" :::);
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < nj) loadw(d, c0 + d * WK);
  if (pdl == 1) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" :::);
  }
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < nj) loadx(d, c0 + d * WK);
  for (int j0 = 0; j0 < nj; j0 += D) {
#pragma unroll
    for (int d = 0; d < D; ++d) {
      if (j0 + d < nj) {
        compute(d);
        if (j0 + d + D < nj) {
          loadw(d, c0 + (j0 + d + D) * WK);
          loadx(d, c0 + (j0 + d + D) * WK);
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
  __syncthreads();
  float* rbuf = smem + WK * E;
  const size_t obase = (size_t)m0 * N + (size_t)tile * BN;
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // every CTA of the cluster has started
  for (int q = threadIdx.x; q < E; q += WK * 32) {
    float v = red[q];
#pragma unroll
    for (int w = 1; w < WK; ++w) v += red[w * E + q];
    const int tok = q / BN, nl = q - tok * BN;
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

template <int NB, int RBW, int D, bool HILO, int MINB>
int launch(const void* wp, const void* x, void* out, int M, int N, int K, int S, int evict, int minsmem, int pdl,
           cudaStream_t stream) {
  constexpr int E = NB * 8 * RBW * 16;
  int smem = (WK + (S > 1 ? S : 0)) * E * 4;
  if (smem < minsmem) smem = minsmem;
  auto kern = lsk_kernel<NB, RBW, D, HILO, MINB>;
  static int smem_set = 48 * 1024;
  cudaError_t e;
  if (smem > smem_set) {
    e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) { cudaGetLastError(); return (int)e; }
    smem_set = smem;
  }
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[2];
  cfg.gridDim = dim3((unsigned)(N / (RBW * 16) * S), (unsigned)((M + NB * 8 - 1) / (NB * 8)), 1);
  cfg.blockDim = dim3(WK * 32, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = stream;
  int na = 0;
  if (S > 1) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = (unsigned)S;
    at[na].val.clusterDim.y = 1;
    at[na].val.clusterDim.z = 1;
    ++na;
  }
  if (pdl) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  e = cudaLaunchKernelEx(&cfg, kern, (const uint4*)wp, (const __nv_bfloat16*)x, out, M, N, K, S, evict, pdl);
  if (e != cudaSuccess) cudaGetLastError();
  return (int)e;
}

}  // namespace lsk

// variant id -> (NB, RBW, D, HILO, MINB); the ids of dev/r2/lsk2.py's frozen table (cand_r2g)
#define LSK_VARIANTS(X) \
  X(0, 1, 1, 2, false, 2) X(1, 1, 1, 4, false, 2) X(4, 2, 2, 2, false, 2) X(5, 4, 1, 1, false, 2) \
  X(8, 4, 2, 1, false, 2) X(10, 1, 1, 2, true, 2) X(12, 2, 1, 2, true, 2) X(13, 4, 1, 1, true, 2)

int64_t lsk_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, int64_t S,
                   int64_t evict, int64_t minsmem, int64_t pdl, int64_t stream) {
#define X(VID, NB_, RBW_, D_, HL_, MB_) \
  if (var == VID) return lsk::launch<NB_, RBW_, D_, HL_, MB_>((const void*)wp, (const void*)x, (void*)out, (int)M, \
                                                   (int)N, (int)K, (int)S, (int)evict, (int)minsmem, (int)pdl, \
                                                   (cudaStream_t)stream);
  LSK_VARIANTS(X)
#undef X
  return -1000;
}

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace bnd {

constexpr int P = 8;    // CTAs per token (cluster size)
constexpr int EPT = 8;  // elements per thread

__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ uint32_t cl_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ void st_remote(float* local_addr, uint32_t peer, float v) {
  uint32_t loc = (uint32_t)__cvta_generic_to_shared(local_addr), rem;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(loc), "r"(peer));
  asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(rem), "f"(v) : "memory");
}
__device__ __forceinline__ void pdl_wait(int pdl) {
  if (pdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" :::);
  }
}

// row sum over the cluster: CTA sum (fixed order), pushed into slot `rank` of every peer's part[], cluster barrier,
// then every CTA adds part[0..P-1] in the same order.
template <int NT>
__device__ __forceinline__ float cluster_sum(float v, float* red, float* part, uint32_t rank) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  if (threadIdx.x < P) {
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < NT / 32; ++i) t += red[i];
    st_remote(part + rank, threadIdx.x, t);
  }
  cl_sync();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < P; ++i) tot += part[i];
  return tot;
}

// Loads of data the previous kernel writes go through asm volatile (ordered after griddepcontrol.wait; a plain
// const dereference may be compiled to a hoisted ld.global.nc and read stale memory under PDL).
__device__ __forceinline__ uint4 ld_v4(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void ld_bf16x8(const __nv_bfloat16* p, float* o) {
  uint4 u = ld_v4(p);
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(h[i]); o[2 * i] = f.x; o[2 * i + 1] = f.y; }
}
__device__ __forceinline__ void st_bf16x8(__nv_bfloat16* p, const float* v) {
  uint4 u;
  __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) h[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
  *reinterpret_cast<uint4*>(p) = u;
}
__device__ __forceinline__ void ld_f32x8(const float* p, float* o) {
  uint4 a = ld_v4(p), b = ld_v4(p + 4);
  o[0] = __uint_as_float(a.x); o[1] = __uint_as_float(a.y); o[2] = __uint_as_float(a.z); o[3] = __uint_as_float(a.w);
  o[4] = __uint_as_float(b.x); o[5] = __uint_as_float(b.y); o[6] = __uint_as_float(b.z); o[7] = __uint_as_float(b.w);
}
__device__ __forceinline__ void st_f32x8(float* p, const float* v) {
  reinterpret_cast<float4*>(p)[0] = make_float4(v[0], v[1], v[2], v[3]);
  reinterpret_cast<float4*>(p)[1] = make_float4(v[4], v[5], v[6], v[7]);
}
__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// attention boundary: s1 = alpha * s + beta * bf16(a * rms(a)); h = bf16(s1 * rms(s1) * w)
template <int H>
__global__ void __cluster_dims__(P, 1, 1) __launch_bounds__(H / (P * EPT))
attn_bnd(const __nv_bfloat16* a, const float* s, float* s1,
         __nv_bfloat16* h, const float* alpha, const float* beta,
         const __nv_bfloat16* w, float post_eps, float pre_eps, int pdl) {
  constexpr int NT = H / (P * EPT);
  __shared__ float red1[NT / 32], red2[NT / 32], part1[P], part2[P];
  cl_arrive_relaxed();
  const uint32_t rank = cl_rank();
  const size_t row = blockIdx.y;
  const int c0 = (int)(rank * (H / P)) + threadIdx.x * EPT;
  float al[EPT], be[EPT], wv[EPT], av[EPT], sv[EPT], v[EPT];
  ld_f32x8(alpha + c0, al);
  ld_f32x8(beta + c0, be);
  ld_bf16x8(w + c0, wv);
  pdl_wait(pdl);
  ld_bf16x8(a + row * H + c0, av);
  ld_f32x8(s + row * H + c0, sv);
  float q = 0.f;
#pragma unroll
  for (int i = 0; i < EPT; ++i) q += av[i] * av[i];
  cl_wait();  // every CTA of the cluster has started: DSMEM is valid
  const float r = rsqrtf(cluster_sum<NT>(q, red1, part1, rank) / H + post_eps);
  q = 0.f;
#pragma unroll
  for (int i = 0; i < EPT; ++i) {
    v[i] = al[i] * sv[i] + be[i] * bfr(av[i] * r);
    q += v[i] * v[i];
  }
  st_f32x8(s1 + row * H + c0, v);
  const float r2 = rsqrtf(cluster_sum<NT>(q, red2, part2, rank) / H + pre_eps);
#pragma unroll
  for (int i = 0; i < EPT; ++i) v[i] = v[i] * r2 * wv[i];
  st_bf16x8(h + row * H + c0, v);
}

// FFN boundary: pi = bf16(f * wpost) (zero past ncols); s2 = alpha * s1 + beta * bf16(pi * rms(pi));
// hid = bf16(s2 * rms(s2) * wnext)
template <int H>
__global__ void __cluster_dims__(P, 1, 1) __launch_bounds__(H / (P * EPT))
ffn_bnd(const __nv_bfloat16* f, int stride_f, int ncols, const float* s1,
        __nv_bfloat16* hid, float* s2, const __nv_bfloat16* wpost,
        const float* alpha, const float* beta, const __nv_bfloat16* wnext,
        float post_eps, float pre_eps, int pdl) {
  constexpr int NT = H / (P * EPT);
  __shared__ float red1[NT / 32], red2[NT / 32], part1[P], part2[P];
  cl_arrive_relaxed();
  const uint32_t rank = cl_rank();
  const size_t row = blockIdx.y;
  const int c0 = (int)(rank * (H / P)) + threadIdx.x * EPT;
  float al[EPT], be[EPT], wp[EPT], wn[EPT], fv[EPT], sv[EPT], v[EPT];
  ld_f32x8(alpha + c0, al);
  ld_f32x8(beta + c0, be);
  ld_bf16x8(wpost + c0, wp);
  ld_bf16x8(wnext + c0, wn);
  pdl_wait(pdl);
  if (c0 < ncols) ld_bf16x8(f + row * (size_t)stride_f + c0, fv);  // ncols is a multiple of EPT
  else {
#pragma unroll
    for (int i = 0; i < EPT; ++i) fv[i] = 0.f;
  }
  ld_f32x8(s1 + row * H + c0, sv);
  float q = 0.f;
#pragma unroll
  for (int i = 0; i < EPT; ++i) {
    fv[i] = bfr(fv[i] * wp[i]);
    q += fv[i] * fv[i];
  }
  cl_wait();
  const float r = rsqrtf(cluster_sum<NT>(q, red1, part1, rank) / H + post_eps);
  q = 0.f;
#pragma unroll
  for (int i = 0; i < EPT; ++i) {
    v[i] = al[i] * sv[i] + be[i] * bfr(fv[i] * r);
    q += v[i] * v[i];
  }
  st_f32x8(s2 + row * H + c0, v);
  const float r2 = rsqrtf(cluster_sum<NT>(q, red2, part2, rank) / H + pre_eps);
#pragma unroll
  for (int i = 0; i < EPT; ++i) v[i] = v[i] * r2 * wn[i];
  st_bf16x8(hid + row * H + c0, v);
}

// pre-expert RMSNorm: out = bf16(x * rms(x) * w)
template <int H>
__global__ void __cluster_dims__(P, 1, 1) __launch_bounds__(H / (P * EPT))
row_norm(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
         float eps, int pdl) {
  constexpr int NT = H / (P * EPT);
  __shared__ float red1[NT / 32 > 0 ? NT / 32 : 1], part1[P];
  cl_arrive_relaxed();
  const uint32_t rank = cl_rank();
  const size_t row = blockIdx.y;
  const int c0 = (int)(rank * (H / P)) + threadIdx.x * EPT;
  float wv[EPT], xv[EPT];
  ld_bf16x8(w + c0, wv);
  pdl_wait(pdl);
  ld_bf16x8(x + row * H + c0, xv);
  float q = 0.f;
#pragma unroll
  for (int i = 0; i < EPT; ++i) q += xv[i] * xv[i];
  cl_wait();
  const float r = rsqrtf(cluster_sum<NT>(q, red1, part1, rank) / H + eps);
#pragma unroll
  for (int i = 0; i < EPT; ++i) xv[i] = xv[i] * r * wv[i];
  st_bf16x8(out + row * H + c0, xv);
}

template <typename K, typename... A>
int launch(K kern, int nthreads, int T, int pdl, cudaStream_t stream, A... args) {
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[1];
  cfg.gridDim = dim3(P, (unsigned)T, 1);
  cfg.blockDim = dim3((unsigned)nthreads, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 1 : 0;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, args...);
  if (e != cudaSuccess) cudaGetLastError();
  return (int)e;
}

}  // namespace bnd

int64_t bnd_attn(int64_t a, int64_t s, int64_t s1, int64_t h, int64_t alpha, int64_t beta, int64_t w, double post_eps,
                 double pre_eps, int64_t T, int64_t pdl, int64_t stream) {
  return bnd::launch(bnd::attn_bnd<8192>, 8192 / (bnd::P * bnd::EPT), (int)T, (int)pdl, (cudaStream_t)stream,
                     (const __nv_bfloat16*)a, (const float*)s, (float*)s1, (__nv_bfloat16*)h, (const float*)alpha,
                     (const float*)beta, (const __nv_bfloat16*)w, (float)post_eps, (float)pre_eps, (int)pdl);
}
int64_t bnd_ffn(int64_t f, int64_t stride_f, int64_t ncols, int64_t s1, int64_t hid, int64_t s2, int64_t wpost,
                int64_t alpha, int64_t beta, int64_t wnext, double post_eps, double pre_eps, int64_t T, int64_t pdl,
                int64_t stream) {
  return bnd::launch(bnd::ffn_bnd<8192>, 8192 / (bnd::P * bnd::EPT), (int)T, (int)pdl, (cudaStream_t)stream,
                     (const __nv_bfloat16*)f, (int)stride_f, (int)ncols, (const float*)s1, (__nv_bfloat16*)hid,
                     (float*)s2, (const __nv_bfloat16*)wpost, (const float*)alpha, (const float*)beta,
                     (const __nv_bfloat16*)wnext, (float)post_eps, (float)pre_eps, (int)pdl);
}
int64_t bnd_rownorm(int64_t x, int64_t w, int64_t out, double eps, int64_t T, int64_t pdl, int64_t stream) {
  return bnd::launch(bnd::row_norm<4096>, 4096 / (bnd::P * bnd::EPT), (int)T, (int)pdl, (cudaStream_t)stream,
                     (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)out, (float)eps, (int)pdl);
}
