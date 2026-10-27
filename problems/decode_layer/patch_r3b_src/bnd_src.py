# ============================================================================ cluster boundaries (round 3b)
# The three per-token norm kernels on the critical path (attention boundary, pre-expert RMSNorm, FFN boundary) ran
# as ONE CTA per token: a latency-bound single-SM pass with two block reductions (stage attribution: ~4.7 us for the
# attention boundary at T = 1). Here a thread-block cluster of P = 8 CTAs shares each token: every CTA holds 1/8 of
# the row in registers, the row sums are exchanged over DSMEM (each CTA pushes its partial into every peer's smem,
# fixed summation order -> identical scale on every CTA), and the per-element math is the Triton kernels' (same
# bf16 rounding points). PDL: the weight slices are loaded before griddepcontrol.wait.
_BND_SRC = r"""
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
"""
_BND_CPP = """
int64_t bnd_attn(int64_t a, int64_t s, int64_t s1, int64_t h, int64_t alpha, int64_t beta, int64_t w, double post_eps,
                 double pre_eps, int64_t T, int64_t pdl, int64_t stream);
int64_t bnd_ffn(int64_t f, int64_t stride_f, int64_t ncols, int64_t s1, int64_t hid, int64_t s2, int64_t wpost,
                int64_t alpha, int64_t beta, int64_t wnext, double post_eps, double pre_eps, int64_t T, int64_t pdl,
                int64_t stream);
int64_t bnd_rownorm(int64_t x, int64_t w, int64_t out, double eps, int64_t T, int64_t pdl, int64_t stream);
"""
