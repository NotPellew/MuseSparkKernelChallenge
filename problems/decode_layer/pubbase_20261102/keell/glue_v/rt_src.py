"""CUDA source pieces of the route variants (V4 standalone route kernel, V1 route fold). Deterministic text.

L2_HELPERS is make_p3_sow3.py's L2 helper block (rt_ex2 .. rt_sumsq) VERBATIM except the tree macro name
OKS_RT_TREE -> NP_RT_TREE (local test K0 asserts this against problems/moe_w4a16/smallt_onelayout_20261102/make_p3_sow3.py).
NP_RT_FUNCS are L2's rt_route / rt_norm with only their inputs / outputs re-plumbed (global ids / weights / local ids
instead of the SOW CTA's shared table; global x rows instead of shared rows; no debug copies); every arithmetic line
is unchanged (local test K0 diffs them line by line).
"""

L2_HELPERS = r'''__device__ __forceinline__ float rt_ex2(float x) { float y; asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float rt_div(float a, float b) { float y; asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y; }
__device__ __forceinline__ float rt_rsqrt(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
// order-preserving u32 key of a float; -0 and +0 share one key (they compare equal)
__device__ __forceinline__ uint32_t rt_key(float v) {
  uint32_t u = __float_as_uint(v);
  u = u == 0x80000000u ? 0u : u;
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float rt_lo(uint32_t w) { return __uint_as_float(w << 16); }          // BF16 pair -> FP32
__device__ __forceinline__ float rt_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t rt_word(const uint4& q, int k) { return k == 0 ? q.x : k == 1 ? q.y : k == 2 ? q.z : q.w; }
__device__ __forceinline__ float rt_pair(float a, float b) { return __fmaf_rn(a, a, __fmul_rn(b, b)); }  // a^2 + b^2 as Triton
// sm_90 tree: balanced over adjacent pairs of f_i = fma(x_2i, x_2i, x_2i+1^2) (the two halves of word i & 3 of q[i >> 2]),
// i = B .. B + N - 1; written depth first (same tree, few live values)
template <int N, int B>
__device__ __forceinline__ float rt_t90(const uint4 (&q)[16]) {
  if constexpr (N == 1) {
    const uint32_t w = rt_word(q[B >> 2], B & 3);
    return rt_pair(rt_lo(w), rt_hi(w));
  } else {
    return __fadd_rn(rt_t90<N / 2, B>(q), rt_t90<N / 2, B + N / 2>(q));
  }
}
// sm_120 tree (f32x2 pairs): balanced over g_j = fma(x_4j, x_4j, x_4j+2^2) (HI false) or h_j = fma(x_4j+1, x_4j+1,
// x_4j+3^2) (HI true), j = B .. B + N - 1
template <int N, int B, bool HI>
__device__ __forceinline__ float rt_t120(const uint4 (&q)[16]) {
  if constexpr (N == 1) {
    const uint32_t a = rt_word(q[B >> 1], 2 * (B & 1)), b = rt_word(q[B >> 1], 2 * (B & 1) + 1);
    return HI ? rt_pair(rt_hi(a), rt_hi(b)) : rt_pair(rt_lo(a), rt_lo(b));
  } else {
    return __fadd_rn(rt_t120<N / 2, B, HI>(q), rt_t120<N / 2, B + N / 2, HI>(q));
  }
}
// per-lane sum of squares of the lane's 128 values q (16 x 8 BF16)
__device__ __forceinline__ float rt_sumsq(const uint4 (&q)[16]) {
#if NP_RT_TREE == 90
  return rt_t90<64, 0>(q);
#else
  return __fadd_rn(rt_t120<32, 0, false>(q), rt_t120<32, 0, true>(q));
#endif
}
'''

NP_RT_FUNCS = r'''// routing of token t by one warp (after griddepcontrol.wait); b4 = this lane's router bias (loaded before the wait).
// Lane l holds experts e = 128 h + 4 l + i (h = 0, 1; i = 0..3), slot s = 4 h + i (Triton's layout; any layout gives
// the same picks). L2's rt_route; outputs: global ids, routing weights, local ids of token t.
__device__ __forceinline__ void np_rt_route(const float* __restrict__ logits, const int* __restrict__ ls_p,
                                            int* __restrict__ ids_out, float* __restrict__ w_out,
                                            int* __restrict__ lid_out, int t, int lane, const float4 (&b4)[2]) {
  const float4* lg = reinterpret_cast<const float4*>(logits + (size_t)t * 256);
  const float4 l4[2] = {__ldcg(lg + lane), __ldcg(lg + 32 + lane)};
  float sc[8];
  uint32_t key[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const float4 lv = l4[s >> 2], bv = b4[s >> 2];
    const int i = s & 3;
    const float lgt = i == 0 ? lv.x : i == 1 ? lv.y : i == 2 ? lv.z : lv.w;
    const float bia = i == 0 ? bv.x : i == 1 ? bv.y : i == 2 ? bv.z : bv.w;
    const float z = __fmul_rn(__fmul_rn(lgt, __uint_as_float(0xBE3504F3u)), __uint_as_float(0x3FB8AA3Bu));
    sc[s] = rt_div(1.f, __fadd_rn(rt_ex2(z), 1.f));
    key[s] = rt_key(__fadd_rn(sc[s], bia));
  }
  int idk[8];
  float vk[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    uint32_t bk = key[0];
    int bs = 0;
#pragma unroll
    for (int s = 1; s < 8; ++s)
      if (key[s] > bk) { bk = key[s]; bs = s; }   // first maximum = this lane's lowest expert among equal values
    float sb = sc[0];
#pragma unroll
    for (int s = 1; s < 8; ++s) sb = bs == s ? sc[s] : sb;
    const uint32_t kmax = __reduce_max_sync(0xffffffffu, bk);
    const int eb = 128 * (bs >> 2) + 4 * lane + (bs & 3);
    const int ek = (int)__reduce_min_sync(0xffffffffu, bk == kmax ? (uint32_t)eb : 0xffffffffu);
    idk[k] = ek;
    vk[k] = __shfl_sync(0xffffffffu, sb, (ek >> 2) & 31);   // sc of the pick, from its lane
#pragma unroll
    for (int s = 0; s < 8; ++s) key[s] = (eb == ek && bs == s) ? 0u : key[s];   // picked: below every value
  }
  const float S = __fadd_rn(__fadd_rn(__fadd_rn(vk[0], vk[4]), __fadd_rn(vk[2], vk[6])),
                            __fadd_rn(__fadd_rn(vk[1], vk[5]), __fadd_rn(vk[3], vk[7])));
  const float den = __fadd_rn(S, __uint_as_float(0x26901D7Du));   // + 1e-15
  const int ls = __ldcg(ls_p);
  if (lane < 8) {
    int id = idk[0];
    float v = vk[0];
#pragma unroll
    for (int k = 1; k < 8; ++k) { id = lane == k ? idk[k] : id; v = lane == k ? vk[k] : v; }
    const float wgt = rt_div(v, den);
    int lid = (id - ls + 256) % 256;
    lid = lid < 32 ? lid : -1;
    ids_out[t * 8 + lane] = id;
    w_out[t * 8 + lane] = wgt;
    lid_out[t * 8 + lane] = lid;
  }
}
// pre-expert norm of pooled row t by one warp (after griddepcontrol.wait) into x row t; the g words (same element
// mapping as the pooled words) were prefetched to L1 before the wait. L2's rt_norm; output: global x row t.
__device__ __forceinline__ void np_rt_norm(const __nv_bfloat16* __restrict__ pooled, const __nv_bfloat16* __restrict__ gpre,
                                           __nv_bfloat16* __restrict__ xo, int t, int lane) {
  const uint4* src = reinterpret_cast<const uint4*>(pooled + (size_t)t * 4096) + lane;
  uint4 q[16];
#pragma unroll
  for (int r = 0; r < 16; ++r) q[r] = __ldcg(src + 32 * r);
  float S = rt_sumsq(q);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) S = __fadd_rn(S, __shfl_xor_sync(0xffffffffu, S, o));
  const float rs = rt_rsqrt(__fmaf_rn(S, __uint_as_float(0x39800000u), __uint_as_float(0x3727C5ACu)));
  uint4* dst = reinterpret_cast<uint4*>(xo + (size_t)t * 4096) + lane;
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    const uint4 gq = __ldg(reinterpret_cast<const uint4*>(gpre) + 32 * r + lane);
    uint32_t o[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t pw = rt_word(q[r], k), gw = rt_word(gq, k);
      const float g0 = bf16r(__fadd_rn(1.f, rt_lo(gw))), g1 = bf16r(__fadd_rn(1.f, rt_hi(gw)));
      const __nv_bfloat162 x2 = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(rs, rt_lo(pw)), g0),
                                                      __fmul_rn(__fmul_rn(rs, rt_hi(pw)), g1));
      o[k] = *reinterpret_cast<const uint32_t*>(&x2);
    }
    const uint4 v = make_uint4(o[0], o[1], o[2], o[3]);
    dst[32 * r] = v;
  }
}
'''

RT_PRELUDE = r'''#ifndef NP_RT_TREE
#define NP_RT_TREE 90   // per-lane sum-of-squares order of Triton's _graft_route on sm_90 (the H200); 120 = sm_120 (local test only)
#endif
#if NP_RT_TREE != 90 && NP_RT_TREE != 120
#error "NP_RT_TREE is 90 or 120"
#endif
__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
'''

# ---- V4: the standalone route kernel (same grid / launch contract as the Triton _graft_route call it replaces)
V4_KERNEL = r'''
// ---- NotPellew V4 (glue_v/make_v4.py): _graft_route at T <= 8 in CUDA. Same grid as the Triton call ((T, 2) programs,
// one warp each: (t, 0) pre-expert norm of pooled row t, (t, 1) top-8 routing of token t), same programmatic launch
// (griddepcontrol.wait, then launch_dependents, as EARLY = False), same arithmetic (L2's bit-exact route / norm code).
// Before the wait only prepare-time constants are read (router bias, the g_preexp lines prefetched to L1).
#include <cuda_bf16.h>
namespace nprt {
''' + RT_PRELUDE + L2_HELPERS + NP_RT_FUNCS + r'''
__global__ void __launch_bounds__(32) np_route_kernel(const __nv_bfloat16* __restrict__ pooled, const float* __restrict__ logits,
                                                      const float* __restrict__ rbias, const __nv_bfloat16* __restrict__ gpre,
                                                      const int* __restrict__ ls_p, int* __restrict__ ids, float* __restrict__ wts,
                                                      int* __restrict__ lids, __nv_bfloat16* __restrict__ xm) {
  const int t = blockIdx.x, lane = threadIdx.x;
  if (blockIdx.y == 1) {
    float4 b4[2];
    b4[0] = __ldg(reinterpret_cast<const float4*>(rbias) + lane);
    b4[1] = __ldg(reinterpret_cast<const float4*>(rbias) + 32 + lane);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    np_rt_route(logits, ls_p, ids, wts, lids, t, lane, b4);
  } else {
#pragma unroll
    for (int r = 0; r < 16; ++r)
      asm volatile("prefetch.global.L1 [%0];" ::"l"(reinterpret_cast<const uint4*>(gpre) + 32 * r + lane));
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    np_rt_norm(pooled, gpre, xm, t, lane);
  }
}
}  // namespace nprt

int np_route_launch(int64_t pooled, int64_t logits, int64_t bias, int64_t gpre, int64_t ls, int64_t ids, int64_t wts,
                    int64_t lids, int64_t xm, int T, int64_t stream) {
  if (T < 1 || T > 8) return -1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)T, 2, 1);
  cfg.blockDim = dim3(32, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  return (int)cudaLaunchKernelEx(&cfg, nprt::np_route_kernel, (const __nv_bfloat16*)pooled, (const float*)logits,
                                 (const float*)bias, (const __nv_bfloat16*)gpre, (const int*)ls, (int*)ids, (float*)wts,
                                 (int*)lids, (__nv_bfloat16*)xm);
}
'''
