// WV9 split merge, warp per row (r10): merges the static-split partials of wv9_kernel (wv8's ws/wsl layout:
// slot = (b * nsplit + c) * 128 + row, row = j * 16 + h; ws[slot][64] normalized o, wsl[slot] log2-lse) and applies
// RMSNorm(o * v_scale) x sigmoid(gate) -> bf16, like wv9::wv_merge. wv_merge runs one 256-thread CTA per row
// (B * L * 16 CTAs: 2,048 at B16, 4,096 at B32 = 2-4 waves after the main kernel ends, ~12 / ~22 us of tail in
// the c94d30f8 profile); here one warp per row (8 rows per CTA, B * L * 2 CTAs: one wave), each lane 2 dims, all
// nsplit partial loads in flight, no shared memory, the row's RMSNorm sum by warp shuffles.
// PDL: launched with programmatic stream serialization right after wv9_kernel (which triggers launch_dependents);
// only inputs (gate row of qkv, v_scale) are read before griddepcontrol.wait; ws / wsl (wv9_kernel's outputs) only
// after it, by ld.global.cg asm volatile (not hoistable above the wait).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace wv9t {

struct MParams {
  const float* ws;           // [B*nsplit][128][64]
  const float* wsl;          // [B*nsplit][128]
  const __nv_bfloat16* qkv;  // [B*L][stride_tok]: gate at 20 * 64
  const float* vsc;
  __nv_bfloat16* out;        // [B*L][1024]
  int B, L, nsplit, stride_tok;
  float eps;
};

__device__ __forceinline__ float mt_ld1(const float* a) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ float2 mt_ld2(const float* a) {
  float2 v;
  asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ float mt_ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

constexpr int MT_MAXP = 16;  // splits per request handled here (more: wv9::wv_merge)

// MAXP = 4 / 8 / 16 >= nsplit. The partial loads are unconditional (a split index past nsplit re-reads split 0 and
// gets weight 0 below), so all 2 x MAXP loads issue back to back before any use (predicated loads were serialized).
// __launch_bounds__(256, 2): without the min-blocks hint ptxas holds the kernel at 32 registers (full occupancy) and
// defers half of the loads behind the exponentials (2+ dependent L2 trips); with it every load is in flight at once
// (sm_90a: 28 / 48 / 80 registers for MAXP 4 / 8 / 16; the grid B*L*2 still fits one wave).
template <int MAXP>
__global__ void __launch_bounds__(256, 2) merge_t(const MParams p) {
  const int lane = threadIdx.x & 31;
  const int rg = blockIdx.x * 8 + (threadIdx.x >> 5);  // global row (b * L + j) * 16 + h
  const bool act = rg < p.B * p.L * 16;
  const int h = rg & 15, bj = rg >> 4, b = bj / p.L, j = bj - b * p.L;
  const int ncl = p.nsplit;
  __nv_bfloat162 g = __floats2bfloat162_rn(0.f, 0.f);
  if (act) g = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)bj * p.stride_tok + 20 * 64 + h * 64 + 2 * lane);
  const float vsc = __ldg(p.vsc);
  asm volatile("griddepcontrol.wait;\n" ::: "memory");  // wv9_kernel's partials are complete and visible
  if (!act) return;
  const size_t base = (size_t)b * ncl * 128 + (size_t)(j * 16 + h);
  float lk[MAXP];
  float2 x[MAXP];
#pragma unroll
  for (int c = 0; c < MAXP; c++) {
    const size_t slot = base + (size_t)(c < ncl ? c : 0) * 128;
    lk[c] = mt_ld1(p.wsl + slot);
    x[c] = mt_ld2(p.ws + slot * 64 + 2 * lane);
  }
  float m = -__int_as_float(0x7f800000);
#pragma unroll
  for (int c = 0; c < MAXP; c++) m = fmaxf(m, c < ncl ? lk[c] : -__int_as_float(0x7f800000));
  const float mu = m == -__int_as_float(0x7f800000) ? 0.f : m;
  float den = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll
  for (int c = 0; c < MAXP; c++) {
    const float w = c < ncl ? mt_ex2(lk[c] - mu) : 0.f;
    den += w;
    o0 += w * x[c].x;
    o1 += w * x[c].y;
  }
  const float inv = den > 0.f ? vsc * __frcp_rn(den) : 0.f;
  o0 *= inv;
  o1 *= inv;
  float ss = o0 * o0 + o1 * o1;
#pragma unroll
  for (int k = 16; k >= 1; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
  const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
  const float2 gf = __bfloat1622float2(g);
  const float y0 = __fdividef(o0 * rs, 1.f + __expf(-gf.x));
  const float y1 = __fdividef(o1 * rs, 1.f + __expf(-gf.y));
  *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)bj * 1024 + h * 64 + 2 * lane) = __floats2bfloat162_rn(y0, y1);
}

}  // namespace wv9t

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

// launch right after wv9_launch(..., nomerge = 1) on the same stream (PDL: it may start while wv9_kernel runs)
void wv9m_launch(at::Tensor ws, at::Tensor wsl, at::Tensor qkv, at::Tensor vsc, at::Tensor out, int64_t B, int64_t L,
                 int64_t nsplit, int64_t stride_tok, double eps) {
  TORCH_CHECK(nsplit >= 1 && nsplit <= wv9t::MT_MAXP, "WV9 merge_t: nsplit 1..16");
  TORCH_CHECK(L >= 1 && L <= 8 && B >= 1, "WV9 merge_t: q_len 1..8");
  wv9t::MParams p;
  p.ws = reinterpret_cast<const float*>(ws.data_ptr());
  p.wsl = reinterpret_cast<const float*>(wsl.data_ptr());
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.vsc = reinterpret_cast<const float*>(vsc.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.B = (int)B;
  p.L = (int)L;
  p.nsplit = (int)nsplit;
  p.stride_tok = (int)stride_tok;
  p.eps = (float)eps;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)((B * L * 16 + 7) / 8), 1, 1);
  cfg.blockDim = dim3(256, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at_[1];
  at_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at_[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at_;
  cfg.numAttrs = 1;
  if (nsplit <= 4)
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, wv9t::merge_t<4>, p));
  else if (nsplit <= 8)
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, wv9t::merge_t<8>, p));
  else
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, wv9t::merge_t<16>, p));
}
