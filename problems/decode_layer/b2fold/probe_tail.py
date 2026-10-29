"""LAB ONLY (lever 1 go / no-go, NEXT_LEVERS.md): the tail a _boundary2 fold into the sliced unpooler (T <= 8) would add.

One kernel shaped like the T <= 8 unpooler (128 CTAs, 8 output columns each over the 1024-column slice): every CTA
writes its f columns and its per-token sum f^2 slot, then one acq_rel counter RMW (no waiting, no polled flag). The
LAST arriver alone does the whole _boundary2 tail: per-token sum f^2 from the 128 slots, n = f / rho(f) and
s2 = a2 s1 + b2 n on the 1024 live columns, sum s2^2 (+ a precomputed sum for columns >= 1024, which the fused kernel's
routing warps could write early), then hidden = s2 * rsqrt(mean s2^2 + 1e-5) * (1 + w_next) for ALL 8192 columns (s2 of
columns >= 1024 pre-written) and s2 for the 1024 live columns. %globaltimer stamps per CTA: before the RMW, after it,
and (last CTA) tail end. Graph replays, L2 hot (inputs just written) and cold (64 MB flush before each replay).
Reports medians over replays (us): tail = last CTA's end - its RMW issue; and end - median CTA RMW issue.
Go criterion (orchestrator): T8 tail < 1.5 us. Today's measured cost to beat: _boundary2 incr 4.7-4.9 us at d1 / v1.
usage (box, exclusive lane): python3 problems/decode_layer/b2fold/probe_tail.py [reps=200]
"""
import statistics
import sys

import torch
from torch.utils.cpp_extension import load_inline

CUDA = r"""
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
template <int NT>
__global__ void __launch_bounds__(NT) fold_probe(const float* __restrict__ mrow, float* __restrict__ f, const float* __restrict__ s1,
    const float* __restrict__ s2pre, const float* __restrict__ sspre, const __nv_bfloat16* __restrict__ gnext, float* __restrict__ slots,
    unsigned* __restrict__ cnt, __nv_bfloat16* __restrict__ hid, float* __restrict__ s2out, unsigned long long* __restrict__ st, int T) {
  const int cta = blockIdx.x, tid = threadIdx.x;
  __shared__ float red[32][8];
  __shared__ float tok[2][8];
  __shared__ int last;
  // "unpooler" work: 8 columns x T tokens per CTA (a stand-in dot product over 64 values), sum f^2 per token -> slot
  float ss = 0.f;
  if (tid < 8 * T) {
    const int t = tid >> 3, c = cta * 8 + (tid & 7);
    float v = 0.f;
    for (int k = 0; k < 64; ++k) v += mrow[t * 64 + k] * (float)((c + k) & 7);
    f[t * 8192 + c] = v;
    ss = v * v;
  }
#pragma unroll
  for (int o = 4; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (tid < 8 * T && (tid & 7) == 0) slots[(tid >> 3) * 128 + cta] = ss;
  __syncthreads();
  if (tid == 0) {
    st[cta * 4 + 0] = gt();
    unsigned old;
    asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;" : "=r"(old) : "l"(cnt) : "memory");
    last = (old & 127u) == 127u;
    st[cta * 4 + 1] = gt();
  }
  __syncthreads();
  if (!last) return;
  // ---- the tail (last CTA only)
  const int w = tid >> 5, l = tid & 31;
  // 1. per-token sum f^2 from the 128 slots (warp t reads token t's 128 slots)
  if (w < T) {
    float a = 0.f;
    for (int j = l; j < 128; j += 32) a += __ldcg(slots + w * 128 + j);
#pragma unroll
    for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if (l == 0) tok[0][w] = rsqrtf(a / 8192.f + 1e-8f);
  }
  __syncthreads();
  // 2. s2 on the 1024 live columns, its sum of squares (+ the precomputed sum of columns >= 1024)
  float part[8];
#pragma unroll
  for (int t = 0; t < 8; ++t) part[t] = 0.f;
  for (int i = tid; i < 1024 * T; i += NT) {
    const int t = i >> 10, c = i & 1023;
    const float n = __ldcg(f + t * 8192 + c) * tok[0][t];
    const float s2 = 0.7f * __ldcg(s1 + t * 8192 + c) + 0.3f * n;
    s2out[t * 8192 + c] = s2;
#pragma unroll
    for (int u = 0; u < 8; ++u) if (u == t) part[u] += s2 * s2;
  }
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    float a = part[t];
#pragma unroll
    for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if (l == 0) red[w][t] = a;
  }
  __syncthreads();
  if (tid < T) {
    float a = sspre[tid];
    for (int j = 0; j < NT / 32; ++j) a += red[j][tid];
    tok[1][tid] = rsqrtf(a / 8192.f + 1e-5f);
  }
  __syncthreads();
  // 3. hidden for all 8192 columns x T (bf16x4 per thread step); s2 of columns >= 1024 pre-written (s2pre)
  for (int i = tid; i < 2048 * T; i += NT) {
    const int t = i >> 11, c = (i & 2047) * 4;
    const float4 s = c < 1024 ? __ldcg(reinterpret_cast<const float4*>(s2out + t * 8192 + c))
                              : __ldcg(reinterpret_cast<const float4*>(s2pre + t * 8192 + c));
    const uint2 gr = __ldg(reinterpret_cast<const uint2*>(gnext + c));
    const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr.x));
    const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr.y));
    const float r = tok[1][t];
    __nv_bfloat162 h0 = __floats2bfloat162_rn(s.x * r * (1.f + g01.x), s.y * r * (1.f + g01.y));
    __nv_bfloat162 h1 = __floats2bfloat162_rn(s.z * r * (1.f + g23.x), s.w * r * (1.f + g23.y));
    uint2 pk; pk.x = *reinterpret_cast<uint32_t*>(&h0); pk.y = *reinterpret_cast<uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(hid + t * 8192 + c) = pk;
  }
  __syncthreads();
  if (tid == 0) st[cta * 4 + 2] = gt();
}
void run(torch::Tensor mrow, torch::Tensor f, torch::Tensor s1, torch::Tensor s2pre, torch::Tensor sspre, torch::Tensor gnext,
         torch::Tensor slots, torch::Tensor cnt, torch::Tensor hid, torch::Tensor s2out, torch::Tensor st, int64_t T, int64_t nt) {
  auto s = at::cuda::getCurrentCUDAStream();
#define ARGS mrow.data_ptr<float>(), f.data_ptr<float>(), s1.data_ptr<float>(), s2pre.data_ptr<float>(), sspre.data_ptr<float>(), \
  reinterpret_cast<const __nv_bfloat16*>(gnext.data_ptr()), slots.data_ptr<float>(), reinterpret_cast<unsigned*>(cnt.data_ptr()), \
  reinterpret_cast<__nv_bfloat16*>(hid.data_ptr()), s2out.data_ptr<float>(), reinterpret_cast<unsigned long long*>(st.data_ptr()), (int)T
  if (nt == 512) fold_probe<512><<<128, 512, 0, s>>>(ARGS); else fold_probe<1024><<<128, 1024, 0, s>>>(ARGS);
}
"""
CPP = "void run(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t);"


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    ext = load_inline(name="b2fold_probe_v1", cpp_sources=CPP, cuda_sources=CUDA, functions=["run"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_include_paths=[],
                      verbose=False)
    dev = "cuda"
    flush = torch.ones(64 * 1024 * 1024 // 4, device=dev)
    sink = torch.empty(1, device=dev)
    for T in (1, 8):
        mrow = torch.randn(T * 64, device=dev)
        f = torch.zeros(8 * 8192, device=dev)
        s1 = torch.randn(8 * 8192, device=dev)
        s2pre = torch.randn(8 * 8192, device=dev)
        sspre = torch.rand(8, device=dev) * 8192
        gnext = (torch.randn(8192, device=dev) * 0.1).to(torch.bfloat16)
        slots = torch.zeros(8 * 128, device=dev)
        cnt = torch.zeros(1, dtype=torch.int32, device=dev)
        hid = torch.empty(8 * 8192, dtype=torch.bfloat16, device=dev)
        s2out = torch.empty(8 * 8192, device=dev)
        st = torch.zeros(128 * 4, dtype=torch.int64, device=dev)
        for nt in (512, 1024):
            for cold in (False, True):
                g = torch.cuda.CUDAGraph()
                ext.run(mrow, f, s1, s2pre, sspre, gnext, slots, cnt, hid, s2out, st, T, nt)
                torch.cuda.synchronize()
                with torch.cuda.graph(g):
                    ext.run(mrow, f, s1, s2pre, sspre, gnext, slots, cnt, hid, s2out, st, T, nt)
                tails, ends = [], []
                for _ in range(reps):
                    st.zero_()
                    if cold:
                        torch.sum(flush, dim=0, out=sink)
                    g.replay()
                    torch.cuda.synchronize()
                    a = st.view(128, 4).cpu()
                    lc = int(a[:, 2].argmax())
                    if int(a[lc, 2]) == 0:
                        continue
                    tails.append((int(a[lc, 2]) - int(a[lc, 0])) / 1e3)
                    ends.append((int(a[lc, 2]) - int(a[:, 0].median())) / 1e3)
                print(f"T={T} threads={nt} L2={'cold' if cold else 'hot '}: tail (last CTA RMW issue -> end) median "
                      f"{statistics.median(tails):.2f} us (p90 {sorted(tails)[int(0.9 * len(tails))]:.2f}); end - median "
                      f"CTA RMW issue {statistics.median(ends):.2f} us  [n={len(tails)}]", flush=True)
    print("PROBE DONE")


if __name__ == "__main__":
    main()
