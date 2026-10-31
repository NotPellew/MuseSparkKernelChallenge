"""Local (RTX 5070 Ti, sm_120) microbench: cost of a barrier-free MoE combine at T=1.
NCTA CTAs each hold a 4096-float (16 KB) fp32 partial of f and accumulate it into ONE 16 KB global buffer with
red.global.add.v4.f32 (variant A), or write it to its own slot (variant B, 132 x 16 KB) for a later reduce.
Timed under a CUDA graph, 200 replays, cold L2 flush (64 MB read) before each.  Indicative only: the 5070 Ti has a
different L2 / atomic unit than the H200; the question is the ORDER of magnitude (sub-us vs several us)."""
import torch, time, sys
from torch.utils.cpp_extension import load_inline
src = r'''
#include <cuda_runtime.h>
__global__ void red_combine(const float4* __restrict__ part, float4* __restrict__ out, int n4) {
  // each CTA: its own 16 KB partial (n4 float4 = 1024), spread over 256 threads = 4 float4 per thread
  const float4* p = part + (size_t)blockIdx.x * n4;
  for (int i = threadIdx.x; i < n4; i += blockDim.x) {
    float4 v = p[i];
    asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(out + i), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
  }
}
__global__ void red_combine_stagger(const float4* __restrict__ part, float4* __restrict__ out, int n4) {
  // same, but each CTA starts at a different offset so no two CTAs hit the same address at the same time
  const float4* p = part + (size_t)blockIdx.x * n4;
  int off = (blockIdx.x * 97) % n4;
  for (int k = threadIdx.x; k < n4; k += blockDim.x) {
    int i = (k + off) % n4;
    float4 v = p[i];
    asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(out + i), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
  }
}
__global__ void slot_write(const float4* __restrict__ part, float4* __restrict__ out, int n4) {
  const float4* p = part + (size_t)blockIdx.x * n4;
  float4* o = out + (size_t)blockIdx.x * n4;
  for (int i = threadIdx.x; i < n4; i += blockDim.x) o[i] = p[i];
}
__global__ void slot_reduce(const float4* __restrict__ slots, float4* __restrict__ out, int n4, int nslot) {
  // one CTA per 256 columns... here: grid = n4/256 CTAs, each thread sums one float4 over nslot slots (coalesced)
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  float4 a = make_float4(0,0,0,0);
  for (int s = 0; s < nslot; ++s) { float4 v = slots[(size_t)s * n4 + i]; a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w; }
  out[i] = a;
}
void run(torch::Tensor part, torch::Tensor out, torch::Tensor slots, int ncta, int mode) {
  int n4 = 1024;
  auto s = at::cuda::getCurrentCUDAStream();
  if (mode == 0) red_combine<<<ncta, 256, 0, s>>>((const float4*)part.data_ptr(), (float4*)out.data_ptr(), n4);
  else if (mode == 1) red_combine_stagger<<<ncta, 256, 0, s>>>((const float4*)part.data_ptr(), (float4*)out.data_ptr(), n4);
  else { slot_write<<<ncta, 256, 0, s>>>((const float4*)part.data_ptr(), (float4*)slots.data_ptr(), n4);
         slot_reduce<<<4, 256, 0, s>>>((const float4*)slots.data_ptr(), (float4*)out.data_ptr(), n4, ncta); }
}
'''
m = load_inline("atomic_combine_bench", cpp_sources="void run(torch::Tensor, torch::Tensor, torch::Tensor, int, int);",
                cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3"], verbose=False,
                extra_include_paths=[], with_cuda=True)
dev = "cuda"
NCTA = int(sys.argv[1]) if len(sys.argv) > 1 else 132
part = torch.randn(NCTA * 4096, device=dev)
out = torch.zeros(4096, device=dev)
slots = torch.zeros(NCTA * 4096, device=dev)
flush = torch.empty(64 << 20, dtype=torch.uint8, device=dev)
def timeit(mode, label):
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(3): m.run(part, out, slots, NCTA, mode)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            m.run(part, out, slots, NCTA, mode)
        gf = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gf, stream=s):
            flush.sum()
    torch.cuda.synchronize()
    ts = []
    for _ in range(200):
        gf.replay(); out.zero_()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000)
    ts.sort()
    # correctness
    out.zero_(); m.run(part, out, slots, NCTA, mode); torch.cuda.synchronize()
    ref = part.view(NCTA, 4096).sum(0)
    err = (out - ref).abs().max().item()
    print(f"{label:28s} NCTA={NCTA} median {ts[100]:7.2f} us  p10 {ts[20]:7.2f}  p90 {ts[180]:7.2f}  maxabs err {err:.2e}")
timeit(0, "red.v4 same-order")
timeit(1, "red.v4 staggered")
timeit(2, "slot write + 4-CTA reduce")
# reference: an empty-ish kernel for the graph+event floor
