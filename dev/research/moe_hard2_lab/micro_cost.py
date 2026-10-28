#!/usr/bin/env python3
"""Micro-cost of the two hardening primitives, on the local GPU (sm_120).

 1. fence.proxy.async.shared::cta in the pattern the kernel uses it
    (last generic LDS of a weight stage, then the empty arrive).
 2. cudaLaunchAttributeCooperative on a graph node, cost per replay.

Caveat: the judge is sm_90a (Hopper).  A FENCE.VIEW.ASYNC.S issue cost and a
driver-side cooperative-attribute check are the same mechanism on both, but
treat the numbers as an order of magnitude, not as judge µs.
"""
from __future__ import annotations

import statistics
import sys

import torch
from torch.utils.cpp_extension import load_inline

SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

// One iteration = one weight stage: 4 x 16B generic LDS + (FENCE) + warp sync
// + mbarrier arrive by lane 0.  NIT iterations, all warps.
template <bool FENCE>
__global__ void stage_loop(unsigned long long* bar, int nit, int* sink) {
  __shared__ __align__(1024) unsigned char buf[36864];
  __shared__ __align__(8) unsigned long long b;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (tid == 0) { asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"((unsigned)__cvta_generic_to_shared(&b))); }
  __syncthreads();
  const unsigned char* pc = buf + warp * 2048;
  unsigned acc = 0;
  for (int i = 0; i < nit; ++i) {
    uint4 a = *reinterpret_cast<const uint4*>(pc + lane * 16);
    uint4 b2 = *reinterpret_cast<const uint4*>(pc + 512 + lane * 16);
    uint4 c = *reinterpret_cast<const uint4*>(pc + 1024 + lane * 16);
    uint4 d = *reinterpret_cast<const uint4*>(pc + 1536 + lane * 16);
    acc += a.x + b2.y + c.z + d.w;
#if __CUDA_ARCH__ >= 900
    if (FENCE) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
    __syncwarp();
    if (lane == 0 && (acc & 0x40000000u)) {
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"((unsigned)__cvta_generic_to_shared(&b)));
    }
  }
  if (acc == 0xdeadbeefu) *sink = acc;
}

void stage_bench(torch::Tensor sink, int64_t nit, int64_t fence, int64_t grid, int64_t nthreads) {
  if (fence) stage_loop<true><<<(int)grid, (int)nthreads>>>(nullptr, (int)nit, sink.data_ptr<int>());
  else stage_loop<false><<<(int)grid, (int)nthreads>>>(nullptr, (int)nit, sink.data_ptr<int>());
}
"""

CPP = "#include <torch/extension.h>\nvoid stage_bench(torch::Tensor sink, int64_t nit, int64_t fence, int64_t grid, int64_t nthreads);\n"

DUMMY = r"""
#include <torch/extension.h>
__global__ void dmy(float* p) { if (threadIdx.x == 999999) p[0] = 1.f; }
void dmy_launch(torch::Tensor p) { dmy<<<(int)gridDim_x_hack(0), 128>>>(p.data_ptr<float>()); }
"""
# the dummy needs grid passed in; write it plainly
DUMMY = r"""
#include <torch/extension.h>
__global__ void dmy(float* p) { if (threadIdx.x == 999999) p[0] = 1.f; }
void plain_launch(torch::Tensor p, int64_t grid) { dmy<<<(int)grid, 128>>>(p.data_ptr<float>()); }
void coop_launch(torch::Tensor p, int64_t grid) {
  float* q = p.data_ptr<float>();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid); cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = 0; cfg.stream = 0;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeCooperative; at[0].val.cooperative = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, dmy, q);
}
"""
DUMMY_CPP = ("#include <torch/extension.h>\nvoid plain_launch(torch::Tensor p, int64_t grid);\n"
             "void coop_launch(torch::Tensor p, int64_t grid);\n")


def graph_time(fn, reps=200):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ts = []
    for _ in range(reps):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3)
    ts.sort()
    return statistics.median(ts)


def main():
    dev = torch.device("cuda")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    print(f"MICRO device={torch.cuda.get_device_name(0)} sms={sms}", flush=True)
    ext = load_inline(name="okc_review_micro_v1", cpp_sources=CPP, cuda_sources=SRC,
                      functions=["stage_bench"], extra_cuda_cflags=["-O3", "-Xcompiler", "-fpermissive"], verbose=False)
    sink = torch.zeros(4, dtype=torch.int32, device=dev)
    nit = 20000
    out = {}
    for nthreads in (288, 544):
        for fence in (0, 1):
            t = graph_time(lambda: ext.stage_bench(sink, nit, fence, sms, nthreads))
            out[(nthreads, fence)] = t
            print(f"MICRO fence={fence} threads={nthreads} {t:8.2f}us  ({t * 1e3 / nit:.2f}ns/iter)", flush=True)
        d = out[(nthreads, 1)] - out[(nthreads, 0)]
        print(f"MICRO fence cost threads={nthreads}: {d * 1e3 / nit:.2f}ns/stage "
              f"({d * 1e3 / nit * 1.78:.1f} cycles at 1.78GHz)", flush=True)
    ext2 = load_inline(name="okc_review_micro_coop_v1", cpp_sources=DUMMY_CPP, cuda_sources=DUMMY,
                       functions=["plain_launch", "coop_launch"], extra_cuda_cflags=["-O3", "-Xcompiler", "-fpermissive"], verbose=False)
    p = torch.zeros(1, device=dev)
    for g in (sms, 132):
        a = graph_time(lambda: ext2.plain_launch(p, g))
        b = graph_time(lambda: ext2.coop_launch(p, g))
        print(f"MICRO dummy grid={g}: plain {a:.2f}us coop {b:.2f}us delta {b - a:+.2f}us", flush=True)


if __name__ == "__main__":
    main()
