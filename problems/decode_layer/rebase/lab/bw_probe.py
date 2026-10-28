"""Roofline ceiling on this H200: cold-L2 DRAM read bandwidth vs size, judge-style (CUDA-graph replay of ONE kernel
after a 256 MB flush, event-timed, net of the empty-graph replay cost), with a plain streaming read kernel
(ld.global.nc.L1::no_allocate v4, grid-stride, 132 x CTAS_PER_SM CTAs x 512 threads; XOR-accumulated so nothing is
dead code). Also a copy (read + write) curve. Writes lab/results/fusion/bw_probe.json.

The asymptotic TB/s is the "hardware could hit" ceiling for the roofline; time(bytes) at small sizes shows the ramp
and tail a single streaming kernel pays (what a kernel of that size cannot avoid on its own).

usage: python3 problems/decode_layer/rebase/lab/bw_probe.py
"""
import json
import os
import statistics

import torch
from torch.utils.cpp_extension import load_inline

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdint.h>
__global__ void __launch_bounds__(512) rd(const int4* __restrict__ p, long long n, int* out) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x, st = (long long)gridDim.x * blockDim.x;
  int acc = 0;
  #pragma unroll 4
  for (; i < n; i += st) {
    int4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p + i));
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x7f3a5c11) out[0] = acc;
}
__global__ void __launch_bounds__(512) cp(const int4* __restrict__ p, int4* __restrict__ q, long long n) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x, st = (long long)gridDim.x * blockDim.x;
  #pragma unroll 4
  for (; i < n; i += st) q[i] = __ldcs(p + i);
}
void read_(torch::Tensor buf, long long nbytes, torch::Tensor out, int ctas) {
  rd<<<ctas, 512, 0, at::cuda::getCurrentCUDAStream()>>>((const int4*)buf.data_ptr(), nbytes / 16, (int*)out.data_ptr());
}
void copy_(torch::Tensor a, torch::Tensor b, long long nbytes, int ctas) {
  cp<<<ctas, 512, 0, at::cuda::getCurrentCUDAStream()>>>((const int4*)a.data_ptr(), (int4*)b.data_ptr(), nbytes / 16);
}
'''
CPP = "void read_(torch::Tensor buf, long long nbytes, torch::Tensor out, int ctas);\n" \
      "void copy_(torch::Tensor a, torch::Tensor b, long long nbytes, int ctas);"


def main():
    ext = load_inline("np_bw_probe_v1", cpp_sources=CPP, cuda_sources="#include <ATen/cuda/CUDAContext.h>\n" + SRC,
                      functions=["read_", "copy_"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    dev = torch.device("cuda")
    big = torch.ones(1 << 30, dtype=torch.uint8, device=dev)          # 1 GiB source
    dst = torch.empty(1 << 29, dtype=torch.uint8, device=dev)
    out = torch.zeros(1, dtype=torch.int32, device=dev)
    flush = torch.ones(64 * 1024, 1024, device=dev)
    sink = torch.empty(1024, device=dev)
    eg = torch.cuda.CUDAGraph()
    tmp = torch.zeros(1, device=dev)
    with torch.cuda.graph(eg):
        tmp.add_(1)

    def time_graph(g, reps=40):
        ts = []
        for _ in range(reps):
            torch.sum(flush, dim=0, out=sink)
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            g.replay()
            b.record()
            torch.cuda.synchronize()
            ts.append(a.elapsed_time(b) * 1e3)
        return statistics.median(ts)
    over = time_graph(eg, 60)
    res = {"replay_overhead_us": over, "read": [], "copy": []}
    sizes_mb = [0.5, 1, 2, 4, 8, 12.6, 16, 28.5, 32, 48, 61, 64, 87, 128, 172, 256, 347, 520, 660, 1024]
    for ctas_per_sm in (4, 8):
        for mb in sizes_mb:
            nb = int(mb * 1e6) // 16 * 16
            g = torch.cuda.CUDAGraph()
            ext.read_(big, nb, out, 132 * ctas_per_sm)
            torch.cuda.synchronize()
            with torch.cuda.graph(g):
                ext.read_(big, nb, out, 132 * ctas_per_sm)
            us = time_graph(g) - over
            res["read"].append({"mb": mb, "ctas_per_sm": ctas_per_sm, "us": us, "tbs": nb / (us * 1e-6) / 1e12})
            print(f"read  {mb:7.1f} MB  {ctas_per_sm} CTA/SM  {us:8.2f} us  {nb / (us * 1e-6) / 1e12:5.2f} TB/s", flush=True)
    for mb in (8, 32, 128, 512):
        nb = int(mb * 1e6) // 16 * 16
        g = torch.cuda.CUDAGraph()
        ext.copy_(big, dst, nb, 132 * 4)
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            ext.copy_(big, dst, nb, 132 * 4)
        us = time_graph(g) - over
        res["copy"].append({"mb_each_way": mb, "us": us, "tbs_rw": 2 * nb / (us * 1e-6) / 1e12})
        print(f"copy  {mb:7.1f} MB each way  {us:8.2f} us  {2 * nb / (us * 1e-6) / 1e12:5.2f} TB/s (read+write)", flush=True)
    os.makedirs(os.path.join(HERE, "results", "fusion"), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, "results", "fusion", "bw_probe.json"), "w"), indent=1)
    print("BW PROBE DONE", flush=True)


if __name__ == "__main__":
    main()
