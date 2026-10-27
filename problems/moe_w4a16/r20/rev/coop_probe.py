"""Cooperative-launch probe (r20 fb): can a persistent grid with an in-grid cross-CTA spin be launched with
cudaLaunchAttributeCooperative inside a captured CUDA graph, followed by a PDL-launched dependent, and what does it cost
per replay vs the ordinary launch? Also checks that an oversized cooperative grid is refused with an error (not hung).
usage: dev/gpurun .venv-judge/bin/python r20/rev/coop_probe.py [smem_kb]"""
import sys
import time

import torch
from torch.utils.cpp_extension import load_inline

SRC = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ int ld_acq(const int* p) { int v; asm volatile("ld.acquire.gpu.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
// CTA b publishes flag[b] = epoch, then waits for CTA (b + 1) % G's flag: needs every CTA co-resident
__global__ void ring(int* flag, int epoch, int* out) {
  extern __shared__ int sm[];
  asm volatile("griddepcontrol.launch_dependents;" :::);
  const int b = blockIdx.x, G = gridDim.x;
  if (threadIdx.x == 0) {
    sm[0] = b;
    __threadfence();
    atomicExch(flag + b, epoch);
    const int* p = flag + (b + 1) % G;
    long long n = 0;
    while (ld_acq(p) < epoch) { if (++n > (1ll << 28)) __trap(); }
    out[b] = sm[0] + 1;
  }
}
__global__ void dep(const int* out, int* sum, int G) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (threadIdx.x == 0 && blockIdx.x == 0) { int s = 0; for (int i = 0; i < G; i++) s += out[i]; sum[0] = s; }
}
int launch(torch::Tensor flag, int64_t epoch, torch::Tensor out, int64_t grid, int64_t smem, int64_t coop, int64_t threads) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid); cfg.blockDim = dim3((unsigned)threads);
  cfg.dynamicSmemBytes = (size_t)smem; cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeCooperative; at[0].val.cooperative = 1;
  cfg.attrs = coop ? at : nullptr; cfg.numAttrs = coop ? 1 : 0;
  int* f = flag.data_ptr<int>(); int e = (int)epoch; int* o = out.data_ptr<int>();
  void* args[] = {(void*)&f, (void*)&e, (void*)&o};
  cudaError_t r = cudaLaunchKernelExC(&cfg, (const void*)ring, args);
  if (r != cudaSuccess) { (void)cudaGetLastError(); return (int)r; }
  return 0;
}
void launch_dep(torch::Tensor out, torch::Tensor sum, int64_t G) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(1); cfg.blockDim = dim3(32); cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  const int* o = out.data_ptr<int>(); int* s = sum.data_ptr<int>(); int g = (int)G;
  void* args[] = {(void*)&o, (void*)&s, (void*)&g};
  C10_CUDA_CHECK(cudaLaunchKernelExC(&cfg, (const void*)dep, args));
}
int occ(int64_t smem, int64_t threads) {
  int n = 0;
  C10_CUDA_CHECK(cudaFuncSetAttribute(ring, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, ring, (int)threads, (size_t)smem);
  return n;
}
"""
PYB = """
m.def("launch", &launch); m.def("launch_dep", &launch_dep); m.def("occ", &occ);
"""


def main():
    smem = int(float(sys.argv[1]) * 1024) if len(sys.argv) > 1 else 200 * 1024
    threads = 640
    ext = load_inline(name="coop_probe_v2", cpp_sources="", cuda_sources=SRC + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {" + PYB + "}\n",
                      extra_cuda_cflags=["-O3"], verbose=False)
    dev = torch.device("cuda")
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    o = ext.occ(smem, threads)
    G = sms * o
    print(f"device {torch.cuda.get_device_name()} SMs {sms} occupancy {o} at {smem // 1024} KB x {threads} thr -> grid {G}")
    flag = torch.zeros(G + 64, dtype=torch.int32, device=dev)
    out = torch.zeros(G + 64, dtype=torch.int32, device=dev)
    s = torch.zeros(1, dtype=torch.int32, device=dev)
    want = G * (G + 1) // 2
    # 1) oversized cooperative grid must be refused, not hang
    rc = ext.launch(flag, 1, out, G + 1, smem, 1, threads)
    print("coop grid G+1 -> rc", rc, "(nonzero = refused)")
    torch.cuda.synchronize()
    # 2) eager plain vs coop
    ep = [2]
    for coop in (0, 1):
        rc = ext.launch(flag, ep[0], out, G, smem, coop, threads); ep[0] += 1
        ext.launch_dep(out, s, G)
        torch.cuda.synchronize()
        print(f"eager coop={coop} rc {rc} sum ok {int(s.item()) == want}")
    # 3) graph capture: ring (coop or plain) -> PDL dependent; epochs baked per graph, so reset flags before each replay
    res = {}
    for coop in (0, 1):
        g = torch.cuda.CUDAGraph()
        zs = torch.cuda.Stream()
        zs.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(zs):
            torch.cuda.synchronize()
        with torch.cuda.graph(g):
            flag.zero_()
            rc = ext.launch(flag, 1, out, G, smem, coop, threads)
            ext.launch_dep(out, s, G)
        print(f"capture coop={coop} rc {rc}")
        s.zero_()
        g.replay()
        torch.cuda.synchronize()
        print(f"graph coop={coop} sum ok {int(s.item()) == want}")
        for _ in range(20):
            g.replay()
        torch.cuda.synchronize()
        ts = []
        for r in range(7):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(200):
                g.replay()
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1) * 1000 / 200)
        ts.sort()
        res[coop] = ts[3]
        print(f"graph coop={coop}: median {ts[3]:.2f} us per replay (min {ts[0]:.2f}, max {ts[-1]:.2f})")
    print(f"coop - plain = {res[1] - res[0]:+.2f} us per replay")
    # 4) a refused cooperative launch inside a capture: is the capture still valid (fallback launches recorded)?
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g):
            flag.zero_()
            rc_bad = ext.launch(flag, 1, out, G + 1, smem, 1, threads)
            rc_ok = ext.launch(flag, 1, out, G, smem, 0, threads)   # the fallback: ordinary launch of a valid grid
            ext.launch_dep(out, s, G)
        s.zero_()
        g.replay()
        torch.cuda.synchronize()
        print(f"refusal in capture: rc {rc_bad} then fallback rc {rc_ok}; capture ok, replay sum ok {int(s.item()) == want}")
    except Exception as e:  # noqa: BLE001
        print(f"refusal in capture: capture FAILED ({type(e).__name__}: {str(e)[:200]})")


if __name__ == "__main__":
    main()
