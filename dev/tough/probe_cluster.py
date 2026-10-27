"""Feasibility probe (local sm_120 or H200): cluster launch with odd sizes, cp.async.bulk + mbarrier
complete_tx, DSMEM push (st.shared::cluster) + one cluster barrier, cudaOccupancyMaxActiveClusters.

usage: flock /tmp/okc_gpu.lock python dev/tough/probe_cluster.py
Prints compile time, max active clusters per (cluster size, smem), and a correctness check of a
split-K-over-cluster row-sum (each CTA bulk-loads a contiguous chunk, sums it, reduces over the cluster).
"""
import os
import time

import torch
from torch.utils.cpp_extension import load_inline

SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// grid = S * T CTAs, cluster (S,1,1). CTA (t, s) sums chunk[t][s] (CH floats, contiguous) into one float,
// pushes it to rank 0 of its cluster via DSMEM; rank 0 sums S partials in rank order and writes out[t].
__global__ void probe_kernel(const float* __restrict__ chunks, float* __restrict__ out, int CH) {
  extern __shared__ __align__(128) unsigned char smem[];
  float* buf = reinterpret_cast<float*>(smem);
  __shared__ __align__(8) uint64_t bar;
  __shared__ float recv[16];
  __shared__ float red[32];
  uint32_t S, rank;
  asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(S));
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const int t = blockIdx.x / S;
  const float* src = chunks + ((size_t)blockIdx.x) * CH;
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&bar)));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t bytes = CH * 4;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(&bar)), "r"(bytes) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_u32(buf)), "l"(src), "r"(bytes), "r"(smem_u32(&bar)) : "memory");
  }
  // wait phase 0
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n"
               "@!p bra WAIT_%=;\n}\n" :: "r"(smem_u32(&bar)) : "memory");
  float acc = 0.f;
  for (int i = threadIdx.x; i < CH; i += blockDim.x) acc += buf[i];
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    float tot = 0.f;
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) tot += red[w];
    // push my partial into rank 0's recv[rank]
    uint32_t local = smem_u32(&recv[rank]);
    uint32_t remote;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(local), "r"(0));
    asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(remote), "f"(tot) : "memory");
  }
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (rank == 0 && threadIdx.x == 0) {
    float tot = 0.f;
    for (uint32_t r = 0; r < S; ++r) tot += recv[r];
    out[t] = tot;
  }
}

static void set_attrs(int smem, bool nonportable) {
  cudaFuncSetAttribute(probe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(probe_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, nonportable ? 1 : 0);
}

int64_t max_clusters(int64_t S, int64_t smem, int64_t threads) {
  set_attrs((int)smem, S > 8);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(S * 64)); cfg.blockDim = dim3((unsigned)threads); cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  int n = -1;
  cudaError_t e = cudaOccupancyMaxActiveClusters(&n, (void*)probe_kernel, &cfg);
  if (e != cudaSuccess) { cudaGetLastError(); return -(int64_t)e; }
  return n;
}

void run(torch::Tensor chunks, torch::Tensor out, int64_t S, int64_t T, int64_t CH, int64_t threads) {
  int smem = (int)(CH * 4);
  set_attrs(smem, S > 8);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(S * T)); cfg.blockDim = dim3((unsigned)threads); cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, probe_kernel, (const float*)chunks.data_ptr<float>(), out.data_ptr<float>(), (int)CH);
  TORCH_CHECK(e == cudaSuccess, "launch failed: ", cudaGetErrorString(e));
}
"""
CPP = "int64_t max_clusters(int64_t S, int64_t smem, int64_t threads);\n" \
      "void run(torch::Tensor chunks, torch::Tensor out, int64_t S, int64_t T, int64_t CH, int64_t threads);"


def main():
    cc = torch.cuda.get_device_capability()
    arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] >= 9 else "")
    t0 = time.time()
    mod = load_inline("okc_probe_cluster", CPP, cuda_sources=SRC, functions=["max_clusters", "run"],
                      extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)
    print(f"[probe] {torch.cuda.get_device_name()} cc={cc} SMs={torch.cuda.get_device_properties(0).multi_processor_count}"
          f" compile={time.time() - t0:.1f}s")
    for smem in (16 << 10, 64 << 10, 96 << 10, 200 << 10):
        row = []
        for S in (1, 2, 3, 4, 6, 7, 8, 16):
            row.append(f"S{S}:{mod.max_clusters(S, smem, 256)}")
        print(f"[occ] smem={smem >> 10}KB " + " ".join(row))
    for S in (1, 2, 3, 4, 7, 8, 16):
        T, CH = 9, 4096
        chunks = torch.randn(S * T * CH, device="cuda")
        out = torch.empty(T, device="cuda")
        try:
            mod.run(chunks, out, S, T, CH, 256)
            torch.cuda.synchronize()
            ref = chunks.view(T, S, CH).double().sum((1, 2))
            err = float((out.double() - ref).abs().max())
            print(f"[run] S={S} ok maxabs={err:.2e}")
        except Exception as e:  # noqa: BLE001
            print(f"[run] S={S} FAIL {str(e)[:100]}")
            torch.cuda.synchronize()


if __name__ == "__main__":
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/tmp/okc_tough_ext")
    main()
