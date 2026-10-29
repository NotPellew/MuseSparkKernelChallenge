"""V3 / V4 of the feed probe: a pure weight-stream kernel with no routing, barrier or flags.

One CTA per SM (grid = c1b's grid). CTA b streams the 36 KB units at addrs[off[b] .. off[b + 1]) in list order through
an NS-slot smem ring: thread 0 issues cp.async.bulk (+ mbarrier complete_tx, the same instruction and, when L2H, the
same evict-first L2 hint 0x12F0... as c1b), 4 consumer warps wait on each full slot, XOR one 16 B word per thread into
a register sink, fence and free the slot. The sink is written once per CTA. CUDA-graph capturable (one launch, no host
sync). V3 = c1b's own per-CTA unit list (traced) with c1b's ring depth (3); V4 = the same byte count as one contiguous
run split into equal per-CTA chunks. Built for sm_90a on the box (sm_120 locally: same PTX, iteration only)."""
import os

import torch
from torch.utils.cpp_extension import load_inline

UNIT_BYTES = 36864

CUDA_SRC = r'''
#include <cstdint>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

namespace fps {
constexpr int UNIT = 36864;
constexpr int NCW = 4;                 // consumer warps
constexpr int NTH = 32 + 32 * NCW;     // warp 0 = producer (lane 0 issues)

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mwait(uint64_t* b, uint32_t ph) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su32(b)), "r"(ph) : "memory");
}

template <int NS, int L2H>
__global__ void __launch_bounds__(NTH, 1) fp_stream(const unsigned long long* __restrict__ addrs, const int* __restrict__ off,
                                                    uint4* __restrict__ sink) {
  extern __shared__ __align__(128) unsigned char sm[];
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + NS * UNIT);
  uint64_t* empty = full + NS;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int i0 = off[blockIdx.x], n = off[blockIdx.x + 1] - i0;
  if (tid == 0) {
    for (int s = 0; s < NS; ++s) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(su32(full + s)));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(su32(empty + s)), "r"(NCW));
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  uint4 acc = make_uint4(0u, 0u, 0u, 0u);
  if (warp == 0) {
    if (lane == 0) {
      for (int i = 0; i < n; ++i) {
        const int s = i % NS;
        if (i >= NS) mwait(empty + s, (uint32_t)((i / NS - 1) & 1));
        const unsigned long long src = addrs[i0 + i];
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(su32(full + s)), "r"(UNIT) : "memory");
        if (L2H)
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                       ::"r"(su32(sm + s * UNIT)), "l"(src), "r"(UNIT), "r"(su32(full + s)), "l"(0x12F0000000000000ull) : "memory");
        else
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                       ::"r"(su32(sm + s * UNIT)), "l"(src), "r"(UNIT), "r"(su32(full + s)) : "memory");
      }
    }
  } else {
    const int ct = tid - 32;
    for (int i = 0; i < n; ++i) {
      const int s = i % NS;
      mwait(full + s, (uint32_t)((i / NS) & 1));
      uint32_t v0, v1, v2, v3;  // one 16 B smem read per thread per unit (rotating slice): the data is consumed
      asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                   : "r"(su32(sm + s * UNIT + (ct + 128 * (i % 18)) * 16)) : "memory");
      acc.x ^= v0; acc.y ^= v1; acc.z ^= v2; acc.w ^= v3;
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(su32(empty + s)) : "memory");
    }
  }
  // XOR sink: one 16 B store per CTA
  for (int o = 16; o; o >>= 1) {
    acc.x ^= __shfl_xor_sync(0xffffffffu, acc.x, o); acc.y ^= __shfl_xor_sync(0xffffffffu, acc.y, o);
    acc.z ^= __shfl_xor_sync(0xffffffffu, acc.z, o); acc.w ^= __shfl_xor_sync(0xffffffffu, acc.w, o);
  }
  __shared__ uint4 red[NTH / 32];
  if (lane == 0) red[warp] = acc;
  __syncthreads();
  if (tid == 0) {
    uint4 r = red[0];
    for (int w = 1; w < NTH / 32; ++w) { r.x ^= red[w].x; r.y ^= red[w].y; r.z ^= red[w].z; r.w ^= red[w].w; }
    sink[blockIdx.x] = r;
  }
}
}  // namespace fps

template <int NS, int L2H>
static void launch(torch::Tensor addrs, torch::Tensor off, torch::Tensor sink, int64_t grid) {
  const size_t smem = (size_t)NS * fps::UNIT + 2 * NS * 8;
  static bool attr = false;
  if (!attr) {
    TORCH_CHECK(cudaFuncSetAttribute(fps::fp_stream<NS, L2H>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) == cudaSuccess, "smem attr");
    attr = true;
  }
  fps::fp_stream<NS, L2H><<<(unsigned)grid, fps::NTH, smem, at::cuda::getCurrentCUDAStream()>>>(
      (const unsigned long long*)addrs.data_ptr(), (const int*)off.data_ptr(), (uint4*)sink.data_ptr());
}

void fp_stream_run(torch::Tensor addrs, torch::Tensor off, torch::Tensor sink, int64_t grid, int64_t ns, int64_t l2h) {
  TORCH_CHECK(addrs.dtype() == torch::kInt64 && off.dtype() == torch::kInt32 && off.numel() == grid + 1, "args");
  TORCH_CHECK(sink.numel() * sink.element_size() >= grid * 16, "sink");
  if (ns == 1 && l2h == 0) launch<1, 0>(addrs, off, sink, grid);
  else if (ns == 1) launch<1, 1>(addrs, off, sink, grid);
  else if (ns == 2 && l2h == 0) launch<2, 0>(addrs, off, sink, grid);
  else if (ns == 2) launch<2, 1>(addrs, off, sink, grid);
  else if (ns == 3 && l2h == 0) launch<3, 0>(addrs, off, sink, grid);
  else if (ns == 3) launch<3, 1>(addrs, off, sink, grid);
  else if (ns == 6 && l2h == 0) launch<6, 0>(addrs, off, sink, grid);
  else if (ns == 6) launch<6, 1>(addrs, off, sink, grid);
  else TORCH_CHECK(false, "ns must be 1, 2, 3 or 6");
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "fp_stream launch");
}
'''
CPP_SRC = "void fp_stream_run(torch::Tensor addrs, torch::Tensor off, torch::Tensor sink, int64_t grid, int64_t ns, int64_t l2h);"

_EXT = None


def ext():
    global _EXT
    if _EXT is None:
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major == 9 else "")
        _EXT = load_inline(name=f"okc_fp29_stream_sm{arch}", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                           functions=["fp_stream_run"],
                           extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo"],
                           verbose=False)
    return _EXT


def csr(lists, dev):
    """per-CTA address lists -> (addrs int64, off int32[G + 1]) on dev"""
    off = [0]
    for l in lists:
        off.append(off[-1] + len(l))
    flat = [a for l in lists for a in l]
    return (torch.tensor(flat if flat else [0], dtype=torch.int64, device=dev),
            torch.tensor(off, dtype=torch.int32, device=dev))


def linear_lists(base_ptr, nunits, G):
    """nunits contiguous units from base_ptr, CTA b gets the b-th equal contiguous chunk"""
    out = []
    for b in range(G):
        u0, u1 = b * nunits // G, (b + 1) * nunits // G
        out.append([base_ptr + u * UNIT_BYTES for u in range(u0, u1)])
    return out
