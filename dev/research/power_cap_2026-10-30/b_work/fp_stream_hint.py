"""b_work copy of dev/probes/feed_probe_2026-10-29/fp_stream.py (md5 97e6ea4a): mwait with suspendTimeHint (FPS_HINT=1)."""
"""V3 / V4 of the feed probe: a pure weight-stream kernel with no routing, barrier or flags.

One CTA per SM (grid = c1b's grid). CTA b streams the 36 KB units of its row tab[b * stride ..] = [n, a_0 .. a_n-1, pad]
in list order through
an NS-slot smem ring: thread 0 issues cp.async.bulk (+ mbarrier complete_tx, the same instruction and, when L2H, the
same evict-first L2 hint 0x12F0... as c1b), 4 consumer warps wait on each full slot, XOR one 16 B word per thread into
a register sink, fence and free the slot. The sink is written once per CTA. CUDA-graph capturable (one launch, no host
sync). V3 = c1b's own per-CTA unit list (traced) with c1b's ring depth (3); V4 = the same byte count as one contiguous
run split into equal per-CTA chunks; V4b = contiguous addresses with c1b's per-CTA unit COUNTS (REVIEW_opus1 S1).
Start (REVIEW_opus1 M3): the row is fixed-stride, so thread 0 issues n and the first NS addresses as independent loads
from one 128 B line before the barrier init: the first TMA waits on ONE cold load, like c1b's first issue (one routing
load). The old CSR layout needed off[b] then addrs[off[b]], two dependent cold loads. V3 / V4 / V4b share the layout.
Built for sm_90a on the box (sm_120 locally: same PTX, iteration only)."""
import hashlib
import os
import struct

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
#ifndef FPS_HINT
#define FPS_HINT 0  // b_work: 0 = the feed probe's try_wait loop; 1 = try_wait with suspendTimeHint 0x989680
#endif
__device__ __forceinline__ void mwait(uint64_t* b, uint32_t ph) {
  uint32_t ok = 0;
  while (!ok) {
#if FPS_HINT
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su32(b)), "r"(ph), "r"(0x989680) : "memory");
#else
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su32(b)), "r"(ph) : "memory");
#endif
  }
}

template <int NS, int L2H>
__device__ __forceinline__ void issue(unsigned char* sm, uint64_t* full, int s, unsigned long long src) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(su32(full + s)), "r"(UNIT) : "memory");
  if (L2H)
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                 ::"r"(su32(sm + s * UNIT)), "l"(src), "r"(UNIT), "r"(su32(full + s)), "l"(0x12F0000000000000ull) : "memory");
  else
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 ::"r"(su32(sm + s * UNIT)), "l"(src), "r"(UNIT), "r"(su32(full + s)) : "memory");
}

template <int NS, int L2H>
__global__ void __launch_bounds__(NTH, 1) fp_stream(const unsigned long long* __restrict__ tab, int stride,
                                                    uint4* __restrict__ sink) {
  extern __shared__ __align__(128) unsigned char sm[];
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + NS * UNIT);
  uint64_t* empty = full + NS;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const unsigned long long* row = tab + (size_t)blockIdx.x * stride;  // [n, a_0, a_1, ...], 128 B aligned
  const int n = (int)row[0];
  unsigned long long pre[NS];  // the first NS addresses: independent of n, same line (stride >= 1 + NS)
#pragma unroll
  for (int s = 0; s < NS; ++s) pre[s] = tid == 0 ? row[1 + s] : 0ull;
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
#pragma unroll
      for (int i = 0; i < NS; ++i)
        if (i < n) issue<NS, L2H>(sm, full, i, pre[i]);
      for (int i = NS; i < n; ++i) {
        const int s = i % NS;
        mwait(empty + s, (uint32_t)((i / NS - 1) & 1));
        issue<NS, L2H>(sm, full, s, row[1 + i]);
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
static void launch(torch::Tensor tab, int64_t stride, torch::Tensor sink, int64_t grid) {
  const size_t smem = (size_t)NS * fps::UNIT + 2 * NS * 8;
  static bool attr = false;
  if (!attr) {
    TORCH_CHECK(cudaFuncSetAttribute(fps::fp_stream<NS, L2H>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) == cudaSuccess, "smem attr");
    attr = true;
  }
  fps::fp_stream<NS, L2H><<<(unsigned)grid, fps::NTH, smem, at::cuda::getCurrentCUDAStream()>>>(
      (const unsigned long long*)tab.data_ptr(), (int)stride, (uint4*)sink.data_ptr());
}

void fp_stream_run(torch::Tensor tab, int64_t stride, torch::Tensor sink, int64_t grid, int64_t ns, int64_t l2h) {
  TORCH_CHECK(tab.dtype() == torch::kInt64 && tab.is_contiguous() && tab.numel() == grid * stride && stride % 16 == 0
              && stride >= 1 + ns && (((uintptr_t)tab.data_ptr()) & 127) == 0, "args");
  TORCH_CHECK(sink.numel() * sink.element_size() >= grid * 16, "sink");
  if (ns == 1 && l2h == 0) launch<1, 0>(tab, stride, sink, grid);
  else if (ns == 1) launch<1, 1>(tab, stride, sink, grid);
  else if (ns == 2 && l2h == 0) launch<2, 0>(tab, stride, sink, grid);
  else if (ns == 2) launch<2, 1>(tab, stride, sink, grid);
  else if (ns == 3 && l2h == 0) launch<3, 0>(tab, stride, sink, grid);
  else if (ns == 3) launch<3, 1>(tab, stride, sink, grid);
  else if (ns == 6 && l2h == 0) launch<6, 0>(tab, stride, sink, grid);
  else if (ns == 6) launch<6, 1>(tab, stride, sink, grid);
  else TORCH_CHECK(false, "ns must be 1, 2, 3 or 6");
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "fp_stream launch");
}
'''
CPP_SRC = "void fp_stream_run(torch::Tensor tab, int64_t stride, torch::Tensor sink, int64_t grid, int64_t ns, int64_t l2h);"

_EXT = None


def ext():
    global _EXT
    if _EXT is None:
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major == 9 else "")
        # stream2: the M3 row layout (new name: no stale-cache mixup with the old CSR build)
        _EXT = load_inline(name=f"b_fpstreamh_sm{arch}", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                           functions=["fp_stream_run"],
                           extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo", "-DFPS_HINT=1"],
                           verbose=False)
    return _EXT


MAX_NS = 6  # the deepest ring fp_stream_run accepts


def table(lists, dev=None):
    """per-CTA address lists -> (tab int64 [G * stride], stride): row b = [n_b, a_0 .. a_{n_b - 1}, 0 pad], stride a
    multiple of 16 (128 B rows) and >= 1 + MAX_NS, so n and the first NS addresses sit in one line (M3)"""
    cap = max([len(l) for l in lists] + [MAX_NS])
    stride = -(-(1 + cap) // 16) * 16
    flat = []
    for l in lists:
        flat += [len(l)] + list(l) + [0] * (stride - 1 - len(l))
    if dev is None:
        return flat, stride
    import torch
    return torch.tensor(flat, dtype=torch.int64, device=dev), stride


def lists_from_table(flat, stride, G):
    """inverse of table() (on the host list read back from the device): the lists the stream kernel will replay"""
    return [list(flat[b * stride + 1: b * stride + 1 + flat[b * stride]]) for b in range(G)]


def order_hash(lists):
    """sha1 over the per-CTA lists (CTA index, count, then each 8 B address in issue order); 12 hex chars"""
    h = hashlib.sha1()
    for b, l in enumerate(lists):
        h.update(struct.pack("<ii", b, len(l)))
        h.update(struct.pack(f"<{len(l)}Q", *l))
    return h.hexdigest()[:12]


def linear_lists(base_ptr, nunits, G):
    """nunits contiguous units from base_ptr, CTA b gets the b-th equal contiguous chunk (V4)"""
    out = []
    for b in range(G):
        u0, u1 = b * nunits // G, (b + 1) * nunits // G
        out.append([base_ptr + u * UNIT_BYTES for u in range(u0, u1)])
    return out


def linear_lists_counts(base_ptr, counts):
    """contiguous units from base_ptr with the given per-CTA counts (V4b: c1b's per-CTA counts, layout-only change)"""
    out, u = [], 0
    for c in counts:
        out.append([base_ptr + (u + k) * UNIT_BYTES for k in range(c)])
        u += c
    return out
