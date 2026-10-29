"""MoE round 2 stamp probe: V3 (the feed probe's pure weight stream, c1b's per-CTA unit lists) with a STAMP template
switch. The kernel text is fp_stream.py's (KernelLab, dev/probes/feed_probe_2026-10-29, md5 asserted) plus asserted
edits; ST=0 compiles fp_stream's kernel unchanged (the A/A arm), ST=1 adds write-only stamps in the stamp probe's layout
dbg[b * 32 + k]: 0 start (thread 0, entry), 8 first unit landed, 9 last phase-A unit landed (index nA[b] - 1), 13 last
unit landed (consumer warp 1 lane 0, after the full-barrier wait), 5 exit (thread 0, after the sink store)."""
import hashlib
import os
import sys

import torch
from torch.utils.cpp_extension import load_inline

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FPDIR = os.path.join(ROOT, "dev", "probes", "feed_probe_2026-10-29")
FPS_MD5 = "97e6ea4a127e89e049fd6b94cc3e2285"
sys.path.insert(0, FPDIR)
import fp_stream  # noqa: E402

assert hashlib.md5(open(fp_stream.__file__, "rb").read()).hexdigest() == FPS_MD5, "fp_stream.py changed"
UNIT_BYTES = fp_stream.UNIT_BYTES
table = fp_stream.table
lists_from_table = fp_stream.lists_from_table


def _rep(t, old, new):
    assert t.count(old) == 1, (t.count(old), old[:80])
    return t.replace(old, new)


def _src():
    t = fp_stream.CUDA_SRC
    t = _rep(t, "template <int NS, int L2H>\n__global__ void __launch_bounds__(NTH, 1) fp_stream(const unsigned long long* __restrict__ tab, int stride,\n"
                "                                                    uint4* __restrict__ sink) {",
             "__device__ __forceinline__ unsigned long long gt() {\n  unsigned long long t;\n"
             "  asm volatile(\"mov.u64 %0, %globaltimer;\" : \"=l\"(t));\n  return t;\n}\n"
             "template <int NS, int L2H, int ST>\n__global__ void __launch_bounds__(NTH, 1) fp_stream(const unsigned long long* __restrict__ tab, int stride,\n"
             "                                                    uint4* __restrict__ sink, unsigned long long* __restrict__ stp,\n"
             "                                                    const int* __restrict__ nA) {")
    t = _rep(t, "  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n",
             "  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n"
             "  if (ST && tid == 0) stp[blockIdx.x * 32 + 0] = gt();\n")
    t = _rep(t, "    const int ct = tid - 32;\n",
             "    const int ct = tid - 32;\n    const int na = ST ? nA[blockIdx.x] : 0;\n")
    t = _rep(t, "      mwait(full + s, (uint32_t)((i / NS) & 1));\n",
             "      mwait(full + s, (uint32_t)((i / NS) & 1));\n"
             "      if (ST && tid == 32) {\n        const unsigned long long tt = gt();\n"
             "        if (i == 0) stp[blockIdx.x * 32 + 8] = tt;\n        if (i == na - 1) stp[blockIdx.x * 32 + 9] = tt;\n"
             "        if (i == n - 1) stp[blockIdx.x * 32 + 13] = tt;\n      }\n")
    t = _rep(t, "    sink[blockIdx.x] = r;\n", "    sink[blockIdx.x] = r;\n    if (ST) stp[blockIdx.x * 32 + 5] = gt();\n")
    # host side: replace the launcher and the entry point
    k = t.index("template <int NS, int L2H>\nstatic void launch(")
    t = t[:k] + r'''template <int NS, int L2H, int ST>
static void launch(torch::Tensor tab, int64_t stride, torch::Tensor sink, torch::Tensor stp, torch::Tensor nA, int64_t grid) {
  const size_t smem = (size_t)NS * fps::UNIT + 2 * NS * 8;
  static bool attr = false;
  if (!attr) {
    TORCH_CHECK(cudaFuncSetAttribute(fps::fp_stream<NS, L2H, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) == cudaSuccess, "smem attr");
    attr = true;
  }
  fps::fp_stream<NS, L2H, ST><<<(unsigned)grid, fps::NTH, smem, at::cuda::getCurrentCUDAStream()>>>(
      (const unsigned long long*)tab.data_ptr(), (int)stride, (uint4*)sink.data_ptr(),
      (unsigned long long*)stp.data_ptr(), (const int*)nA.data_ptr());
}

void stp_stream_run(torch::Tensor tab, int64_t stride, torch::Tensor sink, torch::Tensor stp, torch::Tensor nA, int64_t grid,
                    int64_t ns, int64_t l2h, int64_t st) {
  TORCH_CHECK(tab.dtype() == torch::kInt64 && tab.is_contiguous() && tab.numel() == grid * stride && stride % 16 == 0
              && stride >= 1 + ns && (((uintptr_t)tab.data_ptr()) & 127) == 0, "args");
  TORCH_CHECK(sink.numel() * sink.element_size() >= grid * 16, "sink");
  TORCH_CHECK(stp.dtype() == torch::kInt64 && stp.numel() >= grid * 32 && nA.dtype() == torch::kInt32 && nA.numel() >= grid, "stamps");
#define L3(NS, L, S) if (ns == NS && l2h == L && st == S) { launch<NS, L, S>(tab, stride, sink, stp, nA, grid); return; }
  L3(1, 0, 0) L3(1, 0, 1) L3(1, 1, 0) L3(1, 1, 1) L3(3, 0, 0) L3(3, 0, 1) L3(3, 1, 0) L3(3, 1, 1)
#undef L3
  TORCH_CHECK(false, "ns must be 1 or 3, l2h / st 0 or 1");
}
'''
    return t


CPP_SRC = ("void stp_stream_run(torch::Tensor tab, int64_t stride, torch::Tensor sink, torch::Tensor stp, torch::Tensor nA, "
           "int64_t grid, int64_t ns, int64_t l2h, int64_t st);")
_EXT = None


def ext():
    global _EXT
    if _EXT is None:
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major == 9 else "")
        _EXT = load_inline(name=f"okc_r2s_stream_sm{arch}", cpp_sources=CPP_SRC, cuda_sources=_src(),
                           functions=["stp_stream_run"],
                           extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo"],
                           verbose=False)
    return _EXT
