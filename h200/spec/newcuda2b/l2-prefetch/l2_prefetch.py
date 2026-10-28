#!/usr/bin/env python3
"""NewCUDA-2 #6 / within-call L2 prefetch overlap: kernel A is compute-bound and, in the variant, issues
cp.async.bulk.prefetch.L2.global for the first 32 MB of the 40 MB that kernel B then streams.

Task: "kernel A is compute-bound (an FMA loop, ~20 us) and kernel B streams 40 MB of weights. Variant: A issues
cp.async.bulk.prefetch.L2 for B's first 32 MB. Measure B's time and A+B, with cold L2 per replay."

Why it could work for us: the decode layer and the MoE kernel run ~9 kernels per call in one graph; a weight-heavy
kernel's first tile is on the critical path of the next kernel. If a compute-bound neighbour can drag those bytes
into L2 while it spins on FMA, B's first bytes arrive at L2 bandwidth instead of HBM bandwidth. The ceiling is
HBM's 3.5-4.3 TB/s; L2 is faster than that, so the win is bounded by how much of B fits in L2 (50 MB on H200)
and by whether the prefetch completes during A.

Arms: A (20 us of FMA), Apf (A + the prefetch issue), B (40 MB TMA stream), AB, ABpf. The A/A control is A
against a second instantiation of A. `B_after_A = AB - A` is derived per repetition, so the extra graph node in
AB is the only bias and it is common to both variants.

Claims checked (CLAIMED, dev/research/NEWCUDA_2_libraries_beam_2026-10-28.md #6): "TRT-LLM xqa/tma.h uses
cp.async.bulk.prefetch.L2.global ... Unquantified; hides descriptor/L2 latency."

usage (repo root):  python3 h200/spec/newcuda2b/l2-prefetch/l2_prefetch.py --all --blocks 5 --reps 40
local smoke:        OKC_GPU_MAX_S=300 dev/gpurun .venv-judge/bin/python <this> --quick --out /tmp/nb2b-l2
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nb_common as nb

MB = 1 << 20
STREAM_MB = 40          # the weights B streams
PF_MB = 32              # what A prefetches
NTHREADS_A = 256
NTHREADS_B = 256
CHUNK_F = 8192          # 32 KB per TMA chunk
STAGES = 2
PF_CHUNK = 64 << 10     # one cp.async.bulk.prefetch instruction per 64 KB

CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#define NTA 256
#define NTB 256
#define STAGES 2
#define CHUNK_F 8192        // 32 KB per TMA chunk
#define PF_CHUNK 65536      // bytes per cp.async.bulk.prefetch.L2.global

// ------------------------------------------------------------------ A: compute-bound, no global traffic
// T: A/A tag (identical code, different symbol)
template <int T>
__global__ void __launch_bounds__(NTA) compute_a(float* __restrict__ out, int iters,
                                                 const float* __restrict__ pf_src, long pf_bytes) {
  // the prefetch is fire-and-forget: one thread per block covers its own slice of B's first pf_bytes
  if (pf_src != nullptr && threadIdx.x == 0) {
    // each block covers a 64 KB-aligned slice: cp.async.bulk.prefetch needs a 16 B-aligned address and length
    const long per = ((long)(pf_bytes / gridDim.x) + PF_CHUNK - 1) / PF_CHUNK * PF_CHUNK;
    const long off = (long)blockIdx.x * per;
    const long end = (off + per < pf_bytes) ? off + per : pf_bytes;
    for (long o = off; o < end; o += PF_CHUNK) {
      unsigned n = (unsigned)((end - o < PF_CHUNK) ? (end - o) : PF_CHUNK) & ~15u;
      if (n) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                          :: "l"((const char*)pf_src + o), "r"(n) : "memory");
    }
  }
  const int t = threadIdx.x + blockIdx.x * blockDim.x;
  float a0 = (float)(t & 15), a1 = a0 + 1.f, a2 = a0 + 2.f, a3 = a0 + 3.f;
  float a4 = a0 + 4.f, a5 = a0 + 5.f, a6 = a0 + 6.f, a7 = a0 + 7.f;
  #pragma unroll 2
  for (int i = 0; i < iters; ++i) {
    a0 = fmaf(a0, 1.0000001f, 1.0f); a1 = fmaf(a1, 1.0000001f, 2.0f);
    a2 = fmaf(a2, 1.0000001f, 3.0f); a3 = fmaf(a3, 1.0000001f, 4.0f);
    a4 = fmaf(a4, 1.0000001f, 5.0f); a5 = fmaf(a5, 1.0000001f, 6.0f);
    a6 = fmaf(a6, 1.0000001f, 7.0f); a7 = fmaf(a7, 1.0000001f, 8.0f);
  }
  out[t] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

// ------------------------------------------------------------------ B: 40 MB weight stream through a TMA ring
// One block per SM; block b streams the chunks c with c % gridDim.x == b. Each thread keeps its own slot in `out`
// (no atomics and no shared slot: the value must be bit-identical between arms, that is the integrity gate).
__global__ void __launch_bounds__(NTB) stream_b(const float* __restrict__ src, float* __restrict__ out,
                                                long nchunks) {
  extern __shared__ __align__(1024) float sm[];            // STAGES * CHUNK_F floats
  __shared__ __align__(8) unsigned long long full[STAGES];
  unsigned fb = (unsigned)__cvta_generic_to_shared(&full[0]);
  const unsigned smb = (unsigned)__cvta_generic_to_shared(sm);
  if (threadIdx.x == 0)
    for (int i = 0; i < STAGES; ++i) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(fb + 8 * i));
  __syncthreads();

  const int nb = gridDim.x;
  const unsigned bytes = CHUNK_F * 4;
  float acc = 0.f;
  // issue iteration j on stage j&1
  auto issue = [&](long j) {
    const long c = blockIdx.x + j * (long)nb;
    if (threadIdx.x != 0 || c >= nchunks) return;      // one thread per block owns the stage
    const int s = (int)(j & 1);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb + 8 * s), "r"(bytes) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smb + s * CHUNK_F * 4), "l"(src + c * CHUNK_F), "r"(bytes), "r"(fb + 8 * s) : "memory");
  };
  const long niter = (nchunks - blockIdx.x + nb - 1) / nb;
  if (niter > 0) issue(0);
  for (long j = 0; j < niter; ++j) {
    if (j + 1 < niter) issue(j + 1);
    const int s = (int)(j & 1);
    const unsigned ph = (unsigned)((j >> 1) & 1);
    asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W; }"
                 :: "r"(fb + 8 * s), "r"(ph) : "memory");
    acc += sm[s * CHUNK_F + threadIdx.x] + sm[s * CHUNK_F + threadIdx.x + NTB];
    __syncthreads();          // stage s is free again
  }
  out[blockIdx.x * NTB + threadIdx.x] = acc;   // per-thread slot: a single shared slot would be a write race
}

void launch_a(int64_t tag, torch::Tensor out, int64_t iters, torch::Tensor pf, int64_t pf_bytes, int64_t grid) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const float* p = pf_bytes > 0 ? pf.data_ptr<float>() : nullptr;
  if (tag == 0) compute_a<0><<<grid, NTA, 0, st>>>(out.data_ptr<float>(), (int)iters, p, pf_bytes);
  else          compute_a<1><<<grid, NTA, 0, st>>>(out.data_ptr<float>(), (int)iters, p, pf_bytes);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_b(torch::Tensor src, torch::Tensor out, int64_t grid, int64_t chunk_f) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const size_t smem = STAGES * chunk_f * sizeof(float);
  static bool once = false;
  if (!once) {
    cudaFuncSetAttribute(stream_b, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    once = true;
  }
  const int64_t nchunks = src.numel() / chunk_f;
  stream_b<<<grid, NTB, smem, st>>>(src.data_ptr<float>(), out.data_ptr<float>(), nchunks);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

DECL = ("void launch_a(int64_t tag, torch::Tensor out, int64_t iters, torch::Tensor pf, int64_t pf_bytes, int64_t grid);\n"
        "void launch_b(torch::Tensor src, torch::Tensor out, int64_t grid, int64_t chunk_f);\n")

TARGET_A_US = 20.0
# (arm, kind, prefetch?)
ARM_SPEC = [
    ("A", "A", 0), ("Apf", "A", 1), ("A_aa", "A", 0), ("B", "B", 0), ("AB", "AB", 0), ("ABpf", "AB", 1),
]
SHAPES = {
    "B_prefetched_vs_not": (("AB", "A"), ("ABpf", "Apf")),     # derived per rep: B's own time
    "AB_total_vs_APf": (("AB", None), ("ABpf", None)),
    "A_issue_cost": (("A", None), ("Apf", None)),
}


class L2(nb.Bench):
    """Within-call L2 prefetch overlap (20 us compute kernel + 40 MB weight stream)."""
    name = "l2-prefetch"
    base_arm = "A"
    base_copy_arm = "A_aa"
    arms = {a[0]: a for a in ARM_SPEC}

    def meta(self):
        return {"stream_mb": STREAM_MB, "prefetch_mb": PF_MB, "chunk_kb": CHUNK_F * 4 // 1024, "stages": STAGES,
                "grid_a": self.grid_a, "grid_b": self.grid_b, "iters_a": self.iters,
                "target_a_us": TARGET_A_US}

    def shapes(self):
        def fn(spec):
            a, b = spec
            if b is None:
                return lambda t: t[a]
            return lambda t: t[a] - t[b]
        return {k: (fn(a), fn(b)) for k, (a, b) in SHAPES.items()}

    def summary(self, abs_us):
        return {"A_us": abs_us["A"], "B_alone_us": abs_us["B"], "AB_us": abs_us["AB"], "ABpf_us": abs_us["ABpf"],
                "B_after_A_us": round(abs_us["AB"] - abs_us["A"], 3),
                "B_after_Apf_us": round(abs_us["ABpf"] - abs_us["Apf"], 3),
                "B_TBps_after_A": round(STREAM_MB / max(abs_us["AB"] - abs_us["A"], 1e-6) / 1e3, 3),
                "B_TBps_after_Apf": round(STREAM_MB / max(abs_us["ABpf"] - abs_us["Apf"], 1e-6) / 1e3, 3)}

    def verify(self):
        """A-side arms must agree with each other, B-side arms with each other (different tensors, same math)."""
        import torch
        res = {}
        for group, buf in ((["A", "Apf", "A_aa"], self.aout), (["B", "AB", "ABpf"], self.bout)):
            ref = None
            for n in group:
                buf.zero_()
                torch.cuda.synchronize()
                self.graphs[n].replay()
                torch.cuda.synchronize()
                v = buf.detach().clone()
                if ref is None:
                    ref = v
                    res[n] = True
                else:
                    res[n] = bool(torch.equal(v, ref))
        return res

    def calibrate(self):
        import torch
        K = 512

        def one(n):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self.ext.launch_a(0, self.aout, n, self.weights_t, 0, self.grid_a)
            return g

        g1, g2 = one(K), one(2 * K)
        tm = nb.timer(self.flush_mb, self.gate_us)
        for _ in range(3):
            tm.time_graph(g1), tm.time_graph(g2)
        d = statistics.median([tm.time_graph(g2) - tm.time_graph(g1) for _ in range(9)]) / 1e3
        del g1, g2, tm
        torch.cuda.synchronize()
        return max(1, int(round(TARGET_A_US * K / max(d, 1e-3))))

    def prepare(self):
        import torch
        self.ext = nb.build("l2", CUDA, DECL, ["launch_a", "launch_b"])
        sms = torch.cuda.get_device_properties(0).multi_processor_count
        self.grid_a, self.grid_b = 2 * sms, sms
        self.aout = torch.zeros(self.grid_a * NTHREADS_A, dtype=torch.float32, device="cuda")
        self.bout = torch.zeros(self.grid_b * NTHREADS_B, dtype=torch.float32, device="cuda")
        self.weights_t = torch.randn(STREAM_MB * MB // 4, dtype=torch.float32, device="cuda")
        cj = Path(self.out) / "calib.json"
        if self.block == 0 or not cj.exists():
            self.iters = self.calibrate()
            cj.write_text(json.dumps({"iters": self.iters}))
        else:
            self.iters = int(json.loads(cj.read_text())["iters"])
        # warm up outside the capture: the first launch_b call sets the max-dynamic-smem attribute
        self.ext.launch_b(self.weights_t, self.bout, self.grid_b, CHUNK_F)
        self.ext.launch_a(0, self.aout, 8, self.weights_t, 0, self.grid_a)
        torch.cuda.synchronize()
        self.graphs = {}
        for arm, kind, pf in ARM_SPEC:
            g = torch.cuda.CUDAGraph()
            tag = 1 if arm == "A_aa" else 0
            with torch.cuda.graph(g):
                if kind == "B":
                    self.ext.launch_b(self.weights_t, self.bout, self.grid_b, CHUNK_F)
                else:
                    self.ext.launch_a(tag, self.aout, self.iters, self.weights_t,
                                      PF_MB * MB if pf else 0, self.grid_a)
                    if kind == "AB":
                        self.ext.launch_b(self.weights_t, self.bout, self.grid_b, CHUNK_F)
            self.graphs[arm] = g
        torch.cuda.synchronize()


if __name__ == "__main__":
    sys.exit(nb.main(L2))
