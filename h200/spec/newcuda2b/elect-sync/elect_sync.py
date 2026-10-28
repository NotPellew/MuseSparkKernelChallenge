#!/usr/bin/env python3
"""NewCUDA-2 #9 / elect.sync vs `if (lane == 0)` for the TMA issue in a producer/consumer ring.

Task: "elect.sync vs `if (lane == 0)` for the TMA issue."

What it measures: a 2-warpgroup ring (1 producer warp issuing cp.async.bulk TMA into 4 stages, 4 consumer warps
reading each stage and releasing it) where the ONLY difference between arms is how the producer picks the thread
that issues: `threadIdx.x == 0` (S2R SR_LANEID + ISETP + @P) or `elect.sync` (one ELECT instruction, and it still
works when the issuing warp is not the lowest-numbered one). The ring is deliberately issue-dominated (1 KB
stages, no consumer math) so the issue path is the largest per-iteration cost it can be in our pattern.

Why it matters: DeepEP/TRT-LLM use elect.sync for TMA issue and CUTLASS requires it for a partially exited warp.
If it is free, it is the right idiom everywhere; if it costs, only use it where correctness needs it.

Claims checked (CLAIMED, dev/research/NEWCUDA_2_libraries_beam_2026-10-28.md #9): "elect.sync single-thread
issue ... Unquantified; replaces if(threadIdx.x==0); High feasibility; required by TMA setup."

usage (repo root):  python3 h200/spec/newcuda2b/elect-sync/elect_sync.py --all --blocks 5 --reps 40
local smoke:        OKC_GPU_MAX_S=300 dev/gpurun .venv-judge/bin/python <this> --quick --out /tmp/nb2b-elect
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nb_common as nb

STAGES = 4
STAGE_F = 256          # 1 KB stages: the issue path dominates
ITERS = 2048
NPROD = 32
NCONS = 128
NT = NPROD + NCONS

CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#define STAGES 4
#define STAGE_F 256
#define NT 160
#define NPROD 32
#define NCONS 128

#define MB_INIT(a, c)  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(c))
#define MB_WAIT(a, p)  asm volatile("{ .reg .pred q; W: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1; @!q bra W; }" :: "r"(a), "r"(p) : "memory")
#define MB_ARR(a)      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory")
#define MB_EXP(a, n)   asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(n) : "memory")

// E: 0 = `threadIdx.x == 0` picks the issuer, 1 = elect.sync picks it. T: A/A tag.
template <int E, int T>
__global__ void __launch_bounds__(NT) ring(float* __restrict__ out, const float* __restrict__ src, int iters) {
  __shared__ __align__(128) float st[STAGES][STAGE_F];
  __shared__ __align__(8) unsigned long long full[STAGES], empty[STAGES];
  const unsigned fb = (unsigned)__cvta_generic_to_shared(&full[0]);
  const unsigned eb = (unsigned)__cvta_generic_to_shared(&empty[0]);
  if (threadIdx.x == 0) {
    for (int i = 0; i < STAGES; ++i) { MB_INIT(fb + 8 * i, 1); MB_INIT(eb + 8 * i, NCONS); }
  }
  __syncthreads();

  float acc = 0.f;
  if (threadIdx.x < NPROD) {                              // ---------------- producer warp
    for (int it = 0; it < iters; ++it) {
      const int s = it & (STAGES - 1);
      const unsigned ph = (unsigned)((it >> 2) & 1);
      if (it >= STAGES) MB_WAIT(eb + 8 * s, ph ^ 1u);     // stage free?
      bool leader;
      if (E == 0) {
        leader = (threadIdx.x == 0);
      } else {
        unsigned r;
        asm volatile("{ .reg .b32 l; .reg .pred p; elect.sync l|p, 0xffffffff; selp.b32 %0, 1, 0, p; }"
                     : "=r"(r) :: "memory");
        leader = (r != 0);
      }
      if (leader) {
        MB_EXP(fb + 8 * s, STAGE_F * 4);
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"((unsigned)__cvta_generic_to_shared(&st[s][0])), "l"(src + it * STAGE_F),
                        "r"(STAGE_F * 4), "r"(fb + 8 * s) : "memory");
      }
    }
  } else {                                                // ---------------- consumer warps
    const int lane = threadIdx.x - NPROD;
    for (int it = 0; it < iters; ++it) {
      const int s = it & (STAGES - 1);
      const unsigned ph = (unsigned)((it >> 2) & 1);
      MB_WAIT(fb + 8 * s, ph);
      acc += st[s][lane];
      MB_ARR(eb + 8 * s);
    }
    out[threadIdx.x] = acc;
  }
}

void ring_launch(int64_t e, int64_t tag, torch::Tensor out, torch::Tensor src, int64_t iters) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (e == 0 && tag == 0)      ring<0, 0><<<1, NT, 0, st>>>(out.data_ptr<float>(), src.data_ptr<float>(), (int)iters);
  else if (e == 0 && tag == 1) ring<0, 1><<<1, NT, 0, st>>>(out.data_ptr<float>(), src.data_ptr<float>(), (int)iters);
  else if (e == 1 && tag == 0) ring<1, 0><<<1, NT, 0, st>>>(out.data_ptr<float>(), src.data_ptr<float>(), (int)iters);
  else                         ring<1, 1><<<1, NT, 0, st>>>(out.data_ptr<float>(), src.data_ptr<float>(), (int)iters);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

DECL = "void ring_launch(int64_t e, int64_t tag, torch::Tensor out, torch::Tensor src, int64_t iters);\n"

ARM_SPEC = [("lane0", 0, 0), ("elect", 1, 0), ("lane0_aa", 0, 1)]
SHAPES = {"elect_vs_lane0": ("lane0", "elect")}


class Elect(nb.Bench):
    """elect.sync vs if(lane==0) for the TMA issue in a producer/consumer ring."""
    name = "elect-sync"
    base_arm = "lane0"
    base_copy_arm = "lane0_aa"
    arms = {a[0]: a for a in ARM_SPEC}

    def meta(self):
        return {"stages": STAGES, "stage_kb": STAGE_F * 4 // 1024, "iters": self.iters,
                "threads": NT, "ring_mb": round(ITERS * STAGE_F * 4 / 2 ** 20, 1)}

    def shapes(self):
        return {k: ((lambda n: lambda t: t[n])(a), (lambda n: lambda t: t[n])(b)) for k, (a, b) in SHAPES.items()}

    def watch(self):
        return self.outv

    def summary(self, abs_us):
        return {"us_per_iter_ns": round(abs_us["lane0"] * 1e3 / self.iters, 2),
                "ring_GBs": round(ITERS * STAGE_F * 4 / 1e9 / (abs_us["lane0"] / 1e6), 1)}

    def prepare(self):
        import torch
        self.ext = nb.build("elect", CUDA, DECL, ["ring_launch"])
        self.iters = ITERS
        self.outv = torch.zeros(NT, dtype=torch.float32, device="cuda")
        self.src = torch.randn(ITERS * STAGE_F, dtype=torch.float32, device="cuda")
        self.ext.ring_launch(0, 0, self.outv, self.src, 8)     # warm up / JIT outside the capture
        torch.cuda.synchronize()
        self.graphs = {}
        for arm, e, tag in ARM_SPEC:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self.ext.ring_launch(e, tag, self.outv, self.src, self.iters)
            self.graphs[arm] = g
        torch.cuda.synchronize()


if __name__ == "__main__":
    sys.exit(nb.main(Elect))
