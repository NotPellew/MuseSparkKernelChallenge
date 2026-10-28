#!/usr/bin/env python3
"""NewCUDA-2 #5 / PDL early trigger: a 9-kernel chain in one CUDA graph, griddepcontrol.launch_dependents placed
at four points, measured at the judge's replay shape (gate -> cold-L2 flush -> replay -> event).

Task: "a chain of N kernels where each kernel's tail work is independent of the next kernel's start. Compare
launch_dependents at the end, at 50% and at entry (with griddepcontrol.wait at the dependent's first data use)."

Model of the decode layer (dev/kb: 9-10 kernels/call, PDL). Every kernel is

    [PROLOGUE]  work that does NOT read the predecessor's output  (descriptor setup, index math, weight prefetch)
    griddepcontrol.wait            <- the dependent's FIRST DATA USE is the next instruction
    [HEAD]      read the predecessor's output, compute, WRITE MY OUTPUT   (the real dependency)
    <-- trigger point -->
    [TAIL]      work whose result no later kernel reads (epilogue stores, statistics, a private sink)

Arms (V in the kernel template):
  off    no PDL at all (plain stream-serialised launches -- what our graphs do today)
  end    launch_dependents at the very end of the kernel (after all tail work)
  mid    launch_dependents at 50 % of the tail
  early  launch_dependents IMMEDIATELY after the output write = the earliest point that keeps the chain correct
  entry  launch_dependents at kernel entry, before the output exists. This is the pattern the task text suggests
         ("trigger at entry, wait at the dependent's first data use"); the integrity gate in nb_common
         (`verify`) replays every arm and compares its output with the base arm, and it catches that this one
         does not reproduce it. Its time is reported, flagged RACY, and carries weight 0 in the abstat geomean:
         a trigger is a release, not a promise, so a dependent released before the producing write reads garbage.
         Keep the arm: it is the cheapest detector we have for a mis-placed trigger, and it shows how large a
         fake win looks if you only look at the clock.

Predictions this benchmark tests:
  * end     -> only launch-latency hiding: a small, prologue-independent win over `off`.
  * mid     -> half the tail overlaps the dependent's prologue: gain ~ min(prologue, tail/2) per boundary.
  * early   -> the whole tail overlaps it: gain ~ min(prologue, tail) per boundary, saturating when the prologue
               is longer than the tail. This is the only placement that can be an actual lever for us.
If `early_vs_end` does not grow with the prologue length and saturate at the tail, the claim is dead for our shape
whatever the marketing number says.

Claims checked (all CLAIMED before this run, dev/research/NEWCUDA_2_libraries_beam_2026-10-28.md #5):
  "TRT-LLM PR #7977: +2.19-2.90 % throughput with PDL"; CUTLASS/FA3 place launch_dependents at the last tile.

usage (repo root):  python3 h200/spec/newcuda2b/pdl-trigger/pdl_trigger.py --all --blocks 5 --reps 40
local smoke:        OKC_GPU_MAX_S=300 dev/gpurun .venv-judge/bin/python <this> --quick --out /tmp/nb2b-pdl
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nb_common as nb

GRID, NT = 16, 128

CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#define GRID 16
#define NT 128

// V: 0 = no PDL, 1 = trigger at END, 2 = trigger at 50 % of the tail, 3 = trigger right after the output write
//    (EARLY: the earliest correct point), 4 = trigger at ENTRY (before the output exists -- racy, kept as a hazard)
// T: A/A tag -- 0 and 1 are byte-identical code with different symbols, so an A/A pair is a fresh prepare of the
//    same SASS rather than the same graph timed twice.
template <int V, int T>
__global__ void __launch_bounds__(NT) chain(float* __restrict__ out, const float* __restrict__ in,
                                            float* __restrict__ sink, int pro, int head, int tail) {
  const int t = threadIdx.x + blockIdx.x * blockDim.x;
  if (V == 4) { __syncthreads(); asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

  // PROLOGUE: does not touch `in`. 4 independent FMA chains: issue-bound, ~1 FMA/cycle/scheduler.
  float p0 = (float)(t & 7), p1 = p0 + 1.f, p2 = p0 + 2.f, p3 = p0 + 3.f;
  #pragma unroll 2
  for (int i = 0; i < pro; ++i) {
    p0 = fmaf(p0, 1.0000001f, 1.0f); p1 = fmaf(p1, 1.0000001f, 2.0f);
    p2 = fmaf(p2, 1.0000001f, 3.0f); p3 = fmaf(p3, 1.0000001f, 4.0f);
  }
  sink[t] = p0 + p1 + p2 + p3;

  // ---- first data use: everything above may run under the predecessor
  if (V != 0) asm volatile("griddepcontrol.wait;" ::: "memory");

  // HEAD: the real dependency -- read the predecessor's output, compute, publish mine.
  const float v = in[t];
  float a0 = v, a1 = v + 1.f, a2 = v + 2.f, a3 = v + 3.f;
  #pragma unroll 2
  for (int i = 0; i < head; ++i) {
    a0 = fmaf(a0, 1.0000001f, v); a1 = fmaf(a1, 1.0000001f, v);
    a2 = fmaf(a2, 1.0000001f, v); a3 = fmaf(a3, 1.0000001f, v);
  }
  out[t] = a0 + a1 + a2 + a3;
  if (V == 3) { __syncthreads(); asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }   // EARLY

  // TAIL: no later kernel reads this.
  float q = a0;
  const int half = tail >> 1;
  #pragma unroll 2
  for (int i = 0; i < half; ++i) q = fmaf(q, 1.0000001f, 2.0f);
  if (V == 2) { __syncthreads(); asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }   // 50 %
  #pragma unroll 2
  for (int i = half; i < tail; ++i) q = fmaf(q, 1.0000001f, 3.0f);
  if (V == 1) { __syncthreads(); asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }   // END
  sink[GRID * NT + t] = q;
}

static void launch_vt(int v, int tag, float* o, const float* i, float* s, int pro, int head, int tail,
                      cudaStream_t st) {
  // the no-PDL arm keeps the plain launch path for BOTH tags, so the A/A pair differs only in its symbol
  if (v == 0) {
    if (tag == 0) chain<0, 0><<<GRID, NT, 0, st>>>(o, i, s, pro, head, tail);
    else          chain<0, 1><<<GRID, NT, 0, st>>>(o, i, s, pro, head, tail);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(GRID); cfg.blockDim = dim3(NT); cfg.dynamicSmemBytes = 0; cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  switch (v * 2 + tag) {
    case 2: cudaLaunchKernelEx(&cfg, chain<1, 0>, o, i, s, pro, head, tail); break;
    case 3: cudaLaunchKernelEx(&cfg, chain<1, 1>, o, i, s, pro, head, tail); break;
    case 4: cudaLaunchKernelEx(&cfg, chain<2, 0>, o, i, s, pro, head, tail); break;
    case 6: cudaLaunchKernelEx(&cfg, chain<3, 0>, o, i, s, pro, head, tail); break;
    case 8: cudaLaunchKernelEx(&cfg, chain<4, 0>, o, i, s, pro, head, tail); break;
    default: TORCH_CHECK(false, "no instantiation for v=", v, " tag=", tag);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// one chain of nk kernels, each reading the previous one's output (a real dependency, as in decode)
void chain_launch(int64_t v, int64_t tag, torch::Tensor outs, torch::Tensor in0, torch::Tensor sinks,
                  int64_t pro, int64_t head, int64_t tail, int64_t nk) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  float* op = outs.data_ptr<float>();
  float* sp = sinks.data_ptr<float>();
  const float* ip = in0.data_ptr<float>();
  const int osz = GRID * NT, ssz = 2 * GRID * NT;
  for (int64_t k = 0; k < nk; ++k) {
    launch_vt((int)v, (int)tag, op + k * osz, ip, sp + k * ssz, (int)pro, (int)head, (int)tail, st);
    ip = op + k * osz;
  }
}

int64_t pdl_supported() {
  int dev = 0, major = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  return major >= 9 ? 1 : 0;
}
"""

DECL = ("void chain_launch(int64_t v, int64_t tag, torch::Tensor outs, torch::Tensor in0, torch::Tensor sinks,\n"
        "                  int64_t pro, int64_t head, int64_t tail, int64_t nk);\n"
        "int64_t pdl_supported();\n")

NK = 9                      # our decode layer is ~9-10 kernels/call
VARIANT = {"off": 0, "end": 1, "mid": 2, "early": 3, "entry": 4}
# (arm, variant, A/A tag, prologue multiplier): prologue 0 / 1x / 2x nominal ~1 us
ARM_SPEC = [
    ("off@p0", "off", 0, 0), ("off@p1", "off", 0, 1), ("off@p2", "off", 0, 2),
    ("end@p0", "end", 0, 0), ("end@p1", "end", 0, 1), ("end@p2", "end", 0, 2),
    ("mid@p1", "mid", 0, 1),
    ("early@p0", "early", 0, 0), ("early@p1", "early", 0, 1), ("early@p2", "early", 0, 2),
    ("entry@p1", "entry", 0, 1),
    ("off@p1_aa", "off", 1, 1),          # A/A: separate instantiation of the same code
]
# shape -> (A, B); ratio B/A < 1 means B is faster. weight 0 = reported but kept out of the geomean (racy arm).
SHAPES = {
    "early_vs_end@p0": ("end@p0", "early@p0", 1.0),
    "early_vs_end@p1": ("end@p1", "early@p1", 1.0),
    "early_vs_end@p2": ("end@p2", "early@p2", 1.0),
    "early_vs_mid@p1": ("mid@p1", "early@p1", 1.0),
    "mid_vs_end@p1": ("end@p1", "mid@p1", 1.0),
    "end_vs_off@p1": ("off@p1", "end@p1", 1.0),
    "early_vs_off@p1": ("off@p1", "early@p1", 1.0),
    "RACY_entry_vs_end@p1": ("end@p1", "entry@p1", 0.0),
}


class PDL(nb.Bench):
    """PDL launch_dependents placement in a 9-kernel graph chain."""
    name = "pdl-trigger"
    base_arm = "off@p1"
    base_copy_arm = "off@p1_aa"
    racy_arms = ("entry@p1",)
    arms = {a[0]: a for a in ARM_SPEC}
    weights = {k: v[2] for k, v in SHAPES.items() if v[2] != 1.0}

    def meta(self):
        return {"nk": NK, "grid": GRID, "threads": NT, "iters": self.iters, "pdl": self.pdl,
                "phase_us": {"prologue": 1.0, "head": 1.0, "tail": 2.0},
                "racy_arms": ["entry@p1"]}

    def shapes(self):
        return {k: ((lambda n: lambda t: t[n])(a), (lambda n: lambda t: t[n])(b)) for k, (a, b, _) in SHAPES.items()}

    def watch(self):
        return self.outs

    def summary(self, abs_us):
        p0, p1 = abs_us["off@p0"], abs_us["off@p1"]
        return {"us_per_kernel_at_p0": round(p0 / NK, 3),
                "prologue_us_per_kernel_at_p1": round((p1 - p0) / NK, 3),
                "prologue_us_per_kernel_at_p2": round((abs_us["off@p2"] - p0) / NK / 2, 3)}

    def calibrate(self):
        """iterations per microsecond, measured (block 0 decides, the other blocks inherit: a between-block change
        of the workload size would be noise we injected ourselves)."""
        import torch
        K = 1024

        def one(n):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self.ext.chain_launch(0, 0, self.outs, self.in0, self.sinks, n, 0, 0, 1)
            return g

        g1, g2 = one(K), one(2 * K)
        tm = nb.timer(self.flush_mb, self.gate_us)
        for _ in range(3):
            tm.time_graph(g1), tm.time_graph(g2)
        d = statistics.median([tm.time_graph(g2) - tm.time_graph(g1) for _ in range(9)]) / 1e3   # us for K iters
        del g1, g2, tm
        torch.cuda.synchronize()
        return max(1, int(round(K / max(d, 1e-3))))

    def prepare(self):
        import torch
        self.ext = nb.build("pdl", CUDA, DECL, ["chain_launch", "pdl_supported"])
        self.pdl = int(self.ext.pdl_supported())
        self.outs = torch.zeros(NK * GRID * NT, dtype=torch.float32, device="cuda")
        self.in0 = torch.randn(GRID * NT, dtype=torch.float32, device="cuda")
        self.sinks = torch.zeros(NK * 2 * GRID * NT, dtype=torch.float32, device="cuda")
        cj = Path(self.out) / "calib.json"
        if self.block == 0 or not cj.exists():
            per_us = self.calibrate()
            self.iters = {"pro": per_us, "head": per_us, "tail": 2 * per_us}
            cj.write_text(json.dumps({"iters": self.iters}))
        else:
            self.iters = {k: int(v) for k, v in json.loads(cj.read_text())["iters"].items()}
        self.graphs = {}
        for arm, vname, tag, pmul in ARM_SPEC:
            g = torch.cuda.CUDAGraph()
            it = self.iters
            with torch.cuda.graph(g):
                self.ext.chain_launch(VARIANT[vname], tag, self.outs, self.in0, self.sinks,
                                      it["pro"] * pmul, it["head"], it["tail"], NK)
            self.graphs[arm] = g
        torch.cuda.synchronize()


if __name__ == "__main__":
    sys.exit(nb.main(PDL))
