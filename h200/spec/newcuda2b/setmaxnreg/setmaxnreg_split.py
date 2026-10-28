#!/usr/bin/env python3
"""NewCUDA-2 #1 / setmaxnreg warp specialisation: 1 producer warpgroup + 2 register-heavy consumer warpgroups,
with and without setmaxnreg.dec(40)/inc(232).

Task: "a producer/consumer pipeline with 1 producer warpgroup + 2 consumer warpgroups, consumers register-heavy.
Compare __launch_bounds__ + setmaxnreg.dec(40)/inc(232) vs none; registers per thread from SASS, spills, us.
Remember: setmaxnreg is only kept with __launch_bounds__ (dev/kb/infra.md)."

Shape: 384 threads = wg0 producer (TMA ring, 4 stages of 8 KB) + wg1/wg2 consumers (each stage: 8 shared loads,
then NACC=160 register-resident FMAs). 160 live accumulators want ~176 registers; `__launch_bounds__(384, 1)` lets
ptxas use at most 168 (65536/384), so the no-setmaxnreg consumer must spill. The setmaxnreg arm tells the hardware
to take 88 registers off the producer warpgroup and give the consumers 232 - the configuration CUTLASS/FA3 use.
The question this benchmark settles is whether ptxas ever *compiles* the consumer at 232: it caps the whole kernel
at the launch-bounds entry count, so the SASS may spill in BOTH arms (in which case setmaxnreg cannot win here,
whatever it does on Thor).

`--sass` (also run once by block 0, and printed into meta) compiles the two arms as cubins for the arch of this GPU
AND for sm_90a (the judge) with -Xptxas -v, then reports registers/thread, spill bytes, the SETMAXREG count and
LDL/STL count from the SASS. That is the hard evidence behind whatever ratio the timing shows.

Claims checked (CLAIMED, dev/research/NEWCUDA_2_libraries_beam_2026-10-28.md #1): "CUTLASS PR #3308: 1.74x on Thor
FMHA after enabling setmaxnreg (529 MB spill -> 0)"; and infra.md: hand-written setmaxnreg is silently dropped
without __launch_bounds__ (C7508, verified locally).

usage (repo root):  python3 h200/spec/newcuda2b/setmaxnreg/setmaxnreg_split.py --all --blocks 5 --reps 40
local smoke:        OKC_GPU_MAX_S=300 dev/gpurun .venv-judge/bin/python <this> --quick --out /tmp/nb2b-smnr
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nb_common as nb

STAGES = 4
STAGE_F = 2048         # 8 KB stages
NACC = 200             # consumer accumulators -> ~210 live registers per consumer thread
ITERS = 256
NPROD = 128
NCONS = 256
NT = NPROD + NCONS

KERNEL = r"""
#define STAGES 4
#define STAGE_F 2048
#define NT 384
#define NPROD 128
#define NCONS 256
#define NACC 200

#define MB_INIT(a, c)  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(c))
#define MB_ARR(a)      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory")
#define MB_EXP(a, n)   asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(n) : "memory")
#define MB_WAIT(a, p)  asm volatile("{ .reg .pred q; W: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1; @!q bra W; }" :: "r"(a), "r"(p) : "memory")

// SMNR: 0 = plain __launch_bounds__, 1 = launch bounds + setmaxnreg.dec(40)/inc(232).  T: A/A tag.
template <int SMNR, int T>
__global__ void __launch_bounds__(NT, 1) pipe_kernel(float* __restrict__ out, const float* __restrict__ src,
                                                     float* __restrict__ sink, int iters) {
  __shared__ __align__(128) float st[STAGES][STAGE_F];
  __shared__ __align__(8) unsigned long long full[STAGES], empty[STAGES];
  const unsigned fb = (unsigned)__cvta_generic_to_shared(&full[0]);
  const unsigned eb = (unsigned)__cvta_generic_to_shared(&empty[0]);
  if (threadIdx.x == 0)
    for (int i = 0; i < STAGES; ++i) { MB_INIT(fb + 8 * i, 1); MB_INIT(eb + 8 * i, NCONS); }
  __syncthreads();

  if constexpr (SMNR) {
    // Hopper register re-allocation: the producer warpgroup hands 88 registers/thread back and the two consumer
    // warpgroups take 64 more each. 128*40 + 256*232 = 64512 <= 65536.  (if constexpr, not #if: SMNR is a template
    // parameter and the preprocessor would read it as 0 -- that mistake is why the SASS probe exists.)
    if (threadIdx.x < NPROD) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
    else                     asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
  }

  if (threadIdx.x < NPROD) {                        // ---------------- producer warpgroup
    for (int it = 0; it < iters; ++it) {
      const int s = it & (STAGES - 1);
      const unsigned ph = (unsigned)((it >> 2) & 1);
      if (it >= STAGES) MB_WAIT(eb + 8 * s, ph ^ 1u);
      if (threadIdx.x == 0) {
        MB_EXP(fb + 8 * s, STAGE_F * 4);
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"((unsigned)__cvta_generic_to_shared(&st[s][0])), "l"(src + (long)it * STAGE_F),
                        "r"(STAGE_F * 4), "r"(fb + 8 * s) : "memory");
      }
    }
  } else {                                          // ---------------- 2 consumer warpgroups, register-heavy
    const int lane = threadIdx.x - NPROD;           // 0..255
    float a[NACC];
    #pragma unroll
    for (int i = 0; i < NACC; ++i) a[i] = (float)((lane + i) & 31) * 1e-3f;
    for (int it = 0; it < iters; ++it) {
      const int s = it & (STAGES - 1);
      const unsigned ph = (unsigned)((it >> 2) & 1);
      MB_WAIT(fb + 8 * s, ph);
      // bounded on purpose: an unbounded multiplier would drive the accumulators to inf/NaN and the integrity
      // gate would only see "NaN != NaN"
      float v = 1.0f + 1e-7f * (st[s][lane] + st[s][lane + 256] + st[s][lane + 512] + st[s][lane + 768]
              + st[s][lane + 1024] + st[s][lane + 1280] + st[s][lane + 1536] + st[s][lane + 1792]);
      #pragma unroll
      for (int i = 0; i < NACC; ++i) a[i] = fmaf(a[i], v, 1.0f);
      MB_ARR(eb + 8 * s);
    }
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < NACC; ++i) sum += a[i];
    out[threadIdx.x] = sum;
  }
  if (sink != nullptr && threadIdx.x == 0) sink[blockIdx.x] = 1.f;
}
"""

CUDA = ("#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAException.h>\n"
        + KERNEL + r"""
void pipe_launch(int64_t smnr, int64_t tag, torch::Tensor out, torch::Tensor src, torch::Tensor sink,
                 int64_t iters, int64_t grid) {
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  float* o = out.data_ptr<float>(); const float* p = src.data_ptr<float>(); float* k = sink.data_ptr<float>();
  if (smnr == 0 && tag == 0)      pipe_kernel<0, 0><<<grid, NT, 0, s>>>(o, p, k, (int)iters);
  else if (smnr == 0 && tag == 1) pipe_kernel<0, 1><<<grid, NT, 0, s>>>(o, p, k, (int)iters);
  else if (smnr == 1 && tag == 0) pipe_kernel<1, 0><<<grid, NT, 0, s>>>(o, p, k, (int)iters);
  else                            pipe_kernel<1, 1><<<grid, NT, 0, s>>>(o, p, k, (int)iters);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
""")

DECL = ("void pipe_launch(int64_t smnr, int64_t tag, torch::Tensor out, torch::Tensor src, torch::Tensor sink,\n"
        "                 int64_t iters, int64_t grid);\n")

ARM_SPEC = [("none", 0, 0), ("smnr", 1, 0), ("none_aa", 0, 1)]
SHAPES = {"setmaxnreg_vs_none": ("none", "smnr")}

PROBE = KERNEL + r"""
template __global__ void pipe_kernel<0, 0>(float*, const float*, float*, int);
template __global__ void pipe_kernel<1, 0>(float*, const float*, float*, int);
"""


def sass_probe(archs=("sm_90a",)) -> dict:
    """Compile the two arms as cubins and report registers/spills/SETMAXREG/LDL-STL per arm, per arch."""
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    out = {}
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "probe.cu"
        src.write_text('#include <cuda_runtime.h>\n' + PROBE)
        for a in archs:
            a = a.replace("sm_", "")          # nb.arch() returns "90a"/"120a", the arg above "sm_90a"
            cubin = Path(d) / f"p_{a}.cubin"
            # -gencode, not -arch: the "a" (family) targets are only accepted in the compute_XXa/code=sm_XXa form
            r = subprocess.run([nvcc, f"-gencode=arch=compute_{a},code=sm_{a}", "-O3", "--ptxas-options=-v",
                                "-cubin", "-o", str(cubin), str(src)], capture_output=True, text=True)
            if r.returncode != 0:
                out[a] = {"error": (r.stderr or r.stdout)[-400:]}
                continue
            log = r.stderr + r.stdout
            regs = re.findall(r"Used (\d+) registers", log)
            spills = re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", log)
            n = 0
            for ln in log.splitlines():
                if "Compiling entry function" in ln and "pipe_kernel" in ln:
                    break
                n += 1
            sass = subprocess.run([cuobjdump, "-sass", str(cubin)], capture_output=True, text=True).stdout
            funcs = re.split(r"\n\s*Function : ", sass)
            per = {}
            for f in funcs[1:]:
                name = f.split("\n")[0].strip()
                smnr = "1" if "ILi1E" in name else "0"
                body = f
                per[smnr] = {"setmaxnreg": body.count("SETMAXREG"),
                             "ldl_stl": len(re.findall(r"\b(?:LDL|STL)\b", body))}
            out[a] = {
                "registers_per_thread": [int(x) for x in regs],
                "spill_bytes": [[int(x), int(y)] for x, y in spills],
                "per_instantiation": per,
                "c7508_elided": "C7508" in log,
            }
    return out


class SMR(nb.Bench):
    """setmaxnreg producer/consumer warp specialisation vs plain launch bounds."""
    name = "setmaxnreg"
    base_arm = "none"
    base_copy_arm = "none_aa"
    arms = {a[0]: a for a in ARM_SPEC}

    def meta(self):
        return {"stages": STAGES, "stage_kb": STAGE_F * 4 // 1024, "nacc": NACC, "iters": ITERS,
                "threads": NT, "grid": self.grid, "sass": self.sass}

    def shapes(self):
        return {k: ((lambda n: lambda t: t[n])(a), (lambda n: lambda t: t[n])(b)) for k, (a, b) in SHAPES.items()}

    def watch(self):
        return self.outv

    def summary(self, abs_us):
        s = self.sass.get("90a", {})
        return {"none_us": abs_us["none"], "smnr_us": abs_us["smnr"],
                "regs_sm90a": s.get("registers_per_thread"), "spills_sm90a": s.get("spill_bytes"),
                "per_instantiation_sm90a": s.get("per_instantiation")}

    def prepare(self):
        import torch
        self.ext = nb.build("smnr", CUDA, DECL, ["pipe_launch"])
        sms = torch.cuda.get_device_properties(0).multi_processor_count
        self.grid = sms
        self.outv = torch.zeros(NT, dtype=torch.float32, device="cuda")
        self.sink = torch.zeros(self.grid, dtype=torch.float32, device="cuda")
        self.src = torch.randn(ITERS * STAGE_F, dtype=torch.float32, device="cuda")
        cj = Path(self.out) / "calib.json"
        if self.block == 0 or not cj.exists():
            # the judge arch first, then this GPU: the register/spill facts must be reported for both
            self.sass = sass_probe(tuple(dict.fromkeys(["sm_90a", nb.arch()])))
            cj.write_text(json.dumps({"sass": self.sass}))
        else:
            self.sass = json.loads(cj.read_text())["sass"]
        self.ext.pipe_launch(0, 0, self.outv, self.src, self.sink, 8, self.grid)
        torch.cuda.synchronize()
        self.graphs = {}
        for arm, smnr, tag in ARM_SPEC:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self.ext.pipe_launch(smnr, tag, self.outv, self.src, self.sink, ITERS, self.grid)
            self.graphs[arm] = g
        torch.cuda.synchronize()


if __name__ == "__main__":
    sys.exit(nb.main(SMR))
