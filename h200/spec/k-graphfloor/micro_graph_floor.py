#!/usr/bin/env python3
"""K-10 / E1 -- CUDA-graph launch floor vs node count, with and without PDL (programmatic dependent launch).

Measurements only. Nothing here touches a submission, okc, or any existing file.

For N = 1..16 trivial kernels captured in ONE CUDA graph, this reports the graph-replay time the judge would see
(gate -> 256 MB cold-L2 read flush -> event -> replay -> event, median of --reps) and fits

    us(N) = base + node * N

so `node` is the marginal cost of one more kernel node in a graph and `base` is the graph's fixed replay cost.
Three launch modes:

  plain  cudaLaunchKernelEx, no attributes          -- nodes serialize on the stream (what our 3-kernel MoE /
                                                       13-kernel decode graphs do today)
  pdl    programmatic stream serialization, no wait  -- the dependent grid may start before its predecessor exits
  pdls   launch_dependents at entry, wait at entry   -- the correct PDL pattern when the dependent reads the
                                                        predecessor's output (start the prologue early, wait before use)

Legality: microbench, its own kernels and its own buffers; no cross-call caching, no L2 persistence between calls,
no precision changes.

usage (repo root, okc_dev container):
  python3 h200/spec/k-graphfloor/micro_graph_floor.py --out h200/results/spec/k-graphfloor
Local smoke (sm_120): OKC_GPU_MAX_S=300 dev/gpurun .venv-judge/bin/python <this> --quick --out /tmp/kgf
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "h200"))

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

// mode 0: plain launch. mode 1: PDL, no wait (maximum overlap). mode 2: PDL, launch_dependents at entry + wait
// before the payload (the pattern a dependent kernel uses when it reads its predecessor's output).
__global__ void tiny_kernel(int mode, int* __restrict__ sink) {
  if (mode != 0) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  if (mode == 2) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
  if (sink != nullptr && threadIdx.x == 0 && blockIdx.x == 0) {
    sink[0] = 1;   // keeps the kernel from being folded away; one 4 B store
  }
}

static void launch_one(int mode, int* sink, cudaStream_t st) {
  if (mode == 0) {
    tiny_kernel<<<1, 32, 0, st>>>(mode, sink);
    return;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(1);
  cfg.blockDim = dim3(32);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, tiny_kernel, mode, sink);
}

// n nodes of the same kernel in one stream: what a captured graph node chain replays as.
void launch_n(int64_t n, int64_t mode, torch::Tensor sink) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  int* p = sink.data_ptr<int>();
  for (int64_t i = 0; i < n; ++i) launch_one((int)mode, p, st);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int64_t pdl_supported() {
  int dev = 0, major = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  return major >= 9 ? 1 : 0;
}
"""


def build(verbose: bool = False):
    import torch
    from torch.utils.cpp_extension import load_inline
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major >= 9 else "")
    return load_inline(
        name=f"okc_spec_graphfloor_{arch}",
        cpp_sources="void launch_n(int64_t n, int64_t mode, torch::Tensor sink);\n"
                    "int64_t pdl_supported();\n",
        cuda_sources=CUDA_SRC,
        functions=["launch_n", "pdl_supported"],
        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
        verbose=verbose,
    )


def fit(xs, ys):
    """least squares y = a + b x."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx if sxx else 0.0
    return my - b * mx, b


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(REPO / "h200/results/spec/k-graphfloor"))
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--nmax", type=int, default=16)
    ap.add_argument("--flush-mb", type=int, default=256)
    ap.add_argument("--quick", action="store_true", help="local smoke: n=1,2,4,8 and 12 reps")
    ap.add_argument("--budget-s", type=float, default=420.0, help="internal wall-clock limit (< the queued 8m)")
    args = ap.parse_args(argv)

    import torch
    import replica_core as rc

    t_start = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ext = build()
    pdl = int(ext.pdl_supported())
    print(f"[k-graphfloor] gpu={torch.cuda.get_device_name(0)} cc={torch.cuda.get_device_capability()} pdl={pdl}",
          flush=True)

    sink = torch.zeros(1, dtype=torch.int32, device="cuda")
    timer = rc.Timer(flush_mb=args.flush_mb, gate_us=300.0, order="gate_flush", kind="read")
    ovd = timer.overhead(30)
    ov = ovd["overhead_ns"]
    print(f"[k-graphfloor] replay overhead 2*one-two = {ov / 1e3:.2f} us "
          f"(one {ovd.get('one_ns', 0) / 1e3:.2f}, two {ovd.get('two_ns', 0) / 1e3:.2f})", flush=True)

    ns = [1, 2, 4, 8] if args.quick else list(range(1, args.nmax + 1))
    reps = 12 if args.quick else args.reps
    modes = [0, 1, 2] if pdl else [0]

    # Batched timing: B back-to-back replays inside ONE event pair, divided by B. A single replay of trivial kernels
    # is ~4 us and CUDA events resolve to ~0.5 us, so a single-replay floor is all quantisation; the batch cancels
    # the launch base and resolves the per-node cost. The node cost is the SLOPE over N, so the graph launch cost
    # (the intercept) drops out of the answer.
    def batch_us(g, B=32, samples=15):
        vals = []
        for _ in range(samples):
            timer.flush()
            torch.cuda.synchronize()
            st, en = timer.start, timer.end
            st.record()
            for _ in range(B):
                g.replay()
            en.record()
            en.synchronize()
            vals.append(st.elapsed_time(en) * 1e3 / B)   # us per replay
        return statistics.median(vals)

    rows = []
    for mode in modes:
        for n in ns:
            if time.time() - t_start > args.budget_s:
                print("[k-graphfloor] budget reached, stopping", flush=True)
                break
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                ext.launch_n(n, mode, sink)
            runs = [timer.time_graph(g) for _ in range(reps)]
            med = statistics.median(runs)
            us = (med - ov) / 1e3                      # judge-style: one cold-L2 replay minus replay overhead
            warm = (statistics.median([timer.time_graph(g, flush=False) for _ in range(reps)]) - ov) / 1e3
            bus = batch_us(g)                          # fine-resolution per-replay cost
            rows.append({"mode": mode, "n": n, "us": round(us, 3), "warm_us": round(warm, 3), "batch_us": round(bus, 3),
                         "min_us": round((min(runs) - ov) / 1e3, 3), "n_reps": reps})
            print(f"  mode={mode} n={n:2d}  cold {us:7.3f} us   warm {warm:7.3f} us   batch {bus:7.3f} us", flush=True)
            del g

    fits = {}
    for mode in modes:
        pts = sorted((r["n"], r["batch_us"]) for r in rows if r["mode"] == mode)
        if len(pts) >= 3:
            xs_ = [p[0] for p in pts]
            ys_ = [p[1] for p in pts]
            base, node = fit(xs_, ys_)
            steps = [b[1] - a[1] for a, b in zip(pts, pts[1:])]
            fits[str(mode)] = {
                "base_us": round(base, 3), "node_us": round(node, 3),
                "node_avg_us": round((ys_[-1] - ys_[0]) / (xs_[-1] - xs_[0]), 3),
                "node_step_median_us": round(statistics.median(steps), 3),
                "us_at_1": ys_[0], "us_at_max": ys_[-1], "n_max": xs_[-1],
                "nodes_removed_2_us": round(2 * node, 3), "nodes_removed_4_us": round(4 * node, 3)}

    doc = {"experiment": "k-graphfloor", "what": "CUDA-graph replay floor vs kernel-node count, with/without PDL",
           "gpu": {"name": torch.cuda.get_device_name(0), "cc": list(torch.cuda.get_device_capability()),
                   "sms": torch.cuda.get_device_properties(0).multi_processor_count, "torch": torch.__version__,
                   "pdl_supported": pdl},
           "timer": {"flush_mb": args.flush_mb, "gate_us": 300.0, "order": "gate_flush", "overhead_ns": ov,
                     "one_ns": ovd.get("one_ns"), "two_ns": ovd.get("two_ns")},
           "reps": reps, "quick": bool(args.quick), "rows": rows, "fits": fits,
           "total_s": round(time.time() - t_start, 1)}
    (out / "graph_floor.json").write_text(json.dumps(doc, indent=1))
    (out / "graph_floor.md").write_text(md(doc))
    print(f"[k-graphfloor] wrote {out}/graph_floor.json/.md in {doc['total_s']:.0f}s", flush=True)
    return 0


def md(doc: dict) -> str:
    g = doc["gpu"]
    L = ["# K-10 / E1 - CUDA-graph launch floor vs kernel-node count", "",
         f"{g['name']} ({g['sms']} SMs, cc {g['cc']}, torch {g['torch']}, PDL {g['pdl_supported']}) · "
         f"{doc['reps']} replays · 256 MB read flush + 300 us gate · net of replay overhead "
         f"({doc['timer']['overhead_ns'] / 1e3:.2f} us)" + (" · **QUICK**" if doc["quick"] else ""), "",
         "`us(N)` = gate -> cold-L2 flush -> event -> replay -> event, median (the judge's shape of timing; all "
         "quantisation at this size). `warm` = the same replay without the flush. `batch` = 16 back-to-back replays "
         "inside one event pair / 16, median of 15 samples: fine resolution, and its slope over N is the per-node "
         "floor. The node cost is a slope, so the graph launch cost cancels.", "",
         "| mode | N | cold us | warm us | batch us | min us |", "|---|---|---|---|---|---|"]
    names = {0: "plain", 1: "pdl (no wait)", 2: "pdl (launch_dependents + wait)"}
    for r in doc["rows"]:
        L.append(f"| {names.get(r['mode'], r['mode'])} | {r['n']} | {r['us']:.3f} | {r['warm_us']:.3f} | "
                 f"{r.get('batch_us', float('nan')):.3f} | {r['min_us']:.3f} |")
    L.append("")
    if doc["fits"]:
        L.append("## Fit on the batched column: us(N) = base + node * N")
        L.append("")
        L.append("`node` = least-squares slope; `node (avg)` = (us(N_max) - us(N_min)) / (N_max - N_min); "
                 "`node (step median)` = median of the adjacent differences — three estimators of the same floor, so "
                 "their spread is the noise. `2 nodes` / `4 nodes` = what removing 2 (MoE 3->1) or 4 (decode 13->9) "
                 "kernel boundaries would be worth.")
        L.append("")
        L.append("| mode | base us (graph launch) | node us | node (avg) | node (step median) | us at N=1 | us at N_max "
                 "| 2 nodes | 4 nodes |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for m, f in sorted(doc["fits"].items()):
            L.append(f"| {names.get(int(m), m)} | {f['base_us']:.3f} | {f['node_us']:.3f} | {f['node_avg_us']:.3f} | "
                     f"{f['node_step_median_us']:.3f} | {f['us_at_1']:.3f} | {f['us_at_max']:.3f} | "
                     f"{f['nodes_removed_2_us']:.3f} | {f['nodes_removed_4_us']:.3f} |")
        L.append("")
        L.append("Reading: `node` is what one more kernel boundary costs a fused graph. Multiply by the node count a "
                 "fusion would remove (MoE 3->1 = 2 nodes, decode 13->9 = 4) and compare with the kernel work the "
                 "fusion also saves. If `node` is small, fusion ROI is in-kernel latency, not launch count.")
        L.append("")
    L.append(f"Total {doc['total_s']:.0f}s.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
