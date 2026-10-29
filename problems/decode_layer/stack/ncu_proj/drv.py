#!/usr/bin/env python3
"""ncu driver for the decode projection kernels (sk2 / sk2f): ONE process, one import + prepare, EAGER kernel_fn calls.

Graph-node ncu on decode files returned LaunchFailed (dev/research/WORK_DISTRIBUTION_2026-10-28.md, jobs 0456 / 0472 /
0483), so every profiled call here is a plain kernel_fn call (h200/profile_one.py --mode eager style) inside its own
cudaProfilerStart/Stop range. Inputs are judge-like: replica_core.Problem.make_input with the shape's stable seed, as
h200/profile_one.py builds them. Per shape: 3 warm-up calls outside any range; then per iteration: 512 MB L2 flush ->
sync -> start -> marker kernel (torch.cuda._sleep = spin_kernel, so the export can be split per call) -> kernel_fn ->
sync -> stop. order.json lists the calls in profiling order.

  python3 drv.py <cand.py> <out_prefix> [--iters N] [--list]
    --list: no profiler range; prints every kernel of one eager call per shape (torch.profiler) = the launch order
            used to name the sk2 instances (qkv, o, pr, un), plus eager durations. Run it WITHOUT ncu.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "h200"))

SHAPES = [  # T = batch x q_len; sliding layers (the projections do not depend on the layer type)
    ("T1", "batch 1, ctx 80000, layer sliding, page 1, dist soft"),
    ("T8", "batch 1, ctx 80000, layer sliding, page 1, q_len 8, dist soft"),
    ("T16", "batch 16, ctx 80000, layer sliding, page 1, spread agentic, dist soft"),
]


def main():
    args = sys.argv[1:]
    listing = "--list" in args
    iters = int(args[args.index("--iters") + 1]) if "--iters" in args else 2
    pos = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] != "--iters")]
    cand, prefix = Path(pos[0]).resolve(), pos[1]

    import torch

    import replica_core as rc
    env = rc.gpu_env()
    prob = rc.Problem("muse_decode_layer", small_weights=env["mem_gb"] < 40)
    weights = prob.make_weights(prob.scored())
    side = rc.Side("submission", cand, "submission", prob, weights, rc.sandbox_dir("okc_ncuproj_"), clone_weights=False)
    print(f"[drv] {cand.name} prepare {side.prepare_s:.1f} s", flush=True)
    timer = rc.Timer(flush_mb=512, gate_us=0)
    cudart = torch.cuda.cudart()
    order = []
    for tag, text in SHAPES:
        case = rc.parse_shape(text)
        case.setdefault("load", "adhoc")
        lab = rc.case_label(case)
        static = rc.clone_data(prob.make_input(case, rc.stable_seed(lab), weights))
        for _ in range(3):
            side.call(static)
        torch.cuda.synchronize()
        if listing:
            from torch.profiler import ProfilerActivity, profile
            timer.flush()
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                side.call(static)
                torch.cuda.synchronize()
            evs = sorted((e for e in prof.profiler.kineto_results.events()
                          if e.device_type() == torch.autograd.DeviceType.CUDA and e.duration_ns() > 0),
                         key=lambda e: e.start_ns())
            print(f"SHAPE {tag} | {text}", flush=True)
            for e in evs:
                print(f"KERNEL {tag} {e.duration_ns() / 1e3:8.2f} us  {e.name()[:160]}", flush=True)
            continue
        for i in range(iters):
            timer.flush()
            torch.cuda.synchronize()
            cudart.cudaProfilerStart()
            torch.cuda._sleep(1000)   # marker: spin_kernel splits the export per call
            side.call(static)
            torch.cuda.synchronize()
            cudart.cudaProfilerStop()
            order.append({"tag": tag, "iter": i, "shape": text})
        print(f"[drv] {tag} profiled {iters} eager calls | {text}", flush=True)
    if not listing:
        Path(prefix + ".order.json").write_text(json.dumps(order, indent=1))
    torch.cuda.synchronize()
    print("DRV OK", flush=True)


if __name__ == "__main__":
    main()
