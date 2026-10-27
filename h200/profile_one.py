#!/usr/bin/env python3
"""Profiling driver: one candidate (or the SGLang baseline), one shape, a few replays inside cudaProfilerStart/Stop
ranges so ncu (--profile-from-start off) / nsys (--capture-range=cudaProfilerApi) see only those kernels.

  python h200/profile_one.py <file.py> [--problem bf16] (--index N | --shape 'm 1, layer qkv_gate')
         [--mode graph|eager] [--iters 3] [--single-range] [--no-flush] [--cache-dir DIR] [--list]

graph mode (default) replays the CUDA graph exactly as the judge does; ncu profiles its kernel nodes one by one
(--graph-profiling node) or the whole graph as one result (--graph-profiling graph). eager mode calls kernel_fn
directly (use it when a tool cannot see graph nodes). Per iteration: L2 flush (outside the range unless
--single-range) -> start -> replay -> sync -> stop. `--list` prints the kernels of one replay (torch.profiler)
so you can pick an ncu --kernel regex.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--problem", default=None)
    ap.add_argument("--index", type=int, default=None, help="scored shape index")
    ap.add_argument("--shape", default=None, help="TASK.md syntax")
    ap.add_argument("--mode", choices=["graph", "eager"], default="graph")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--single-range", action="store_true", help="one profiler range around all iterations (nsys)")
    ap.add_argument("--no-flush", action="store_true")
    ap.add_argument("--cache-dir", default=None,
                    help="fresh TRITON_CACHE_DIR/TORCH_EXTENSIONS_DIR/TMPDIR root (cold compile; ncu.sh --fresh-cache)")
    ap.add_argument("--small-weights", default="auto", choices=["auto", "yes", "no"])
    ap.add_argument("--list", action="store_true", help="print the kernels of one replay and exit (no profiler range)")
    args = ap.parse_args()
    if args.cache_dir:
        import tempfile
        os.environ["TRITON_CACHE_DIR"] = str(Path(args.cache_dir) / "triton")
        os.environ["TORCH_EXTENSIONS_DIR"] = str(Path(args.cache_dir) / "torch_ext")
        tmp = Path(args.cache_dir) / "tmp"  # load_inline(build_directory=tempfile.gettempdir()/...) files
        tmp.mkdir(parents=True, exist_ok=True)
        os.environ["TMPDIR"] = str(tmp)
        tempfile.tempdir = str(tmp)
    import re

    import torch

    import replica_core as rc
    path = Path(args.file).resolve()
    problem = args.problem
    if problem is None:
        m = re.match(r"#\s*okc:\s*problem=(\S+)", path.read_text().splitlines()[0])
        problem = m.group(1) if m else "bf16"
    env = rc.gpu_env()
    small = args.small_weights == "yes" or (args.small_weights == "auto" and env["mem_gb"] < 40)
    prob = rc.Problem(problem, small_weights=small)
    if args.shape:
        case = rc.parse_shape(args.shape)
        case.setdefault("load", "adhoc")
    else:
        case = prob.scored()[args.index or 0]
    lab = rc.case_label(case)
    weights = prob.make_weights(prob.scored()) if prob.has_weights else None
    modname = "baseline" if path.name == "baseline.py" else "submission"
    side = rc.Side(modname, path, modname, prob, weights, rc.sandbox_dir("okc_prof_"), clone_weights=False)
    data = prob.make_input(case, rc.stable_seed(lab), weights)
    static = rc.clone_data(data)
    timer = rc.Timer(flush_mb=512, gate_us=0)
    print(f"[profile_one] {prob.name} {path.name} shape: {lab} mode={args.mode} iters={args.iters}", flush=True)
    for _ in range(args.warmup):
        side.call(static)
    torch.cuda.synchronize()
    g = None
    if args.mode == "graph":
        g, _ = rc.capture(lambda: side.call(static))

    def once():
        if g is not None:
            g.replay()
        else:
            side.call(static)

    if args.list:
        from torch.profiler import ProfilerActivity, profile
        timer.flush()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            once()
            torch.cuda.synchronize()
        evs = sorted((e for e in prof.profiler.kineto_results.events()
                      if e.device_type() == torch.autograd.DeviceType.CUDA and e.duration_ns() > 0),
                     key=lambda e: e.start_ns())
        for e in evs:
            print(f"KERNEL {e.duration_ns() / 1e3:8.2f} us  {e.name()}")
        return
    cudart = torch.cuda.cudart()
    nvtx = torch.cuda.nvtx
    if args.single_range:
        cudart.cudaProfilerStart()
    for i in range(args.iters):
        if not args.no_flush:
            timer.flush()
        torch.cuda.synchronize()
        if not args.single_range:
            cudart.cudaProfilerStart()
        nvtx.range_push(f"okc_iter_{i}")
        t0 = time.perf_counter()
        once()
        torch.cuda.synchronize()
        nvtx.range_pop()
        if not args.single_range:
            cudart.cudaProfilerStop()
        print(f"[profile_one] iter {i}: {1e6 * (time.perf_counter() - t0):.1f} us wall", flush=True)
    if args.single_range:
        cudart.cudaProfilerStop()
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
