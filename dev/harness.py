"""Local judge-alike: correctness via reference.py, then CUDA-graph replay timing with cold L2.

usage: python dev/harness.py <submission.py> [--shapes scored|tests|all] [--layers a,b] [--ms 1,16] [--reps N]
Prints per-shape µs for the candidate and for a local cuBLAS stand-in for SGLang's baseline.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
import statistics
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import reference  # noqa: E402

SCORED_MS = (1, 16, 32, 8, 128, 256)
LAYERS = ("qkv_gate", "o", "pooler", "unpooler", "router")
TESTS = [(1, "qkv_gate", "normal"), (7, "pooler", "normal"), (33, "o", "normal"), (130, "unpooler", "normal"),
         (5, "unpooler", "normal"), (8, "router", "normal"), (9, "router", "outliers"),
         (512, "qkv_gate", "outliers"), (1000, "unpooler", "outliers")]


def load_module(path):
    spec = importlib.util.spec_from_file_location(os.path.basename(path).replace(".py", ""), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def baseline_prepare(weights):
    state = {name: w.contiguous() for name, w in weights.items()}
    r = weights["router"]
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    state["router_hi_t"] = hi.t().contiguous()
    state["router_lo_t"] = lo.t().contiguous()
    return state


def baseline_kernel(data, state):
    x, layer = data["x"], data["config"]["layer"]
    if layer != "router":
        return F.linear(x, state[layer][: data["config"]["n"]])
    if x.shape[0] <= 8:
        return F.linear(x.float(), state["router"])
    acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
    acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
    return acc


_FLUSH = None


def flush_l2():
    global _FLUSH
    if _FLUSH is None:
        _FLUSH = torch.empty(256 * 2**20 // 4, dtype=torch.float32, device="cuda")
    _FLUSH.zero_()


TIMER = "cupti"


def _cupti_spans(g, reps):
    """Per replay: first kernel start -> last kernel end (ns), from CUPTI; the L2 flush is a neg_ kernel."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            _FLUSH.neg_()
            g.replay()
        torch.cuda.synchronize()
    evs = sorted((e for e in prof.profiler.kineto_results.events()
                  if e.device_type() == torch.autograd.DeviceType.CUDA and e.duration_ns() > 0),
                 key=lambda e: e.start_ns())
    spans, cur = [], None
    for e in evs:
        if "neg_kernel" in e.name():
            if cur:
                spans.append(cur[1] - cur[0])
            cur = None
        else:
            s0, s1 = e.start_ns(), e.start_ns() + e.duration_ns()
            cur = (s0, s1) if cur is None else (min(cur[0], s0), max(cur[1], s1))
    if cur:
        spans.append(cur[1] - cur[0])
    return [s / 1e3 for s in spans]


def time_graph(fn, data, state, reps=50):
    static = {"x": data["x"].clone(), "config": data["config"]}
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn(static, state)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn(static, state)
    flush_l2()
    if TIMER == "cupti":
        return statistics.median(_cupti_spans(g, reps))
    ts = []
    for _ in range(reps):
        flush_l2()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1e3)
    # event timestamps tick at ~1.024 us on the 5070 Ti: a trimmed mean dithers below that
    ts.sort()
    q = len(ts) // 4
    return statistics.fmean(ts[q:len(ts) - q])


def empty_graph_cost(reps=50):
    def noop(d, s):
        d["x"].add_(0)  # minimal kernel
    data = {"x": torch.zeros(1, device="cuda"), "config": {}}
    return time_graph(noop, data, None, reps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sub")
    ap.add_argument("--shapes", default="scored")
    ap.add_argument("--layers", default=",".join(LAYERS))
    ap.add_argument("--ms", default=None)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--no-base", action="store_true")
    ap.add_argument("--no-time", action="store_true")
    args = ap.parse_args()

    mod = load_module(args.sub)
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    bstate = baseline_prepare(weights)

    ok_all = True
    if args.shapes in ("tests", "all"):
        for i, (m, layer, dist) in enumerate(TESTS):
            data = reference.generate_input(m, layer, seed=100 + i, dist=dist)
            out = mod.kernel_fn(data, state)
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(data, out, weights)
            ok_all &= ok
            print(f"test m={m:<5} {layer:<9} {dist:<8} {'PASS' if ok else 'FAIL'}  {msg}")
    if args.shapes == "tests":
        sys.exit(0 if ok_all else 1)

    ms = [int(v) for v in args.ms.split(",")] if args.ms else list(SCORED_MS)
    layers = args.layers.split(",")
    fixed = 0.0 if TIMER == "cupti" else empty_graph_cost()
    print(f"graph fixed cost ~{fixed:.2f} us (subtracted)")
    print(f"{'layer':<9} {'m':>4} {'base':>8} {'yours':>8} {'speedup':>8}  check")
    logs = {}
    for m in ms:
        for layer in layers:
            data = reference.generate_input(m, layer, seed=7 + m)
            out = mod.kernel_fn(data, state)
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(data, out, weights)
            ok_all &= ok
            if args.no_time:
                print(f"{layer:<9} {m:>4} {'PASS' if ok else 'FAIL ' + msg}")
                continue
            t = time_graph(mod.kernel_fn, data, state, args.reps) - fixed
            tb = float("nan") if args.no_base else time_graph(baseline_kernel, data, bstate, args.reps) - fixed
            logs.setdefault(m, []).append((tb, t))
            print(f"{layer:<9} {m:>4} {tb:8.2f} {t:8.2f} {tb / t:7.3f}x  {'ok' if ok else 'FAIL ' + msg}")
    if not args.no_time and not args.no_base:
        sp = [sum(b for b, _ in v) / sum(y for _, y in v) for v in logs.values()]
        print("load speedups:", " ".join(f"m{m}:{s:.3f}" for m, s in zip(logs, sp)),
              f" geo={math.exp(sum(map(math.log, sp)) / len(sp)):.3f}")
    print("ALL OK" if ok_all else "SOME FAILED")


if __name__ == "__main__":
    main()
