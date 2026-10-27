"""Local judge-alike for muse_prefill_layer: correctness via reference.check_implementation.

usage (always under the GPU lock):
  flock /tmp/okc_gpu.lock .venv-judge/bin/python problems/prefill_layer/dev_harness.py <cand.py> \
      [--cases tests|nearby|small|all|<idx,idx>] [--time] [--reps N]

Local timings (--time, CUPTI spans of a CUDA-graph replay, cold L2) are for sanity only: the
5070 Ti (sm_120) does not rank configs like the H200 does. The harness, not the candidate,
imports reference.py.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reference  # noqa: E402

# TASK.md's tests (page 64 where the task says so: the outliers case is the 64-token-page test).
TESTS = [
    dict(batch=1, ctx=0, layer="sliding", q_len=300, page=1),
    dict(batch=1, ctx=3000, layer="full", q_len=753, page=1),
    dict(batch=2, ctx=2500, layer="sliding", q_len=753, page=1),
    dict(batch=3, ctx=5000, layer="full", q_len=200, dist="outliers", page=64),
    dict(batch=1, ctx=4096, layer="sliding", q_len=4096, page=1),
]
# Nearby shapes that must also stay correct: odd lengths, page 64, kv_scale != 1, agentic spread.
NEARBY = [
    dict(batch=1, ctx=2100, layer="sliding", q_len=257, page=1, dist="soft"),
    dict(batch=2, ctx=3000, layer="full", q_len=511, page=1, dist="soft", spread="agentic"),
    dict(batch=1, ctx=1000, layer="full", q_len=1000, page=64, kv_scale=1.0 / 64),
    dict(batch=4, ctx=1500, layer="sliding", q_len=300, page=1, kv_scale=1.0 / 64, spread="mixed"),
    dict(batch=1, ctx=0, layer="full", q_len=2048, page=1),
    dict(batch=1, ctx=5000, layer="sliding", q_len=1999, page=64, dist="soft"),
]
SMALL = [TESTS[0], TESTS[3]]
# Scored-like big shapes (RoPE at large positions, T=16384 memory/graph safety).
BIG = [
    dict(batch=1, ctx=80000, layer="sliding", q_len=753, page=1, dist="soft"),
    dict(batch=1, ctx=0, layer="full", q_len=16384, page=1, dist="soft"),
]


def load_module(path):
    spec = importlib.util.spec_from_file_location(os.path.basename(path).replace(".py", ""), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_case(case, weights, seed):
    c = {**case, "seed": seed}
    c["local_start"] = reference.case_fields(c, weights)["local_start"]
    return reference.generate_input(**c)


_FLUSH = None


def _cupti_span(g, reps):
    from torch.profiler import ProfilerActivity, profile

    global _FLUSH
    if _FLUSH is None:
        _FLUSH = torch.empty(256 * 2**20 // 4, dtype=torch.float32, device="cuda")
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
    return statistics.median(spans) / 1e3


def time_graph(mod, data, state, reps):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            mod.kernel_fn(data, state)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        mod.kernel_fn(data, state)
    torch.cuda.synchronize()
    return _cupti_span(g, reps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sub")
    ap.add_argument("--cases", default="tests")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--router-seed", type=int, default=None)
    ap.add_argument("--tune", action="store_true", help="keep the candidate's in-prepare sweep on")
    args = ap.parse_args()

    sel = {"tests": TESTS, "nearby": NEARBY, "small": SMALL, "all": TESTS + NEARBY, "big": BIG}.get(args.cases)
    if sel is None:
        sel = [(TESTS + NEARBY)[int(i)] for i in args.cases.split(",")]
    mod = load_module(args.sub)
    if hasattr(mod, "TUNE") and not args.tune:
        mod.TUNE = False
    weights = reference.generate_weights(reference.WEIGHTS_SEED, router_seed=args.router_seed)
    t0 = time.time()
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    print(f"prepare {time.time() - t0:.1f}s")
    ok_all = True
    for i, case in enumerate(sel):
        data = make_case(case, weights, seed=1000 + i)
        t1 = time.time()
        out = mod.kernel_fn(data, state)
        torch.cuda.synchronize()
        raw = reference.collect(data, out)
        ok, msg = reference.check_implementation(data, raw, weights)
        ok_all &= ok
        extra = ""
        if args.time and ok:
            extra = f"  local {time_graph(mod, data, state, args.reps):9.1f} us"
        print(f"{'PASS' if ok else 'FAIL'} {case} ({time.time() - t1:.1f}s){extra}\n     {msg}", flush=True)
        del data, out, raw
        torch.cuda.empty_cache()
    print("ALL OK" if ok_all else "SOME FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
