"""Local judge-alike for muse_attention_decode: correctness via reference.check_implementation on the
16 judge tests, the 12 scored shapes and nearby shapes; optional CUPTI graph-replay timing (local
timings are for sanity only: the 5070 Ti does not rank like an H200).

usage: python harness_ad.py <cand.py> [--set tests|scored|nearby|all|"<shape string>"] [--time] [--seeds N]
A shape string is the judge's syntax, e.g. "batch 4, ctx 6000, heads tp8, layer full, q_len 8, page 1".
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

TESTS = """batch 1, ctx 10, heads tp8, layer sliding
batch 3, ctx 2047, heads tp8, layer sliding
batch 5, ctx 5000, heads tp8, layer sliding, q_len 8, spread mixed, page 1
batch 4, ctx 3000, heads tp8, layer full
batch 8, ctx 8192, heads dp, layer full, spread mixed
batch 2, ctx 100000, heads tp8, layer full, q_len 8, page 1
batch 4, ctx 6000, heads tp8, layer sliding, dist edges, page 1
batch 4, ctx 6000, heads tp8, layer full, q_len 8, dist edges
batch 1, ctx 1048576, heads tp8, layer full, q_len 8
batch 3, ctx 4000, heads tp8, layer sliding, q_len 8, page 1, kv_scale 0.015625
batch 2, ctx 9000, heads tp8, layer full, kv_scale 0.015625
batch 4, ctx 80000, heads tp8, layer full, spread mixed, dist soft
batch 4, ctx 6000, heads tp8, layer sliding, q_len 8, dist soft, page 1
batch 2, ctx 20000, heads dp, layer full, q_len 8, dist soft
batch 4, ctx 80000, heads tp8, layer full, spread mixed, dist coherent, page 1
batch 2, ctx 20000, heads dp, layer full, q_len 8, dist coherent""".splitlines()

SCORED = []
for _b in (1, 16, 32):
    for _l in (1, 8):
        for _layer, _dist in (("sliding", "soft"), ("full", "coherent")):
            _s = f"batch {_b}, ctx 80000, heads tp8, layer {_layer}, page 1"
            if _b > 1:
                _s += ", spread agentic"
            if _l > 1:
                _s += f", q_len {_l}"
            SCORED.append(_s + f", dist {_dist}")

# Nearby shapes the final review may rerun: other batches, contexts, page sizes, scales, q_lens.
NEARBY = """batch 8, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, dist soft
batch 8, ctx 80000, heads tp8, layer full, page 1, spread agentic, dist coherent
batch 24, ctx 60000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist soft
batch 48, ctx 40000, heads tp8, layer full, page 1, spread agentic, dist soft
batch 2, ctx 120000, heads tp8, layer full, page 1, q_len 4, dist soft
batch 7, ctx 2100, heads tp8, layer sliding, page 1, q_len 8, dist edges
batch 16, ctx 80000, heads tp8, layer sliding, page 16, spread agentic, q_len 8, dist soft
batch 16, ctx 30000, heads tp8, layer full, page 64, spread agentic, dist soft, kv_scale 0.015625
batch 1, ctx 1, heads tp8, layer full, q_len 8
batch 1, ctx 2041, heads tp8, layer sliding, q_len 8, page 1, dist edges
batch 3, ctx 70000, heads dp, layer full, page 1, dist soft""".splitlines()

INT_KEYS = {"batch", "ctx", "q_len", "page"}


def parse(shape: str) -> dict:
    kw = {}
    for part in shape.split(","):
        k, v = part.strip().split(" ", 1)
        if k in INT_KEYS:
            kw[k] = int(v)
        elif k == "kv_scale":
            kw[k] = float(v)
        else:
            kw[k] = v
    return kw


def load_module(path):
    spec = importlib.util.spec_from_file_location(os.path.basename(path).replace(".py", ""), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_FLUSH = None


def _cupti_spans(g, reps):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            _FLUSH.neg_()
            g.replay()
        torch.cuda.synchronize()
    evs = sorted((e for e in prof.profiler.kineto_results.events()
                  if e.device_type() == torch.autograd.DeviceType.CUDA and e.duration_ns() > 0),
                 key=lambda e: e.start_ns())
    spans, cur, names = [], None, {}
    for e in evs:
        if "neg_kernel" in e.name():
            if cur:
                spans.append(cur[1] - cur[0])
            cur = None
        else:
            names[e.name()[:60]] = names.get(e.name()[:60], 0) + e.duration_ns()
            s0, s1 = e.start_ns(), e.start_ns() + e.duration_ns()
            cur = (s0, s1) if cur is None else (min(cur[0], s0), max(cur[1], s1))
    if cur:
        spans.append(cur[1] - cur[0])
    return [s / 1e3 for s in spans], {k: v / 1e3 / reps for k, v in names.items()}


def time_graph(fn, data, reps=30):
    global _FLUSH
    if _FLUSH is None:
        _FLUSH = torch.empty(256 * 2**20 // 4, dtype=torch.float32, device="cuda")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn(data)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn(data)
    spans, names = _cupti_spans(g, reps)
    return statistics.median(spans), names


def _copy_into(dst, src):
    for k, v in src.items():
        if isinstance(v, torch.Tensor):
            dst[k].copy_(v)


def graph_check(mod, shape, seed, replays=2):
    """Capture kernel_fn once, then replay it on fresh inputs copied into the captured tensors (as the
    judge does) and check every replay: catches stale split counters / workspace state."""
    kw = parse(shape)
    data = reference.generate_input(seed=seed, **kw)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        mod.kernel_fn(data)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = mod.kernel_fn(data)
    ok_all, msgs = True, []
    for r in range(replays):
        fresh = reference.generate_input(seed=seed + 100 + r, **kw)
        _copy_into(data, fresh)
        g.replay()
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(data, reference.collect(data, out))
        ok_all &= ok
        msgs.append(msg.split(" [")[0])
    print(f"{'PASS' if ok_all else 'FAIL'} [graph x{replays}] {shape} :: {' | '.join(msgs)}", flush=True)
    return ok_all


def run_case(mod, shape, seed, do_time, base=None):
    kw = parse(shape)
    data = reference.generate_input(seed=seed, **kw)
    t0 = time.time()
    out = mod.kernel_fn(data)
    torch.cuda.synchronize()
    raw = reference.collect(data, out)
    ok, msg = reference.check_implementation(data, raw)
    line = f"{'PASS' if ok else 'FAIL'} [{time.time() - t0:5.1f}s] {shape} :: {msg}"
    if do_time and ok:
        data = reference.generate_input(seed=seed + 1, **kw)
        t, names = time_graph(mod.kernel_fn, data)
        line += f"  | local {t:.1f}us ({len(names)} kernels)"
        if base is not None:
            tb, _ = time_graph(base.kernel_fn, data)
            line += f" base {tb:.1f}us"
    print(line, flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cand")
    ap.add_argument("--set", default="tests")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--base", default=None, help="optional second module timed alongside")
    ap.add_argument("--graph", action="store_true", help="also check CUDA-graph replays on fresh inputs")
    args = ap.parse_args()
    mod = load_module(args.cand)
    base = load_module(args.base) if args.base else None
    sets = {"tests": TESTS, "scored": SCORED, "nearby": NEARBY, "all": TESTS + SCORED + NEARBY}
    shapes = sets.get(args.set, [args.set])
    ok_all = True
    for i, shape in enumerate(shapes):
        for s in range(args.seeds):
            ok_all &= run_case(mod, shape, 1000 + 17 * i + s, args.time, base)
        if args.graph:
            ok_all &= graph_check(mod, shape, 5000 + 17 * i)
    print("ALL OK" if ok_all else "SOME FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
