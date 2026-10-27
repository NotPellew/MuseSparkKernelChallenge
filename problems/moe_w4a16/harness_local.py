"""Local correctness harness for muse_moe_w4a16 (sm_120 box: correctness only, never tune on its timings).

usage: python harness_local.py <cand.py> [--shapes tests|scored|nearby|all|bs:dist,...] [--seeds N] [--time]

Weights are generated with 32 experts (reference.N_EXPERTS patched during generate_weights only) so the
bank fits next to other agents on the shared 16 GB GPU; routing still draws from 256 experts, and the
ep8/busiest rotation maps the busiest GPU's experts to 0-31, which is all ep8 ever reads.
Wrap every invocation in: flock /tmp/okc_gpu.lock ...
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
import reference  # noqa: E402  (local harness only; submissions never import it)

TESTS = [(4, "normal"), (33, "normal"), (257, "normal"), (128, "skewed"), (1, "normal")]
SCORED = [(1, "normal"), (16, "normal"), (32, "normal"), (8, "normal"), (128, "normal"), (256, "normal")]
NEARBY = [(2, "normal"), (3, "normal"), (12, "normal"), (24, "normal"), (64, "normal"), (96, "normal"),
          (192, "normal"), (300, "normal"), (512, "normal"), (16, "skewed"), (256, "skewed"), (1, "skewed")]


def load_module(path):
    spec = importlib.util.spec_from_file_location(os.path.basename(path).replace(".py", ""), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def local_weights(n_experts=32, seed=reference.WEIGHTS_SEED):
    saved = reference.N_EXPERTS
    reference.N_EXPERTS = n_experts
    try:
        return reference.generate_weights(seed)
    finally:
        reference.N_EXPERTS = saved


def graph_time_us(fn, reps=30):
    """CUPTI span per replay (first kernel start -> last kernel end), cold-ish L2 via a 256 MB neg_."""
    from torch.profiler import ProfilerActivity, profile

    flush = torch.empty(64 * 2**20, dtype=torch.float32, device="cuda")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            flush.neg_()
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
    return statistics.median(spans) / 1e3 if spans else float("nan")


def parse_shapes(arg):
    if arg == "tests":
        return TESTS
    if arg == "scored":
        return SCORED
    if arg == "nearby":
        return NEARBY
    if arg == "all":
        return TESTS + SCORED + NEARBY
    out = []
    for tok in arg.split(","):
        bs, _, dist = tok.partition(":")
        out.append((int(bs), dist or "normal"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cand")
    ap.add_argument("--shapes", default="tests")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--time", action="store_true")
    args = ap.parse_args()

    weights = local_weights()
    mod = load_module(args.cand)
    t0 = time.time()
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    print(f"prepare {time.time() - t0:.1f}s")
    ok_all = True
    for bs, dist in parse_shapes(args.shapes):
        for seed in range(args.seeds):
            data = reference.generate_input(bs, "ep8", seed=4242 + 17 * seed + bs, dist=dist)
            out = mod.kernel_fn(data, state)
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(data, out, weights)
            ok_all &= ok
            line = f"bs={bs:<4} {dist:<7} seed={seed} {'PASS' if ok else 'FAIL'}  {msg}"
            if args.time and seed == 0:
                line += f"  local_span={graph_time_us(lambda: mod.kernel_fn(data, state)):.1f}us (sm_120, not H200)"
            print(line, flush=True)
    print("ALL OK" if ok_all else "SOME FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
