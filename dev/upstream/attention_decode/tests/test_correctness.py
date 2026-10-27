"""Correctness of the muse_attn package against the problem's reference math (reference.check_implementation: the judge's
check, FP8-query-aware tolerance, per-row bound, cache-entry check, NaN/Inf).

Per shape: build the judge's input, route it, run the step eagerly, check; then (unless --no-graph) capture the call in a
CUDA graph and replay it on --replays FRESH draws of the same shape (what the judge's timing loop does), checking every
replay. Steps routed to the `fa3` fall-back are run with a stand-in (the reference math: SGLang is not installed here) and
only eagerly.

usage (local card = sm_120, so wgmma / setmaxnreg run as the mma.sync emulation build):
  dev/gpurun .venv-judge/bin/python -I dev/upstream/attention_decode/tests/test_correctness.py --set all
  --set tests|scored|routes|all   or   --shape "batch 4, ctx 6000, heads tp8, layer full, q_len 8"
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]  # tests/ (common) and the package root (muse_attn)

import argparse
import sys
import time

import torch

import common as C
import muse_attn

ap = argparse.ArgumentParser()
ap.add_argument("--set", default="all", choices=["tests", "scored", "routes", "all"])
ap.add_argument("--shape", action="append", default=[])
ap.add_argument("--replays", type=int, default=3)
ap.add_argument("--no-graph", action="store_true")
ap.add_argument("--seed", type=int, default=1234)
args = ap.parse_args()

shapes = list(args.shape)
if not shapes:
    shapes = {"tests": C.TESTS, "scored": C.SCORED, "routes": C.ROUTES, "all": C.TESTS + C.SCORED + C.ROUTES}[args.set]

att = muse_attn.MuseAttention(fallback=C.reference_fallback)
print(f"device {torch.cuda.get_device_name()} sm_{''.join(map(str, torch.cuda.get_device_capability()))}; "
      f"build: {att.build_info()}", flush=True)
bad = 0
rows = []
for shape in shapes:
    t0 = time.time()
    data = C.make(shape, args.seed)
    route = att.route_for(data)
    label = muse_attn.route_label(route)
    out = att(data)
    ok, msg = C.check(data, out)
    status = "PASS" if ok else "FAIL"
    graph = "-"
    if ok and not args.no_graph and label != "fa3":
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            att(data)  # warm-up on the side stream (allocator, attributes)
        torch.cuda.current_stream().wait_stream(s)
        with torch.cuda.graph(g):
            gout = att(data)
        nbad = 0
        for r in range(args.replays):
            C.refill(data, C.make(shape, args.seed + 1 + r))
            g.replay()
            gok, gmsg = C.check(data, gout)
            if not gok:
                nbad += 1
                msg = f"graph replay {r}: {gmsg}"
        graph = f"{args.replays - nbad}/{args.replays}"
        if nbad:
            ok, status = False, "FAIL"
        del g, gout
    bad += not ok
    print(f"{status}  {label:34s} graph {graph:5s} {time.time() - t0:5.1f}s  [{shape}]  {msg}", flush=True)
    del data, out
    torch.cuda.empty_cache()
print(f"{len(shapes) - bad}/{len(shapes)} shapes pass")
sys.exit(1 if bad else 0)
