"""o13: o9/stress9h.py + the MoE DF counters (state["ms"]["rdy"]) must be zero after every replay.
Judge-like stress (lesson 4): kernel_fn captured ONCE into a CUDA graph, then for every replay a fresh input
(new seed) is copied into the static input, the L2 is flushed, the graph replays and the reference check runs on
the replay's outputs. Also reports which attention route each case took.
usage (under dev/gpurun): python stress.py <cand.py> [--plan set:sl=1] [--reps 100] --cases "batch 16, ctx 1250, layer sliding, q_len 8;..."
"""
import argparse
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import local_check as lc  # noqa: E402
import reference  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("cand")
ap.add_argument("--plan", default="")
ap.add_argument("--reps", type=int, default=100)
ap.add_argument("--cases", required=True)
ap.add_argument("--seed", type=int, default=5000)
ap.add_argument("--qkvupd", type=int, default=-1, help="force the lsk PDL mode of the qkv GEMM (2: trigger early)")
args = ap.parse_args()

mod = lc.load_module(args.cand)
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = mod.prepare({k: v.clone() for k, v in weights.items()})
if args.plan:
    lc.override_plans(mod, state, args.plan)
if args.qkvupd >= 0:
    for b, p in state["plans"].items():
        c = p.get("qkv")
        if c and c[0] == "lsk":
            p["qkv"] = (c[0], c[1][:4] + (args.qkvupd,), c[2])
    print("[qkvupd]", {b: p["qkv"][:2] for b, p in state["plans"].items()})
routes = []
for nm in ("_run_sl", "_run_sl2", "_run_wv8", "_run_wv9", "_run_c1", "_ad_run_k1", "_attention"):
    if hasattr(mod, nm):
        f = getattr(mod, nm)

        def wrap(*a, _f=f, _n=nm, **k):
            routes.append(_n)
            return _f(*a, **k)

        setattr(mod, nm, wrap)
flush = torch.empty(256 * 2**20 // 4, device="cuda")
ok_all = True
for ci, text in enumerate([c for c in args.cases.split(";") if c.strip()]):
    case = lc.parse_case(text, args.seed + 1000 * ci)
    data = lc.make_data(case, weights)
    routes.clear()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        mod.kernel_fn(data, state)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    route = sorted(set(routes))
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = mod.kernel_fn(data, state)
    bad, worst, t0, rdybad = 0, "", time.time(), 0
    for r in range(args.reps):
        fresh = lc.make_data({**case, "seed": case["seed"] + 1 + r}, weights)
        for k, v in fresh.items():
            if isinstance(v, torch.Tensor):
                data[k].copy_(v)
        flush.neg_()
        g.replay()
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(fresh, reference.collect(data, out), weights)
        if state.get("ms") is not None and int(state["ms"]["rdy"].abs().sum()) != 0:
            rdybad += 1
            ok, msg = False, msg + " | RDY NONZERO"
        if not ok:
            bad += 1
            worst = msg
    del g
    ok_all &= bad == 0
    print(f"{'OK  ' if bad == 0 else 'FAIL'} {bad}/{args.reps} bad [{time.time() - t0:.0f}s] rdy_bad={rdybad} route={route} {text}"
          + (f" | {worst[:200]}" if bad else ""), flush=True)
    torch.cuda.empty_cache()
print("ALL OK" if ok_all else "SOME FAILED")
