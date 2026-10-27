import argparse
import os
import sys
import time

import torch

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
HERE = os.path.join(ROOT, "problems/decode_layer")
sys.path.insert(0, HERE)
import local_check as lc
import reference

ap = argparse.ArgumentParser()
ap.add_argument("cand")
ap.add_argument("--suite", choices=("full", "dfl"), default="full")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--seed", type=int, default=61000)
ap.add_argument("--cz-nocores", action="store_true")
args = ap.parse_args()

mod = lc.load_module(args.cand)
if args.cz_nocores:
    mod.CZ_CORES = False
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = mod.prepare({k: v.clone() for k, v in weights.items()})
torch.cuda.synchronize()
if args.cz_nocores:
    entries = [(b, k, c) for b, p in state["plans"].items() for k, c in p.items()
               if isinstance(c, tuple) and len(c) == 3 and c[0] == "lskc"]
    assert len(entries) == 7, entries
    print("CZ_ROUTES", [(b, k, c[1]) for b, k, c in entries], flush=True)

routes, moe_calls = [], []
for name in ("_run_sl", "_run_sl2", "_run_wv8", "_run_wv9", "_run_c1", "_ad_run_k1", "_attention"):
    if hasattr(mod, name):
        fn = getattr(mod, name)
        def wrap(*a, _f=fn, _n=name, **kw):
            routes.append(_n)
            return _f(*a, **kw)
        setattr(mod, name, wrap)
for name in ("_ms_gemm1", "_ms_gemm2"):
    fn = getattr(mod, name)
    def mwrap(*a, _f=fn, _n=name, **kw):
        vi = a[1]
        moe_calls.append((_n, vi, kw.get("dflow", 0), mod._ms_is_dfl(vi)))
        return _f(*a, **kw)
    setattr(mod, name, mwrap)

cases = []
if args.suite == "full":
    for T in (1, 8, 16, 17, 24, 32, 33, 64, 128, 136, 200, 256, 264):
        forms = [(T, 1)] if T <= 64 else [(T // 8, 8)]
        if T == 8:
            forms.append((1, 8))
        for batch, q_len in forms:
            for layer in ("full", "sliding"):
                text = f"batch {batch}, ctx 20000, layer {layer}, spread mixed, page 1"
                if q_len > 1:
                    text += ", q_len 8"
                cases.append(text)
    for batch, q_len in ((1, 8), (16, 8), (32, 8)):
        for layer in ("full", "sliding"):
            cases.append(f"batch {batch}, ctx 80000, layer {layer}, page 1, q_len 8"
                         + (", spread agentic, dist soft" if batch > 1 else ", dist soft"))
    cases += [
        "batch 24, ctx 3000, layer sliding, page 16, spread mixed, kv_scale 0.015625",
        "batch 32, ctx 3000, layer full, page 64, spread mixed, kv_scale 0.015625",
        "batch 16, ctx 20000, layer full, page 16, q_len 8, spread mixed",
        "batch 32, ctx 3000, layer sliding, page 64, q_len 8, spread mixed",
    ]
else:
    for batch, q_len in ((8, 1), (16, 1), (24, 1), (32, 1), (16, 8), (32, 8)):
        for layer in ("full", "sliding"):
            text = f"batch {batch}, ctx 3000, layer {layer}, page 1, spread mixed"
            if q_len > 1:
                text += ", q_len 8"
            cases.append(text)

flush = torch.empty(256 * 2**20 // 4, dtype=torch.float32, device="cuda")
total_bad = total_counter_bad = total_replays = 0
for ci, text in enumerate(cases):
    case = lc.parse_case(text, args.seed + 1000 * ci)
    data = lc.make_data(case, weights)
    routes.clear()
    moe_calls.clear()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        mod.kernel_fn(data, state)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    route = sorted(set(routes))
    moe = sorted(set(moe_calls))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = mod.kernel_fn(data, state)
    bad = counter_bad = 0
    t0 = time.time()
    for r in range(args.reps):
        fresh = lc.make_data({**case, "seed": case["seed"] + 1 + r}, weights)
        for key, value in fresh.items():
            if isinstance(value, torch.Tensor):
                data[key].copy_(value)
        flush.neg_()
        graph.replay()
        torch.cuda.synchronize()
        total_replays += 1
        ok, msg = reference.check_implementation(fresh, reference.collect(data, out), weights)
        if not ok:
            bad += 1
            worst = msg
        if state.get("ms") is not None and int((state["ms"]["rdy"] != 0).sum()):
            counter_bad += 1
    total_bad += bad
    total_counter_bad += counter_bad
    if args.suite == "full":
        T = case["batch"] * case.get("q_len", 1)
        if case["page"] == 1 and case["ctx"] in (20000, 80000):
            if (T == 256 or (T == 128 and case["layer"] == "full")) and case.get("q_len") == 8:
                assert "_run_wv9" in route, (text, route)
            if T == 8 and case.get("q_len") == 8 and case["layer"] == "full":
                assert "_run_wv9" in route, (text, route)
        if 24 <= T <= 32 and state.get("ms") is not None:
            assert any(call[0] == "_ms_gemm2" and call[2] == 17 and call[3] for call in moe), (text, moe)
        if 9 <= T <= 22 and state.get("ms") is not None:
            assert all(call[2] == 0 for call in moe), (text, moe)
    print(f"{'OK' if bad == 0 and counter_bad == 0 else 'FAIL'} ref_bad={bad} rdy_bad={counter_bad}/{args.reps} "
          f"[{time.time() - t0:.1f}s] route={route} moe={moe} {text}"
          + (f" | {worst[:240]}" if bad else ""), flush=True)
    del graph, out, data
    torch.cuda.empty_cache()
print("REPLAY_SUMMARY", args.suite, os.path.basename(args.cand), "cases", len(cases),
      "replays", total_replays, "reference_bad", total_bad, "rdy_bad", total_counter_bad, flush=True)
assert total_bad == 0 and total_counter_bad == 0
print("REPLAY_OK", flush=True)
