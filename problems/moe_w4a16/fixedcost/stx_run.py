#!/usr/bin/env python3
"""Fixed-cost wait-point inventory (H200, measurement only): push c1 with OKC_DEBUG + OKC_STX stamps (stx_c1.py), the
6 scored shapes at the judge's case seeds and at vj_ab's 4242 + bs. 5 cold-L2 graph replays per case. Per CTA, the
stamps relative to the earliest CTA start of that replay; medians / max over CTAs, then medians over replays.
Writes h200/results/opus_fixedcost/stx.json.   python3 problems/moe_w4a16/fixedcost/stx_run.py (repo root)"""
import importlib.util
import json
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "problems", "moe_w4a16"))
import reference  # noqa: E402

JUDGE = {1: 8498658049937637325, 16: 8498681131784361766, 32: 8498704213631086208, 8: 8498727295477810651,
         128: 8498750377324535095, 256: 8498773459171259540}
OUT = os.path.join(ROOT, "h200", "results", "opus_fixedcost")


def load(path):
    spec = importlib.util.spec_from_file_location("moe_stx", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for attr in ("MAIN_DEFINES", "TINY_DEFINES", "TINY2_DEFINES", "MID_DEFINES"):
        setattr(mod, attr, tuple(getattr(mod, attr)) + ("-DOKC_DEBUG=1", "-DOKC_STX=1"))
    return mod


def ext_for(mod, state, bs):
    sfx = state.get("sfx", ())
    if mod.TINY_DEFINES and bs <= mod.TINY_MAX_M:
        defs, b = tuple(mod.TINY_DEFINES) + sfx, "TINY"
    elif mod.TINY2_DEFINES and bs <= mod.TINY2_MAX_M:
        defs, b = tuple(mod.TINY2_DEFINES) + sfx, "TINY2"
    elif mod.MID_DEFINES and bs <= mod.MID_MAX_M:
        defs, b = tuple(mod.MID_DEFINES) + sfx, "MID"
    else:
        defs, b = tuple(mod._main_defines(sfx)) + sfx, "WGS"
    return mod._ext(defs), b


def med(v):
    v = [x for x in v if x is not None]
    return round(statistics.median(v), 3) if v else None


def mx(v):
    v = [x for x in v if x is not None]
    return round(max(v), 3) if v else None


def one(mod, state, weights, bs, seed, flush, reps=5):
    G = state["grid"]
    ext, build = ext_for(mod, state, bs)
    data = reference.generate_input(bs, "ep8", seed=seed, dist="normal", device="cuda")
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].to(torch.int32).contiguous()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    out = torch.empty((bs, 4096), dtype=torch.bfloat16, device="cuda")
    dbg = torch.zeros(G * 24, dtype=torch.int64, device="cuda")
    scratch = list(state["scratch"]) + [dbg]

    def fn():
        ext.okc_run(state["w"], scratch, x, ids, tw, out, 0, 32, G)

    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    per = []
    for _ in range(reps):
        dbg.zero_()
        flush.add_(1)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        m = dbg[:G * 8].view(G, 8).cpu().tolist()
        xs = dbg[G * 8:G * 24].view(G, 16).cpu().tolist()
        t0 = min(r[0] for r in m if r[0] > 0)

        def col(rows, k):
            return [(r[k] - t0) / 1000.0 if r[k] > 0 else None for r in rows]

        def dif(a, b):
            return [(y - x_) if (x_ is not None and y is not None) else None for x_, y in zip(a, b)]

        start, routed, adone, bdone, bpass, ex = (col(m, k) for k in (0, 1, 2, 3, 4, 5))
        gath, joined = col(m, 7), col(m, 6)
        fw, fx, fmma, lasta, fb, lastb, pfi, barr = (col(xs, k) for k in (0, 1, 2, 3, 4, 5, 6, 8))
        first_mma = fmma if build == "WGS" else fw
        span = max(v for v in ex if v is not None)
        r = {"event_us": e0.elapsed_time(e1) * 1000.0, "span_us": span,
             "start_skew": mx(start), "route": med(dif(start, routed)), "route_max": mx(routed),
             "gather": med(dif(routed, gath)) if build == "WGS" else None, "joined": med(joined) if build == "WGS" else None,
             "prod_first_issue": med(pfi) if build == "WGS" else None,
             "first_w": med(fw), "first_w_max": mx(fw), "first_x": med(fx) if build == "WGS" else None,
             "first_mma": med(first_mma), "first_mma_max": mx(first_mma),
             "last_a": med(lasta), "a_done": med(adone), "a_done_max": mx(adone),
             "first_b": med(fb), "first_b_max": mx(fb), "last_b": med(lastb), "last_b_max": mx(lastb),
             "b_done": med(bdone), "b_done_max": mx(bdone), "barrier_arrive_max": mx(barr),
             "barrier_pass": med(bpass), "exit": med(ex), "exit_max": mx(ex)}
        r["outside_us"] = r["event_us"] - span
        r["final"] = None if r["exit"] is None or r["barrier_pass"] is None else r["exit"] - r["barrier_pass"]
        r["lastmma_to_exit"] = None if r["last_b_max"] is None else span - r["last_b_max"]
        per.append(r)
    ok, msg = reference.check_implementation(data, out, weights)
    del g
    summ = {k: (round(statistics.median(p[k] for p in per if p[k] is not None), 3)
                if any(p[k] is not None for p in per) else None) for k in per[0]}
    ids_ = data["topk_ids"]
    c = torch.bincount(ids_[(ids_ >= 0) & (ids_ < 32)].long(), minlength=32)
    summ.update({"build": build, "seed": seed, "experts": int((c > 0).sum()), "routes": int(c.sum()), "ok": bool(ok)})
    return summ


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "stx_c1.py")
    mod = load(path)
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    flush = torch.ones(64 * 1024, 1024, dtype=torch.int32, device="cuda")
    os.makedirs(OUT, exist_ok=True)
    res = {"file": path, "cases": []}
    for bs in (1, 8, 16, 32, 128, 256):
        for tag, seed in (("judge", JUDGE[bs]), ("vjab", 4242 + bs)):
            s = one(mod, state, weights, bs, seed, flush)
            s.update({"bs": bs, "seedtag": tag})
            res["cases"].append(s)
            print("STX_CASE " + json.dumps(s), flush=True)
    json.dump(res, open(os.path.join(OUT, "stx.json"), "w"), indent=1)
    keys = ["outside_us", "start_skew", "route", "gather", "joined", "prod_first_issue", "first_w", "first_x", "first_mma",
            "first_mma_max", "a_done", "a_done_max", "first_b", "first_b_max", "last_b_max", "b_done_max",
            "barrier_arrive_max", "barrier_pass", "final", "exit_max", "lastmma_to_exit", "event_us"]
    print("\n| bs | seed | build | experts | " + " | ".join(keys) + " |", flush=True)
    print("|" + "---|" * (len(keys) + 4), flush=True)
    for s in res["cases"]:
        print(f"| {s['bs']} | {s['seedtag']} | {s['build']} | {s['experts']} | " + " | ".join(str(s.get(k)) for k in keys) + " |", flush=True)
    print("STX_DONE", flush=True)


if __name__ == "__main__":
    main()
