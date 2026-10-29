#!/usr/bin/env python3
"""unitready phase stamps (H200, debug builds): hard5 + B-wait stamps (cand_ur_basedbg.py) vs the candidate.

Per CTA (OKC_DEBUG=1 builds): dbg[c * 8 + k], k = 0 start, 1 routed, 2 A done, 3 B done, 4 grid barrier passed;
dbg[G * 8 + 4 c + 2 s + {0, 1}] = before / after the first doneA wait of phase-B segment s (base: one segment).
Five cold-L2 graph replays per shape, the scored shapes' bs at the judge's dist, seeds 4242 + bs (as chunked/phase_spread.py).
All times in us from the earliest CTA start of that replay. Outputs are reference-checked.

  python3 problems/moe_w4a16/unitready/phase_ur.py [cand.py]   (repo root, H200)
"""
import importlib.util
import json
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROB = os.path.dirname(HERE)
sys.path.insert(0, PROB)
import reference  # noqa: E402


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for attr in ("MAIN_DEFINES", "TINY_DEFINES", "TINY2_DEFINES", "MID_DEFINES"):
        setattr(mod, attr, tuple(getattr(mod, attr)) + ("-DOKC_DEBUG=1",))
    return mod


def ext_for(mod, state, bs):
    sfx = state.get("sfx", ())
    if mod.TINY_DEFINES and bs <= mod.TINY_MAX_M:
        defs = tuple(mod.TINY_DEFINES) + sfx
    elif mod.TINY2_DEFINES and bs <= mod.TINY2_MAX_M:
        defs = tuple(mod.TINY2_DEFINES) + sfx
    elif mod.MID_DEFINES and bs <= mod.MID_MAX_M:
        defs = tuple(mod.MID_DEFINES) + sfx
    else:
        defs = tuple(mod._main_defines(sfx)) + sfx
    return mod._ext(defs)


def st(v):
    v = sorted(v)
    if not v:
        return None
    return {"min": round(v[0], 3), "med": round(statistics.median(v), 3), "max": round(v[-1], 3)}


def run(mod, state, weights, bs, data, flush, reps=5):
    G = state["grid"]
    ext = ext_for(mod, state, bs)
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
    recs = []
    for _ in range(reps):
        dbg.zero_()
        flush.add_(1)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        m = dbg[:G * 8].view(G, 8).cpu().double()
        w = dbg[G * 8:G * 12].view(G, 4).cpu().double()
        t0 = m[:, 0][m[:, 0] > 0].min().item()

        def col(t, k):
            c = t[:, k]
            return [(v - t0) / 1000.0 for v in c.tolist() if v > 0]

        stall = [[], []]
        for c in range(G):
            for s in range(2):
                a, b = w[c, 2 * s].item(), w[c, 2 * s + 1].item()
                if a > 0 and b > 0:
                    stall[s].append((b - a) / 1000.0)
        recs.append({"event_us": e0.elapsed_time(e1) * 1000.0, "a_done": st(col(m, 2)), "b_done": st(col(m, 3)),
                     "barrier": st(col(m, 4)), "wait0_end": st(col(w, 1)), "wait1_end": st(col(w, 3)),
                     "stall0": st(stall[0]), "stall1": st(stall[1])})
    ok, msg = reference.check_implementation(data, out, weights)
    del g
    if not ok:
        raise SystemExit(f"phase_ur bs{bs} reference failed: {msg}")

    def med(key, stat):
        vals = [r[key][stat] for r in recs if r[key] is not None]
        return round(statistics.median(vals), 3) if vals else None

    summary = {k: {s: med(k, s) for s in ("min", "med", "max")}
               for k in ("a_done", "b_done", "barrier", "wait0_end", "wait1_end", "stall0", "stall1")}
    summary["event_us"] = round(statistics.median(r["event_us"] for r in recs), 2)
    return {"summary": summary, "reps": recs}


def main():
    cand = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "cand_ur_tg.py")
    mods = {"base": load(os.path.join(HERE, "cand_ur_basedbg.py"), "ur_phase_base"), "cand": load(cand, "ur_phase_cand")}
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    states = {n: m.prepare({k: v.clone() for k, v in weights.items()}) for n, m in mods.items()}
    torch.cuda.synchronize()
    flush = torch.ones(64 * 1024, 1024, dtype=torch.int32, device="cuda")
    res = {"cand": cand, "shapes": {}}
    for bs in (1, 8, 16, 32):
        data = reference.generate_input(bs, "ep8", seed=4242 + bs, dist="normal", device="cuda")
        row = {}
        for n in ("base", "cand", "base", "cand"):  # two passes each, interleaved
            r = run(mods[n], states[n], weights, bs, data, flush)
            row.setdefault(n, []).append(r)
            print(f"PHASE_UR bs={bs} side={n} " + json.dumps(r["summary"]), flush=True)
        res["shapes"][f"bs{bs}"] = row
    path = os.path.join(HERE, "results", "phase_ur.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(res, open(path, "w"))
    print(f"PHASE_UR_DONE {path}", flush=True)


if __name__ == "__main__":
    main()
