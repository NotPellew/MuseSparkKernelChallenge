#!/usr/bin/env python3
"""Stamp comparison (H200, measurement only): stx_c1b_rr.py (c1b) vs stx_rr3.py (RR v3) on WGS routings, 7 cold-L2 graph replays each,
per-CTA stamps relative to the earliest CTA start (fixedcost/stx_run.py semantics), medians over replays. Extra columns: the x-producer's
phase-B doneAs wait (slot 9 ns summed over its waits, slot 10 spin iterations) per CTA: median / max / sum over CTAs.
Only MAIN_DEFINES is built with the debug stamps (TINY / TINY2 / MID stay the cached release builds).
  python3 problems/moe_w4a16/reread_sonnet/stx_cmp.py"""
import importlib.util, json, os, statistics, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import reference  # noqa: E402

SEEDS = [(256, 263009, "split3"), (128, 135084, "split2"), (256, 4498, "nosplit"), (128, 4370, "nosplit")]
FILES = [("c1b", "stx_c1b_rr.py"), ("rr3", "stx_rr3.py")]


def load(path):
    spec = importlib.util.spec_from_file_location("stx_" + os.path.basename(path)[:-3], path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.MAIN_DEFINES = tuple(mod.MAIN_DEFINES) + ("-DOKC_DEBUG=1", "-DOKC_STX=1")
    return mod


def med(v):
    v = [x for x in v if x is not None]
    return round(statistics.median(v), 2) if v else None


def mx(v):
    v = [x for x in v if x is not None]
    return round(max(v), 2) if v else None


def one(mod, state, weights, bs, seed, flush, reps=7):
    G = state["grid"]
    sfx = state.get("sfx", ())
    ext = mod._ext(tuple(mod._main_defines(sfx)) + tuple(sfx))
    d = reference.generate_input(bs, "ep8", seed=seed, dist="normal", device="cuda")
    x = d["hidden_states"].contiguous(); ids = d["topk_ids"].to(torch.int32).contiguous(); tw = d["topk_weights"].to(torch.float32).contiguous()
    out = torch.empty((bs, 4096), dtype=torch.bfloat16, device="cuda")
    dbg = torch.zeros(G * 24, dtype=torch.int64, device="cuda")
    scratch = list(state["scratch"]) + [dbg]
    fn = lambda: ext.okc_run(state["w"], scratch, x, ids, tw, out, 0, 32, G)
    for _ in range(3): fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    per = []
    for _ in range(reps):
        dbg.zero_(); flush.add_(1)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
        m = dbg[:G * 8].view(G, 8).cpu().tolist(); xs = dbg[G * 8:G * 24].view(G, 16).cpu().tolist()
        t0 = min(r[0] for r in m if r[0] > 0)
        col = lambda rows, k: [(r[k] - t0) / 1000.0 if r[k] > 0 else None for r in rows]
        routed, adone, bdone, bpass, ex, gath, joined = (col(m, k) for k in (1, 2, 3, 4, 5, 7, 6))
        fmma, lasta, fb, lastb = (col(xs, k) for k in (2, 3, 4, 5))
        wait = [r[9] / 1000.0 for r in xs]; spins = [r[10] for r in xs]
        ad = med(adone)
        per.append({"event_us": e0.elapsed_time(e1) * 1000.0, "routed": med(routed), "gathered": med(gath), "joined": med(joined), "joined_max": mx(joined),
                    "first_mma": med(fmma), "a_done": ad, "a_done_max": mx(adone), "first_b_x": med(fb), "first_b_x_minus_adone": round(med(fb) - ad, 2),
                    "last_b": med(lastb), "last_b_max": mx(lastb), "b_done": med(bdone), "b_done_max": mx(bdone), "barrier_pass": med(bpass), "exit_max": mx(ex),
                    "dwait_med": med(wait), "dwait_max": mx(wait), "dwait_sum": round(sum(wait), 1), "dspins_sum": sum(spins)})
    ok, msg = reference.check_implementation(d, out, weights)
    del g
    s = {k: round(statistics.median(p[k] for p in per), 2) for k in per[0]}
    s["ok"] = bool(ok)
    return s


def main():
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    flush = torch.ones(64 * 1024, 1024, dtype=torch.int32, device="cuda")
    res = {}
    for name, f in FILES:
        mod = load(os.path.join(HERE, f))
        state = mod.prepare({k: v.clone() for k, v in weights.items()})
        for bs, seed, tag in SEEDS:
            s = one(mod, state, weights, bs, seed, flush)
            res[(name, bs, seed)] = s
            print("STXC " + json.dumps({"file": name, "bs": bs, "seed": seed, "tag": tag, **s}), flush=True)
        del state, mod
        torch.cuda.empty_cache()
    keys = ["event_us", "gathered", "joined", "joined_max", "a_done", "a_done_max", "first_b_x_minus_adone", "last_b_max", "b_done_max", "barrier_pass", "exit_max", "dwait_med", "dwait_max", "dspins_sum"]
    for bs, seed, tag in SEEDS:
        a, b = res[("c1b", bs, seed)], res[("rr3", bs, seed)]
        print(f"STXC_DIFF bs{bs} s{seed} ({tag}): " + "  ".join(f"{k} {a[k]}->{b[k]}" for k in keys), flush=True)
    print("STXC_DONE", flush=True)


if __name__ == "__main__":
    main()
