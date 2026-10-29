#!/usr/bin/env python3
"""MoE holes, option 2 (H200, measurement only): the WGS final pass inside, on c1b's stamp copy finx_c1b.py.
WGS shapes bs32 / 128 / 256 at the judge's case seeds and vj_ab's 4242 + bs; arms base (c1b) and twpf (-DOKC_TWPF=1:
topk_w L2 prefetch after route), interleaved per replay, REPS cold-L2 graph replays each (OKC_DEBUG + OKC_STX builds).
Per CTA that holds a final token (blockIdx < M), relative to its own barrier pass (DBG 4), in us:
  zero = final start (flag zeroing), p1 = pass-1 y landed, red = 2 CTA syncs + 16-way sum, p2 = pass-2 landed
  (topk_w + y re-read), st = store + sync, round1 = first token round, last = last round end, exit.
Medians / max over those CTAs, then medians over replays. Base arm also: per-CTA A / B done (median over replays) + the
routing, for option 3 on standalone c1b (bcut.py). Writes h200/results/holes/finx.json.
  python3 -u problems/moe_w4a16/holes/finx_run.py [finx_c1b.py]   (repo root)"""
import json
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "problems", "moe_w4a16", "fixedcost"))
import stx_run  # noqa: E402  (load() adds -DOKC_DEBUG=1 -DOKC_STX=1; JUDGE seeds; reference)

reference = stx_run.reference
OUT = os.path.join(ROOT, "h200", "results", "holes")
REPS = int(os.environ.get("FINX_REPS", "9"))
ARMS = {"base": (), "twpf": ("-DOKC_TWPF=1",)}
KEYS = ("zero", "p1", "red", "p2", "st", "round1", "last", "exit")


def med(v):
    v = [x for x in v if x is not None]
    return round(statistics.median(v), 3) if v else None


def mx(v):
    v = [x for x in v if x is not None]
    return round(max(v), 3) if v else None


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "finx_c1b.py")
    mod = stx_run.load(path)
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    G = state["grid"]
    sfx = state.get("sfx", ())
    flush = torch.ones(64 * 1024, 1024, dtype=torch.int32, device="cuda")
    exts = {a: mod._ext(tuple(mod._main_defines(sfx)) + sfx + extra) for a, extra in ARMS.items()}
    os.makedirs(OUT, exist_ok=True)
    res = {"file": path, "grid": G, "reps": REPS, "cases": []}
    for bs in (32, 128, 256):
        for tag, seed in (("judge", stx_run.JUDGE[bs]), ("vjab", 4242 + bs)):
            data = reference.generate_input(bs, "ep8", seed=seed, dist="normal", device="cuda")
            x = data["hidden_states"].contiguous()
            ids = data["topk_ids"].to(torch.int32).contiguous()
            tw = data["topk_weights"].to(torch.float32).contiguous()
            runs = {}
            for a, ext in exts.items():
                out = torch.empty((bs, 4096), dtype=torch.bfloat16, device="cuda")
                dbg = torch.zeros(G * 24, dtype=torch.int64, device="cuda")
                scratch = list(state["scratch"]) + [dbg]

                def fn(ext=ext, out=out, scratch=scratch):
                    ext.okc_run(state["w"], scratch, x, ids, tw, out, 0, 32, G)
                for _ in range(3):
                    fn()
                torch.cuda.synchronize()
                ok, msg = reference.check_implementation(data, out, weights)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    fn()
                runs[a] = {"g": g, "dbg": dbg, "out": out, "ok": bool(ok), "per": [], "cta_ab": []}
            for rep in range(REPS):
                order = list(runs) if rep % 2 == 0 else list(runs)[::-1]
                for a in order:
                    r = runs[a]
                    r["dbg"].zero_()
                    flush.add_(1)
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record()
                    r["g"].replay()
                    e1.record()
                    torch.cuda.synchronize()
                    m = r["dbg"][:G * 8].view(G, 8).cpu().tolist()
                    xs = r["dbg"][G * 8:G * 24].view(G, 16).cpu().tolist()
                    t0 = min(row[0] for row in m if row[0] > 0)
                    cols = {k: [] for k in KEYS}
                    for c in range(min(G, bs)):  # CTAs that hold a final token
                        bp, ex = m[c][4], m[c][5]
                        s13, s9, s10, s11, s12, s14 = (xs[c][k] for k in (13, 9, 10, 11, 12, 14))
                        if min(bp, s13, s9, s10, s11, s12, s14) <= 0:
                            continue
                        d = lambda a_, b_: (b_ - a_) / 1000.0  # noqa: E731
                        for k, v in (("zero", d(bp, s13)), ("p1", d(s13, s9)), ("red", d(s9, s10)), ("p2", d(s10, s11)),
                                     ("st", d(s11, s12)), ("round1", d(s13, s12)), ("last", d(bp, s14)), ("exit", d(bp, ex))):
                            cols[k].append(v)
                    # per-CTA A / B done (DBG 2 / 3) for option 3 on standalone c1b (fat-first job order; bcut.py)
                    r["cta_ab"].append([((row[2] - t0) / 1000.0 if row[2] > 0 else None, (row[3] - t0) / 1000.0 if row[3] > 0 else None)
                                        for row in m])
                    bpass = [(row[4] - t0) / 1000.0 for row in m if row[4] > 0]
                    exits = [(row[5] - t0) / 1000.0 for row in m if row[5] > 0]
                    per = {"event_us": e0.elapsed_time(e1) * 1000.0, "barrier_pass": med(bpass), "exit_max": mx(exits),
                           "n_ctas": len(cols["p1"])}
                    per["combine"] = per["exit_max"] - per["barrier_pass"]
                    for k in KEYS:
                        per[k + "_med"], per[k + "_max"] = med(cols[k]), mx(cols[k])
                    r["per"].append(per)
            for a, r in runs.items():
                summ = {k: round(statistics.median(p[k] for p in r["per"] if p[k] is not None), 3) for k in r["per"][0]}
                summ.update({"bs": bs, "seedtag": tag, "arm": a, "ok": r["ok"]})
                print("FINX_CASE " + json.dumps(summ), flush=True)
                if a == "base":
                    summ["cta_A_done"] = [med([rep_[c][0] for rep_ in r["cta_ab"]]) for c in range(G)]
                    summ["cta_B_done"] = [med([rep_[c][1] for rep_ in r["cta_ab"]]) for c in range(G)]
                    summ["ids"] = data["topk_ids"].cpu().tolist()
                res["cases"].append(summ)
            del runs
    json.dump(res, open(os.path.join(OUT, "finx.json"), "w"), indent=1)
    cols = ["event_us", "combine", "n_ctas"]  # (cta_A_done / cta_B_done / ids are in the json only) + [k + s for k in KEYS for s in ("_med", "_max")]
    print("\n| bs | seed | arm | ok | " + " | ".join(cols) + " |", flush=True)
    print("|" + "---|" * (len(cols) + 4), flush=True)
    for s in res["cases"]:
        print(f"| {s['bs']} | {s['seedtag']} | {s['arm']} | {s['ok']} | " + " | ".join(str(s.get(k)) for k in cols) + " |", flush=True)
    print("FINX_DONE", flush=True)


if __name__ == "__main__":
    main()
