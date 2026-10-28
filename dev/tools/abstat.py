#!/usr/bin/env python3
"""Noise-aware verdict for a paired A/B timing experiment (team rule, Yannic 2026-10-28: "make sure our tests can
distinguish between noise and actual improvements; any actual improvement is worth it").

Why a tool: a single process's replay-to-replay spread underestimates the real noise (a fresh prepare/build, SM
placement and clocks move between processes), and a fixed "ratio <= 0.97" bar throws away real 1-2 % wins. So the
verdict here is based on INDEPENDENT BLOCKS (separate processes, each with its own prepare of both variants, A/B order
alternating between blocks) plus an A/A control (the base against a separately built copy of itself).

Input JSON (ns or us, any unit, the same for A and B):
  {"blocks": [ {"<shape>": {"A": [t, ...], "B": [t, ...]}, ...},   # block = one process; reps interleaved ABAB/BABA
               ... ],
   "weights": {"<shape>": w, ...},          # optional, default 1 (use the judge's per-shape weights when known)
   "aa":     {"blocks": [ ... same shape as above, A vs a fresh copy of A ... ]}}   # optional but recommended
Ratio = B / A (< 1: B is faster). Per block and shape: median of the paired per-rep ratios B_i / A_i. Per block: the
weighted geomean over shapes. The CI comes from a bootstrap over BLOCKS (shapes stay together inside a block), so it
includes the between-process noise. With fewer than 3 blocks the verdict is at most "INSUFFICIENT".

Verdict:  REAL WIN   CI upper < 1 and the effect is larger than the A/A spread (|1 - A/A| bound)
          REAL LOSS  CI lower > 1, same A/A condition
          NOISE      CI contains 1 (or the effect is inside the A/A band): no evidence either way; more blocks can help
Per shape the same rule flags shapes that are really slower (a "no regression elsewhere" check).

usage: python3 dev/tools/abstat.py result.json [--boot 5000] [--json out.json]
       python3 dev/tools/abstat.py --selftest
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics as st
import sys


def _block_ratios(block: dict) -> dict:
    out = {}
    for shape, ab in block.items():
        a, b = ab["A"], ab["B"]
        n = min(len(a), len(b))
        if n == 0:
            continue
        out[shape] = st.median(b[i] / a[i] for i in range(n))
    return out


def _geo(ratios: dict, weights: dict) -> float:
    ws = sum(weights.get(s, 1.0) for s in ratios)
    return math.exp(sum(weights.get(s, 1.0) * math.log(r) for s, r in ratios.items()) / ws)


_T975 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23, 15: 2.13, 20: 2.09}


def _ci(vals: list, boot: int, rng: random.Random, stat=st.median) -> tuple:
    """95 % CI: the WIDER of a percentile bootstrap and (for means) a Student-t interval. With few blocks the bootstrap
    alone is too narrow, the t interval keeps the verdict honest."""
    if len(vals) < 2:
        return (vals[0], vals[0]) if vals else (float("nan"), float("nan"))
    bs = sorted(stat([rng.choice(vals) for _ in vals]) for _ in range(boot))
    lo, hi = bs[int(0.025 * boot)], bs[int(0.975 * boot) - 1]
    if stat is st.mean:
        df = len(vals) - 1
        t = _T975.get(df) or _T975[max(k for k in _T975 if k <= df)]
        m, h = st.mean(vals), t * st.stdev(vals) / math.sqrt(len(vals))
        lo, hi = min(lo, m - h), max(hi, m + h)
    return lo, hi


def analyse(doc: dict, boot: int = 5000, seed: int = 1) -> dict:
    rng = random.Random(seed)
    w = doc.get("weights", {})
    blocks = [_block_ratios(b) for b in doc["blocks"]]
    shapes = sorted(set().union(*blocks)) if blocks else []
    geos = [_geo(b, w) for b in blocks if b]
    res = {"n_blocks": len(geos), "geo_blocks": geos}
    res["geo"] = math.exp(st.mean(math.log(g) for g in geos)) if geos else float("nan")
    # bootstrap the geomean of block geomeans over blocks
    lg = [math.log(g) for g in geos]
    lo, hi = _ci(lg, boot, rng, stat=st.mean)
    res["ci"] = (math.exp(lo), math.exp(hi))
    aa_band = 0.0
    if doc.get("aa"):
        aa = analyse({"blocks": doc["aa"]["blocks"], "weights": w}, boot, seed + 1)
        res["aa"] = {"geo": aa["geo"], "ci": aa["ci"], "n_blocks": aa["n_blocks"]}
        aa_band = max(abs(1 - aa["ci"][0]), abs(aa["ci"][1] - 1), abs(1 - aa["geo"]))
    res["aa_band"] = aa_band

    def verdict(g, ci, n):
        if n < 3:
            return "INSUFFICIENT (need >= 3 independent blocks)"
        eff = abs(1 - g)
        if ci[1] < 1 and eff > aa_band:
            return "REAL WIN"
        if ci[0] > 1 and eff > aa_band:
            return "REAL LOSS"
        return "NOISE"

    res["verdict"] = verdict(res["geo"], res["ci"], res["n_blocks"])
    per = {}
    for s in shapes:
        rs = [b[s] for b in blocks if s in b]
        l2 = [math.log(r) for r in rs]
        a, b_ = _ci(l2, boot, rng, stat=st.mean)
        g = math.exp(st.mean(l2))
        per[s] = {"ratio": g, "ci": (math.exp(a), math.exp(b_)), "verdict": verdict(g, (math.exp(a), math.exp(b_)), len(rs))}
    res["shapes"] = per
    res["regressions"] = [s for s, v in per.items() if v["verdict"] == "REAL LOSS"]
    return res


def report(res: dict) -> str:
    L = [f"blocks {res['n_blocks']}  geomean B/A {res['geo']:.4f}  95% CI [{res['ci'][0]:.4f}, {res['ci'][1]:.4f}]"
         f"  A/A band ±{100 * res['aa_band']:.2f}%" + (f" (A/A geo {res['aa']['geo']:.4f}, {res['aa']['n_blocks']} blocks)" if "aa" in res else "  (no A/A control!)"),
         f"VERDICT: {res['verdict']}" + (f"  — but REAL regressions on: {', '.join(res['regressions'])}" if res["regressions"] else "")]
    for s, v in res["shapes"].items():
        L.append(f"  {s:<40} {v['ratio']:.4f} [{v['ci'][0]:.4f}, {v['ci'][1]:.4f}]  {v['verdict']}")
    return "\n".join(L)


def _selftest() -> int:
    rng = random.Random(7)

    def mk(eff, nblk, reps=40, shapes=("s1", "s2", "s3")):
        blocks = []
        for _ in range(nblk):
            proc = rng.gauss(0, 0.01)  # between-process noise 1 %
            blk = {}
            for s in shapes:
                base = 100 * (1 + rng.gauss(0, 0.005))
                A = [base * (1 + proc + rng.gauss(0, 0.02)) for _ in range(reps)]
                B = [base * (1 + proc + rng.gauss(0, 0.004)) * eff * (1 + rng.gauss(0, 0.02)) for _ in range(reps)]
                blk[s] = {"A": A, "B": B}
            blocks.append(blk)
        return blocks

    ok = True
    for eff, want in ((0.985, "REAL WIN"), (1.0, "NOISE"), (1.02, "REAL LOSS")):
        r = analyse({"blocks": mk(eff, 6), "aa": {"blocks": mk(1.0, 6)}})
        print(f"effect {eff}: {r['verdict']}  geo {r['geo']:.4f} ci [{r['ci'][0]:.4f}, {r['ci'][1]:.4f}] aa ±{100*r['aa_band']:.2f}%")
        ok &= r["verdict"] == want
    print("selftest", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("json", nargs="?")
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--json", dest="out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return _selftest()
    res = analyse(json.load(open(a.json)), a.boot)
    print(report(res))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
