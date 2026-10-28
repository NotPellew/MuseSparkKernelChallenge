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
Per shape the same rule flags shapes that are really slower (a "no regression elsewhere" check), but CORRECTED for
multiple comparisons (2026-10-28: with 12 shapes per A/B, uncorrected 95 % intervals flagged "real" losses on shapes a
change does not touch): a shape is REAL only if its block t-test survives Holm-Bonferroni over all shapes (family-wise
5 %) AND the effect is larger than the A/A band. The uncorrected verdict is still printed as "raw" for reference.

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


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularized incomplete beta (Numerical Recipes betacf)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1.0 + aa / 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1.0 + aa / 1e-300
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-12:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def _t_sf2(t: float, df: int) -> float:
    """Two-sided p-value P(|T| >= |t|) of Student's t with df degrees of freedom."""
    if df <= 0:
        return 1.0
    return _betai(df / 2.0, 0.5, df / (df + t * t))


def _t_ppf(q: float, df: int) -> float:
    """Quantile of Student's t (q > 0.5) by bisection on the two-sided tail."""
    tail = 2.0 * (1.0 - q)
    lo, hi = 0.0, 1e4
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _t_sf2(mid, df) > tail:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _holm(pvals: dict, alpha: float = 0.05) -> dict:
    """Holm-Bonferroni step-down: shape -> significant (family-wise error <= alpha)."""
    order = sorted(pvals, key=lambda k: pvals[k])
    m, sig, stop = len(order), {}, False
    for i, k in enumerate(order):
        if not stop and pvals[k] <= alpha / (m - i):
            sig[k] = True
        else:
            stop = True
            sig[k] = False
    return sig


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
    per, pvals = {}, {}
    for s in shapes:
        rs = [b[s] for b in blocks if s in b]
        l2 = [math.log(r) for r in rs]
        a, b_ = _ci(l2, boot, rng, stat=st.mean)
        g = math.exp(st.mean(l2))
        n = len(l2)
        if n >= 2:
            sd = st.stdev(l2)
            m = st.mean(l2)
            pvals[s] = (0.0 if m != 0 else 1.0) if sd == 0 else _t_sf2(m / (sd / math.sqrt(n)), n - 1)
        else:
            pvals[s] = 1.0
        per[s] = {"ratio": g, "ci": (math.exp(a), math.exp(b_)), "n": n, "p": pvals[s],
                  "verdict_raw": verdict(g, (math.exp(a), math.exp(b_)), n)}
    sig = _holm(pvals) if pvals else {}
    for s, v in per.items():
        if v["n"] < 3:
            v["verdict"] = "INSUFFICIENT (need >= 3 independent blocks)"
        elif sig.get(s) and abs(1 - v["ratio"]) > aa_band:
            v["verdict"] = "REAL WIN" if v["ratio"] < 1 else "REAL LOSS"
        else:
            v["verdict"] = "NOISE"
    res["shapes"] = per
    res["per_shape_rule"] = f"Holm-Bonferroni over {len(per)} shapes, family-wise 5 %, plus |effect| > A/A band"
    res["regressions"] = [s for s, v in per.items() if v["verdict"] == "REAL LOSS"]
    res["regressions_raw"] = [s for s, v in per.items() if v["verdict_raw"] == "REAL LOSS"]
    return res


def report(res: dict) -> str:
    L = [f"blocks {res['n_blocks']}  geomean B/A {res['geo']:.4f}  95% CI [{res['ci'][0]:.4f}, {res['ci'][1]:.4f}]"
         f"  A/A band ±{100 * res['aa_band']:.2f}%" + (f" (A/A geo {res['aa']['geo']:.4f}, {res['aa']['n_blocks']} blocks)" if "aa" in res else "  (no A/A control!)"),
         f"VERDICT: {res['verdict']}" + (f"  — but REAL regressions on: {', '.join(res['regressions'])}" if res["regressions"] else "")]
    L.append(f"per shape: {res.get('per_shape_rule', '')}  (raw = uncorrected 95 %, for reference only)")
    for s, v in res["shapes"].items():
        raw = "" if v.get("verdict_raw") == v["verdict"] else f"   (raw: {v.get('verdict_raw')})"
        L.append(f"  {s:<40} {v['ratio']:.4f} [{v['ci'][0]:.4f}, {v['ci'][1]:.4f}]  p={v.get('p', float('nan')):.2g}  "
                 f"{v['verdict']}{raw}")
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

    # t distribution against textbook values (two-sided 95 %: df 5 -> 2.5706, df 10 -> 2.2281)
    for df, want in ((5, 2.5706), (10, 2.2281), (3, 3.1824)):
        got = _t_ppf(0.975, df)
        print(f"t_975(df={df}) = {got:.4f} (want {want})")
        ok &= abs(got - want) < 2e-3

    # per-shape false alarms with 12 shapes and NO real effect: raw (uncorrected) vs Holm-corrected
    shapes12 = tuple(f"s{i}" for i in range(12))
    sims, fp_raw, fp_cor = 60, 0, 0
    for _ in range(sims):
        r = analyse({"blocks": mk(1.0, 6, reps=24, shapes=shapes12), "aa": {"blocks": mk(1.0, 6, reps=24, shapes=shapes12)}},
                    boot=300)
        fp_raw += any(v["verdict_raw"].startswith("REAL") for v in r["shapes"].values())
        fp_cor += any(v["verdict"].startswith("REAL") for v in r["shapes"].values())
    print(f"null, 12 shapes x {sims} A/Bs: >=1 per-shape REAL verdict raw {fp_raw}/{sims}, corrected {fp_cor}/{sims}")
    ok &= fp_cor <= 0.12 * sims

    # power: one shape really 3 % slower, the rest unchanged -> the corrected test must still catch it
    def mk_one(eff, nblk, reps=24):
        blocks = []
        for _ in range(nblk):
            proc = rng.gauss(0, 0.01)
            blk = {}
            for s in shapes12:
                base = 100 * (1 + rng.gauss(0, 0.005))
                e = eff if s == "s0" else 1.0
                A = [base * (1 + proc + rng.gauss(0, 0.02)) for _ in range(reps)]
                B = [base * (1 + proc + rng.gauss(0, 0.004)) * e * (1 + rng.gauss(0, 0.02)) for _ in range(reps)]
                blk[s] = {"A": A, "B": B}
            blocks.append(blk)
        return blocks

    hit = 0
    for _ in range(20):
        r = analyse({"blocks": mk_one(1.03, 6), "aa": {"blocks": mk(1.0, 6, reps=24, shapes=shapes12)}}, boot=300)
        hit += r["shapes"]["s0"]["verdict"] == "REAL LOSS"
    print(f"power: a 3 % loss on one of 12 shapes flagged {hit}/20 (corrected)")
    ok &= hit >= 16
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
