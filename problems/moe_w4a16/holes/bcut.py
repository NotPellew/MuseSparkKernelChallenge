#!/usr/bin/env python3
"""MoE holes option 3 (CPU only): classify the WGS per-CTA B ends by where the stream-K cut falls (29c's method, extended
to phase B). Data (MEASURED, decode 0415 = hard5's WGS, same as c1b's): problems/decode_layer/moegap/results/
phase_exact.json (per CTA A_done / B_done, 5 reps, packA / packB = stage counts by n-tiles) + exact_{i}.pt (routings).
Model: jobs per local expert in EXPERT order (tot > 8 -> ceil(tot / 64) chunks of <= 64, else one job; the decode build's
order, VERIFIED below; standalone c1b puts fat chunks first); wgs_prefix / wgs_stage_at / wgs_range exact integer math; B keeps its
range order (no wgs_split reorder); a split unit is finished by the CTA holding its first stage (OKC_WGSDFIN bit 1).
VERIFIED when every CTA's modeled per-n-tile stage counts equal packA / packB.
  .venv-judge/bin/python problems/moe_w4a16/holes/bcut.py      -> results/bcut.json
"""
import json
import os
import statistics

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MG = os.path.join(HERE, "..", "..", "decode_layer", "moegap", "results")
CA = [112, 135, 140, 158, 173, 185, 200, 207]
CB = [100, 104, 115, 123, 132, 144, 156, 174]
G, FT_T, SK_T = 132, 64, 8


def jobs_of(ids, fat_first=False):
    """Job token counts in S.jC order. The decode build behind 0415 orders jobs by EXPERT (fat chunks and skinny jobs
    interleaved): that order reproduces packA / packB of all 3960 records exactly; standalone c1b's route() puts all fat
    chunks first (fat_first=True), which does NOT match these records."""
    cnt = [0] * 32
    for e in ids.flatten().tolist():
        if 0 <= e < 32:
            cnt[e] += 1
    fat, skinny, order = [], [], []
    for e in range(32):
        tot = cnt[e]
        if tot > SK_T:
            js = [min(FT_T, tot - q * FT_T) for q in range((tot + FT_T - 1) // FT_T)]
            fat += js
            order += js
        elif tot > 0:
            skinny.append(tot)
            order.append(tot)
    return fat + skinny if fat_first else order


def ranges(jc, pb):
    cost = [(CB if pb else CA)[(c + 7) // 8 - 1] for c in jc]
    sh = 8 if pb else 9
    pre, acc = [], 0
    for cs in cost:
        pre.append(acc)
        acc += cs << sh
    tot, nj = acc, len(jc)

    def stage_at(x):
        lo = max(j for j in range(nj) if pre[j] <= x)
        return (lo << sh) + (x - pre[lo]) // cost[lo]
    out = []
    for c in range(G):
        g0 = stage_at(tot * c // G)
        g1 = (nj << sh) if c == G - 1 else stage_at(tot * (c + 1) // G)
        out.append((g0, g1))
    return out


def pack(jc, g0, g1, pb):
    sh = 8 if pb else 9
    v = 0
    for gs in range(g0, g1):
        v += 1 << (8 * ((jc[gs >> sh] + 7) // 8 - 1))
    return v


def geometry(jc, g0, g1, pb):
    """lead = stages of a leading partial unit (unit started before g0), trail = stages of a trailing partial (unit runs on
    past g1), n_full = whole units, cost = modeled cost of the range, fin = this CTA finishes a split unit (B: it holds the
    unit's first stage = its trailing partial)."""
    sh = 8 if pb else 9
    lead = (16 - g0 % 16) if g0 % 16 else 0
    trail = g1 % 16 if g1 % 16 else 0
    if g0 // 16 == (g1 - 1) // 16 and (g0 % 16 or g1 % 16):  # the whole range lies inside one unit
        lead, trail = g1 - g0, 0
        if g0 % 16 == 0:
            lead, trail = 0, g1 - g0
    lead, trail = min(lead, g1 - g0), min(trail, max(0, g1 - g0 - lead))
    n_full = (g1 - g0 - lead - trail) // 16
    cost = sum((CB if pb else CA)[(jc[gs >> sh] + 7) // 8 - 1] for gs in range(g0, g1))
    return dict(lead=lead, trail=trail, n_full=n_full, cost=cost, stages=g1 - g0)


def ols(X, y):
    import numpy as np
    X = np.column_stack([np.ones(len(y))] + [np.asarray(c, float) for c in X])
    beta, *_ = np.linalg.lstsq(X, np.asarray(y, float), rcond=None)
    pred = X @ beta
    ss_res = float(((np.asarray(y) - pred) ** 2).sum())
    ss_tot = float(((np.asarray(y) - np.mean(y)) ** 2).sum())
    return beta.tolist(), 1 - ss_res / ss_tot if ss_tot else 0.0, pred


def main():
    pe = json.load(open(os.path.join(MG, "phase_exact.json")))
    recs = pe["records"]
    out = {"datasets": {}}
    for i in sorted({r["i"] for r in recs}):
        d = torch.load(os.path.join(MG, f"exact_{i}.pt"), map_location="cpu", weights_only=False)
        jc = jobs_of(d["ids"])
        T = d["ids"].shape[0]
        rA, rB = ranges(jc, 0), ranges(jc, 1)
        rows = [r for r in recs if r["i"] == i]
        reps = sorted({r["rep"] for r in rows})
        ok = all(pack(jc, *rA[r["cta"]], 0) == r["packA"] and pack(jc, *rB[r["cta"]], 1) == r["packB"] for r in rows)
        per = []
        for c in range(G):
            rr = [r for r in rows if r["cta"] == c]
            per.append(dict(cta=c, A_done=statistics.median(r["A_done_us"] for r in rr), B_done=statistics.median(r["B_done_us"] for r in rr),
                            B_us=statistics.median(r["B_us"] for r in rr), **{"A_" + k: v for k, v in geometry(jc, *rA[c], 0).items()},
                            **{"B_" + k: v for k, v in geometry(jc, *rB[c], 1).items()}))
        bmed = statistics.median(p["B_done"] for p in per)
        amed = statistics.median(p["A_done"] for p in per)
        for p in per:
            p["B_rel"] = p["B_done"] - bmed
            p["A_rel"] = p["A_done"] - amed
        # classes by B cut geometry
        cls = {}
        for p in per:
            k = ("L" if p["B_lead"] else "-") + ("T" if p["B_trail"] else "-")
            cls.setdefault(k, []).append(p)
        y = [p["B_rel"] for p in per]
        fits = {}
        fits["A_end only"] = ols([[p["A_rel"] for p in per]], y)
        fits["B geometry only"] = ols([[p["B_lead"] > 0 for p in per], [p["B_trail"] > 0 for p in per], [p["B_lead"] for p in per],
                                       [p["B_trail"] for p in per], [p["B_cost"] for p in per]], y)
        fits["A_end + B geometry"] = ols([[p["A_rel"] for p in per], [p["B_lead"] > 0 for p in per], [p["B_trail"] > 0 for p in per],
                                          [p["B_lead"] for p in per], [p["B_trail"] for p in per], [p["B_cost"] for p in per]], y)
        fits["A geometry (A_end proxy)"] = ols([[p["A_lead"] > 0 for p in per], [p["A_trail"] > 0 for p in per], [p["A_lead"] for p in per],
                                                [p["A_trail"] for p in per], [p["A_cost"] for p in per]], [p["A_rel"] for p in per])
        # residual sd per CTA across reps (random part)
        rsd = statistics.median(statistics.pstdev([r["B_done_us"] - statistics.median(q["B_done_us"] for q in rows if q["rep"] == r["rep"])
                                                   for r in rows if r["cta"] == c]) for c in range(G))
        spread = max(y)
        res = {"T": T, "jobs": len(jc), "verified": ok, "reps": len(reps), "B_spread_max_minus_med": round(spread, 2),
               "B_rel_sd": round(statistics.pstdev(y), 2), "B_rep_sd_median_cta": round(rsd, 2),
               "classes": {k: {"n": len(v), "B_rel_mean": round(statistics.mean(p["B_rel"] for p in v), 2),
                               "A_rel_mean": round(statistics.mean(p["A_rel"] for p in v), 2),
                               "B_us_mean": round(statistics.mean(p["B_us"] for p in v), 2)} for k, v in sorted(cls.items())},
               "R2": {k: round(v[1], 3) for k, v in fits.items()},
               "beta": {k: [round(b, 3) for b in v[0]] for k, v in fits.items()}}
        # what a perfect static model could remove: the spread of the fitted residual (max - median) vs today's
        import numpy as np
        resid = np.asarray(y) - fits["A_end + B geometry"][2]
        res["B_spread_if_model_removed"] = round(float(resid.max() - np.median(resid)), 2)
        resid_b = np.asarray(y) - fits["B geometry only"][2]
        res["B_spread_if_B_geometry_removed"] = round(float(resid_b.max() - np.median(resid_b)), 2)
        top = sorted(per, key=lambda p: -p["B_rel"])[:8]
        res["latest8"] = [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in p.items() if k in
                           ("cta", "B_rel", "A_rel", "B_lead", "B_trail", "B_n_full", "B_cost", "A_lead", "A_trail")} for p in top]
        out["datasets"][i] = res
        print(f"i{i} T{T} jobs {len(jc)} VERIFIED {ok} | B spread (max-med) {res['B_spread_max_minus_med']} sd {res['B_rel_sd']} "
              f"rep-sd {res['B_rep_sd_median_cta']} | R2 {res['R2']} | spread left if A_end+B geometry modeled "
              f"{res['B_spread_if_model_removed']}, if B geometry only {res['B_spread_if_B_geometry_removed']}", flush=True)
        for k, v in res["classes"].items():
            print(f"    B class {k}: n {v['n']:3d}  B_rel {v['B_rel_mean']:+6.2f}  A_rel {v['A_rel_mean']:+6.2f}  B_us {v['B_us_mean']:.2f}", flush=True)
        print("    latest 8 CTAs: " + "; ".join(f"c{p['cta']} B{p['B_rel']:+.1f} A{p['A_rel']:+.1f} BL{p['B_lead']} BT{p['B_trail']} AL{p['A_lead']} AT{p['A_trail']}"
                                           for p in res["latest8"]), flush=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "bcut.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
