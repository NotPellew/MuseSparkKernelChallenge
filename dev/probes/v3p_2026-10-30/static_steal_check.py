#!/usr/bin/env python3
"""Static steal-order check (pre-registered in STATIC_STEAL_CHECK.md before the data was read; T3 + KernelLab 30x).
Reads h200/results/v3p_2026-10-30/v3p_cta_h200_p{1,2}.npz, arm V3s (the fp_stream baseline, stamped), bs8 and bs16.
Per CTA and replay: busy = exit (slot 5) - start (slot 0), in us.
  - Spearman rank correlation of busy across replay pairs (all pairs; median), per bs and process
  - last-5 % recurrence: fraction of replays in which a CTA is among the slowest 5 % by busy (max; share of CTAs > 15 %)
  - Spearman of busy (median over replays) vs the CTA's assigned unit count is NOT possible from the npz (per-CTA
    unit lists are not saved); the trace stats show the counts are near-uniform (bs8 28-30, bs16 87-89 units)
  - reachable gain = exit_max - mean exit - one tile; one tile = median CTA busy / median units per CTA
Decision (pre-registered): PASS if Spearman >= 0.5 AND last-5 % recurrence >= 15 % for the worst CTAs, in both processes,
at bs8 or bs16; PARK if Spearman < 0.2 at both bs; else INCONCLUSIVE.
Usage: static_steal_check.py [results_dir]"""
import json
import os
import sys

import numpy as np

R = sys.argv[1] if len(sys.argv) > 1 else "h200/results/v3p_2026-10-30"
SLOTS = (0, 5, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 21, 22, 23, 24, 25, 26)
I_START, I_EXIT = SLOTS.index(0), SLOTS.index(5)
UNITS_MED = {"bs8": 29.0, "bs16": 87.0}   # v3p_h200_p*.json stats units_per_cta_min_med_max (median)


def ranks(a):
    """average ranks along the last axis (ties averaged)"""
    order = np.argsort(a, axis=-1, kind="stable")
    r = np.empty_like(order, dtype=np.float64)
    n = a.shape[-1]
    np.put_along_axis(r, order, np.arange(n, dtype=np.float64)[None, :].repeat(a.shape[0], 0), axis=-1)
    out = np.empty_like(r)
    for i in range(a.shape[0]):   # average ties
        v = a[i]
        _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
        s = np.zeros(len(cnt))
        np.add.at(s, inv, r[i])
        out[i] = (s / cnt)[inv]
    return out


def analyse(h, bs):
    st, ex = h[:, :, I_START].astype(np.float64), h[:, :, I_EXIT].astype(np.float64)
    ok = (st > 0) & (ex > 0)
    good = ok.all(axis=1)
    st, ex = st[good], ex[good]
    busy = (ex - st) / 1000.0                                   # us, per replay x CTA
    t0 = st.min(axis=1, keepdims=True)
    exit_rel = (ex - t0) / 1000.0
    rk = ranks(busy)
    rc = rk - rk.mean(axis=1, keepdims=True)
    cov = rc @ rc.T
    d = np.sqrt(np.diag(cov))
    corr = cov / np.outer(d, d)
    iu = np.triu_indices(len(corr), 1)
    sp = corr[iu]
    n_slow = max(1, int(round(0.05 * busy.shape[1])))
    slow = np.argsort(-busy, axis=1)[:, :n_slow]
    rec = np.zeros(busy.shape[1])
    for row in slow:
        rec[row] += 1
    rec /= busy.shape[0]
    tile = float(np.median(busy)) / UNITS_MED[bs]
    tail = float(np.median(exit_rel.max(axis=1) - exit_rel.mean(axis=1)))
    return {"replays": int(busy.shape[0]), "ctas": int(busy.shape[1]),
            "spearman_median": round(float(np.median(sp)), 3), "spearman_p10_p90": [round(float(np.percentile(sp, 10)), 3), round(float(np.percentile(sp, 90)), 3)],
            "slow5_n": n_slow, "recurrence_max": round(float(rec.max()), 3), "share_ctas_rec_gt_15pct": round(float((rec > 0.15).mean()), 3),
            "top5_recurrence": [round(float(x), 3) for x in np.sort(rec)[::-1][:5]],
            "busy_median_us": round(float(np.median(busy)), 3), "busy_cta_spread_us_median": round(float(np.median(busy.max(1) - busy.min(1))), 3),
            "tail_exitmax_minus_mean_us": round(tail, 3), "one_tile_us": round(tile, 3), "reachable_gain_us": round(tail - tile, 3)}


def main():
    res = {}
    for p in (1, 2):
        z = np.load(os.path.join(R, f"v3p_cta_h200_p{p}.npz"))
        for bs in ("bs8", "bs16"):
            res[f"p{p}_{bs}"] = analyse(z[f"V3s_{bs}"], bs)
    for k, v in res.items():
        print(f"STEAL_CHECK {k}: " + json.dumps(v))
    verdict = {}
    for bs in ("bs8", "bs16"):
        a, b = res[f"p1_{bs}"], res[f"p2_{bs}"]
        if all(x["spearman_median"] >= 0.5 and x["recurrence_max"] >= 0.15 for x in (a, b)):
            verdict[bs] = "PASS"
        elif all(x["spearman_median"] < 0.2 for x in (a, b)):
            verdict[bs] = "PARK"
        else:
            verdict[bs] = "INCONCLUSIVE"
    overall = "PASS" if "PASS" in verdict.values() else "PARK" if all(v == "PARK" for v in verdict.values()) else "INCONCLUSIVE"
    print("STEAL_CHECK_VERDICT " + overall + " " + json.dumps(verdict))


if __name__ == "__main__":
    main()
