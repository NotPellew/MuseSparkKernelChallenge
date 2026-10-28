#!/usr/bin/env python3
"""Fold several judge_replica runs into one A/B table: per scored shape, median ours_us per side and the B/A ratio.

usage: compare_runs.py DIR PATTERN_A PATTERN_B [--min-us X]
  DIR holds the --json outputs, e.g. r_130_1.json r_130_2.json r_134_1.json r_134_2.json
  PATTERN_A / PATTERN_B are glob fragments picking a side ('130' / '134').
Prints one row per shape (median over blocks, plus each block's value so a noisy block is visible) and the geomean
of B/A over shapes. < 1 means B (the second side) is faster.
"""
import glob
import json
import math
import os
import statistics
import sys


def load(path):
    d = json.load(open(path))
    rows = d.get("shapes") or d.get("per_shape") or {}
    out = {}
    if isinstance(rows, dict):
        for k, v in rows.items():
            u = v.get("ours_us") if isinstance(v, dict) else None
            if u:
                out[k] = float(u)
    elif isinstance(rows, list):
        for v in rows:
            u = v.get("ours_us")
            if u and v.get("label"):
                out[v["label"]] = float(u)
    return out


def main():
    d, pa, pb = sys.argv[1], sys.argv[2], sys.argv[3]
    sideA, sideB = {}, {}
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        base = os.path.basename(f)
        rows = load(f)
        if not rows:
            print(f"  (no shapes in {base})")
            continue
        if pa in base:
            for k, v in rows.items():
                sideA.setdefault(k, []).append(v)
        elif pb in base:
            for k, v in rows.items():
                sideB.setdefault(k, []).append(v)
    keys = [k for k in sideA if k in sideB]
    if not keys:
        print("no shape measured on both sides")
        return 1
    print(f"{'shape':60s} {'A blocks':>28s} {'B blocks':>28s} {'A med':>9s} {'B med':>9s} {'B/A':>7s}")
    ratios = []
    for k in keys:
        a, b = sideA[k], sideB[k]
        ma, mb = statistics.median(a), statistics.median(b)
        r = mb / ma
        ratios.append(r)
        print(f"{k[:60]:60s} {' '.join(f'{x:8.2f}' for x in a):>28s} {' '.join(f'{x:8.2f}' for x in b):>28s} "
              f"{ma:9.2f} {mb:9.2f} {r:7.4f}")
    gm = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
    print(f"\ngeomean B/A over {len(ratios)} shapes: {gm:.4f}  (< 1: B faster;  per-shape |B/A-1| < 0.01 is noise)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
