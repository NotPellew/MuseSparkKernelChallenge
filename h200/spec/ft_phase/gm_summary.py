#!/usr/bin/env python3
"""nsys --gpu-metrics-devices sqlite export -> per-metric stats over the samples inside the kernel-busy window.
   python3 gm_summary.py X.sqlite [--out gm_summary.csv]
Uses the tables GPU_METRICS (timestamp, typeId, value) + TARGET_INFO_GPU_METRICS (typeId, metricName) and
CUPTI_ACTIVITY_KIND_KERNEL (start, end) for the busy window. Prints 'GM_SUMMARY NONE' when a table is missing (no
counters permission / no metrics: reported, not fatal)."""
import argparse
import csv
import sqlite3
import statistics
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sqlite")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    con = sqlite3.connect(a.sqlite)
    names = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
    if "GPU_METRICS" not in names or "TARGET_INFO_GPU_METRICS" not in names:
        print("GM_SUMMARY NONE: no GPU_METRICS table (" + ", ".join(sorted(n for n in names if "METRIC" in n.upper())) + ")")
        return 0
    mn = {r[0]: r[1] for r in con.execute("select metricId, metricName from TARGET_INFO_GPU_METRICS")} if _has(con, "TARGET_INFO_GPU_METRICS", "metricId") \
        else {r[0]: r[1] for r in con.execute("select typeId, metricName from TARGET_INFO_GPU_METRICS")}
    busy = None
    if "CUPTI_ACTIVITY_KIND_KERNEL" in names:
        busy = con.execute("select min(start), max(end) from CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
    vals = {}
    for ts, tid, v in con.execute("select timestamp, typeId, value from GPU_METRICS"):
        if busy and busy[0] is not None and not (busy[0] <= ts <= busy[1]):
            continue
        vals.setdefault(tid, []).append(v)
    rows = []
    for tid, vs in sorted(vals.items()):
        rows.append({"metric": mn.get(tid, str(tid)), "n": len(vs), "median": statistics.median(vs), "mean": statistics.fmean(vs), "max": max(vs)})
    for r in rows:
        print(f"{r['metric']:48s} n {r['n']:6d} median {r['median']:12.4g} mean {r['mean']:12.4g} max {r['max']:12.4g}")
    if a.out:
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["metric", "n", "median", "mean", "max"])
            w.writeheader()
            w.writerows(rows)
    print(f"GM_SUMMARY OK {len(rows)} metrics")
    return 0


def _has(con, table, col):
    return col in {r[1] for r in con.execute(f"pragma table_info({table})")}


if __name__ == "__main__":
    sys.exit(main())
