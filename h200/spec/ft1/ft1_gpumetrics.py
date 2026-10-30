"""FT-1 P2b (CPU): nsys --gpu-metrics-devices samples (DRAM bandwidth / SM active / issue / tensor over time) binned per
kernel of every replay, from the nsys sqlite export (UNTESTED on real gpu-metrics data: the PC cannot sample; P0 saves
a small sqlite of the box's schema first, h200/results/ft1/p0/gm_probe.sqlite).

Schema (nsys 2024-2025): GPU_METRICS(timestamp, typeId, metricId, value) + TARGET_INFO_GPU_METRICS(typeId, metricId,
metricName, ...). Metric names differ across versions, so they are matched by substring (METRICS below). A sample at
time t covers [t - period, t]; it is credited to a kernel when t falls inside [start, end + period / 2]. In-context and
sampled: 10-20 us kernels get 1-2 samples per replay at 100 kHz, hence the medians over >= 20 replays. Not timing.
"""
from __future__ import annotations

import bisect
import sqlite3
import statistics as st

METRICS = {"dram_rd_pct": "DRAM Read", "dram_wr_pct": "DRAM Write", "sm_active_pct": "SMs Active",
           "sm_issue_pct": "SM Issue", "tensor_pct": "Tensor Active", "warps_pct": "Warps in Flight"}


def load(path):
    """-> ({short: [(t, v)] sorted}, names found)"""
    con = sqlite3.connect(path)
    tabs = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "GPU_METRICS" not in tabs or "TARGET_INFO_GPU_METRICS" not in tabs:
        con.close()
        return {}, sorted(tabs)
    names = {}
    cur = con.execute("SELECT * FROM TARGET_INFO_GPU_METRICS")
    cols = [d[0] for d in cur.description]
    for row in cur.fetchall():
        r = dict(zip(cols, row))
        names[(r.get("typeId"), r.get("metricId"))] = r.get("metricName", "")
    series = {k: [] for k in METRICS}
    for t, ty, mid, v in con.execute("SELECT timestamp, typeId, metricId, value FROM GPU_METRICS"):
        nm = names.get((ty, mid), "")
        for k, sub in METRICS.items():
            if sub.lower() in nm.lower():
                series[k].append((int(t), float(v)))
    con.close()
    for k in series:
        series[k].sort()
    return {k: v for k, v in series.items() if v}, sorted(set(names.values()))


def per_kernel(series: dict, reps_abs: list[list[tuple]], period_ns: float) -> list[dict]:
    """reps_abs: replays as [(start_ns, end_ns, name, gx)] in ABSOLUTE trace time (same kernel sequence) ->
    per position {metric: median of the samples credited to it, 'n': samples}"""
    if not reps_abs:
        return []
    out = []
    ts = {k: [x[0] for x in v] for k, v in series.items()}
    for i in range(len(reps_abs[0])):
        d = {"pos": i, "name": reps_abs[0][i][2]}
        for k, v in series.items():
            vals = []
            for rp in reps_abs:
                s, e = rp[i][0], rp[i][1] + period_ns / 2
                a, b = bisect.bisect_left(ts[k], s), bisect.bisect_right(ts[k], e)
                vals += [x[1] for x in v[a:b]]
            d[k] = st.median(vals) if vals else None
            d["n"] = max(d.get("n", 0), len(vals))
        out.append(d)
    return out
