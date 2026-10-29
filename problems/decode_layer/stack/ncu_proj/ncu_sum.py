#!/usr/bin/env python3
"""Per-kernel table of the metrics pass: ncu raw CSV (`--page raw --csv --print-units base`) + drv.py's order.json.

  python3 ncu_sum.py <metrics.csv> <order.json> [--out table.csv] [--nsys sk2_durations.csv]

Splits the export at every marker row (spin_kernel = one eager kernel_fn call), names the sk2 instances of a call by
launch order (4 per call -> qkv, o, pr, un; otherwise sk2#k) and prints per shape x kernel the MEDIAN over the calls:
duration, DRAM read MB / TB/s / % of peak, issue active %, achieved occupancy %, SM active cycles avg / max / min,
imbalance = 1 - avg/max and the tail cost dur x (1 - avg/max) (DERIVED), the top 5 warp stalls (cycles per issued
instruction) and their sum. Fails (exit 1) if the call count differs from order.json or a call has no sk2 row.
--nsys (run_nsys.sh's graph-replay durations): adds nsys_us / nsys_exp_us / ratio = ncu dur / nsys dur and
xcheck = DIFF>15% when |ratio - 1| > 0.15 (KernelLab 29zo: trust the stall % only where it says ok).
"""
from __future__ import annotations

import csv
import json
import re
import statistics
import sys

STALL_RX = re.compile(r"smsp__average_warps_issue_stalled_(\w+?)_per_issue_active\.ratio")


def f(v):
    try:
        return float(str(v).replace(",", ""))
    except (TypeError, ValueError):
        return None


def main():
    a = sys.argv[1:]
    out = a[a.index("--out") + 1] if "--out" in a else None
    nsys = {}
    if "--nsys" in a:
        try:
            for r in csv.DictReader(open(a[a.index("--nsys") + 1])):
                nsys[(r["tag"], r["kernel"])] = (f(r["nsys_dur_us"]), f(r["nsys_exposed_us"]))
        except OSError:
            print("NOTE: no nsys table: the ncu / nsys cross-check is skipped (rerun ncu_sum.py --nsys at home)")
    rows = [r for r in csv.reader(open(a[0], errors="replace")) if r]
    order = json.load(open(a[1]))
    h = next(i for i, r in enumerate(rows) if r and r[0] == "ID")
    head = rows[h]
    body = [dict(zip(head, r)) for r in rows[h + 1:] if r[0] and r[0][0].isdigit()]
    calls, cur = [], None
    for d in body:
        name = d.get("Kernel Name", "")
        if "spin_kernel" in name:
            cur = []
            calls.append(cur)
        elif "sk2_kernel" in name and cur is not None:
            cur.append(d)
    if len(calls) != len(order):
        print(f"NCU_SUM FAIL: {len(calls)} marked calls in the export, order.json has {len(order)}")
        sys.exit(1)
    if any(not c for c in calls):
        print("NCU_SUM FAIL: a call has no sk2_kernel row")
        sys.exit(1)
    groups = {}
    for o, c in zip(order, calls):
        names = ["qkv", "o", "pr", "un"] if len(c) == 4 else [f"sk2#{k}" for k in range(len(c))]
        for role, d in zip(names, c):
            groups.setdefault((o["tag"], role), []).append(d)
    cols = ["tag", "kernel", "n", "grid", "block", "regs", "dur_us", "dram_rd_mb", "dram_tbps", "dram_pct", "issue_pct",
            "occ_pct", "cyc_avg", "cyc_max", "cyc_min", "imb_pct", "tail_us", "stall_sum", "top_stalls", "nsys_us",
            "nsys_exp_us", "ratio", "xcheck"]
    table = []
    for (tag, role), ds in groups.items():
        def med(k):
            v = [x for x in (f(d.get(k)) for d in ds) if x is not None]
            return statistics.median(v) if v else None
        dur = med("gpu__time_duration.sum")
        rd = med("dram__bytes_read.sum")
        ca, cm, cn = med("sm__cycles_active.avg"), med("sm__cycles_active.max"), med("sm__cycles_active.min")
        stalls = {}
        for k in head:
            m = STALL_RX.fullmatch(k)
            if m and m.group(1) != "selected":
                v = med(k)
                if v is not None:
                    stalls[m.group(1)] = v
        top = sorted(stalls.items(), key=lambda kv: -kv[1])[:5]
        imb = (1 - ca / cm) if ca and cm else None
        nd, ne = nsys.get((tag, role), (None, None))
        ratio = dur / 1e3 / nd if dur and nd else None
        table.append({
            "tag": tag, "kernel": role, "n": len(ds), "grid": ds[0].get("launch__grid_size", ""),
            "block": ds[0].get("launch__block_size", ""), "regs": ds[0].get("launch__registers_per_thread", ""),
            "dur_us": dur / 1e3 if dur else None, "dram_rd_mb": rd / 2**20 if rd else None,
            "dram_tbps": rd / dur / 1e3 if rd and dur else None,
            "dram_pct": med("dram__throughput.avg.pct_of_peak_sustained_elapsed"),
            "issue_pct": med("smsp__issue_active.avg.pct_of_peak_sustained_active"),
            "occ_pct": med("sm__warps_active.avg.pct_of_peak_sustained_active"),
            "cyc_avg": ca, "cyc_max": cm, "cyc_min": cn, "imb_pct": 100 * imb if imb is not None else None,
            "tail_us": dur / 1e3 * imb if dur and imb is not None else None,
            "stall_sum": sum(stalls.values()) if stalls else None,
            "top_stalls": " ".join(f"{k}:{v:.2f}" for k, v in top), "nsys_us": nd, "nsys_exp_us": ne,
            "ratio": ratio, "xcheck": "" if ratio is None else ("DIFF>15%" if abs(ratio - 1) > 0.15 else "ok")})

    def fmt(v):
        return f"{v:.2f}" if isinstance(v, float) else str(v)
    print(" | ".join(cols))
    for t in table:
        print(" | ".join(fmt(t[c]) for c in cols))
    if out:
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(table)
    nx = [t for t in table if t["xcheck"]]
    if nx:
        print(f"XCHECK {sum(t['xcheck'] == 'ok' for t in nx)}/{len(nx)} rows within 15 % of nsys; flagged: "
              + (" ".join(f"{t['tag']}.{t['kernel']}" for t in nx if t["xcheck"] != "ok") or "none"))
    print(f"NCU_SUM OK {len(calls)} calls, {len(table)} shape x kernel rows")


if __name__ == "__main__":
    main()
