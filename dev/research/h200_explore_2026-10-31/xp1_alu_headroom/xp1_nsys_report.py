#!/usr/bin/env python3
"""XP1 nsys pass post-processor (CPU only). Separate profiled pass, never a timing source for the verdict.

  python3 xp1_nsys_report.py RESULTS_DIR      needs nsys_cuda_gpu_trace.csv (nsys stats --report cuda_gpu_trace --format csv,
                                              graph nodes visible via --cuda-graph-trace=node) and nsys_schedule.json
Writes nsys_kernels.json, nsys_table.md (per-op: execution, wait before, wait after, x floor), nsys_lanes.svg (one lane per
engine row: flush kernel, wait, stream kernel; boxes sized by measured time). Wait REASONS are INFERRED labels, not measured.
Sequence check: the alu_stream kernels in start order must equal the schedule exactly, else the table is marked INVALID.
"""
from __future__ import annotations

import csv
import json
import re
import statistics
import sys
from pathlib import Path

FLOOR_BPS = 4.8e12
NAME_M = re.compile(r"alu_stream(?:ILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E|<\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\s*>)")


def aname(u, n, m, t):
    return f"U{u}_N{n}_M{m}" + ("_twin" if t else "")


def read_trace(path: Path):
    rows = []
    with open(path, newline="") as f:
        text = f.read()
    # nsys prefixes some banner lines before the CSV header
    start = text.index('"Start (ns)"') if '"Start (ns)"' in text else text.index("Start (ns)")
    rd = csv.DictReader(text[start:].splitlines())
    for r in rd:
        try:
            s, d = float(r["Start (ns)"]), float(r["Duration (ns)"])
        except (KeyError, ValueError):
            continue
        rows.append({"start": s, "dur": d, "name": r.get("Name", "")})
    rows.sort(key=lambda r: r["start"])
    return rows


def main():
    res = Path(sys.argv[1])
    sched = json.loads((res / "nsys_schedule.json").read_text())["events"]
    tr = read_trace(res / "nsys_cuda_gpu_trace.csv")
    seq, prev_end = [], None
    for i, r in enumerate(tr):
        m = NAME_M.search(r["name"])
        if not m:
            continue
        g = [int(x) for x in m.groups() if x is not None]
        # nearest earlier non-stream kernel = the flush that preceded this replay (gap = wait before)
        j = i - 1
        while j >= 0 and NAME_M.search(tr[j]["name"]):
            j -= 1
        before = tr[j] if j >= 0 else None
        nxt = tr[i + 1] if i + 1 < len(tr) else None
        seq.append({"arm": aname(*g), "start": r["start"], "dur_us": r["dur"] / 1e3,
                    "wait_before_us": (r["start"] - (before["start"] + before["dur"])) / 1e3 if before else None,
                    "flush_us": before["dur"] / 1e3 if before else None,
                    "wait_after_us": (nxt["start"] - (r["start"] + r["dur"])) / 1e3 if nxt else None})
    ok = len(seq) == len(sched) and all(a["arm"] == b["arm"] for a, b in zip(seq, sched))
    out = {"sequence_check": "PASS" if ok else f"FAIL: {len(seq)} stream kernels in trace vs {len(sched)} scheduled", "cells": {}}
    if ok:
        agg = {}
        for s, e in zip(seq, sched):
            agg.setdefault((e["size"], e["arm"], e["bytes"]), []).append(s)
        for (size, arm, nb), v in agg.items():
            floor_us = nb / FLOOR_BPS * 1e6
            dur = statistics.median(x["dur_us"] for x in v)
            out["cells"][f"{size}/{arm}"] = {
                "n": len(v), "kernel_us_med": round(dur, 3), "floor_us": round(floor_us, 3), "x_floor": round(dur / floor_us, 3),
                "wait_before_us_med": round(statistics.median(x["wait_before_us"] for x in v if x["wait_before_us"] is not None), 3),
                "flush_us_med": round(statistics.median(x["flush_us"] for x in v if x["flush_us"] is not None), 3)}
    (res / "nsys_kernels.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    L = ["# XP1 nsys per-operation table (separate profiled pass; MEASURED kernel durations from nsys, not clean timing)", "",
         f"sequence check: **{out['sequence_check']}**", "",
         "wait-before = gap between the end of the preceding cold-L2 flush kernel and the start of the stream kernel. "
         "Reason is INFERRED (graph-launch latency after the flush; no other work is queued).", "",
         "| size / arm | n | kernel us (med) | floor us (4.8 TB/s) | x floor | flush us | wait before us |", "|---|---|---|---|---|---|---|"]
    for k, c in sorted(out["cells"].items()):
        L.append(f"| {k} | {c['n']} | {c['kernel_us_med']} | {c['floor_us']} | {c['x_floor']} | {c['flush_us_med']} | {c['wait_before_us_med']} |")
    (res / "nsys_table.md").write_text("\n".join(L) + "\n")
    # lane diagram: first scheduled cell of the largest size, boxes sized by measured time
    if ok and seq:
        i0 = max(range(len(sched)), key=lambda i: (sched[i]["bytes"], -i))
        s0 = seq[i0]
        fl, gap, kd = s0["flush_us"] or 0, s0["wait_before_us"] or 0, s0["dur_us"]
        tot = fl + gap + kd
        W = 900.0
        sc = W / tot if tot else 1.0
        x1, x2 = fl * sc, (fl + gap) * sc
        svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(W) + 60}" height="120">',
               f'<text x="5" y="14" font-size="11">XP1 lane (stream 0), {sched[i0]["size"]} {sched[i0]["arm"]}: boxes sized by nsys-measured time; wait is a gap</text>',
               f'<rect x="30" y="30" width="{x1:.1f}" height="30" fill="#9ecae1"/><text x="34" y="50" font-size="10">flush {fl:.1f} us</text>',
               f'<rect x="{30 + x2:.1f}" y="30" width="{kd * sc:.1f}" height="30" fill="#fdae6b"/>'
               f'<text x="{34 + x2:.1f}" y="50" font-size="10">{sched[i0]["arm"]} {kd:.1f} us</text>',
               f'<text x="{30 + x1:.1f}" y="80" font-size="10">wait {gap:.2f} us (graph launch after flush, inferred)</text>', '</svg>']
        (res / "nsys_lanes.svg").write_text("\n".join(svg))
    print(f"XP1 NSYS REPORT {out['sequence_check']} cells={len(out['cells'])}")
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
