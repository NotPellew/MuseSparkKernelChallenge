#!/usr/bin/env python3
"""XP2 nsys pass post-processor (CPU only). A separate profiled pass, never a timing source for the verdict.

  python3 xp2_nsys_report.py RESULTS_DIR   needs nsys_cuda_gpu_trace.csv (nsys stats --report cuda_gpu_trace --format csv; graph nodes
                                           visible via --cuda-graph-trace=node) and nsys_schedule.json
Writes nsys_kernels.json, nsys_table.md (per op: execution, wait before, wait after, flush), nsys_lanes.svg (one lane per arm: flush kernel,
wait, arm kernel, wait; boxes sized by measured time). Wait REASONS are INFERRED labels, not measured.
Sequence check: the pair_kernel launches in start order must equal the schedule exactly, else the table is marked INVALID.
"""
from __future__ import annotations

import csv
import json
import re
import statistics
import sys
from pathlib import Path

NAME_M = re.compile(r"pair_kernel(?:ILi(\d+)ELi(\d+)ELi(\d+)E|<\s*(\d+),\s*(\d+),\s*(\d+)\s*>)")


def aname(nb, g, t):
    return f"NB{nb}_G{g}" + ("_twin" if t else "")


def read_trace(path: Path):
    text = path.read_text()
    start = text.index('"Start (ns)"') if '"Start (ns)"' in text else text.index("Start (ns)")
    rows = []
    for r in csv.DictReader(text[start:].splitlines()):
        try:
            rows.append({"start": float(r["Start (ns)"]), "dur": float(r["Duration (ns)"]), "name": r.get("Name", "")})
        except (KeyError, ValueError):
            continue
    rows.sort(key=lambda r: r["start"])
    return rows


def main():
    res = Path(sys.argv[1])
    sched = json.loads((res / "nsys_schedule.json").read_text())["events"]
    tr = read_trace(res / "nsys_cuda_gpu_trace.csv")
    seq = []
    for i, r in enumerate(tr):
        m = NAME_M.search(r["name"])
        if not m:
            continue
        g = [int(x) for x in m.groups() if x is not None]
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
    out = {"sequence_check": "PASS" if ok else f"FAIL: {len(seq)} pair kernels in trace vs {len(sched)} scheduled", "cells": {}}
    if ok:
        agg = {}
        for s, e in zip(seq, sched):
            agg.setdefault(f"NB{e['nb']}/{e['shape']}/{e['arm']}", []).append(s)

        def med(v, k):
            xs = [x[k] for x in v if x[k] is not None]
            return round(statistics.median(xs), 3) if xs else None
        for k, v in agg.items():
            out["cells"][k] = {"n": len(v), "kernel_us_med": med(v, "dur_us"), "wait_before_us_med": med(v, "wait_before_us"),
                               "flush_us_med": med(v, "flush_us"), "wait_after_us_med": med(v, "wait_after_us")}
    (res / "nsys_kernels.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    L = ["# XP2 nsys per-operation table (separate profiled pass; MEASURED nsys kernel durations, not the clean timing)", "",
         f"sequence check: **{out['sequence_check']}**", "",
         "wait before = gap between the end of the preceding cold-L2 flush kernel and the start of the arm kernel; wait after = gap to the next "
         "launch (the next replay's flush). Reasons are INFERRED (graph launch latency after a flush; nothing else is queued).", "",
         "| cell / arm | n | kernel us (med) | flush us | wait before us | wait after us |", "|---|---|---|---|---|---|"]
    for k, c in sorted(out["cells"].items()):
        L.append(f"| {k} | {c['n']} | {c['kernel_us_med']} | {c['flush_us_med']} | {c['wait_before_us_med']} | {c['wait_after_us_med']} |")
    (res / "nsys_table.md").write_text("\n".join(L) + "\n")
    if ok:
        pick = [(k, v) for k, v in out["cells"].items() if k.startswith("NB1/long/NB1_G") and "twin" not in k]
        W, y, svg = 900.0, 30, []
        tot = max((c["flush_us_med"] or 0) + (c["wait_before_us_med"] or 0) + c["kernel_us_med"] + (c["wait_after_us_med"] or 0)
                  for _, c in pick) if pick else 1.0
        sc = W / tot
        svg.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(W) + 60}" height="{40 + 50 * len(pick)}">')
        svg.append('<text x="5" y="14" font-size="11">XP2 stream lanes (NB1 long): flush, wait, arm kernel, wait; boxes sized by nsys-measured medians; waits are gaps (reason inferred)</text>')
        for k, c in pick:
            x = 30.0
            for label, d, col in (("flush", c["flush_us_med"] or 0, "#9ecae1"), ("wait", c["wait_before_us_med"] or 0, "#eeeeee"),
                                  (k.split("/")[-1], c["kernel_us_med"], "#fdae6b"), ("wait", c["wait_after_us_med"] or 0, "#eeeeee")):
                s = d * sc
                svg.append(f'<rect x="{x:.1f}" y="{y}" width="{max(s, 1):.1f}" height="28" fill="{col}" stroke="#888"/>')
                svg.append(f'<text x="{x + 2:.1f}" y="{y + 18}" font-size="9">{label} {d:.2f}us</text>')
                x += s
            y += 50
        svg.append("</svg>")
        (res / "nsys_lanes.svg").write_text("\n".join(svg))
    print(f"XP2 NSYS REPORT {out['sequence_check']} cells={len(out['cells'])}")
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
