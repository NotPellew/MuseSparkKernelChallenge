#!/usr/bin/env python3
"""XP2 v2 nsys pass post-processor (CPU only). A separate profiled pass, never a timing source for the verdict.

  python3 xp2_nsys_report.py RESULTS_DIR   needs nsys_cuda_gpu_trace.csv (nsys stats --report cuda_gpu_trace --format csv; graph nodes visible via
                                           --cuda-graph-trace=node) and nsys_schedule.json (written by the profiled process, carries its loaded-.so md5)
Writes nsys_kernels.json, nsys_table.md (per op: execution, flush, wait before, wait after) and nsys_lanes.svg (one lane per ACTUAL stream id found in the trace,
boxes sized by measured time, waits are gaps). Wait REASONS are INFERRED labels, not measured.
STRICT: every trace row must have a finite positive duration and a finite start; the pair_kernel launches in start order must equal the schedule EXACTLY (count and
arm sequence, 6 reps x 32 cells expected by the analyzer); all pair kernels and the kernels flushing before them sit on ONE stream id; every pair kernel is preceded by
at least one non-pair kernel on that stream whose summed duration is >= MIN_FLUSH_US (a 256 MB read cannot be faster). Violations are listed in trace_errors and the
sequence check FAILs; the analyzer then reports INVALID.
"""
from __future__ import annotations

import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

NAME_M = re.compile(r"pair_kernel(?:ILi(\d+)ELi(\d+)ELi(\d+)E|<\s*(\d+),\s*(\d+),\s*(\d+)\s*>)")
MIN_FLUSH_US = 30.0


def aname(nb, g, t):
    return f"NB{nb}_G{g}" + ("_twin" if t else "")


def read_trace(path: Path):
    text = path.read_text()
    start = text.index('"Start (ns)"') if '"Start (ns)"' in text else text.index("Start (ns)")
    rows, errs = [], []
    for k, r in enumerate(csv.DictReader(text[start:].splitlines())):
        try:
            s, d = float(r["Start (ns)"]), float(r["Duration (ns)"])
        except (KeyError, ValueError):
            errs.append(f"row {k}: unreadable start/duration")
            continue
        if not (math.isfinite(s) and math.isfinite(d) and d > 0):
            errs.append(f"row {k}: non-finite/non-positive start {s} or duration {d}")
            continue
        rows.append({"start": s, "dur": d, "name": r.get("Name", ""), "strm": (r.get("Strm") or r.get("Stream") or "").strip()})
    rows.sort(key=lambda r: r["start"])
    return rows, errs


def main():
    res = Path(sys.argv[1])
    sj = json.loads((res / "nsys_schedule.json").read_text())
    sched = sj["events"]
    tr, errs = read_trace(res / "nsys_cuda_gpu_trace.csv")
    seq, prev_end_idx = [], -1
    for i, r in enumerate(tr):
        m = NAME_M.search(r["name"])
        if not m:
            continue
        g = [int(x) for x in m.groups() if x is not None]
        between = [x for x in tr[prev_end_idx + 1:i] if x["strm"] == r["strm"]]
        fl = sum(x["dur"] for x in between) / 1e3
        last = between[-1] if between else None
        nxt = tr[i + 1] if i + 1 < len(tr) else None
        if not between or fl < MIN_FLUSH_US:
            errs.append(f"pair kernel #{len(seq)} ({aname(*g)}): preceding same-stream work {fl:.1f} us < {MIN_FLUSH_US} us (no cold-L2 flush before it)")
        seq.append({"arm": aname(*g), "idx": i, "start": r["start"], "dur_us": r["dur"] / 1e3, "strm": r["strm"], "flush_us": fl if between else None,
                    "wait_before_us": (r["start"] - (last["start"] + last["dur"])) / 1e3 if last else None,
                    "wait_after_us": (nxt["start"] - (r["start"] + r["dur"])) / 1e3 if nxt else None})
        prev_end_idx = i
    if len({s["strm"] for s in seq}) > 1:
        errs.append(f"pair kernels on several streams: {sorted({s['strm'] for s in seq})}")
    ok = len(seq) == len(sched) and all(a["arm"] == b["arm"] for a, b in zip(seq, sched)) and not errs
    out = {"sequence_check": "PASS" if ok else f"FAIL: {len(seq)} pair kernels in trace vs {len(sched)} scheduled; {len(errs)} trace errors",
           "trace_errors": errs[:20], "so_md5": sj.get("so_md5"), "cells": {}}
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
         "flush = summed duration of the non-pair kernels on the same stream between two pair kernels (the cold-L2 reduction); wait before = gap from the end of the last such kernel to "
         "the pair kernel's start; wait after = gap to the next row. Reasons are INFERRED (graph launch latency after a flush; nothing else is queued).", "",
         "| cell / arm | n | kernel us (med) | flush us | wait before us | wait after us |", "|---|---|---|---|---|---|"]
    for k, c in sorted(out["cells"].items()):
        L.append(f"| {k} | {c['n']} | {c['kernel_us_med']} | {c['flush_us_med']} | {c['wait_before_us_med']} | {c['wait_after_us_med']} |")
    (res / "nsys_table.md").write_text("\n".join(L) + "\n")
    if ok:
        want = [("NB1/long/NB1_G1", None), ("NB1/long/NB1_G2", None)]
        first = {}
        for s, e in zip(seq, sched):
            first.setdefault(f"NB{e['nb']}/{e['shape']}/{e['arm']}", s)
        sel = [first[k] for k, _ in want if k in first]
        if sel:
            t0 = min(tr[s["idx"] - 1]["start"] for s in sel)
            t1 = max(tr[s["idx"]]["start"] + tr[s["idx"]]["dur"] for s in sel) + 20e3
            rows = [r for r in tr if r["start"] + r["dur"] >= t0 and r["start"] <= t1]
            streams = sorted({r["strm"] for r in rows})
            W = 900.0
            sc = W / (t1 - t0)
            svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(W) + 80}" height="{50 + 40 * len(streams)}">',
                   '<text x="5" y="14" font-size="11">XP2 ACTUAL stream lanes (first NB1/long replay of G1 and G2, nsys trace): boxes sized by measured time; gaps are waits (reasons inferred)</text>']
            for li, st in enumerate(streams):
                y = 30 + 40 * li
                svg.append(f'<text x="2" y="{y + 18}" font-size="9">stream {st}</text>')
                for r in rows:
                    if r["strm"] != st:
                        continue
                    x = 60 + (max(r["start"], t0) - t0) * sc
                    w = max(1.0, (min(r["start"] + r["dur"], t1) - max(r["start"], t0)) * sc)
                    pair = NAME_M.search(r["name"])
                    svg.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="28" fill="{"#fdae6b" if pair else "#9ecae1"}" stroke="#888"/>')
                    svg.append(f'<text x="{x + 2:.1f}" y="{y + 18}" font-size="8">{"pair" if pair else "flush/other"} {r["dur"] / 1e3:.1f}us</text>')
            svg.append("</svg>")
            (res / "nsys_lanes.svg").write_text("\n".join(svg))
    print(f"XP2 NSYS REPORT {out['sequence_check']} cells={len(out['cells'])}")
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
