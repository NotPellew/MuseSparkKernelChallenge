#!/usr/bin/env python3
"""XP3 nsys pass post-processor (separate profiled pass, both arms interleaved; never a verdict input).
  python3 xp3_nsys_report.py RESULTS_DIR   needs nsys_cuda_gpu_trace.csv + nsys_schedule.json
All stream kernels are the SAME pinned XP1 reader (U4 N0 MIX0), so arms are told apart only by schedule order; the stream-kernel
count and kernel identity are checked against the schedule. Writes nsys_kernels.json, nsys_table.md (kernel us, flush us, wait before,
x uncompressed floor, compressible/ordinary ratio)."""
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "xp1_alu_headroom"))
import xp1_nsys_report as n1  # noqa: E402  (pinned, unedited: read_trace, NAME_M)

res = Path(sys.argv[1])
sched = json.loads((res / "nsys_schedule.json").read_text())["events"]
tr = n1.read_trace(res / "nsys_cuda_gpu_trace.csv")
seq = []
for i, r in enumerate(tr):
    m = n1.NAME_M.search(r["name"])
    if not m:
        continue
    g = tuple(int(x) for x in m.groups() if x is not None)
    j = i - 1
    while j >= 0 and n1.NAME_M.search(tr[j]["name"]):
        j -= 1
    b = tr[j] if j >= 0 else None
    seq.append({"id": g, "dur_us": r["dur"] / 1e3, "flush_us": b["dur"] / 1e3 if b else None,
                "wait_us": (r["start"] - (b["start"] + b["dur"])) / 1e3 if b else None})
ok = len(seq) == len(sched) and all(s["id"] == (4, 0, 0, 0) for s in seq)
cells = {}
if ok:
    for s, e in zip(seq, sched):
        cells.setdefault(f"{e['dataset']}/{e['kind']}", []).append(s)
out = {"sequence_check": "PASS" if ok else f"FAIL: {len(seq)} reader kernels vs {len(sched)} scheduled (or wrong kernel)", "cells": {}}
floor_us = 67108864 / 4.8e12 * 1e6
for k, v in cells.items():
    out["cells"][k] = {"n": len(v), "kernel_us_med": round(statistics.median(x["dur_us"] for x in v), 3),
                       "flush_us_med": round(statistics.median(x["flush_us"] for x in v if x["flush_us"] is not None), 3),
                       "wait_before_us_med": round(statistics.median(x["wait_us"] for x in v if x["wait_us"] is not None), 3),
                       "x_uncompressed_floor": round(statistics.median(x["dur_us"] for x in v) / floor_us, 3)}
(res / "nsys_kernels.json").write_text(json.dumps(out, indent=1, sort_keys=True))
L = ["# XP3 nsys per-operation table (separate profiled pass; pooler-size 67 MB stream, U4 reader)", "",
     f"sequence check: **{out['sequence_check']}**", "",
     f"floor = 67,108,864 B / 4.8 TB/s = {floor_us:.2f} us (UNCOMPRESSED bytes). A compressible arm below it is INFERRED fewer physical bytes, not a measured ratio. "
     "Wait reasons are INFERRED (graph launch after the flush kernel).", "",
     "| dataset/alloc | n | kernel us | flush us | wait before us | x floor |", "|---|---|---|---|---|---|"]
for k, c in sorted(out["cells"].items()):
    L.append(f"| {k} | {c['n']} | {c['kernel_us_med']} | {c['flush_us_med']} | {c['wait_before_us_med']} | {c['x_uncompressed_floor']} |")
for ds in ("zeros", "judge_bf16"):
    a, b = out["cells"].get(f"{ds}/O1"), out["cells"].get(f"{ds}/C")
    if a and b:
        L.append(f"\n{ds}: kernel C/O1 = {b['kernel_us_med'] / a['kernel_us_med']:.3f}")
(res / "nsys_table.md").write_text("\n".join(L) + "\n")
print(f"XP3 NSYS REPORT {out['sequence_check']} cells={len(out['cells'])}")
sys.exit(0 if ok else 3)
