#!/usr/bin/env python3
"""XP1 v3 strict trace contract (CPU only). Replaces xp1v2_nsys_report.py; same output file names so the analyzer is unchanged in shape.

  python3 xp1v3_nsys_report.py RESULTS_DIR      needs nsys_cuda_gpu_trace.csv (default `nsys stats --report cuda_gpu_trace`), profile_executed.json

The fixed per-replay operation sequence, declared BEFORE data (nothing is filtered, nothing is learned from the trace):
  1. `[CUDA memset]`   the torch global-reduction semaphore init (cudaMemsetAsync): memory-op row, empty launch dims, Bytes <= 0.001 MB, duration <= 20 us
  2. `at::native::reduce_kernel<...ReduceOp<float, ...sum_functor<float, float, float>...>>`: grid (8,264,1) block (32,4,1)
  3. `xp1::alu_stream<(int)U, (int)N, (int)MIX, (int)TAG>` (nsys default demangled spelling, observed in the H200 CSVs h200/results/ft2/bf16/n_cuda_gpu_trace.csv:41;
     the mangled spelling `alu_streamILi4ELi9ELi0ELi0E` is also accepted): block (512,1,1), grid (arm grid,1,1)
Sources of (1)-(2) (SOURCE-DERIVED, not measured on this shape): torch 2.14.1 ATen/native/cuda/Reduce.cuh setReduceConfig for a (65536,1024) fp32 reduction over dim 0 on 132 SMs x 2048
threads/SM: output_vec_size 4, block (32,4,1), ctas_per_output 264, grid (8,264,1), global reduce -> cudaMemsetAsync of 8 x 4 = 32 semaphore bytes before the kernel (Reduce.cuh:1158-1182, 1260-1266);
the memset-then-reduce_kernel row pair itself is observed in the fetched H200 trace ft2/bf16 (n_cuda_gpu_trace.csv:40-41, a different reduction shape). A mismatch is a FAIL, never silently absorbed.
Checks: Cn1 columns/parse; Cn2 device/context/stream present and identical on every row; Cn3 durations finite > 0, same stream NON-OVERLAPPING (each op starts at or after the previous one ends);
Cn4 exactly 384 groups of exactly (memset, reduce_kernel, alu_stream), each op's type/name/dims/bytes as declared; Cn5 alu_stream arm == fixed schedule, per replay; Cn6 no other row (memcpy, other kernels, trailing rows);
Cn7 the executed list recorded by the profile process equals the fixed schedule."""
from __future__ import annotations

import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "xp1_v2"))
import xp1v2_common as c  # noqa: E402  (pinned v2 helpers: schedule, sizes, floor)

CAST = re.compile(r"alu_stream<\(int\)(\d+), \(int\)(\d+), \(int\)(\d+), \(int\)(\d+)>")
MANGLED = re.compile(r"alu_streamILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E")
REDUCE_REQUIRED = ("at::native::reduce_kernel<", "sum_functor<float, float, float>")
REDUCE_GRID, REDUCE_BLOCK = ("8", "264", "1"), ("32", "4", "1")
MEMSET_MAX_MB, MEMSET_MAX_US = 0.001, 20.0
NEED = ["Start", "Duration", "GrdX", "GrdY", "GrdZ", "BlkX", "BlkY", "BlkZ", "Bytes", "Device", "Ctx", "Strm", "Name"]


def arm_of(name):
    m = CAST.search(name) or MANGLED.search(name)
    return [int(x) for x in m.groups()] if m else None


def read_rows(path: Path):
    errs = []
    lines = Path(path).read_text(errors="replace").splitlines()
    hi = next((i for i, l in enumerate(lines) if l.lstrip('"').startswith("Start")), None)
    if hi is None:
        return [], ["Cn1: no CSV header line starting with Start"]
    rd = csv.DictReader(lines[hi:])
    alt = {"Strm": ("Strm", "Stream"), "Ctx": ("Ctx", "Context")}
    cols = {n: next((f for f in (rd.fieldnames or []) if any(f.startswith(a) for a in alt.get(n, (n,)))), None) for n in NEED}
    miss = [n for n, f in cols.items() if f is None]
    if miss:
        return [], [f"Cn1: missing columns {miss} in {rd.fieldnames}"]
    rows = []
    for i, r in enumerate(rd):
        try:
            g = lambda k: (r[cols[k]] or "").strip()  # noqa: E731
            rows.append({"i": i, "start": float(g("Start")), "dur": float(g("Duration")), "grd": (g("GrdX"), g("GrdY"), g("GrdZ")),
                         "blk": (g("BlkX"), g("BlkY"), g("BlkZ")), "mb": g("Bytes"), "dev": g("Device"), "ctx": g("Ctx"), "strm": g("Strm"),
                         "name": r[cols["Name"]] or ""})
        except (ValueError, TypeError, KeyError):
            errs.append(f"Cn1: row {i} does not parse: {str(r)[:100]}")
    return rows, errs


def kind(r):
    if r["grd"][0] and r["grd"][0] not in ("N/A",):
        if arm_of(r["name"]) is not None:
            return "alu"
        if all(s in r["name"] for s in REDUCE_REQUIRED):
            return "reduce"
        return "other_kernel"
    return "memset" if r["name"].strip().startswith("[CUDA memset]") else "other_op"


def contract(rows, executed, sched, grids):
    errs = []
    if executed != sched:
        errs.append("Cn7: executed schedule recorded by the profile process differs from the fixed schedule")
    if not rows:
        return errs + ["Cn4: no rows"], []
    ids = {(r["dev"], r["ctx"], r["strm"]) for r in rows}
    if len(ids) != 1 or any(not x for t in ids for x in t):
        errs.append(f"Cn2: device/context/stream must be present and identical on every row, got {sorted(ids)}")
    if any(not (math.isfinite(r["dur"]) and r["dur"] > 0 and math.isfinite(r["start"])) for r in rows):
        errs.append("Cn3: non-finite or non-positive duration/start")
    if any(b["start"] < a["start"] + a["dur"] for a, b in zip(rows, rows[1:])):
        errs.append("Cn3: an operation starts before the previous one on the stream has ended (overlap)")
    kinds = [kind(r) for r in rows]
    if len(rows) != 3 * len(sched):
        errs.append(f"Cn4: {len(rows)} rows, the fixed sequence needs 3 x {len(sched)} = {3 * len(sched)}")
    bad = [(r["i"], k, r["name"][:40]) for r, k in zip(rows, kinds) if k in ("other_kernel", "other_op")]
    if bad:
        errs.append(f"Cn6: unexpected operations (first: {bad[:3]})")
    groups = []
    if len(rows) == 3 * len(sched):
        for gi, e in enumerate(sched):
            m, rd, al = rows[3 * gi: 3 * gi + 3]
            km = kinds[3 * gi: 3 * gi + 3]
            if km != ["memset", "reduce", "alu"]:
                errs.append(f"Cn4: replay {gi}: operation sequence {km} != [memset, reduce, alu]")
                break
            if not (m["mb"] and float(m["mb"]) <= MEMSET_MAX_MB and m["dur"] / 1e3 <= MEMSET_MAX_US and m["blk"] == ("", "", "")):
                errs.append(f"Cn4: replay {gi}: memset not a bounded memory op (MB={m['mb']!r}, {m['dur'] / 1e3:.1f} us, blk={m['blk']})")
            if rd["grd"] != REDUCE_GRID or rd["blk"] != REDUCE_BLOCK:
                errs.append(f"Cn4: replay {gi}: reduce_kernel launch {rd['grd']}/{rd['blk']} != {REDUCE_GRID}/{REDUCE_BLOCK}")
            if arm_of(al["name"]) != e["idsig"]:
                errs.append(f"Cn5: replay {gi}: alu_stream {arm_of(al['name'])} != scheduled {e['idsig']}")
            if al["blk"] != ("512", "1", "1") or al["grd"] != (str(grids.get(e["arm"])), "1", "1"):
                errs.append(f"Cn5: replay {gi}: alu_stream launch {al['grd']}/{al['blk']} != ({grids.get(e['arm'])},1,1)/(512,1,1)")
            groups.append([m, rd, al])
            if len(errs) > 12:
                break
    return errs, groups


def main():
    res = Path(sys.argv[1])
    rows, errs = read_rows(res / "nsys_cuda_gpu_trace.csv")
    ex = json.loads((res / "profile_executed.json").read_text())
    sched = c.profile_schedule()
    e2, groups = contract(rows, ex["events"], sched, ex["grids"])
    errs += e2
    ok = not errs and len(groups) == len(sched)
    ops = []
    for i, r in enumerate(rows):
        prev = rows[i - 1] if i else None
        nxt = rows[i + 1] if i + 1 < len(rows) else None
        ops.append({**r, "kind": kind(r), "gap_before_us": (r["start"] - prev["start"] - prev["dur"]) / 1e3 if prev else None,
                    "gap_after_us": (nxt["start"] - r["start"] - r["dur"]) / 1e3 if nxt else None})
    with open(res / "profile_ops.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "kind", "stream", "name", "start_ns", "dur_us", "gap_before_us", "gap_after_us"])
        for i, o in enumerate(ops):
            w.writerow([i, o["kind"], o["strm"], o["name"][:80], o["start"], o["dur"] / 1e3, o["gap_before_us"], o["gap_after_us"]])
    cells = {}
    if ok:
        for g, e in zip(groups, sched):
            cells.setdefault(f"{e['size']}/{e['arm']}", []).append(g[2]["dur"] / 1e3)
    (res / "profile_cells.json").write_text(json.dumps({"cells": cells, "flush_expected": "memset(32B semaphores) + reduce_kernel grid 8x264x1 block 32x4x1"}, indent=1))
    (res / "profile_contract.json").write_text(json.dumps({"pass": ok, "errors": errs, "groups": len(groups), "rows": len(rows)}, indent=1))
    L = ["# XP1 v3 profile per-operation report (separate profiled pass; MEASURED nsys durations; wait causes are INFERRED)", "",
         f"trace contract: **{'PASS' if ok else 'FAIL'}** ({len(rows)} rows, {len(groups)} replay groups of memset + reduce_kernel + alu_stream)"] + [f"- {x}" for x in errs] + [""]
    if ok:
        nb = dict(c.SIZES)
        by = {}
        for gi, (g, e) in enumerate(zip(groups, sched)):
            k = f"{e['size']}/{e['arm']}"
            d = by.setdefault(k, {"memset": [], "reduce": [], "alu": [], "gap_alu_before": [], "gap_alu_after": []})
            for nm, r in zip(("memset", "reduce", "alu"), g):
                d[nm].append(r["dur"] / 1e3)
            d["gap_alu_before"].append(ops[3 * gi + 2]["gap_before_us"])
            if ops[3 * gi + 2]["gap_after_us"] is not None:
                d["gap_alu_after"].append(ops[3 * gi + 2]["gap_after_us"])
        L += ["| size/arm | n | memset us | reduce_kernel us | alu_stream us | floor us (4.8 TB/s nominal, logical bytes) | x floor | gap reduce-end -> alu start us | gap alu-end -> next memset us |",
              "|---|---|---|---|---|---|---|---|---|"]
        for k, d in sorted(by.items()):
            fl = nb[k.split("/")[0]] / c.FLOOR_BPS * 1e6
            m = statistics.median(d["alu"])
            L.append(f"| {k} | {len(d['alu'])} | {statistics.median(d['memset']):.3f} | {statistics.median(d['reduce']):.3f} | {m:.3f} | {fl:.2f} | {m / fl:.3f} | "
                     f"{statistics.median(d['gap_alu_before']):.3f} | {statistics.median(d['gap_alu_after']) if d['gap_alu_after'] else float('nan'):.3f} |")
        idx0 = next(i for i, e in enumerate(sched) if e["size"] == "pooler_bf16")
        g0 = groups[idx0]
        t0, span = g0[0]["start"], g0[2]["start"] + g0[2]["dur"] - g0[0]["start"]
        W = 900.0
        streams = sorted({r["strm"] for r in rows})
        svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(W) + 140}" height="{40 + 50 * len(streams)}">',
               f'<text x="5" y="14" font-size="11">XP1 v3 lanes: replay {idx0} ({sched[idx0]["arm"]}, {sched[idx0]["size"]}); boxes = nsys-measured time; white space = gaps (cause INFERRED)</text>']
        for li, s in enumerate(streams):
            y = 30 + 50 * li
            svg.append(f'<text x="5" y="{y + 20}" font-size="10">stream {s}</text>')
            for r, col in zip(g0, ("#c7e9c0", "#9ecae1", "#fdae6b")):
                if r["strm"] == s:
                    x = 90 + (r["start"] - t0) / span * W
                    svg.append(f'<rect x="{x:.1f}" y="{y}" width="{max(1.0, r["dur"] / span * W):.1f}" height="30" fill="{col}"/>'
                               f'<text x="{x + 2:.1f}" y="{y + 18}" font-size="9">{r["dur"] / 1e3:.1f}us</text>')
        svg.append("</svg>")
        (res / "profile_lanes.svg").write_text("\n".join(svg))
    (res / "profile_report.md").write_text("\n".join(L) + "\n")
    print(f"XP1V3 PROFILE REPORT contract={'PASS' if ok else 'FAIL'} groups={len(groups)}", flush=True)
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
