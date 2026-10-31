#!/usr/bin/env python3
"""XP1 v2 strict trace contract + per-operation table + real stream lanes (CPU only).

  python3 xp1v2_nsys_report.py RESULTS_DIR     needs nsys_cuda_gpu_trace.csv, profile_executed.json
Contract (every item is a FAIL, nothing is skipped silently; v1 accepted a foreign-stream memcpy as the flush and a negative duration):
  C1 the CSV has the columns Start, Duration, Strm, Ctx, Device, GrdX, BlkX, Name and every data row parses
  C2 durations finite > 0, starts non-decreasing
  C3 every row is on ONE (device, context, stream); only kernel rows exist (no memcpy/memset/other work between replays)
  C4 rows split into groups [flush kernels..., one alu_stream kernel]; exactly len(fixed schedule) = 384 groups
  C5 every flush kernel name contains 'reduce'; the ordered flush signature (names + grid/block dims) is IDENTICAL in all groups, 1..3 kernels
  C6 the i-th alu_stream kernel is exactly the i-th scheduled arm (U,N,MIX,TAG parsed from the name), block 512, grid == the arm's launched grid
  C7 the executed list recorded by the profile process equals the fixed schedule (independent of this trace)
Outputs: profile_ops.csv (every op: stream, start, duration, gap before, gap after), profile_cells.json (per size/arm kernel durations by rep),
profile_report.md, profile_lanes.svg (one lane per real stream id; wait reasons are INFERRED, never measured), profile_contract.json."""
from __future__ import annotations

import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xp1v2_common as c  # noqa: E402

NAME_M = re.compile(r"alu_stream(?:ILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E|<\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\s*>)")
NEED = ["Start", "Duration", "Strm", "Ctx", "Device", "GrdX", "BlkX", "Name"]


def read_rows(path: Path) -> tuple[list[dict], list[str]]:
    errs = []
    text = Path(path).read_text(errors="replace")
    lines = text.splitlines()
    hi = next((i for i, l in enumerate(lines) if l.startswith('"Start') or l.startswith("Start")), None)
    if hi is None:
        return [], ["C1: no CSV header line starting with Start"]
    rd = csv.DictReader(lines[hi:])
    alt = {"Strm": ("Strm", "Stream"), "Ctx": ("Ctx", "Context")}
    cols = {n: next((f for f in (rd.fieldnames or []) if any(f.startswith(a) for a in alt.get(n, (n,)))), None) for n in NEED}
    miss = [n for n, f in cols.items() if f is None]
    if miss:
        return [], [f"C1: missing columns {miss} in {rd.fieldnames}"]
    rows = []
    for i, r in enumerate(rd):
        try:
            rows.append({"start": float(r[cols["Start"]]), "dur": float(r[cols["Duration"]]), "strm": r[cols["Strm"]],
                         "ctx": r[cols["Ctx"]], "dev": r[cols["Device"]], "grd": (r[cols["GrdX"]], r.get("GrdY", ""), r.get("GrdZ", "")),
                         "blk": (r[cols["BlkX"]], r.get("BlkY", ""), r.get("BlkZ", "")), "name": r[cols["Name"]], "line": i})
            if r[cols["GrdX"]].strip() in ("", "N/A"):
                errs.append(f"C3: row {i} is not a kernel launch ({r[cols['Name']][:60]})")
        except (ValueError, TypeError, KeyError):
            errs.append(f"C1: row {i} does not parse: {str(r)[:100]}")
    return rows, errs


def contract(rows, executed, sched, grids) -> tuple[list[str], list[dict]]:
    errs, groups = [], []
    if executed != sched:
        errs.append("C7: executed schedule recorded by the profile process differs from the fixed schedule")
    if not rows:
        return errs + ["C4: no rows"], groups
    if any(not (math.isfinite(r["dur"]) and r["dur"] > 0 and math.isfinite(r["start"])) for r in rows):
        errs.append("C2: non-finite or non-positive duration/start")
    if any(b["start"] < a["start"] for a, b in zip(rows, rows[1:])):
        errs.append("C2: starts not non-decreasing")
    if len({(r["dev"], r["ctx"], r["strm"]) for r in rows}) != 1:
        errs.append(f"C3: more than one (device, context, stream): {sorted({(r['dev'], r['ctx'], r['strm']) for r in rows})}")
    cur = []
    for r in rows:
        cur.append(r)
        if NAME_M.search(r["name"]):
            groups.append(cur)
            cur = []
    if cur:
        errs.append(f"C4: {len(cur)} trailing rows after the last alu_stream kernel")
    if len(groups) != len(sched):
        errs.append(f"C4: {len(groups)} replay groups, fixed schedule has {len(sched)}")
        return errs, groups
    sigs = set()
    for i, (g, e) in enumerate(zip(groups, sched)):
        fl, k = g[:-1], g[-1]
        m = NAME_M.search(k["name"])
        idsig = [int(x) for x in m.groups() if x is not None]
        if idsig != e["idsig"]:
            errs.append(f"C6: replay {i}: kernel {idsig} != scheduled {e['idsig']}")
        if k["blk"][0] != "512" or k["grd"][0] != str(grids.get(e["arm"])):
            errs.append(f"C6: replay {i}: launch dims grid {k['grd'][0]} block {k['blk'][0]} != {grids.get(e['arm'])}/512")
        if not (1 <= len(fl) <= 3) or any("reduce" not in f["name"].lower() for f in fl):
            errs.append(f"C5: replay {i}: flush part {[f['name'][:40] for f in fl]} is not 1-3 'reduce' kernels")
        sigs.add(tuple((f["name"], f["grd"], f["blk"]) for f in fl))
        if len(errs) > 12:
            break
    if len(sigs) != 1:
        errs.append(f"C5: {len(sigs)} different flush signatures across replays (expected exactly 1)")
    return errs, groups


def main():
    res = Path(sys.argv[1])
    rows, errs = read_rows(res / "nsys_cuda_gpu_trace.csv")
    ex = json.loads((res / "profile_executed.json").read_text())
    sched = c.profile_schedule()
    e2, groups = contract(rows, ex["events"], sched, ex["grids"])
    errs += e2
    ok = not errs
    ops = []
    for i, r in enumerate(rows):
        prev = rows[i - 1] if i else None
        nxt = rows[i + 1] if i + 1 < len(rows) else None
        ops.append({**r, "gap_before_us": (r["start"] - prev["start"] - prev["dur"]) / 1e3 if prev else None,
                    "gap_after_us": (nxt["start"] - r["start"] - r["dur"]) / 1e3 if nxt else None})
    with open(res / "profile_ops.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "stream", "name", "start_ns", "dur_us", "gap_before_us", "gap_after_us"])
        for i, o in enumerate(ops):
            w.writerow([i, o["strm"], o["name"][:80], o["start"], o["dur"] / 1e3, o["gap_before_us"], o["gap_after_us"]])
    cells = {}
    if ok:
        for g, e in zip(groups, sched):
            cells.setdefault(f"{e['size']}/{e['arm']}", []).append(g[-1]["dur"] / 1e3)
        flush_sig = [(f["name"][:50], f["grd"][0]) for f in groups[0][:-1]]
    else:
        flush_sig = None
    (res / "profile_cells.json").write_text(json.dumps({"cells": cells, "flush_signature": flush_sig}, indent=1))
    (res / "profile_contract.json").write_text(json.dumps({"pass": ok, "errors": errs, "groups": len(groups), "rows": len(rows)}, indent=1))
    L = ["# XP1 v2 profile per-operation report (separate profiled pass; MEASURED nsys durations; wait causes are INFERRED)", "",
         f"trace contract: **{'PASS' if ok else 'FAIL'}** ({len(rows)} rows, {len(groups)} replay groups)"] + [f"- {x}" for x in errs] + [""]
    if ok:
        L += [f"flush signature (identical in all replays): {flush_sig}", "",
              "| size/arm | n | kernel us (med) | floor us (4.8 TB/s, logical bytes, nominal) | x floor | gap flush-end -> kernel start us (med) | gap kernel-end -> next op us (med) |",
              "|---|---|---|---|---|---|---|"]
        gb, ga = {}, {}
        for gi, g in enumerate(groups):
            k = g[-1]
            idx = rows.index(k)
            e = sched[gi]
            gb.setdefault(f"{e['size']}/{e['arm']}", []).append(ops[idx]["gap_before_us"])
            ga.setdefault(f"{e['size']}/{e['arm']}", []).append(ops[idx]["gap_after_us"])
        nb = dict(c.SIZES)
        for key, v in sorted(cells.items()):
            fl = nb[key.split("/")[0]] / c.FLOOR_BPS * 1e6
            m = statistics.median(v)
            after = [x for x in ga[key] if x is not None]
            L.append(f"| {key} | {len(v)} | {m:.3f} | {fl:.2f} | {m / fl:.3f} | {statistics.median(gb[key]):.3f} | {statistics.median(after) if after else float('nan'):.3f} |")
        # lanes: one row per real stream id, the first replay of the largest scheduled size, boxes sized by measured time
        idx0 = next(i for i, e in enumerate(sched) if e["size"] == "pooler_bf16")
        g0 = groups[idx0]
        t0 = g0[0]["start"]
        span = g0[-1]["start"] + g0[-1]["dur"] - t0
        W = 900.0
        streams = sorted({r["strm"] for r in rows})
        svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(W) + 140}" height="{40 + 50 * len(streams)}">',
               f'<text x="5" y="14" font-size="11">XP1 v2 lanes: replay {idx0} ({sched[idx0]["arm"]}, {sched[idx0]["size"]}), boxes sized by nsys-measured time; gaps are white space (cause INFERRED)</text>']
        for li, s in enumerate(streams):
            y = 30 + 50 * li
            svg.append(f'<text x="5" y="{y + 20}" font-size="10">stream {s}</text>')
            for r in g0:
                if r["strm"] != s:
                    continue
                x = 90 + (r["start"] - t0) / span * W
                wbox = max(1.0, r["dur"] / span * W)
                col = "#fdae6b" if NAME_M.search(r["name"]) else "#9ecae1"
                svg.append(f'<rect x="{x:.1f}" y="{y}" width="{wbox:.1f}" height="30" fill="{col}"/><text x="{x + 2:.1f}" y="{y + 18}" font-size="9">{r["dur"] / 1e3:.1f}us</text>')
        svg.append("</svg>")
        (res / "profile_lanes.svg").write_text("\n".join(svg))
    (res / "profile_report.md").write_text("\n".join(L) + "\n")
    print(f"XP1V2 PROFILE REPORT contract={'PASS' if ok else 'FAIL'} groups={len(groups)}", flush=True)
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
