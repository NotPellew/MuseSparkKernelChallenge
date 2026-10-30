#!/usr/bin/env python3
"""P2 post-processor: nsys cuda_gpu_trace CSV (from ftdrv.py --mode nsys, --cuda-graph-trace=node) -> per-kernel table.

  python3 nsys_report.py --trace X_cuda_gpu_trace.csv --schedule nsys_T.schedule.json --out DIR --tag T

The driver wraps every timed replay in three spin kernels (gate, start marker, end marker); ftlib.cut_replays cuts the
replays out of the node trace and the schedule (shape order, warm + reps per shape) assigns them to shapes. Per shape:
median over replays of the span, each kernel's own duration and EXCLUSIVE time (earliest-started owner), and the gaps
between kernels (nothing running). Writes kernels_<tag>.csv, gaps_<tag>.csv, shapes_<tag>.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ftlib  # noqa: E402


def build(events: list[dict], schedule: dict) -> dict:
    """-> {index: {label, weight, summary, ...}} plus 'warnings'. The trace is cut at the separators (one segment per
    scheduled shape, failed shapes included), then each segment into replays by the 3-marker groups."""
    warns = []
    shapes = schedule["shapes"]
    segs = ftlib.split_segments(events)
    if len(segs) != len(shapes):
        warns.append(f"{len(segs)} trace segments but {len(shapes)} scheduled shapes: trace and schedule disagree")
    out = {}
    for s, seg in zip(shapes, segs):
        reps = ftlib.cut_replays(seg)
        want = s["warm"] + s["reps"]
        if s.get("failed"):
            warns.append(f"shape {s['index']} FAILED in the driver (see errors_nsys_*.txt); {len(reps)} replays kept")
        elif len(reps) != want:
            warns.append(f"shape {s['index']}: {len(reps)} replays in the trace, schedule wants {want}")
        out[s["index"]] = {**s, "summary": ftlib.summarize_replays(reps, drop=min(s["warm"], max(0, len(reps) - 1)))}
    return {"shapes": out, "warnings": warns, "overhead": schedule.get("overhead", {})}


def write_tables(res: dict, out: Path, tag: str):
    out.mkdir(parents=True, exist_ok=True)
    kf = out / f"kernels_{tag}.csv"
    gf = out / f"gaps_{tag}.csv"
    sf = out / f"shapes_{tag}.csv"
    with open(kf, "w", newline="") as fk, open(gf, "w", newline="") as fg, open(sf, "w", newline="") as fs:
        wk = csv.writer(fk)
        wg = csv.writer(fg)
        ws = csv.writer(fs)
        wk.writerow(["shape_idx", "shape", "weight", "ordinal", "kernel", "dur_us", "dur_p10", "dur_p90", "excl_us", "overlap_us", "start_us", "exclb_us"])
        wg.writerow(["shape_idx", "shape", "before_ordinal", "after_ordinal", "before", "after", "gap_us", "n_present"])
        ws.writerow(["shape_idx", "shape", "weight", "n", "n_odd", "n_kernels", "span_us", "span_p10", "span_p90", "head_us"])
        for idx, s in sorted(res["shapes"].items()):
            sm = s["summary"]
            if not sm:
                ws.writerow([idx, s["label"], s.get("weight"), 0, 0, 0, "", "", "", ""])
                continue
            ws.writerow([idx, s["label"], s.get("weight"), sm["n"], sm["n_odd"], len(sm["kernels"]),
                         ftlib.fnum(sm["span_us"]), ftlib.fnum(sm["span_p10"]), ftlib.fnum(sm["span_p90"]), ftlib.fnum(sm["head_us"])])
            for i, k in enumerate(sm["kernels"]):
                wk.writerow([idx, s["label"], s.get("weight"), i, k["name"], ftlib.fnum(k["dur_us"]), ftlib.fnum(k["dur_p10"]),
                             ftlib.fnum(k["dur_p90"]), ftlib.fnum(k["excl_us"]), ftlib.fnum(k["overlap_us"]), ftlib.fnum(k["start_us"]), ftlib.fnum(k["exclb_us"])])
            for g in sm["gaps"]:
                wg.writerow([idx, s["label"], g["before"], g["after"], sm["kernels"][g["before"]]["name"][:80],
                             sm["kernels"][g["after"]]["name"][:80], ftlib.fnum(g["us"]), g["n_present"]])
    return kf, gf, sf


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--schedule", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="p")
    a = ap.parse_args(argv)
    events = ftlib.read_nsys_trace(Path(a.trace))
    if not events:
        print("NSYS_REPORT FAILED: no kernel rows in the trace")
        return 1
    res = build(events, json.loads(Path(a.schedule).read_text()))
    kf, gf, sf = write_tables(res, Path(a.out), a.tag)
    for w in res["warnings"]:
        print("WARN", w)
    for idx, s in sorted(res["shapes"].items()):
        sm = s["summary"]
        if sm:
            print(f"shape {idx:2d} {s['label'][:70]:70s} span {sm['span_us']:9.2f} us  kernels {len(sm['kernels']):2d}  "
                  f"n {sm['n']} odd {sm['n_odd']}")
    print(f"NSYS_REPORT {'OK' if not res['warnings'] else 'WARN'}: {kf} {gf} {sf}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
