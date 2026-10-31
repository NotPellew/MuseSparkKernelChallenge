#!/usr/bin/env python3
"""Gate readout of every built window-B table (copies numbers from <table>_checks.json and <table>_shape_totals.csv; nothing re-derived but
the floor-sum ratio). Gate 1: max(sum bytes/4.8 TB/s, sum FLOPs/989 TFLOP/s) == the shape's speed_of_light_ns within 1 %.
Gate 2: nsys span vs P1 clean event within 3 %, else 'split distorted' (text copied from the table). Run BEFORE mark_p4.py."""
import csv, glob, json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
R = ROOT / "dev/research/windowB_results_2026-10-31"
P4_INVALID_TABLES = ("windowB_prefill_hard2b",)       # ft2 prefill P1: power-capped (p4_validity.json logs[3], [4])
out = []
for tag in ("final",):
    for chk in sorted(glob.glob(str(R / f"out_{tag}/*/*_checks.json"))):
        name = Path(chk).name[:-len("_checks.json")]
        checks = json.load(open(chk))
        tot = {r["shape"]: r for r in csv.DictReader(open(chk.replace("_checks.json", "_shape_totals.csv")))}
        for shape, c in checks.items():
            sb = c["sum_bytes"] / 4.8e12 * 1e9
            sf = c["sum_flops"] / 989e12 * 1e9
            fs = max(sb, sf)
            sol = c.get("sol_ns")
            rel = (fs / sol - 1) * 100 if sol else None
            det = tot[shape]["time_moved_detail"]
            m = re.search(r"nsys span ([-+]?[\d.]+)% -> (OK|SPLIT DISTORTED)", det)
            p1 = re.search(r"clean event median ([\d.]+) us", det)
            span = float(tot[shape]["clean_us"]) if tot[shape]["clean_us"] else None
            off = round(float(p1.group(1)) - span, 3) if (p1 and span is not None) else None   # offset_us = P1 clean event - nsys span (KernelLab 31r ruling 3)
            out.append(dict(floors=tag, table=name, shape=shape, floor_sum_ns=round(fs, 3), sol_ns=round(sol, 3) if sol else None,
                            floor_sum_vs_sol_pct=round(rel, 3) if rel is not None else None,   # on ACTUAL-routing tables this is actual - SOL (not a gate)
                            gate_floor_sum=("n/a by construction (actual != SOL basis)" if str(c.get("moe_basis", "")).startswith("ACTUAL") else
                                            "PASS" if rel is not None and abs(rel) <= 1.0 else ("NO SOL" if rel is None else "FAIL")),
                            moe_basis=c.get("moe_basis"), coverage_missing=c.get("coverage_missing"),
                            nsys_vs_p1_pct=float(m.group(1)) if m else None,
                            gate_nsys_vs_p1=(m.group(2) if m else "no P1"),
                            p1_clean_us=float(p1.group(1)) if p1 else None, nsys_span_us=span, offset_us=off,
                            p1_valid=("INVALID (P4)" if name.split("__")[0] in P4_INVALID_TABLES else "valid" if m else "n/a")))
(R / "gates.json").write_text(json.dumps(out, indent=1))
print(len(out), "shape gate rows")
