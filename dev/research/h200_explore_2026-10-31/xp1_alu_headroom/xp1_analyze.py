#!/usr/bin/env python3
"""XP1 analysis + verdict. Rule is fixed in XP1_PREREG.md (sealed by md5 before any run); thresholds live in ONE place below.

  python3 xp1_analyze.py RESULTS_DIR            -> RESULTS_DIR/{xp1_cells.csv, xp1_report.md, verdict.json}; last stdout line
                                                   `XP1 VERDICT <NAME> ...`; exit 0 verdict, 3 INVALID.
CPU only; reads raw_B1.json raw_B2.json (clean timing), sass_gate_*.json, arm_info.json, p4_B*.json (P4 validity),
optional nsys_kernels.json (separate profiled pass). Raw samples are never modified or dropped.
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import xp_common as xc  # noqa: E402

AA_TOL = 0.015            # |median(twin/control) - 1| must be <= this in every (block, size, U), else INVALID
HIDE_TH = 1.03            # HIDDEN: 95% CI upper bound of (arm / same-U control) <= this in a block
H1_SIZES = ["qkv_12bit", "qkv_bf16", "pooler_12bit", "pooler_bf16"]   # >= 28 MB
H1_U = (4, 8)
H1_MIX = (0, 1)
H1_N = 9
FLOOR_BPS = xc.NOMINAL_HBM_BPS


def classify(lo, hi):
    if hi <= HIDE_TH:
        return "HIDDEN"
    if lo > HIDE_TH:
        return "EXPOSED"
    return "AMBIG"


def load(res: Path):
    blocks = {}
    for b in (1, 2):
        p = res / f"raw_B{b}.json"
        if p.exists():
            blocks[b] = json.loads(p.read_text())
    return blocks


def analyze(res: Path):
    invalid = []
    blocks = load(res)
    for b in (1, 2):
        if b not in blocks:
            invalid.append(f"raw_B{b}.json missing")
    arms = None
    if blocks:
        any_b = next(iter(blocks.values()))
        arms = {a["name"]: a for a in any_b["arms"]}
    # --- gates recorded by the driver (each process wrote its own); P4 per timing block
    for g in ("sass_gate_warm.json", "sass_gate_measure1.json", "sass_gate_measure2.json"):
        p = res / g
        if not p.exists():
            invalid.append(f"{g} missing")
        elif not json.loads(p.read_text()).get("pass"):
            invalid.append(f"{g} not PASS")
    p4 = {}
    for b in (1, 2):
        p = res / f"p4_B{b}.json"
        if not p.exists():
            invalid.append(f"p4_B{b}.json missing")
            continue
        logs = json.loads(p.read_text())["logs"]
        v = [l["verdict"] for l in logs]
        p4[b] = v
        if v != ["VALID"]:
            invalid.append(f"P4 B{b}: {v} ({[l.get('reason') for l in logs]})")
    if len({d["so_md5"] for d in blocks.values()}) > 1:
        invalid.append("the two blocks ran different .so files")
    cells = []
    aa = []
    floor_viol = []
    sizes = None
    if len(blocks) == 2:
        sizes = list(next(iter(blocks.values()))["sizes"].keys())
        for b, d in sorted(blocks.items()):
            for sname in sizes:
                nb = d["sizes"][sname]["bytes"]
                floor_us = nb / FLOOR_BPS * 1e6
                raw = d["sizes"][sname]["raw_net_us"]
                for an, a in arms.items():
                    v = raw[an]
                    if statistics.median(v) < floor_us:
                        floor_viol.append(f"B{b} {sname} {an}: median {statistics.median(v):.2f} us < nominal floor {floor_us:.2f} us")
                    ctl = raw[f"U{a['U']}_N0_M0"]
                    ratios = [x / y for x, y in zip(v, ctl)]
                    med = statistics.median(ratios)
                    lo, hi = xc.percentile_ci(ratios)
                    row = {"block": b, "size": sname, "bytes": nb, "arm": an, "U": a["U"], "N": a["N"], "MIX": a["MIX"],
                           "twin": a["TAG"], "regs": a["regs"], "occ": a["occ"], "net_us_med": round(statistics.median(v), 3),
                           "floor_us": round(floor_us, 3), "x_floor": round(statistics.median(v) / floor_us, 3),
                           "ratio_vs_ctl": round(med, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                           "class": classify(lo, hi) if a["N"] > 0 else ("AA" if a["TAG"] else "CTL")}
                    cells.append(row)
                    if a["TAG"]:
                        aa.append(row)
    for r in aa:
        if abs(r["ratio_vs_ctl"] - 1) > AA_TOL:
            invalid.append(f"A/A B{r['block']} {r['size']} U{r['U']}: ratio {r['ratio_vs_ctl']} outside 1 +- {AA_TOL}")
    if floor_viol:
        invalid.append("FLOOR VIOLATION (faster than 4.8 TB/s): " + "; ".join(floor_viol[:4]))
    out = {"invalid": invalid, "n_cells": len(cells), "aa_max_dev": max((abs(r["ratio_vs_ctl"] - 1) for r in aa), default=None)}
    if invalid or not cells:
        out["verdict"] = "INVALID"
        return out, cells
    # --- H1: dequant-like point N = 9 hidden under the stream?
    h1 = []
    for sname in H1_SIZES:
        for u in H1_U:
            for mix in H1_MIX:
                per_block = [next(c for c in cells if c["block"] == b and c["size"] == sname and c["U"] == u and c["MIX"] == mix
                                  and c["N"] == H1_N and not c["twin"]) for b in (1, 2)]
                cl = [c["class"] for c in per_block]
                tag = "HIDDEN" if cl == ["HIDDEN", "HIDDEN"] else "EXPOSED" if cl == ["EXPOSED", "EXPOSED"] else "AMBIG"
                h1.append({"size": sname, "U": u, "MIX": mix, "class": tag, "blocks": cl,
                           "ratio": [c["ratio_vs_ctl"] for c in per_block], "ci": [[c["ci_lo"], c["ci_hi"]] for c in per_block]})
    out["h1"] = h1
    n_h = sum(1 for x in h1 if x["class"] == "HIDDEN")
    n_e = sum(1 for x in h1 if x["class"] == "EXPOSED")
    out["verdict"] = "ALU9_HIDDEN" if n_h == len(h1) else "ALU9_EXPOSED" if n_e >= 1 else "ALU9_MIXED"
    out["h1_counts"] = {"hidden": n_h, "exposed": n_e, "ambig": len(h1) - n_h - n_e, "cells": len(h1)}
    return out, cells


def run_name(u, n, m):
    return f"U{u}_N{n}_M{m}"


def knee_table(cells):
    """largest nominal N that is HIDDEN in both blocks (every smaller N tested too), per (size, U, MIX)."""
    by = {}
    for c in cells:
        if c["N"] > 0 and not c["twin"]:
            by.setdefault((c["size"], c["U"], c["MIX"]), {}).setdefault(c["N"], []).append(c["class"])
    rows = []
    for (s, u, m), d in sorted(by.items()):
        knee = 0
        for n in sorted(d):
            if d[n] == ["HIDDEN", "HIDDEN"]:
                knee = n
            else:
                break
        rows.append((s, u, m, knee))
    return rows


def write_outputs(res: Path, out, cells):
    xc.dump(res / "verdict.json", out)
    if cells:
        with open(res / "xp1_cells.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cells[0].keys()))
            w.writeheader()
            w.writerows(cells)
    L = [f"# XP1 report (script-derived; thresholds AA_TOL={AA_TOL}, HIDE_TH={HIDE_TH})", "",
         f"**VERDICT: {out['verdict']}**", ""]
    if out["invalid"]:
        L += ["## INVALID reasons"] + [f"- {x}" for x in out["invalid"]] + [""]
    if "h1" in out:
        L += ["## H1 cells (N = 9, MIX 0/1, U 4/8, sizes >= 28 MB): class per block, ratio vs same-U N=0 control (95% CI)", "",
              "| size | U | MIX | class | B1 ratio [CI] | B2 ratio [CI] |", "|---|---|---|---|---|---|"]
        for x in out["h1"]:
            L.append(f"| {x['size']} | {x['U']} | {x['MIX']} | {x['class']} | {x['ratio'][0]} [{x['ci'][0][0]}, {x['ci'][0][1]}] | "
                     f"{x['ratio'][1]} [{x['ci'][1][0]}, {x['ci'][1][1]}] |")
        L += [""]
        try:
            sg = {r["arm"]: r["sass_alu_per_word"] for r in json.loads((res / "sass_gate_warm.json").read_text())["rows"]}
        except Exception:  # noqa: BLE001
            sg = {}
        L += ["## Knee: largest nominal N hidden in BOTH blocks (all smaller N hidden too); 0 = even the smallest N is not hidden", "",
              "SASS ops/word = ALU-class instructions per 32-bit word above the N=0 control, counted from cuobjdump of the loaded .so "
              "(MIX 3: packed-bf16 HMUL2/HFMA2 instructions per word). It is the x-axis to quote; nominal N is only the source-level count.", "",
              "| size | U | MIX | knee N | SASS ops/word at knee |", "|---|---|---|---|---|"]
        for s_, u, m, k in knee_table(cells):
            L.append(f"| {s_} | {u} | {m} | {k} | {sg.get(run_name(u, k, m), '-') if k else 0} |")
        L += ["", "## Control time and occupancy (block 1, N=0)", "", "| size | U | net us | x floor | regs | CTAs/SM |", "|---|---|---|---|---|---|"]
        for c in cells:
            if c["block"] == 1 and c["N"] == 0 and not c["twin"]:
                L.append(f"| {c['size']} | {c['U']} | {c['net_us_med']} | {c['x_floor']} | {c['regs']} | {c['occ']} |")
    (res / "xp1_report.md").write_text("\n".join(L) + "\n")


def main():
    res = Path(sys.argv[1])
    out, cells = analyze(res)
    write_outputs(res, out, cells)
    extra = ""
    if "h1_counts" in out:
        extra = f" h1={out['h1_counts']} aa_max_dev={out['aa_max_dev']}"
    elif out["invalid"]:
        extra = " " + "; ".join(out["invalid"][:3])
    print(f"XP1 VERDICT {out['verdict']}{extra}", flush=True)
    sys.exit(3 if out["verdict"] == "INVALID" else 0)


if __name__ == "__main__":
    main()
