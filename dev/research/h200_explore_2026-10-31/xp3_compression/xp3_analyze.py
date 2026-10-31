#!/usr/bin/env python3
"""XP3 analysis + verdict (rule fixed in XP3_PREREG.md). CPU only.
  python3 xp3_analyze.py RESULTS_DIR   -> verdict.json, xp3_cells.csv, xp3_report.md; last stdout line `XP3 VERDICT <NAME> ...`
exit 0 verdict, 3 INVALID. (A STOP at the probe is decided by xp3_job.sh and never reaches this script.)"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import xp_common as xc  # noqa: E402

AA_TOL = 0.015
BAND = 0.03                       # NEUTRAL: CI within [0.97, 1.03]; FASTER: CI upper < 0.97; SLOWER: CI lower > 1.03
FLOOR_BPS = xc.NOMINAL_HBM_BPS
DATASETS = ["zeros", "random", "judge_bf16"]
SIZES = ["o_bf16", "qkv_bf16", "pooler_bf16"]
ENGAGE_SIZES = ["qkv_bf16", "pooler_bf16"]


def cls(lo, hi):
    if hi < 1 - BAND:
        return "FASTER"
    if lo > 1 + BAND:
        return "SLOWER"
    if lo >= 1 - BAND and hi <= 1 + BAND:
        return "NEUTRAL"
    return "MIXED"


def both(c1, c2):
    return c1 if c1 == c2 else "MIXED"


def analyze(res: Path):
    invalid, cells = [], []
    probe = json.loads((res / "probe.json").read_text()) if (res / "probe.json").exists() else None
    if not probe or probe.get("verdict") != "GRANTED":
        invalid.append("probe.json missing or not GRANTED")
    blocks = {}
    for b in (1, 2):
        p = res / f"raw_B{b}.json"
        if p.exists():
            blocks[b] = json.loads(p.read_text())
        else:
            invalid.append(f"raw_B{b}.json missing")
        for g in (f"sass_gate_measure{b}.json", f"numerics_B{b}.json"):
            gp = res / g
            if not gp.exists():
                invalid.append(f"{g} missing")
            else:
                j = json.loads(gp.read_text())
                if g.startswith("sass") and not j.get("pass"):
                    invalid.append(f"{g} not PASS")
                if g.startswith("numerics") and j.get("errors"):
                    invalid.append(f"{g} has errors")
        pp = res / f"p4_B{b}.json"
        if not pp.exists():
            invalid.append(f"p4_B{b}.json missing")
        else:
            v = [l["verdict"] for l in json.loads(pp.read_text())["logs"]]
            if v != ["VALID"]:
                invalid.append(f"P4 B{b}: {v}")
    if len({d["xp1_so_md5"] for d in blocks.values()}) > 1:
        invalid.append("blocks ran different XP1 readers")
    below = []
    if len(blocks) == 2:
        for b, d in sorted(blocks.items()):
            for key, c in d["cells"].items():
                ds, size = key.split("/")
                nb = c["bytes"]
                floor_us = nb / FLOOR_BPS * 1e6
                for series in ("cold_net_us", "warm_net_us"):
                    raw = c[series]
                    for u in (4, 8):
                        o1, o2, cc = raw[f"U{u}_O1"], raw[f"U{u}_O2"], raw[f"U{u}_C"]
                        for label, v in (("AA", [x / y for x, y in zip(o2, o1)]), ("CvO", [x / y for x, y in zip(cc, o1)])):
                            lo, hi = xc.percentile_ci(v)
                            med = statistics.median(v)
                            cells.append({"block": b, "series": series[:4], "dataset": ds, "size": size, "U": u, "cmp": label,
                                          "ratio_med": round(med, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                                          "class": cls(lo, hi), "o1_us": round(statistics.median(o1), 3),
                                          "c_us": round(statistics.median(cc), 3), "floor_us": round(floor_us, 3)})
                        if series == "cold_net_us":
                            for nm in (f"U{u}_O1", f"U{u}_O2"):      # ordinary arms must respect the physical floor
                                if statistics.median(raw[nm]) < floor_us:
                                    invalid.append(f"FLOOR B{b} {key} {nm}: {statistics.median(raw[nm]):.2f} us < {floor_us:.2f} us")
                            if statistics.median(raw[f"U{u}_C"]) < floor_us:
                                below.append(f"B{b} {key} U{u}: compressible arm {statistics.median(raw[f'U{u}_C']):.2f} us is BELOW the uncompressed 4.8 TB/s floor {floor_us:.2f} us")
        for r in cells:
            if r["series"] == "cold" and r["cmp"] == "AA" and abs(r["ratio_med"] - 1) > AA_TOL:
                invalid.append(f"A/A B{r['block']} {r['dataset']}/{r['size']} U{r['U']}: {r['ratio_med']}")
    out = {"invalid": invalid, "probe": probe and {k: probe[k] for k in ("verdict", "reason", "query", "alloc_compressible") if k in probe},
           "compressible_below_uncompressed_floor": below[:12]}
    if invalid or not cells:
        out["verdict"] = "INVALID"
        return out, cells

    def cell_class(ds, size, u):
        cs = [next(r for r in cells if r["block"] == b and r["series"] == "cold" and r["cmp"] == "CvO" and r["dataset"] == ds
                   and r["size"] == size and r["U"] == u) for b in (1, 2)]
        return both(cs[0]["class"], cs[1]["class"]), cs

    z = [cell_class("zeros", s, u)[0] for s in ENGAGE_SIZES for u in (4, 8)]
    rnd = [cell_class("random", s, u)[0] for s in SIZES for u in (4, 8)]
    jd = [cell_class("judge_bf16", s, u)[0] for s in SIZES for u in (4, 8)]
    out["zeros_control"], out["random_control"], out["judge_bf16"] = z, rnd, jd
    if any(c != "FASTER" for c in z):
        out["verdict"] = "NO_ENGAGEMENT"            # granted but the positive control (zeros) is not faster: effect unobservable
    elif any(c != "NEUTRAL" for c in rnd):
        out["verdict"] = "CONFOUNDED"               # incompressible bytes moved: a mapping effect, not compression
    elif all(c == "NEUTRAL" for c in jd):
        out["verdict"] = "COMP_NEUTRAL"
    elif all(c == "FASTER" for c in jd):
        out["verdict"] = "COMP_FASTER"
    elif all(c == "SLOWER" for c in jd):
        out["verdict"] = "COMP_SLOWER"
    else:
        out["verdict"] = "COMP_MIXED"
    return out, cells


def main():
    res = Path(sys.argv[1])
    out, cells = analyze(res)
    xc.dump(res / "verdict.json", out)
    if cells:
        with open(res / "xp3_cells.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cells[0]))
            w.writeheader()
            w.writerows(cells)
    L = [f"# XP3 report (script-derived; BAND={BAND}, AA_TOL={AA_TOL})", "", f"**VERDICT: {out['verdict']}**", ""]
    if out["invalid"]:
        L += ["## INVALID reasons"] + [f"- {x}" for x in out["invalid"]] + [""]
    if "judge_bf16" in out:
        L += ["## Controls and the question (cold L2, classes agree in both blocks)", "",
              f"- zeros (positive control, sizes >= 37.7 MB, U4/U8): {out['zeros_control']}",
              f"- random bytes (negative control, all sizes): {out['random_control']}",
              f"- judge BF16 pooler weights (the question, all sizes): {out['judge_bf16']}", ""]
    if out.get("compressible_below_uncompressed_floor"):
        L += ["## Compressible arms below the uncompressed 4.8 TB/s floor (INFERRED fewer physical bytes; granted != measured ratio)", ""]
        L += [f"- {x}" for x in out["compressible_below_uncompressed_floor"]] + [""]
    L += ["## Cells (block 1 shown; ratio = compressible / ordinary O1; AA = ordinary twin / O1)", "",
          "| series | dataset | size | U | cmp | ratio [CI] | class | O1 us | C us |", "|---|---|---|---|---|---|---|---|---|"]
    for r in cells:
        if r["block"] == 1:
            L.append(f"| {r['series']} | {r['dataset']} | {r['size']} | {r['U']} | {r['cmp']} | {r['ratio_med']} [{r['ci_lo']}, {r['ci_hi']}] | {r['class']} | {r['o1_us']} | {r['c_us']} |")
    L += ["", "`warm` rows: no flush, L2 state is whatever the previous replays left; a warm difference is a cache effect and is NOT a physical-DRAM claim."]
    (res / "xp3_report.md").write_text("\n".join(L) + "\n")
    print(f"XP3 VERDICT {out['verdict']} zeros={out.get('zeros_control')} random={out.get('random_control')} judge={out.get('judge_bf16')}"
          if "judge_bf16" in out else f"XP3 VERDICT {out['verdict']} {'; '.join(out['invalid'][:3])}", flush=True)
    sys.exit(3 if out["verdict"] == "INVALID" else 0)


if __name__ == "__main__":
    main()
