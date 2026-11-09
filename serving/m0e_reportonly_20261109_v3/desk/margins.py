#!/usr/bin/env python3
"""DESK, no box time (PREREG.md section 2.2; Yannic's answer 2: YES): the t32 and t1024 margins of the main job (Opus's
re-check of 8c74d628, note N3), read from the main job's FETCHED results on the PC, read only:

  python3 -I -B serving/m0e_reportonly_20261109_v3/desk/margins.py \
      [--raw h200/results/m0e_20261109T130658Z/raw_results] [--out serving/m0e_reportonly_20261109_v3/desk/out]

For each of the 20 Part B items (20_part_b/run/items/<tag>.json), separately for the two iso1024 runs of the one build,
t32 (32 runner calls of 32 rows; record key "t32") and t1024 (one runner call; record key "main"):
  clean   the largest per-expert |bias| and excess, as fractions of the MAIN bounds (0.130, 2.70e-3): how close the clean
          real-weight statistic came to rejecting;
  defect  for each planted defect of that run (Q-expert, K-expert, K-expert-neg: bias; K-scale16, O-group16: excess), its
          statistic at the planted expert over the bound: how far above the bound the smallest detected defect sat.
Writes margins.json and margins.md into --out only. It refuses an --out inside the main job's results, and it opens the
main job's files for reading only (it never writes, moves or deletes there). No verdict; the main verdicts stand as they are.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PK = HERE.parent
REPO = PK.parents[1]
BOUNDS = {"bias": 0.130, "excess": 2.70e-3}
RUNS = (("t32", "t32"), ("t1024", "main"))       # (report name, record key / defect build label)
DEFECTS = {"Q-expert": "bias", "K-expert": "bias", "K-expert-neg": "bias", "K-scale16": "excess", "O-group16": "excess"}


def plan_tags() -> list:
    return [it["tag"] for it in json.loads((PK / "manifest/items.json").read_text())["items"] if it["part"] == "B"]


def item_margins(rec: dict) -> dict:
    out = {}
    for name, key in RUNS:
        clean = rec["clean"][key]
        assert set(clean) == {"bias", "excess"} and all(len(clean[k]) == 32 for k in clean), f"clean.{key} is not 32 + 32 values"
        row = {"clean_max_bias": max(abs(v) for v in clean["bias"]), "clean_max_excess": max(abs(v) for v in clean["excess"])}
        row["clean_max_bias_frac"] = row["clean_max_bias"] / BOUNDS["bias"]
        row["clean_max_excess_frac"] = row["clean_max_excess"] / BOUNDS["excess"]
        defs = [d for d in rec["defects"] if d["build"] == key]
        assert sorted(d["defect"] for d in defs) == sorted(DEFECTS), f"{key}: defects {[d['defect'] for d in defs]}"
        facs = {}
        for d in defs:
            assert d["stat"] == DEFECTS[d["defect"]], f"{d['defect']} stat {d['stat']}"
            facs[d["defect"]] = abs(d[d["stat"]]) / BOUNDS[d["stat"]]
        worst = min(facs, key=facs.get)
        row.update(defect_factors=facs, defect_min_factor=facs[worst], defect_min_name=worst,
                   defects_below_bound=sorted(k for k, v in facs.items() if v < 1))
        out[name] = row
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(REPO / "h200/results/m0e_20261109T130658Z/raw_results"))
    ap.add_argument("--out", default=str(HERE / "out"))
    a = ap.parse_args()
    raw, out = Path(a.raw).resolve(), Path(a.out).resolve()
    if out == raw or raw in out.parents or out in raw.parents:
        raise SystemExit(f"refused: --out {out} overlaps the main job's results {raw}")
    out.mkdir(parents=True, exist_ok=True)
    items_dir = raw / "20_part_b/run/items"
    inputs, items = {}, {}
    for tag in plan_tags():
        p = items_dir / f"{tag}.json"
        with p.open("rb") as fh:     # read only
            data = fh.read()
        inputs[str(p.relative_to(raw))] = hashlib.md5(data).hexdigest()
        rec = json.loads(data)
        assert rec["item"] == tag and rec["admission"]["outcome"] == "fast", f"{tag}: not an admitted record"
        items[tag] = item_margins(rec)
    summary = {}
    for name, _ in RUNS:
        rows = {t: v[name] for t, v in items.items()}
        cb = max(rows, key=lambda t: rows[t]["clean_max_bias_frac"])
        ce = max(rows, key=lambda t: rows[t]["clean_max_excess_frac"])
        dm = min(rows, key=lambda t: rows[t]["defect_min_factor"])
        summary[name] = {"clean_max_bias_frac": rows[cb]["clean_max_bias_frac"], "clean_max_bias_item": cb,
                         "clean_max_excess_frac": rows[ce]["clean_max_excess_frac"], "clean_max_excess_item": ce,
                         "defect_min_factor": rows[dm]["defect_min_factor"], "defect_min_item": dm,
                         "defect_min_name": rows[dm]["defect_min_name"],
                         "defects_below_bound": sum(len(r["defects_below_bound"]) for r in rows.values()),
                         "defects": sum(len(r["defect_factors"]) for r in rows.values())}
    rep = {"desk": True, "verdict": None, "raw_results": str(raw.relative_to(REPO)) if REPO in raw.parents else str(raw),
           "inputs_md5": inputs, "bounds": BOUNDS, "summary": summary, "items": items}
    (out / "margins.json").write_text(json.dumps(rep, indent=1) + "\n")
    L = ["# Main job's t32 and t1024 margins (desk, read only; no verdict)", "",
         f"Source: `{rep['raw_results']}/20_part_b/run/items/` (20 records, md5s in margins.json). Bounds: bias 0.130, "
         "excess 2.70e-3 (MAIN_BLOCK_BOUNDS, both runs).", "",
         "| run | clean max bias / bound (item) | clean max excess / bound (item) | smallest defect / bound (item, defect) | defects below bound |",
         "|---|---|---|---|---|"]
    for name, _ in RUNS:
        s = summary[name]
        L.append(f"| {name} | {s['clean_max_bias_frac']:.3f} ({s['clean_max_bias_item']}) | {s['clean_max_excess_frac']:.3f} "
                 f"({s['clean_max_excess_item']}) | {s['defect_min_factor']:.2f}x ({s['defect_min_item']}, {s['defect_min_name']}) | "
                 f"{s['defects_below_bound']} of {s['defects']} |")
    L += ["", "## Per item", "", "| item | run | clean bias frac | clean excess frac | smallest defect factor (defect) |", "|---|---|---|---|---|"]
    for tag, v in items.items():
        for name, _ in RUNS:
            r = v[name]
            L.append(f"| {tag} | {name} | {r['clean_max_bias_frac']:.3f} | {r['clean_max_excess_frac']:.3f} | "
                     f"{r['defect_min_factor']:.2f}x ({r['defect_min_name']}) |")
    (out / "margins.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:8]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
