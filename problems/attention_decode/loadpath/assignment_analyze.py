#!/usr/bin/env python3
import argparse
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "dev" / "tools"))
from abstat import analyse, report

ap = argparse.ArgumentParser()
ap.add_argument("--blocks", type=int, nargs="+", default=[0, 1, 2, 3, 4])
a = ap.parse_args()
outdir = HERE / "results" / "assignment_ab"
outdir.mkdir(exist_ok=True)
blocks = [json.loads((HERE / "results" / f"assignment_block{i}.json").read_text()) for i in a.blocks]
aa = {"blocks": [{s: {"A": b[s]["base"], "B": b[s]["base2"]} for s in b["shapes"]} for b in blocks]}
summary = {}
for shape in blocks[0]["shapes"]:
    summary[shape] = {n: st.median([b["shapes"][shape]["median_us"][n] for b in blocks]) for n in blocks[0]["shapes"][shape]["median_us"]}
(outdir / "summary.json").write_text(json.dumps(summary, indent=1))
for arm in ("seg0", "seg300", "seg900", "seg1200"):
    doc = {"blocks": [{s: {"A": b[s]["base"], "B": b[s][arm]} for s in b["shapes"]} for b in blocks], "aa": aa}
    result = analyse(doc)
    (outdir / f"verdict_{arm}.json").write_text(json.dumps(result, indent=1))
    print(f"===== {arm}\n{report(result)}", flush=True)
