#!/usr/bin/env python3
"""The two measured stream curves side by side (job 0245 = USED; window B's bw pass = NOT used, P4 INSUFFICIENT) and the two no-op values
(window B graphfloor 0.476 us = USED; earlier cited 0.55 us = not used).  Descriptive only; the tables are built with the final set alone."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
R = ROOT / "dev/research/windowB_results_2026-10-31"
A = json.load(open(ROOT / "dev/research/timing_table/measured_floors_earlier/tt_stream.json"))
B = json.load(open(ROOT / "h200/results/floors_b/tt_stream.json"))
pa = {p["mb"]: p["tbps"] for p in A["points"]}; pb = {p["mb"]: p["tbps"] for p in B["points"]}
L = ["# stream curves: job 0245 (USED in the final tables) vs window B bw pass (NOT used: P4 INSUFFICIENT in its step-stamp window) -- MEASURED", "",
     "| MB | job 0245 TB/s (used) | window B bw pass TB/s (not used) | ratio |", "|---|---|---|---|"]
for mb in sorted(pa):
    L.append(f"| {mb:g} | {pa[mb]:.4f} | {pb.get(mb, float('nan')):.4f} | {pb.get(mb, float('nan'))/pa[mb]:.3f} |")
nA = json.load(open(ROOT / "dev/research/timing_table/measured_floors_earlier/tt_noop.json")); nB = json.load(open(ROOT / "h200/results/floors_b/tt_noop.json"))
L += ["", f"no-op launch (tt-noop-v1): USED = window B graphfloor {nB['noop_us']} us (modes {nB['modes']}: 0 plain, 1 PDL, 2); NOT used = earlier cited {nA['noop_us']} us (k-graphfloor job 0204, raw file not in repo)", "",
      "gemm_rate (bf16 cuBLAS, h200/results/floors_b/gemm_rate.json): window P4 INSUFFICIENT (8 < 10 busy samples, frozen tool); the samples present are clock-perturbed (SM 1440-1830 MHz, SW power cap in 3/8 busy samples); unused, not wired into any table.", ""]
(R / "floors_compare.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
