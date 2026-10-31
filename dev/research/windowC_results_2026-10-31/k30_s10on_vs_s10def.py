#!/usr/bin/env python3
"""DESCRIPTIVE: does s10on's wrong-path (no RR) row change routing, or only weights? (KernelLab 31y checked S9 call 0.)
Compares every s10on eager call with the s10def call of the same index, per case: expert ids equal? max |rwts diff|?
  .venv-judge/bin/python -I dev/research/windowC_results_2026-10-31/k30_s10on_vs_s10def.py h200/results/s10_skew_k30/pt
"""
import sys
from pathlib import Path
import torch
pt = Path(sys.argv[1])
for cs in ["S8", "S9", "U9", "S16", "U16", "S16F"]:
    a = torch.load(pt / f"s10on__{cs}.pt", map_location="cpu", weights_only=False)["eager"]
    b = torch.load(pt / f"s10def__{cs}.pt", map_location="cpu", weights_only=False)["eager"]
    ids_same = sum(torch.equal(x["rids"], y["rids"]) for x, y in zip(a, b))
    # ids as sets per token (order within top-8 may differ)
    set_same = sum(all(set(r1.tolist()) == set(r2.tolist()) for r1, r2 in zip(x["rids"], y["rids"])) for x, y in zip(a, b))
    dw = max((x["rwts"].float() - y["rwts"].float()).abs().max().item() for x, y in zip(a, b))
    dh = max((x["hidden"].float() - y["hidden"].float()).abs().max().item() for x, y in zip(a, b)) if "hidden" in a[0] else float("nan")
    print(f"{cs:5s} calls {len(a)}: rids bit-equal {ids_same}/{len(a)}, expert sets equal {set_same}/{len(a)}, max|d rwts| {dw:.3g}, max|d hidden| {dh:.3g}")
