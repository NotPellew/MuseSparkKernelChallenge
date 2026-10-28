#!/usr/bin/env python3
"""Summarize full-kernel deep measurements; no adoption verdict from one block."""
import argparse
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--blocks", type=int, nargs="+", default=[0])
a = ap.parse_args()
blocks = [json.loads((HERE / "results" / f"deep_block{i}.json").read_text()) for i in a.blocks]
out = {}
for shape in blocks[0]["shapes"]:
    names = blocks[0]["shapes"][shape]["median_us"]
    med = {n: st.median([b["shapes"][shape]["median_us"][n] for b in blocks]) for n in names}
    base = med["base"]
    derived = {
        "exposed_compute_base_minus_nocomp": base - med["nocomp"],
        "page_index_noload_minus_noload2": med["noload"] - med["noload2"],
        "red_and_traffic_base_minus_nored": base - med["nored"],
        "grid_finalize_nored_minus_nofin": med["nored"] - med["nofin"],
        "grid4_over_base": med["grid4"] / base - 1,
        "grid6_over_base": med["grid6"] / base - 1,
        "swaphalf_over_base": med["swaphalf"] / base - 1,
        "grid4swap_over_base": med["grid4swap"] / base - 1,
        "aa_base2_over_base": med["base2"] / base - 1,
    }
    out[shape] = {"median_us": med, "derived_us_or_ratio": derived}
    print("\n", shape)
    for n, v in med.items():
        print(f"{n:12s} {v:8.3f} us")
    for n, v in derived.items():
        print(f"{n:42s} {v:8.4f}")
(HERE / "results" / "deep_summary.json").write_text(json.dumps(out, indent=1))
for i in a.blocks:
    p = HERE / "results" / f"deep_profile{i}.json"
    if not p.exists():
        continue
    prof = json.loads(p.read_text())
    for shape, r in prof.items():
        print(f"\nPROFILE block{i} {shape}: segments={r['segments_per_cta']} tail={r['slowest_finalize_minus_median_us']:.3f} us")
        for name, v in r["intervals_us"].items():
            print(f"{name:24s} median={v['median']:8.3f} mean={v['mean']:8.3f} p95={v['p95']:8.3f} max={v['max']:8.3f}")
