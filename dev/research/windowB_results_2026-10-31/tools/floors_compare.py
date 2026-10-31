#!/usr/bin/env python3
"""floors A (earlier measured) vs floors B (this window) -- reported side by side, never mixed. Reads the two stream/no-op files and the built tables."""
import csv, glob, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
R = ROOT / "dev/research/windowB_results_2026-10-31"
A = json.load(open(ROOT / "dev/research/timing_table/measured_floors_earlier/tt_stream.json"))
B = json.load(open(ROOT / "h200/results/floors_b/tt_stream.json"))
pa = {p["mb"]: p["tbps"] for p in A["points"]}; pb = {p["mb"]: p["tbps"] for p in B["points"]}
L = ["# floors A (earlier measured) vs floors B (this window, h200/results/floors_b) -- MEASURED, side by side", "",
     "floors_b smi.csv is INVALID as a whole under P4 (SM 1440-1830, sw_power_cap 3/25 busy samples); the graphfloor pass alone was VALID (17 busy samples, 1830 MHz, no cap) -- KernelLab has not ruled whether a per-pass reading is allowed; tables are built with BOTH sets and never mixed.", "",
     "| MB | A TB/s (earlier) | B TB/s (window B) | B/A |", "|---|---|---|---|"]
for mb in sorted(pa):
    L.append(f"| {mb:g} | {pa[mb]:.4f} | {pb.get(mb, float('nan')):.4f} | {pb.get(mb, float('nan'))/pa[mb]:.3f} |")
nA = json.load(open(ROOT / "dev/research/timing_table/measured_floors_earlier/tt_noop.json")); nB = json.load(open(ROOT / "h200/results/floors_b/tt_noop.json"))
L += ["", f"no-op launch (tt-noop-v1): A {nA['noop_us']} us (cited, k-graphfloor job 0204 slope 0.55-0.59 PDL, 0.66 plain; raw file not in repo); B {nB['noop_us']} us (modes {nB['modes']}: 0 = plain 0.631, 1 = PDL 0.484, 2 = {nB['modes']['2']}; smallest over modes)", "",
      "gemm_rate (bf16 cuBLAS, floors_b/gemm_rate.json, graph-replay incl. launch, 1-3 % at m=753): not wired into tt-stream; see README.", "", "## effect on the built tables (floorsA vs floorsB; same inputs)", "",
      "| table | rows | rows with floor_achievable differing > 1 % | max rel diff | rows whose floor_kind differs | rows ranked differently (top-10 by gain_achievable) |", "|---|---|---|---|---|---|"]
def load(p):
    return list(csv.DictReader(open(p)))
for fa in sorted(glob.glob(str(R / "out_floorsA/*/*_numeric.csv"))):
    fb = fa.replace("floorsA", "floorsB")
    ra, rb = load(fa), load(fb)
    key = lambda r: r["row_id"].split("|", 1)[1]
    ia = {key(r): r for r in ra}; ib = {key(r): r for r in rb}
    nd = 0; mx = 0.0; nk = 0
    for k, a in ia.items():
        b = ib.get(k)
        if not b: continue
        try:
            x, y = float(a["floor_achievable_us"]), float(b["floor_achievable_us"])
            if x > 0:
                rel = abs(y / x - 1)
                mx = max(mx, rel); nd += rel > 0.01
        except ValueError:
            pass
        nk += a["floor_kind"] != b["floor_kind"]
    def top(rows):
        s = [r for r in rows if r["op_type"] in ("kernel", "group") and r["gain_achievable_us"] not in ("", None)]
        s.sort(key=lambda r: -float(r["gain_achievable_us"]) if r["gain_achievable_us"].replace(".", "", 1).replace("-", "", 1).isdigit() else 0)
        return [r["row_id"].split("|", 1)[1] for r in s[:10]]
    ta, tb = top(ra), top(rb)
    L.append(f"| {Path(fa).name.split('__')[0]} | {len(ra)} | {nd} | {mx*100:.1f} % | {nk} | {sum(1 for i in range(10) if i < len(ta) and i < len(tb) and ta[i] != tb[i])} |")
(R / "floors_compare.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
