#!/usr/bin/env python3
"""L59.r2 analysis, part 4 (retained data only): where the clean arms' worst row / block noise comes from (the summary's
row ulpmax 49, row excess 1.78e-3, row |bias| 1.35, iso1024 block ulpmax 6), and whether M0d and stock share it.
  .venv/bin/python -I serving/m0_20261104_gate/l59r2/noise_rows.py > serving/m0_20261104_gate/l59r2/noise_rows.json"""
import csv, gzip, json
from collections import Counter, defaultdict
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
ITEMS = REPO / "h200/results/gate_20261104T190317Z/raw_results/03_measure/run/items"
F = lambda v: float(v) if v not in ("", "nan", "None") else float("nan")   # noqa: E731
rows, blocks = [], []
for f in sorted(ITEMS.glob("*_rows.csv.gz")):
    rows += list(csv.DictReader(gzip.open(f, "rt")))
for f in sorted(ITEMS.glob("*_blocks.csv")):
    blocks += list(csv.DictReader(open(f)))
key = lambda r: (r["layer"], r["rank"], r["case"], r["row"])   # noqa: E731
by = defaultdict(dict)
for r in rows:
    by[key(r)][r["arm"]] = r
out = {"rows": len(rows), "blocks": len(blocks)}


def pick(r, cols=("layer", "rank", "case", "arm", "row", "rel", "excess", "bias", "n_sig", "ulpmax", "ndiff", "n2p_sig", "share", "dom_n")):
    return {c: r[c] for c in cols}


def top(stat, n=8, absval=False):
    rs = sorted(rows, key=lambda r: -(abs(F(r[stat])) if absval else F(r[stat])) if F(r[stat]) == F(r[stat]) else 0)[:n]
    res = []
    for r in rs:
        other = by[key(r)]["stock" if r["arm"] == "m0d" else "m0d"]
        res.append({"this": pick(r), "other_arm_same_row": pick(other)})
    return res


out["top_row_ulpmax"] = top("ulpmax")
out["top_row_excess"] = top("excess")
out["top_row_abs_bias"] = top("bias", absval=True)
# row ulpmax distribution per arm and case kind
hist = {a: Counter() for a in ("m0d", "stock")}
kind = {a: defaultdict(Counter) for a in ("m0d", "stock")}
for r in rows:
    u = int(F(r["ulpmax"]))
    b = "0" if u == 0 else "1" if u == 1 else "2" if u == 2 else "3-5" if u <= 5 else "6-10" if u <= 10 else ">10"
    hist[r["arm"]][b] += 1
    kind[r["arm"]]["iso" if r["case"].startswith("iso") else "T"][b] += 1
out["row_ulpmax_hist"] = {a: dict(h) for a, h in hist.items()}
out["row_ulpmax_hist_by_kind"] = {a: {k: dict(v) for k, v in d.items()} for a, d in kind.items()}
# same rows: is M0d's ulpmax > 10 row also > 10 in stock?
both = Counter()
for k, d in by.items():
    if "m0d" in d and "stock" in d:
        m, s = int(F(d["m0d"]["ulpmax"])) > 10, int(F(d["stock"]["ulpmax"])) > 10
        both[f"m0d>{10}:{m} stock>{10}:{s}"] += 1
out["rows_ulpmax_over_10_both_arms"] = dict(both)
iso1024 = [b for b in blocks if b["case"] == "iso1024"]
iso1024.sort(key=lambda b: -F(b["ulpmax"]))
out["top_iso1024_block_ulpmax"] = [{c: b[c] for c in ("layer", "rank", "arm", "block", "rel", "excess", "bias", "ulpmax", "ndiff", "n1")} for b in iso1024[:10]]
out["iso1024_block_ulpmax_hist"] = {a: dict(Counter(int(F(b["ulpmax"])) for b in iso1024 if b["arm"] == a)) for a in ("m0d", "stock")}
iso1024.sort(key=lambda b: -F(b["excess"]))
out["top_iso1024_block_excess"] = [{c: b[c] for c in ("layer", "rank", "arm", "block", "rel", "excess", "bias", "ulpmax", "ndiff", "n1")} for b in iso1024[:6]]
# the iso32 single-row blocks of L59.r2: the whole spread
l = [b for b in blocks if b["layer"] == "59" and b["rank"] == "2" and b["case"] == "iso32"]
out["L59r2_iso32_rows"] = {a: [[int(b["block"]), F(b["rel"]), int(F(b["ulpmax"])), int(F(b["ndiff"]))] for b in l if b["arm"] == a] for a in ("m0d", "stock")}
print(json.dumps(out, indent=1))
