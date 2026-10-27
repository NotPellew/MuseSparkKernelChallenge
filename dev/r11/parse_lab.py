"""Parse the LABR / LABU / LABN / LABROU lines of an r11 lab check log and propose R11_OURS.

usage: python3 dev/r11/parse_lab.py <log-or-status.json> [--thr 1.03] [--soft 1.00]
Rule: a sampled m is 'ours' if its lab ratio (F.linear net time / r10_d route net time) >= thr. R11_OURS ranges are maximal runs of
consecutive sampled m (m <= 64 every m; above, every 4th) that are all >= thr; the scored m (1, 8, 16, 32, 128, 256) are always ours
and only inform. A run may bridge ONE sampled point whose ratio is in [soft, thr) when both neighbours are >= thr (noise floor).
Everything else is F.linear. Also prints the NULL spread and the points where the OLD (r10_d) route lost (< 0.99).
"""
import argparse
import json
import re
import sys

SCORED = (1, 8, 16, 32, 128, 256)
ap = argparse.ArgumentParser()
ap.add_argument("path")
ap.add_argument("--thr", type=float, default=1.03)
ap.add_argument("--soft", type=float, default=1.00)
a = ap.parse_args()
txt = open(a.path).read()
if a.path.endswith(".json"):
    d = json.loads(txt)
    txt = d.get("log_tail") or d.get("log") or txt
names = {"poo": "pooler", "unp": "unpooler", "qkv": "qkv_gate", "o": "o"}
dense = {}
for line in txt.splitlines():
    mt = re.match(r"LABR (\w+) (.*)", line)
    if mt:
        dense[names[mt.group(1)]] = sorted((int(p.split(":")[0]), int(p.split(":")[1]) / 100.0) for p in mt.group(2).split())
for line in txt.splitlines():
    if line.startswith("LABN"):
        vals = [int(x.split("=")[1]) / 100.0 for x in line.split()[-100:] if "=" in x and x.split("=")[1].isdigit()]
        if vals:
            print(f"NULL (F.linear vs F.linear) n={len(vals)} min {min(vals):.2f} max {max(vals):.2f} mean {sum(vals) / len(vals):.3f}")
    if line.startswith("LABROU"):
        print(line[:600])
ours = {}
for layer, rows in dense.items():
    ms = [m for m, _ in rows]
    r = dict(rows)
    keep = []
    for i, m in enumerate(ms):
        if m in SCORED:
            continue
        ok = r[m] >= a.thr
        if not ok and a.soft <= r[m] < a.thr and 0 < i < len(ms) - 1:
            ok = r[ms[i - 1]] >= a.thr and r[ms[i + 1]] >= a.thr
        keep.append((m, ok))
    runs, cur = [], None
    for m, ok in keep:
        if ok:
            cur = [m, m] if cur is None else [cur[0], m]
        elif cur is not None:
            runs.append(tuple(cur))
            cur = None
    if cur is not None:
        runs.append(tuple(cur))
    # scored m inside / adjacent: extend a run to include scored m it touches (they are ours anyway)
    ours[layer] = runs
    loses = [(m, v) for m, v in rows if v < 0.99 and m not in SCORED]
    print(f"{layer:9s} ours-ranges {runs}")
    print(f"          points <0.99 (not scored): {' '.join(f'{m}:{v:.2f}' for m, v in loses)}")
    sc = " ".join(f"{m}:{r[m]:.2f}" for m in SCORED if m in r)
    print(f"          scored m (informational): {sc}")
print("R11_OURS proposal (router stays (1, 256)):")
print(repr({**{l: tuple(v) for l, v in ours.items()}, "router": ((1, 256),)}))
