#!/usr/bin/env python3
"""Router-row variants at U9 token 8 / S16F token 10: what differs (ids, weights by how many ulps); and per-token output
diffs between calls that share / do not share the router row."""
import sys
from pathlib import Path
import torch
PT = Path("h200/results/s10_skew/cases/pt")
SIDES = ["s10on", "s10off", "s10def", "s9on", "s9off", "s8d", "s8doff"]

def calls(r):
    return [("e%d" % i, c) for i, c in enumerate(r["eager"])] + [("g%d" % i, c) for i, c in enumerate(r["graph"])]

for case, tok in (("U9", 8), ("S16F", 10), ("S16F", 4), ("S16F", 11)):
    R = {s: torch.load(PT / f"{s}__{case}.pt") for s in SIDES}
    print(f"=== {case} token {tok}")
    seen = {}
    for s, r in R.items():
        for nm, c in calls(r):
            k = (tuple(c["rids"][tok].tolist()), tuple(c["rwts"][tok].view(torch.int32).tolist()))
            seen.setdefault(k, []).append(f"{s}.{nm}")
    keys = list(seen)
    for i, k in enumerate(keys):
        print(f"  v{i}: {len(seen[k])} calls; ids {k[0]}")
        print(f"       wts {[f'{v:.9g}' for v in torch.tensor(k[1], dtype=torch.int32).view(torch.float32).tolist()]}")
    if len(keys) > 1:
        a = torch.tensor(keys[0][1], dtype=torch.int32); b = torch.tensor(keys[1][1], dtype=torch.int32)
        print("  weight ulp diffs v1-v0:", (b - a).tolist(), " ids equal:", keys[0][0] == keys[1][0])
