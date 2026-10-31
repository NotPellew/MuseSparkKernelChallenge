#!/usr/bin/env python3
"""DESCRIPTIVE profile of the blind-pass merge (no vote, nothing decided here): per table, how often the 4 reviewers agree per field.
  python3 -I disagree_profile.py <blind dir> <table name>"""
import json, sys
from collections import Counter
from pathlib import Path
B, t = Path(sys.argv[1]), sys.argv[2]
R = ["kimi", "deepseek", "codex", "kernellab"]
ans = {r: json.load(open(B / r / f"{t}.json")) for r in R}
n = len(ans[R[0]])
agree = Counter(); trip = Counter(); lowc = 0; kinds = {f: Counter() for f in ("why_kind", "needed", "cut_kind", "confidence")}
three = Counter()
for i in range(n):
    rows = [ans[r][i] for r in R]
    for f in ("why_kind", "needed", "cut_kind", "confidence"):
        vals = [x.get(f) for x in rows]
        for v in vals: kinds[f][v] += 1
        if len(set(vals)) == 1: agree[f] += 1
    keys = [(x.get("why_kind"), x.get("needed"), x.get("cut_kind")) for x in rows]
    if len(set(keys)) == 1:
        trip["all3_same"] += 1
        if any(x.get("confidence") == "low" for x in rows): lowc += 1
    c = Counter(keys).most_common(1)[0][1]
    three[c] += 1
print(f"{t}: {n} rows x {len(R)} reviewers")
for f in ("why_kind", "needed", "cut_kind", "confidence"):
    print(f"  {f:10s} all-4 agree on {agree[f]:3d}/{n} rows; values: {dict(kinds[f].most_common())}")
print(f"  why+needed+cut identical across all 4: {trip['all3_same']}/{n} (of these, blocked only by a 'low' confidence: {lowc})")
print(f"  largest identical (why, needed, cut) group per row: {dict(sorted(three.items()))}  (4 = all, 1 = all different)")
per = {r: Counter((x.get('why_kind'), x.get('needed')) for x in ans[r]) for r in R}
for r in R: print(f"  {r:9s} (why_kind, needed): {dict(per[r].most_common(4))}")
