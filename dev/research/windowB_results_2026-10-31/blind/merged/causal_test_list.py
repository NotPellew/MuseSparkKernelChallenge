#!/usr/bin/env python3
"""DESCRIPTIVE: rank the agent-table GROUP rows by the time above the achievable floor, next to the 4 blind reviewers' needed / cut_kind and the
falsifiers they proposed. No vote, no verdict: every row is DISAGREE in the merge; this only orders the causal tests (numbers copied from the table).
  python3 -I causal_test_list.py <final dir> <blind dir> <table> [--top N] > out.md"""
import csv, json, sys
from pathlib import Path
F, B, t = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
top = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 15
R = ["kimi", "deepseek", "codex", "kernellab"]
rows = list(csv.DictReader(open(F / f"{t}_agent.csv")))
ans = {r: json.load(open(B / r / f"{t}.json")) for r in R}
def num(x):
    try: return float(x)
    except (TypeError, ValueError): return None
items = []
for i, row in enumerate(rows):
    if row["row_kind"] != "GROUP": continue
    g = num(row.get("gain_ach_sum_us")); s = num(row.get("gain_nom_score_pct_sum"))
    items.append((g if g is not None else -1, i, row, s))
items.sort(key=lambda x: -x[0])
print(f"# Causal-test list from the blind reasons pass: {t} (DESCRIPTIVE; all rows DISAGREE, no vote)\n")
print(f"Source: `{F / (t + '_agent.csv')}` (GROUP rows only, sorted by `gain_ach_sum_us` = time above the achievable floor summed over the table's shapes); reviewers {', '.join(R)}.")
print("`cuttable n/4` counts reviewers answering needed=cuttable. Falsifiers are quoted from the reviewers (first 160 chars), never merged into one.\n")
print("| # | row | op / role / phase | gain_ach_sum_us | gain_nom_score_pct_sum | ratio_nom_median | needed (k/d/c/KL) | cut_kind (k/d/c/KL) | cuttable n/4 |")
print("|---|---|---|---|---|---|---|---|---|")
for k, (g, i, row, s) in enumerate(items[:top], 1):
    nd = "/".join(ans[r][i]["needed"] for r in R); ck = "/".join(ans[r][i]["cut_kind"] for r in R)
    nc = sum(ans[r][i]["needed"] == "cuttable" for r in R)
    print(f"| {k} | {i} | {row['op_type']} / {row['role']} / {row['phase']} | {row.get('gain_ach_sum_us')} | {row.get('gain_nom_score_pct_sum')} | {row.get('ratio_nom_median')} | {nd} | {ck} | {nc} |")
print("\n## Falsifiers proposed per row (top rows)\n")
for k, (g, i, row, s) in enumerate(items[:top], 1):
    print(f"**{k}. row {i}: {row['op_type']} / {row['role']} / {row['phase']}** (gain_ach_sum_us {row.get('gain_ach_sum_us')})")
    for r in R:
        a = ans[r][i]
        print(f"- {r} ({a['why_kind']}, {a['needed']}, {a['cut_kind']}, conf {a['confidence']}): {(a.get('falsifier') or '-')[:160]}")
    print()
