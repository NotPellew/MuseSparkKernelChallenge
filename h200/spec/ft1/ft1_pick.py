#!/usr/bin/env python3
"""FT-1 P3 kernel pick (CPU, runs on the box between P2 and P3): the ncu --kernel-name regex for one problem.

  python3 h200/spec/ft1/ft1_pick.py <decode|moe|attn> [--res h200/results/ft1]   -> prints the regex, writes p3/pick.json

Rule (fixed before any data): at each P3 shape (ft1_common.NCU_SHAPES) and file, rank the kernels by excess =
nsys rule-A exclusive - (their role floor x their share of the role's exclusive time); take the top NCU_TOP_N (8); the
regex = the union of their function stems (template arguments dropped, so every instance of a stem is profiled: e.g. all
sk2_kernel launches) + the _ft1_marker kernel. Without P2 data: the fixed per-problem fallback (every kernel family).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import ft1_common as C
import ft1_floors as F
import ft1_report as R
import ft1_trace as T

FALLBACK = {"decode": ["sk2_kernel", "moe_fused", "attn_kernel", "_boundary", "_route", "nvjet", "qb_kernel", "ol_projection",
                       "rl_early_projection"],
            "moe": ["moe_fused"], "attn": ["attn_kernel", "attn_combine"]}


def stem(name: str) -> str:
    n = name.replace("void ", "")
    n = re.split(r"[<(]", n, maxsplit=1)[0]
    return n.split("::")[-1].strip()


def pick(pkey: str, res: Path):
    d = res / pkey / "p2"
    cases = C.judge_cases(pkey)
    chosen, why, rest = [], [], []
    for s in [f["role"] for f in C.files(pkey)]:
        ns = R.nsys_side(d, s)
        for i in C.NCU_SHAPES[pkey]:
            seg = ns.get(i)
            if not seg:
                continue
            c = cases[i]
            bsv = F.backsolve(pkey, c, c.get("_judge_sol_ns", c["_floor_us"] * 1e3))
            rl = T.roles(pkey, seg["names"], seg["T"])
            rf = F.role_floors_us(pkey, F.components(pkey, c, bsv["router_load"], bsv["router_distinct"]), list(dict.fromkeys(rl)))
            tot = {}
            for k, r in zip(seg["kernels"], rl):
                tot[r] = tot.get(r, 0.0) + k["exA"]
            ex = []
            for k, r in zip(seg["kernels"], rl):
                share = k["exA"] / tot[r] if tot[r] else 0.0
                ex.append((k["exA"] - rf.get(r, 0.0) * share, k["name"], r))
            ranked = sorted(ex, reverse=True)
            for e, n, r in ranked[:C.NCU_TOP_N]:
                why.append({"side": s, "idx": i, "kernel": T.short(n), "role": r, "excess_us": round(e, 3)})
                if stem(n) not in chosen:
                    chosen.append(stem(n))
            for e, n, r in ranked[C.NCU_TOP_N:]:   # outside the top-N (KernelLab zzc): logged, never silent
                rest.append({"side": s, "idx": i, "kernel": T.short(n), "role": r, "excess_us": round(e, 3), "_stem": stem(n)})
    src = "P2 top-N"
    if not chosen:
        chosen, src = list(FALLBACK[pkey]), "fallback (no P2 data)"
    rx = "regex:" + "|".join(["_ft1_marker"] + [re.escape(x) for x in chosen])
    for x in rest:   # its stem may be profiled anyway (the regex takes every instance of a chosen stem)
        x["stem_profiled"] = x.pop("_stem") in chosen
    lost = [x for x in rest if not x["stem_profiled"]]
    if lost:
        print(f"pick {pkey}: {len(lost)} kernel rows outside the top-{C.NCU_TOP_N} with an unprofiled stem (no phase data): "
              + "; ".join(sorted({x['kernel'] for x in lost}))[:400], file=sys.stderr)
    (res / pkey / "p3").mkdir(parents=True, exist_ok=True)
    (res / pkey / "p3" / "pick.json").write_text(json.dumps({"source": src, "stems": chosen, "regex": rx, "ranked": why,
                                                            "outside_top_n": rest}, indent=1))
    return rx, src


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("problem", choices=list(C.PROBLEMS))
    ap.add_argument("--res", default=str(C.RESULTS))
    a = ap.parse_args()
    rx, src = pick(a.problem, Path(a.res))
    print(rx)
