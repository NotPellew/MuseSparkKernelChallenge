#!/usr/bin/env python3
"""MoE holes desk bound (tail + combine, wait + route) on c1b 832a2eae, from MEASURED stamps (box 0564, stamp copy
stx_c1b.py 13d9a5d2, OKC_DEBUG + OKC_STX, judge + vj_ab seeds; us from the earliest CTA start; DBG-inflated).
Holes per shape (MEASURED): route end, B spread = b_done_max - b_done (median CTA), barrier = barrier_pass - b_done_max,
combine = exit_max - barrier_pass. Removable parts are ESTIMATED with the floors below; score = geomean over the 6 board
loads of t / (t - saved), board times MEASURED (29u section 3, c1b era).
  python3 problems/moe_w4a16/holes/bound.py
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
BOARD_US = {1: 25.6, 16: 99.8, 32: 125.5, 8: 68.4, 128: 182.6, 256: 222.5}  # MEASURED (29u s3)
# ESTIMATED floors
RANDOM_SPREAD = 1.6   # max - median of a 132-CTA random B end, sd 0.4-0.9 us (decode 0415 re-analysis) x ~2.4
BARRIER_FLOOR = 0.5   # CTA_SYNC + one atomic + one acquire poll round trip
PASS1_US = 1.0        # one dependent L2 round trip per final item (skinny FINCOL + FINPF MEASURED 0.64-0.96 us)

cases = [json.loads(l.split("STX_CASE ", 1)[1]) for l in open(os.path.join(HERE, "results/stx_c1b_0564.log")) if "STX_CASE" in l]
rows = []
for c in cases:
    bs, wgs = c["bs"], c["build"] == "WGS"
    r = dict(bs=bs, seed=c["seedtag"], build=c["build"], route=c["route"], first_w=c["first_w"], first_mma=c["first_mma"],
             issue=c["prod_first_issue"], spread=c["b_done_max"] - c["b_done"], barrier=c["barrier_pass"] - c["b_done_max"],
             combine=c["exit_max"] - c["barrier_pass"], combine_med=c["exit"] - c["barrier_pass"])
    # route: skinny builds pre-issue weights at entry (FAST1): route is off the first-MMA path when it ends first
    r["route_cp"] = max(0.0, r["route"] - r["first_w"]) if not wgs else r["issue"]  # WGS: weights wait for route+gather+join
    r["route_rm_upper"] = 0.0 if not wgs else r["issue"] - r["route"]               # issue at route end (structural x path)
    r["spread_rm"] = max(0.0, r["spread"] - RANDOM_SPREAD) if wgs else 0.0          # skinny: equal-cost units (29c), random
    r["barrier_rm"] = max(0.0, r["barrier"] - BARRIER_FLOOR)
    rounds = math.ceil(bs / 132)
    r["combine_rm"] = max(0.0, r["combine"] - PASS1_US * rounds) if wgs else max(0.0, r["combine"] - 0.6)
    rows.append(r)


def score(saved):
    return math.exp(sum(math.log(t / (t - saved.get(bs, 0.0))) for bs, t in BOARD_US.items()) / len(BOARD_US))


out = {"rows": rows, "levers": {}}
hdr = "| bs | seed | build | route end | first W / issue | first MMA | B spread | barrier | combine max (med) |"
print(hdr)
print("|" + "---|" * 9)
for r in rows:
    fw = f"{r['first_w']:.2f}" + (f" / {r['issue']:.2f}" if r["issue"] else "")
    print(f"| {r['bs']} | {r['seed']} | {r['build']} | {r['route']:.2f} | {fw} | {r['first_mma']:.2f} | {r['spread']:.2f} | "
          f"{r['barrier']:.2f} | {r['combine']:.2f} ({r['combine_med']:.2f}) |")
for seed in ("judge", "vjab"):
    sel = {r["bs"]: r for r in rows if r["seed"] == seed}
    for key in ("spread_rm", "combine_rm", "barrier_rm", "route_rm_upper"):
        saved = {bs: sel[bs][key] for bs in sel}
        out["levers"][f"{seed}.{key}"] = {"saved_us": saved, "score_x": score(saved)}
        print(f"{seed:5s} {key:15s} " + " ".join(f"bs{bs}:{v:.2f}" for bs, v in sorted(saved.items())) + f"  -> x{score(saved):.4f}")
json.dump(out, open(os.path.join(HERE, "results/bound.json"), "w"), indent=1)
