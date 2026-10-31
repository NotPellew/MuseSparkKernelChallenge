#!/usr/bin/env python3
"""CLAIMED prepare-time estimate for the item-1 schedule. Not a measurement: it replays the per-build wall times that
the old structure measured on the judge-like H200 box (j1b_info.json, up to 5 concurrent builds) through the scheduler's
exact dispatch rule (list scheduling in plan order on W workers). It assumes a build takes the same wall time at any
concurrency, which is false when the box runs out of cores or RAM: the numbers below are lower bounds for W > 5.
Input numbers are read from the raw file by this script (nothing typed by hand)."""
import heapq
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
J1B = os.path.join(REPO, "h200/results/recovery_0762_0765_20261031T100922Z/j1b_rnx/j1b_info.json")


def load():
    d = json.load(open(J1B))
    t = {r["name"]: r["s"] for r in d["load_inline"] if r["ok"]}
    pick = lambda frag: [v for k, v in t.items() if frag in k]
    att = pick("np2b_muse_att")[0]
    moes = sorted([v for k, v in t.items() if "okc_moe_w4a16" in k], reverse=True)
    main = [v for k, v in t.items() if "okc_wgs1" in k and "okc_nw16" in k][0]
    others = [v for k, v in t.items() if "okc_moe_w4a16" in k and "okc_nw8_okc_tiny1" in k]
    return {"att7": att, "main": main, "moe_other": others, "bfp": pick("bf16proj")[0], "lt": pick("muse_cublaslt")[0],
            "gld": pick("gld_cublaslt")[0], "qbig": pick("qbig_")[0], "olayer": pick("olayer_")[0], "rl": pick("rl_")[0],
            "prepare_full_s": d["prepare_full_s"], "phases": d["phases"]}


def schedule(durs, workers):
    """durs: [(name, seconds)] in plan order; list scheduling. Returns {name: (start, end)}, makespan."""
    free = [(0.0, i) for i in range(workers)]
    heapq.heapify(free)
    out = {}
    for name, d in durs:
        t, i = heapq.heappop(free)
        out[name] = (t, t + d)
        heapq.heappush(free, (t + d, i))
    return out, max(e for _, e in out.values())


def plans(m):
    rnx = [("att7", m["att7"]), ("moe_main", m["main"])] + [(f"moe_o{i}", v) for i, v in enumerate(m["moe_other"])]
    rest = [("bfp", m["bfp"]), ("lt", m["lt"]), ("gld", m["gld"]), ("qbig", m["qbig"]), ("olayer", m["olayer"]), ("rl", m["rl"])]
    rnx2w = [("att7", m["att7"]), ("moe_main", m["main"])]
    return {"rnx2 (5 first-batch builds)": rnx + rest, "rnx2w (2 first-batch builds)": rnx2w + rest}


def main():
    m = load()
    full = m["prepare_full_s"]
    ph = m["phases"]
    first_join = ph["builds"]
    serial = m["bfp"] + m["lt"] + m["gld"]           # bfp build, v18 pool (= lt build), gld build: the old serial wall
    nonbuild = full - first_join - serial
    bank = ph["fa3 + Marlin bank"]
    lines = ["# prepare_fast item-1 schedule: CLAIMED estimates (replayed from measured per-build times)", "",
             f"Source: {os.path.relpath(J1B, REPO)} (cand_stack10rnx, same build layout as rnx2). prepare_full_s = {full} s (MEASURED).",
             f"MEASURED phases: first batch joined at {first_join} s; serial builds after it: bfp {m['bfp']} + lt/v18 pool {m['lt']} + gld {m['gld']} = {serial:.1f} s.",
             f"DERIVED: non-build wall = {full} - {first_join} - {serial:.1f} = {nonbuild:.1f} s (fa3 + Marlin bank phase was {bank} s of it).",
             "",
             "Model: each build keeps its measured wall time at any concurrency (CLAIMED, false once cores or RAM run out), consumers",
             "wait for their build, non-build work is unchanged. new_prepare = makespan_of_all_builds + non_build_after_the_last_build",
             "(bounded below by the first-batch join + the non-build work, bounded above by makespan + all non-build work).", ""]
    for label, plan in plans(m).items():
        lines += [f"## {label}", "", "| workers | makespan of all builds (s) | first-batch join (s) | est. prepare, item 1 only (s) | est. prepare, items 1+3 (s) |", "|---|---|---|---|---|"]
        nfirst = 5 if "rnx2 (" in label else 2
        for w in (1, 2, 3, 4, 5, 6, 7, 8, 11):
            sch, mk = schedule(plan, w)
            fj = max(sch[n][1] for n, _ in plan[:nfirst])
            est1 = mk + nonbuild * 0.5 if w >= 5 else mk + nonbuild
            est13 = est1 - bank
            lines.append(f"| {w} | {mk:.1f} | {fj:.1f} | {est1:.0f} | {est13:.0f} |")
        lines.append("")
    lines += ["Reading: the estimate column adds half of the non-build wall when workers >= 5 (part of it overlaps the tail",
              "of the builds) and all of it below that: both are guesses, not measurements. Memory and CPU limits of the judge",
              "VM were not measured, so W > 5 is an assumption to test, not a default; the delivered default is 5 (the old batch's",
              "concurrency). Root's prepare diagnostic (spec/PREPARE_DIAG_SPEC_draft.md) measures the real values."]
    out = os.path.join(HERE, "out", "lpt_estimates.md")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
