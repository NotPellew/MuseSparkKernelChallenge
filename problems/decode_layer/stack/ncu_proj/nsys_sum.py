#!/usr/bin/env python3
"""Kernel timeline of h200/nsys.sh traces (graph replays, cold L2 flush between them) -> per-position medians, the sk2
durations for the ncu cross-check, and KernelLab's L2 gap rule (GROKBOT_answer_2026-10-29zo, L2).

  python3 nsys_sum.py <dir> TAG [TAG ...]      reads <dir>/s8d_<TAG>_cuda_gpu_trace.csv, writes <dir>/sk2_durations.csv

Replays are split at the `_replica_flush` kernel. Per kernel position (median over replays, us): duration, gap = start -
previous kernel's end (negative = PDL overlap), exposed = max(0, end - max(start, latest end of ALL earlier kernels)). sk2 instances are named by
launch order (4 per replay -> qkv, o, pr, un; otherwise sk2#k).
L2 rule, only for tags T128 / T256: A = moe_fused start - previous kernel's end (router / top-8), B = next kernel's start
- moe_fused end; visible = max(0, A) + max(0, B). GO (prologue fold on the build list) if visible >= 1.5 us at BOTH,
CLOSE if < 1 us at EITHER, else GRAY. Exit 1 if a trace is missing, a replay's kernel list differs from the others, or
moe_fused is missing at T128 / T256.
"""
from __future__ import annotations

import csv
import re
import statistics
import sys
from collections import Counter
from pathlib import Path


def short(name: str) -> str:
    n = re.sub(r"^void ", "", name).replace("(anonymous namespace)::", "").replace("<unnamed>::", "")
    n = n.split("<")[0].split("(")[0]
    return n.split("::")[-1]


def replays(path: Path):
    rows = list(csv.DictReader(open(path, errors="replace")))
    out, cur = [], None
    for r in rows:
        name = r.get("Name", "")
        if "_replica_flush" in name:
            cur = []
            out.append(cur)
            continue
        if cur is None or not r.get("GrdX"):   # memcpy / memset rows have no grid
            continue
        s, d = float(r["Start (ns)"]) / 1e3, float(r["Duration (ns)"]) / 1e3
        cur.append({"name": short(name), "grid": r["GrdX"], "start": s, "end": s + d, "dur": d})
    return [x for x in out if x]


def main():
    d = Path(sys.argv[1])
    tags = sys.argv[2:]
    fail = 0
    sk2_rows, l2 = [], {}
    for tag in tags:
        p = d / f"s8d_{tag}_cuda_gpu_trace.csv"
        if not p.exists():
            print(f"NSYS_SUM FAIL: {p} missing")
            fail = 1
            continue
        reps = replays(p)
        sig = Counter(tuple(k["name"] for k in r) for r in reps)
        main_sig, n_main = sig.most_common(1)[0]
        if len(sig) > 1:
            print(f"NSYS_SUM FAIL: {tag}: {len(sig)} different kernel lists over {len(reps)} replays")
            fail = 1
        reps = [r for r in reps if tuple(k["name"] for k in r) == main_sig]
        print(f"== {tag}: {len(reps)} replays x {len(main_sig)} kernels (medians, us)")
        print("pos | kernel | grid | dur | gap | exposed | start_rel")
        med = []
        for i in range(len(main_sig)):
            def m(f):
                return statistics.median(f(r) for r in reps)
            dur = m(lambda r: r[i]["dur"])
            gap = m(lambda r: r[i]["start"] - r[i - 1]["end"]) if i else 0.0
            exp_ = m(lambda r: max(0.0, r[i]["end"] - max(r[i]["start"], max(k["end"] for k in r[:i])))) if i else dur
            rel = m(lambda r: r[i]["start"] - r[0]["start"])
            med.append({"name": main_sig[i], "dur": dur, "gap": gap, "exposed": exp_})
            print(f"{i} | {main_sig[i]} | {reps[0][i]['grid']} | {dur:.2f} | {gap:+.2f} | {exp_:.2f} | {rel:.2f}")
        span = statistics.median(r[-1]["end"] - r[0]["start"] for r in reps)
        print(f"{tag} span first start -> last end: {span:.2f} us")
        sk2 = [k for k in med if k["name"] == "sk2_kernel"]
        names = ["qkv", "o", "pr", "un"] if len(sk2) == 4 else [f"sk2#{j}" for j in range(len(sk2))]
        for role, k in zip(names, sk2):
            sk2_rows.append({"tag": tag, "kernel": role, "nsys_dur_us": round(k["dur"], 3),
                             "nsys_exposed_us": round(k["exposed"], 3)})
        if tag in ("T128", "T256"):
            idx = [i for i, k in enumerate(med) if k["name"] == "moe_fused"]
            if not idx or idx[0] == 0 or idx[0] == len(med) - 1:
                print(f"NSYS_SUM FAIL: {tag}: moe_fused missing or at the edge")
                fail = 1
                continue
            i = idx[0]
            a, b = med[i]["gap"], med[i + 1]["gap"]
            vis = max(0.0, a) + max(0.0, b)
            l2[tag] = vis
            print(f"L2 {tag}: A ({med[i - 1]['name']} end -> moe_fused start) {a:+.2f} us, B (moe_fused end -> "
                  f"{med[i + 1]['name']} start) {b:+.2f} us, visible {vis:.2f} us")
    with open(d / "sk2_durations.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["tag", "kernel", "nsys_dur_us", "nsys_exposed_us"])
        w.writeheader()
        w.writerows(sk2_rows)
    if "T128" in l2 and "T256" in l2:
        v = (l2["T128"], l2["T256"])
        dec = "GO" if min(v) >= 1.5 else ("CLOSE" if min(v) < 1.0 else "GRAY")
        print(f"L2_DECISION {dec} (visible T128 {v[0]:.2f} us, T256 {v[1]:.2f} us; GO >= 1.5 at both, CLOSE < 1 at either)")
    print("NSYS_SUM OK" if not fail else "NSYS_SUM FAILED")
    sys.exit(fail)


if __name__ == "__main__":
    main()
