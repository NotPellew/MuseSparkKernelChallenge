#!/usr/bin/env python3
"""KPERM3 A/B profile read-out v2 (review F9).  Strict: any missing run / shape / kernel / inconsistent replay normalization is INVALID (exit 3).
  python3 bandwidth_report2.py --experts experts2.json --a A1.sqlite A2.sqlite --b B1.sqlite B2.sqlite --iters 20 [--chunk 64] [--dram dram.json]
Per arm and shape it reports, SEPARATELY:
  logical minimum bytes   = distinct local experts x 28,311,552 B (one copy of each touched expert)             [reference routing]
  dispatched bytes        = sum over experts of ceil(tokens/chunk) x 28,311,552 B  (each job re-streams its expert; chunk = --chunk,
                            default 64 = the c1b/WGS split size measured in dev/kb/moe_w4a16.md M-SPLIT-REREAD; an ASSUMPTION for other bases)
  profile MoE rate        = bytes / (nsys moe_fused kernel span per replay)  - a PROFILE rate, not the clean runtime, not a DRAM counter
  actual DRAM bytes       = UNAVAILABLE unless --dram supplies a separately collected counter pass (never inferred)
A rate above 4.8 TB/s is flagged '!': check the byte model (re-read/cache residency), the trace and the routing before concluding anything.
Time moved is reported as the aggregate moe_fused delta + all other kernels; no gather-only time is identifiable here.
Normalization is bound to the traces: moe_fused instances per shape range must be a positive multiple of --iters, and identical across the
runs of one arm."""
import argparse
import json
import math
import sqlite3
import statistics
import sys

BYTES_PER_EXPERT = 16_777_216 + 2_097_152 + 8_388_608 + 1_048_576
FLOOR_BW = 4.8e12


class Invalid(Exception):
    pass


def load(path, iters, nshapes):
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        cols = [r[1] for r in con.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")]
        if not cols:
            raise Invalid(f"{path}: no kernel table")
        name_col = "demangledName" if "demangledName" in cols else "shortName"
        if "graphNodeId" not in cols:
            raise Invalid(f"{path}: kernel table has no graphNodeId (graph-node tracing required to separate the flush)")
        ranges = {t: (s, e) for t, s, e in con.execute("SELECT text, start, end FROM NVTX_EVENTS WHERE text LIKE 'shape%'")}
        if len(ranges) != nshapes:
            raise Invalid(f"{path}: {len(ranges)} shape ranges, want {nshapes}")
        out = {}
        for shp, (s, e) in ranges.items():
            per, cnt = {}, 0
            for nm, ks, ke in con.execute(f"SELECT str.value, k.start, k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds str ON str.id = k.{name_col} "
                                          "WHERE k.start >= ? AND k.end <= ? AND k.graphNodeId IS NOT NULL AND k.graphNodeId != 0", (s, e)):
                per[nm] = per.get(nm, 0) + (ke - ks)
                cnt += "moe_fused" in nm
            if cnt == 0 or cnt % iters:
                raise Invalid(f"{path} {shp}: {cnt} moe_fused instances (want a positive multiple of iters={iters})")
            out[shp] = ({nm: t / iters for nm, t in per.items()}, cnt // iters)
        return out
    except sqlite3.Error as ex:
        raise Invalid(f"{path}: sqlite error {ex}")


def arm(paths, iters, n):
    runs = [load(p, iters, n) for p in paths]
    res = {}
    for s in runs[0]:
        for r in runs:
            if s not in r:
                raise Invalid(f"shape {s} missing in a run of the same arm")
        if len({r[s][1] for r in runs}) != 1:
            raise Invalid(f"{s}: moe_fused instances per replay differ across runs of one arm")
        names = set().union(*[r[s][0].keys() for r in runs])
        res[s] = ({nm: statistics.mean(r[s][0].get(nm, 0.0) for r in runs) for nm in names}, runs[0][s][1])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", required=True)
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--iters", type=int, required=True)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--dram", default=None)
    a = ap.parse_args()
    try:
        ex = json.load(open(a.experts))["shapes"]
        A, B = arm(a.a, a.iters, len(ex)), arm(a.b, a.iters, len(ex))
        if set(A) != set(B) or len(A) != len(ex):
            raise Invalid("A / B shape ranges differ")
        dram = json.load(open(a.dram)) if a.dram else {}
        print(f"profile (nsys) read-out; chunk={a.chunk} (assumed re-read split size); DRAM = " + ("counter pass supplied" if dram else "UNAVAILABLE"))
        print(f"{'shape':7s} {'T':>4s} {'dist':>4s} {'jobs':>4s} {'minMB':>7s} {'dispMB':>7s} | {'A moe us':>8s} {'A min TB/s':>10s} {'A disp TB/s':>11s} | "
              f"{'B moe us':>8s} {'B min TB/s':>10s} {'B disp TB/s':>11s} | {'dMoE us':>8s} {'dOther us':>9s}")
        for text, v in sorted(ex.items(), key=lambda kv: kv[1]["i"]):
            s = f"shape{v['i']}"
            if s not in A:
                raise Invalid(f"{s} missing")
            jobs = sum(math.ceil(n / a.chunk) for n in v["per_expert_tokens"] if n > 0)
            mn, dp = v["distinct_local_experts"] * BYTES_PER_EXPERT, jobs * BYTES_PER_EXPERT
            row = []
            for D in (A, B):
                d = D[s][0]
                moe = sum(t for n, t in d.items() if "moe_fused" in n)
                tot = sum(d.values())
                if not (moe > 0 and math.isfinite(moe)):
                    raise Invalid(f"{s}: non-positive moe time")
                row.append((moe / 1e3, tot / 1e3, mn / (moe * 1e-9) / 1e12, dp / (moe * 1e-9) / 1e12))
            fl = lambda x: "!" if x > 4.8 else " "
            print(f"{s:7s} {v['T']:4d} {v['distinct_local_experts']:4d} {jobs:4d} {mn / 1e6:7.1f} {dp / 1e6:7.1f} | {row[0][0]:8.1f} {row[0][2]:9.2f}{fl(row[0][2])} {row[0][3]:10.2f}{fl(row[0][3])} | "
                  f"{row[1][0]:8.1f} {row[1][2]:9.2f}{fl(row[1][2])} {row[1][3]:10.2f}{fl(row[1][3])} | {row[1][0] - row[0][0]:+8.1f} {(row[1][1] - row[1][0]) - (row[0][1] - row[0][0]):+9.1f}")
    except Invalid as e:
        print(f"BANDWIDTH_REPORT INVALID: {e}")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
