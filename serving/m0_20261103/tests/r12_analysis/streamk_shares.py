#!/usr/bin/env python3
"""Round 12, item 1(a): which T can make M0c's WGS kernel nondeterministic? An exact Python port of the kernel's
stream-K stage assignment (wgs_prefix / wgs_stage_at / wgs_range, job building; out_m0c module CUDA_SRC) on the H200
grid (132 CTAs), over the MoE board's own routing generator (problems/moe_w4a16/reference.py, on CPU: the box's CUDA
RNG draws other routings of the same distribution).

Mechanism (source): a unit (256 rows x 16 stages) cut between CTAs is merged by every share doing
red.global.add.v4.f32 of its FP32 partial into one zeroed fixup slot; the finisher reads the slot. Two shares commute
exactly ((0 + a) + b == (0 + b) + a); three or more do not (FP32 addition is not associative), so the sum, and after
BF16 rounding sometimes the output, depends on arrival order.
Round 13 correction (Sol R12-S1): the round-12 text here also blamed "the post-expert norm's per-row sum of squares, an
FP32 atomicAdd over a job's 16 phase-B units" for the tiny T256 spread. That is FALSE for the active path: the serving
build sets OKC_WGSFINSS=1, its phase-B epilogue writes y only, and its final pass forms each route's sum of squares with
per-thread sums, warp shuffles and a fixed-order sum of the 16 warps' partials; the atomicAdd(ss_cur(), ...) sites are in
the skinny / fat paths, which a WGS build never compiles in (MEASURED: tests/m0d_sass_inventory.py, the only float
atomic in the SASS is the stream-K REDG.E.ADD.F32x4). Also, "none at T256" holds for these board routings only, not for
every soak input: the soak's hot_input (one local expert with every token: four 64-token jobs at T256) gives 56 phase-B
units of three shares (Sol, MEASURED CPU); the hot-input rows below show it.

  python3 -I serving/m0_20261103/tests/r12_analysis/streamk_shares.py     # CPU only
"""
import collections
import importlib.util
import json
import statistics
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "problems/moe_w4a16"))   # reference.py imports its sibling checks.py / nvfp4.py
spec = importlib.util.spec_from_file_location("moe_board_ref", REPO / "problems/moe_w4a16/reference.py")
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)

G = 132                                     # gridDim.x = multi_processor_count on the H200 (module: "grid")
WGS_CA = [112, 135, 140, 158, 173, 185, 200, 207]   # OKC_WGSA
WGS_CB = [100, 104, 115, 123, 132, 144, 156, 174]   # OKC_WGSB
U = (80, 70)                                # OKC_WGSU, OKC_WGSUB (per-unit epilogue cost, before stage 0)
SK_T, FT_T = 8, 64


def cost(pb, cnt):
    return (WGS_CB if pb else WGS_CA)[((cnt + 7) >> 3) - 1]


def jobs(counts):
    """Job token counts in kernel order: fat jobs (an expert with > SK_T tokens, FT_T-token chunks), then skinny."""
    fat, skinny = [], []
    for tot in counts:
        if tot > SK_T:
            fat += [min(FT_T, tot - q * FT_T) for q in range((tot + FT_T - 1) // FT_T)]
        elif tot > 0:
            skinny.append(tot)
    return fat + skinny


def prefix(jc, pb):
    pre, acc = [], 0
    for c in jc:
        pre.append(acc)
        acc += (cost(pb, c) * 16 + U[pb]) << (4 if pb else 5)
    pre.append(acc)
    return pre, acc


def stage_at(jc, pre, pb, x):
    lo, hi = 0, len(jc)
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if pre[mid] <= x:
            lo = mid
        else:
            hi = mid
    cs = cost(pb, jc[lo])
    cu = 16 * cs + U[pb]
    r = x - pre[lo]
    un = r // cu
    rem = r - un * cu
    st = 0 if rem < U[pb] else min(15, (rem - U[pb]) // cs)
    return (lo << (9 - pb)) + un * 16 + st


def shares(jc, pb):
    """Units -> number of CTAs (shares) whose stage range touches them."""
    if not jc:
        return {}
    pre, tot = prefix(jc, pb)
    assert tot * G < 2 ** 32
    touch = collections.Counter()
    for c in range(G):
        g0 = stage_at(jc, pre, pb, tot * c // G)
        g1 = (len(jc) << (9 - pb)) if c == G - 1 else stage_at(jc, pre, pb, tot * (c + 1) // G)
        for u in range(g0 >> 4, ((g1 - 1) >> 4) + 1 if g1 > g0 else g0 >> 4):
            touch[u] += 1
    return touch


def local_counts(t, seed, dist):
    d = ref.generate_input(t, "ep8", seed=seed, dist=dist, device="cpu")
    ids = d["topk_ids"].flatten()
    loc = ids[(ids >= 0) & (ids < 32)]
    return torch.bincount(loc, minlength=32).tolist()


rows = []
measured = {"default": {1: 4.288e-4, 4: 1.968e-4, 8: 1.320e-4, 16: 1.080e-4, 32: 6.823e-5, 128: 1.602e-5, 256: 5.473e-8},
            "swapped": {1: 1.721e-9, 4: 1.939e-4, 8: 1.478e-4, 16: 9.734e-5, 32: 7.534e-5, 128: 1.602e-5, 256: 2.318e-7}}
print(f"H200 grid {G} CTAs; per T over 16 board routings (seeds 1000..1015, normal / skewed alternating), units of phase A "
      f"(32 per job) and phase B (16 per job) with 1 / 2 / >= 3 shares; the H200 soak's MEASURED synced spread for comparison")
print(f"{'T':>4} {'jobs':>5} {'A units':>7} {'A 2-share':>9} {'A >=3':>6} {'B units':>7} {'B 2-share':>9} {'B >=3':>6} "
      f"{'max shares':>10} | {'synced spread default / swapped (H200 soak)':>44}")
for t in (1, 4, 8, 16, 32, 128, 256):
    hj = jobs([t] + [0] * 31)   # round 13 (Sol R12-S1): the soak's hot_input, one local expert with every token
    ha, hb = shares(hj, 0), shares(hj, 1)
    hot = {"jobs": len(hj), "A3": sum(1 for v in ha.values() if v >= 3), "B3": sum(1 for v in hb.values() if v >= 3),
           "max": max(list(ha.values()) + list(hb.values()) + [0])}
    per = []
    for k in range(16):
        jc = jobs(local_counts(t, 1000 + k, "skewed" if k % 2 else "normal"))
        a, b = shares(jc, 0), shares(jc, 1)
        per.append({"jobs": len(jc), "A": len(a), "A2": sum(1 for v in a.values() if v == 2), "A3": sum(1 for v in a.values() if v >= 3),
                    "B": len(b), "B2": sum(1 for v in b.values() if v == 2), "B3": sum(1 for v in b.values() if v >= 3),
                    "max": max(list(a.values()) + list(b.values()) + [0])})
    med = {k: statistics.median(p[k] for p in per) for k in per[0]}
    rows.append({"T": t, "median": med, "max_shares": max(p["max"] for p in per), "per_input": per, "hot_input": hot})
    print(f"{t:>4} {med['jobs']:>5.0f} {med['A']:>7.0f} {med['A2']:>9.0f} {med['A3']:>6.0f} {med['B']:>7.0f} {med['B2']:>9.0f} "
          f"{med['B3']:>6.0f} {max(p['max'] for p in per):>10} | {measured['default'][t]:>20.2e} / {measured['swapped'][t]:.2e}"
          f" | hot_input: {hot['jobs']} jobs, >= 3-share units A {hot['A3']} / B {hot['B3']}, max shares {hot['max']}")
out = Path(__file__).resolve().parents[1] / "out" / "r13_streamk_shares.json"   # round 13 (+ hot_input); r12's receipt kept
out.write_text(json.dumps({"grid": G, "rows": rows, "h200_soak_synced_spread": measured}, indent=1))
print(f"written {out}")
