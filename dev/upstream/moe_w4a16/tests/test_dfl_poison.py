"""DFL slow-producer poison test (with negative controls).

What it checks: K2 (PDL-launched behind K1, no griddepcontrol.wait) may read an expert's `inter` rows only after K1 has finished ALL
of that expert's tasks. The test makes K1 a slow producer, fills `inter` with NaN, runs K1 then K2 (no K3), and requires
  (a) no y row of a local pair is NaN (a K2 task that read a not-yet-written inter row would produce NaN), and
  (b) the release counters equal EXACTLY the number of K1 tasks of each expert, computed independently here from the routing
      (tiles of K1's tiling x K1 row-block groups) - every task released exactly once.
Then it zeroes the counters (K3 would).

Modes (each is a separate build of csrc/ with a test macro; the macros are compiled out of the shipped build):
  slow        MOE_TEST_SLOW_PRODUCER   every 5th K1 CTA sleeps 40 us before each task (so other CTAs finish, K2 CTAs start in the freed
                                       slots and must wait for the late experts)          expected: 0 poisoned, 0 count mismatches
  slowstores  MOE_TEST_SLOW_STORES     warps != 0 of every 3rd K1 CTA store their inter rows 80 us late (the flush barrier must hold
                                       warp 0's release back)                              expected: 0 poisoned, 0 mismatches
  nopoll      SLOW_PRODUCER + MOE_TEST_NOPOLL                 NEGATIVE CONTROL: K2 never waits.   expected: poisoned (test is sensitive)
  nobar       SLOW_STORES + MOE_TEST_NO_FLUSH_BARRIER         NEGATIVE CONTROL: no flush barrier. expected: poisoned (test is sensitive)

usage: dev/gpurun .venv-judge/bin/python -I dev/upstream/moe_w4a16/tests/test_dfl_poison.py --mode slow [--reps 5] [--sizes 3,8,...]
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["slow", "slowstores", "nopoll", "nobar", "plain"])
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--sizes", default="3,4,5,6,8,9,11,12,16,22,23,24,31,32,33,40,47,48,63,64,65,96,127,128,129,130,181")
ap.add_argument("--routings", default="normal,skewed,hot1,all8,dup")
ap.add_argument("--forced-a4", action="store_true", help="also run the dequant-once a4 pair (buckets 256+) at bs 3-34, where it fits sm_120")
args = ap.parse_args()
FLAGS = {"slow": "-DMOE_TEST_SLOW_PRODUCER", "slowstores": "-DMOE_TEST_SLOW_STORES", "plain": "",
         "nopoll": "-DMOE_TEST_SLOW_PRODUCER -DMOE_TEST_NOPOLL",
         "nobar": "-DMOE_TEST_SLOW_STORES -DMOE_TEST_NO_FLUSH_BARRIER"}[args.mode]
os.environ["MUSE_MOE_NVCC_FLAGS"] = FLAGS

import torch

import common as C
from muse_moe import MuseMoE, build, dispatch

w = C.local_weights()
mw = C.moe_weights(w)
moe = MuseMoE(mw)
assert moe.ext is not None, build.info()
print(f"[env] mode {args.mode} flags '{FLAGS}'  {torch.cuda.get_device_name()}  {build.info()}", flush=True)


def expected_counters(e, ids):
    """Per local expert: K1 tiles x row-block groups, from the routing alone."""
    v1 = moe.dev.info[e.k1]
    nrbg = mw.w13_nrb // ((8 // v1["ks"]) * v1["rb"])
    hit = (ids.unsqueeze(-1) == torch.arange(32, device=ids.device, dtype=ids.dtype)).any(dim=1).sum(dim=0).tolist()   # tokens per expert
    need = []
    for c in hit:
        wdt = v1["nt8"] if not v1["adapt"] else min(v1["nt8"], 1 if c <= 8 else (2 if c <= 16 else 4))
        need.append(((c + 8 * wdt - 1) // (8 * wdt)) * nrbg if c else 0)
    return need


def run_plan(label, plan_fn):
    orig = moe.plan
    moe.plan = plan_fn
    tot_poison = tot_cnt = tot_runs = 0
    try:
        for bs in [int(b) for b in args.sizes.split(",")]:
            for dist in args.routings.split(","):
                e = moe.plan(bs)
                if not e.dfl:
                    continue
                if not (moe.dev.smem_ok(e.k1, bs) and moe.dev.smem_ok(e.k2, bs)):
                    print(f"  skip  {label} bs {bs}: {e.k1} does not fit this card (judge-only)", flush=True)
                    continue
                poisoned = cnt_bad = 0
                for rep in range(args.reps):
                    d = C.make_input(bs, dist, 4242 + bs + 1000 * rep)
                    ids = d["topk_ids"].to(torch.int32).contiguous()
                    x = d["hidden_states"].contiguous()
                    need = expected_counters(e, ids)
                    inter = torch.full((bs * 8, 4096), float("nan"), dtype=torch.bfloat16, device="cuda")
                    y = torch.zeros((bs * 8, 4096), dtype=torch.float32, device="cuda")
                    moe.ws.rdy.zero_()
                    torch.cuda.synchronize()
                    moe._launch_k1(e, x, ids, inter)
                    moe._launch_k2(e, ids, inter, y)
                    torch.cuda.synchronize()
                    loc = ((ids >= 0) & (ids < 32)).reshape(-1)
                    nan_rows = int(torch.isnan(y[loc]).any(dim=1).sum())
                    got = moe.ws.rdy.tolist()
                    poisoned += nan_rows > 0
                    cnt_bad += got != need
                    moe.ws.rdy.zero_()
                tot_poison += poisoned
                tot_cnt += cnt_bad
                tot_runs += args.reps
                print(f"  {label:10s} bs {bs:4d} {dist:7s} {e.k1}+{e.k2} FL{e.dfl}: {poisoned}/{args.reps} runs poisoned, "
                      f"{cnt_bad}/{args.reps} count mismatches", flush=True)
    finally:
        moe.plan = orig
    return tot_poison, tot_cnt, tot_runs


base_plan = moe.plan
tp, tc, tr = run_plan("table", base_plan)
if args.forced_a4:
    p2, c2, r2 = run_plan("forced-a4", lambda b: dispatch.TABLE[256] if b <= 34 else base_plan(b))
    tp, tc, tr = tp + p2, tc + c2, tr + r2
print(f"\nPOISON_TOTAL mode {args.mode}: {tp}/{tr} runs poisoned, {tc}/{tr} count mismatches")
if args.mode in ("slow", "slowstores", "plain"):
    print("RESULT:", "PASS" if tp == 0 and tc == 0 else "FAIL")
    sys.exit(0 if tp == 0 and tc == 0 else 1)
else:
    # a negative control must trip the test (otherwise the test could not have caught the bug)
    print("RESULT (negative control):", "SENSITIVE - the broken protocol is detected" if tp > 0 else "NOT SENSITIVE - the control did not trip the test")
    sys.exit(0 if tp > 0 else 1)
