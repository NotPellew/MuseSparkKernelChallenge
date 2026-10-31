#!/usr/bin/env python3
"""Tests for lockvalid.py: synthetic arms (valid / each failure mode) and the real 1830 rehearsal as a negative control.
  python3 -I h200/spec/windowC/test_lockvalid.py     (no GPU, no box)"""
import datetime
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
LV = os.path.join(HERE, "lockvalid.py")
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
T0 = 1793400000.0


def make_arm(d, arm, lock=1400, power=600.0, reasons=0x0, sm=None, n_per_turn=40, rungs=(16, 32), profiled_reasons=None,
             ok=True, n_fast=62, n_fallback=0, one_off=None, hot_n=0):
    os.makedirs(os.path.join(d, arm), exist_ok=True)
    t = T0
    res_rungs, lines = [], []
    for c in rungs:
        turns = []
        for k in range(3):
            wall = n_per_turn * 0.5
            turns.append(dict(turn=k, wall=wall, t_start=t, profiled=(k == 1)))
            for i in range(n_per_turn):
                ts = t + 0.5 * i + 0.1
                prof = (k == 1)
                r = (profiled_reasons if (prof and profiled_reasons is not None) else reasons)
                s = sm if sm is not None else lock
                p = power
                if one_off is not None and c == 32 and k == 2 and i == 3:
                    s = one_off
                if hot_n and c == 32 and k == 0 and i < hot_n:
                    p = 701.0
                dt = datetime.datetime.fromtimestamp(ts, datetime.timezone.utc)
                lines.append(f"{dt:%Y/%m/%d %H:%M:%S}.{dt.microsecond // 1000:03d}, {s}, 3201, {p:.2f}, 50, 90, 70000, 0x{r:016x}")
            t += wall + 5  # an idle gap between turns
            lines.append(f"{datetime.datetime.fromtimestamp(t - 2, datetime.timezone.utc):%Y/%m/%d %H:%M:%S}.000, 1400, 3201, 130.00, 45, 0, 70000, 0x0000000000000001")
        res_rungs.append(dict(c=c, tag=f"{arm}_p0", turns=turns))
    json.dump(dict(arm=arm, ok=ok, rc=0 if ok else 1, n_fast=n_fast, n_fallback=n_fallback, rungs=res_rungs), open(os.path.join(d, arm, "result.json"), "w"))
    open(os.path.join(d, arm, "smi.csv"), "w").write("\n".join(lines) + "\n")


def run(mode, d, lock=1400, extra=()):
    p = subprocess.run([sys.executable, "-I", LV, mode, d, "--lock", str(lock), *extra], capture_output=True, text=True)
    last = [x for x in p.stdout.splitlines() if x.startswith("LOCKVALID")]
    return p.returncode, (last[-1] if last else p.stdout + p.stderr)


fails = 0


def check(name, got, want):
    global fails
    ok = want in got
    fails += (not ok)
    print(("ok   " if ok else "FAIL ") + name + " -> " + got)


with tempfile.TemporaryDirectory() as tmp:
    def case(name, mode, want, arms, lock=1400, **kw_unused):
        d = os.path.join(tmp, name)
        for arm, kw in arms.items():
            make_arm(d, arm, **kw)
        rc, last = run(mode, d, lock, ("--rungs", "32") if mode == "probe" else ())
        check(name, last, want)
        assert rc == 0, rc

    case("probe_valid", "probe", "probe VALID", {"ourswgs": dict(rungs=(32,), n_per_turn=40)})
    case("probe_too_few_samples", "probe", "probe INVALID", {"ourswgs": dict(rungs=(32,), n_per_turn=20)})
    case("probe_clock_drift", "probe", "probe INVALID", {"ourswgs": dict(rungs=(32,), sm=1395)})
    case("probe_one_off_sample", "probe", "probe INVALID", {"ourswgs": dict(rungs=(32,), one_off=1380)})
    case("probe_power_702_once", "probe", "probe INVALID", {"ourswgs": dict(rungs=(32,), hot_n=1)})
    case("probe_cap_flag", "probe", "probe INVALID", {"ourswgs": dict(rungs=(32,), reasons=0x4 | 0x1)})
    case("probe_thermal", "probe", "probe INVALID", {"ourswgs": dict(rungs=(32,), reasons=0x20)})
    case("probe_run_failed", "probe", "probe INVALID", {"ourswgs": dict(rungs=(32,), ok=False)})
    # KernelLab fix 1 (2026-10-31): the probe must prove the fast path too (n_fast >= 1 and n_fallback == 0)
    case("probe_fallback_path", "probe", "probe INVALID", {"ourswgs": dict(rungs=(32,), n_fallback=1)})
    case("probe_no_fast_layer", "probe", "probe INVALID", {"ourswgs": dict(rungs=(32,), n_fast=0)})
    case("probe_n_fast_missing", "probe", "probe INVALID", {"ourswgs": dict(rungs=(32,), n_fast=None)})
    case("pair_valid", "pair", "pair VALID", {"ourswgs": dict(), "stock": dict(n_fast=0)})
    case("pair_stock_has_fast", "pair", "pair INVALID", {"ourswgs": dict(), "stock": dict(n_fast=3)})
    case("pair_ours_fallback", "pair", "pair INVALID", {"ourswgs": dict(n_fallback=1), "stock": dict(n_fast=0)})
    case("pair_stock_capped", "pair", "pair INVALID", {"ourswgs": dict(), "stock": dict(n_fast=0, reasons=0x4)})
    case("pair_cap_only_in_profiled", "pair", "pair INVALID",
         {"ourswgs": dict(profiled_reasons=0x4), "stock": dict(n_fast=0)})
    case("pair_lock_1300_ok", "pair", "pair VALID", {"ourswgs": dict(lock=1300), "stock": dict(lock=1300, n_fast=0)}, lock=1300)
    case("pair_lock_mismatch", "pair", "pair INVALID", {"ourswgs": dict(lock=1300), "stock": dict(lock=1300, n_fast=0)}, lock=1400)
    # a 1 % allowance: 1 capped sample of 240 pooled / 80 per rung is > 1 % per rung (1/80 = 1.25 %) -> INVALID; 0 -> VALID covered above

# the real rehearsal (locked at 1830 by `up`, capped): the unlocked, capped arms must read INVALID under any lock
real = os.path.join(ROOT, "h200/results/serving_rehearsal/shard62")
if os.path.isdir(real):
    for lock in (1400, 1830):
        p = subprocess.run([sys.executable, "-I", LV, "pair", real, "--lock", str(lock)], capture_output=True, text=True)
        last = [x for x in p.stdout.splitlines() if x.startswith("LOCKVALID")]
        check(f"real_rehearsal_lock{lock}_negative_control", last[-1] if last else p.stdout + p.stderr, "pair INVALID")
else:
    print("skip real negative control (no h200/results/serving_rehearsal/shard62)")
print("TESTS FAILED" if fails else "ALL TESTS PASSED", fails)
sys.exit(1 if fails else 0)
