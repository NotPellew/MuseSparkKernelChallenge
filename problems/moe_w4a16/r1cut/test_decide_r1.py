#!/usr/bin/env python3
"""CPU test of r1_run.py --decide on synthetic box data (GO / STOP / INCONCLUSIVE / INVALID units / no clock / bad data beats STOP)."""
import datetime, json, os, sys, tempfile, time
sys.argv = sys.argv[:1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r1_run as M  # noqa: E402
import numpy as np  # noqa: E402


def mk(d, d16, d8, umax16=88, smax16=89, clock=True, ref=(), stm=()):
    M.OUT = d
    t = time.time()
    for p in (1, 2):
        cases = {}
        for bs, dd, um, sm, su in ((8, d8, 30, 30, 3840), (16, d16, umax16, smax16, 11520)):
            cases[f"bs{bs}"] = {"timed_window_epoch": [t, t + 5], "paired_diff_us": {"V1r-V1n": [dd, dd - 1, dd + 1]},
                                "V1rs_units_max": um, "V1s_units_max": sm, "V1rs_units_sum": su, "V1s_units_sum": su}
        ru = {f"bs{b}_{a}": {"REG": 150, "STACK": 0, "LOCAL": 0} for b in (8, 16) for a in ("V1n", "V1r")}
        json.dump({"tag": f"h200_p{p}", "grid": 132, "cases": cases, "ref_fail": list(ref), "stamp_missing": list(stm), "res_usage": ru,
                   "utc_offset_s": 0}, open(os.path.join(d, f"r1_h200_p{p}.json"), "w"))
    if clock:
        with open(os.path.join(d, "clocks_arms.csv"), "w") as f:
            for i in range(20):
                ts = datetime.datetime.fromtimestamp(t + i * 0.2, datetime.timezone.utc).strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]
                f.write(f"{ts}, 1830 MHz, 500 W, 50, 0x0\n")
    M.R.OUT = d


def verdict(d):
    M.decide()
    return open(os.path.join(d, "decide.txt")).read().splitlines()[2].split()[1]


cases = [("GO", dict(d16=-0.6, d8=0.1)), ("STOP", dict(d16=-0.1, d8=0.0)), ("INCONCLUSIVE", dict(d16=-0.3, d8=0.0)),
         ("STOP", dict(d16=-0.6, d8=0.7)), ("INVALID", dict(d16=-0.6, d8=0.0, umax16=89)), ("INVALID", dict(d16=-0.6, d8=0.0, clock=False)),
         # bad data + would-be STOP -> INVALID (Kimi review r1): reference failure, unit-count failure, missing stamps
         ("INVALID", dict(d16=-0.1, d8=0.7, ref=("bs16 V1r case 2",))), ("INVALID", dict(d16=-0.1, d8=0.0, umax16=89)),
         ("INVALID", dict(d16=-0.1, d8=0.0, stm=("bs16 V1rs: 140 / 150",))),
         # spill / clock stay no-GO only: a STOP with an unsteady clock is still STOP
         ("STOP", dict(d16=-0.1, d8=0.0, clock=False))]
bad = 0
for want, kw in cases:
    with tempfile.TemporaryDirectory() as d:
        mk(d, **kw)
        got = verdict(d)
        print("OK " if got == want else "BAD", want, got, kw)
        bad += got != want
print("R1_TEST", "PASS" if not bad else f"FAIL {bad}")
sys.exit(1 if bad else 0)
