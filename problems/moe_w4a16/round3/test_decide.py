#!/usr/bin/env python3
"""CPU test of r3_run.py --decide on synthetic inputs (no GPU). Every case gives the expected verdict of all five
sections (IDEA1, IDEA2, RELDIET, ABLATION, D3), including bad data + a would-be STOP / FAIL -> INVALID (round 3b fix,
Kimi review: INVALID takes precedence everywhere). Run: .venv/bin/python problems/moe_w4a16/round3/test_decide.py"""
import datetime
import io
import json
import os
import sys
import tempfile
from contextlib import redirect_stdout

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r3_run as R  # noqa: E402

G, ROUNDS = 132, 40
RNG = np.random.default_rng(7)


def stamps(nA, nB, n0A, n0B, sw, ready_spin, b_start_extra, tg, cad=1.2, a_extra=0.0, credit=1.0, windows=True):
    """one arm's synthetic per-CTA stamps (ROUNDS x G x K) in r3_run's CTA_T / CTA_D layout"""
    a = np.full((ROUNDS, G, len(R.CTA_T) + len(R.CTA_D)), np.nan, np.float32)
    T = {s: i for i, s in enumerate(R.CTA_T)}
    D = {s: len(R.CTA_T) + i for i, s in enumerate(R.CTA_D)}
    for r in range(ROUNDS):
        nz = RNG.normal(0, 0.3, G)
        fa = 3.3 + RNG.normal(0, 0.1, G)
        la = fa + (nA - 1) * cad + (sw if tg else 0) + a_extra + nz
        ad = la + 1.0
        s10 = ad + 0.3
        s11 = s10 + ready_spin + b_start_extra
        fb = s11 + 0.26
        lb = fb + (nB - 1) * cad + (sw if tg else 0) + RNG.normal(0, 0.3, G)
        bd = lb + 1.2
        arr = bd + 0.5
        pas = arr.max() + 0.6
        ex = np.full(G, pas + 0.6)
        vals = {0: np.zeros(G), 1: np.full(G, 2.4), 2: ad, 3: bd, 4: np.full(G, pas), 5: ex, 8: fa, 9: la, 10: s10, 11: s11,
                12: fb, 13: lb, 16: arr, 17: ad + credit, 18: lb, 27: fa + n0A * cad}
        if tg and windows:
            vals.update({21: fa + (n0A - 1) * cad, 22: fa + (n0A + 1) * cad + sw, 23: fb + (n0B - 1) * cad, 24: fb + (n0B + 1) * cad + sw})
        for s, v in vals.items():
            a[r, :, T[s]] = v
        a[r, :, D[14]] = ready_spin + b_start_extra + (0.5 if tg else 0.0)
        a[r, :, D[15]] = 2 if tg else 1
        a[r, :, D[19]] = 5.0
        a[r, :, D[20]] = 2.0
        a[r, :, D[25]] = 2 if tg else 1
        a[r, :, D[26]] = 2 if tg else 1
        a[r, :, D[28]] = nA
        a[r, :, D[29]] = nB
        a[r, :, D[30]] = n0A if tg else nA
        a[r, :, D[31]] = n0B if tg else nB
    return a


def write_case(out, d16=-2.5, d18=-0.2, sw=0.8, clock=True, ref_fail=(), stamp_missing=(), tg_spin=0.55, a_extra=0.0,
               windows=True, dcl=0.4, dv=0.3, cut16=2.0, cut8=0.7, d3_ok=ROUNDS):
    os.makedirs(out, exist_ok=True)
    t0 = 1.0e9
    for k in (1, 2):
        res = {"res_usage": {f"bs{b}_{a}": {"REG": 96 if a.startswith("V1w") else 145, "STACK": 0, "LOCAL": 0}
                             for b in (1, 8, 16) for a in ("V1n", "V1w")}, "cases": {}, "ref_fail": list(ref_fail),
               "stamp_missing": list(stamp_missing), "grid": G, "rounds": ROUNDS, "utc_offset_s": 0}
        cta = {}
        for b in (1, 8, 16):
            win = [t0 + 10 * k + b, t0 + 10 * k + b + 2.0]
            pd = {"V1w-V1n": [d16 if b == 16 else d18, 0, 0], "V1z-V1n": [0.1, 0, 0], "V1w-V1z": [0.0, 0, 0],
                  "V1s-V1n": [1.0, 0, 0], "V1ws-V1w": [1.0, 0, 0], "V1r-V1n": [-dv, 0, 0]}
            if b != 1:
                cut = cut16 if b == 16 else cut8
                pd.update({"V1t-V1n": [1.5, 0, 0], "V1a1-V1n": [-0.3 * cut, 0, 0], "V1a2-V1a1": [-0.5 * cut, 0, 0],
                           "V1a3-V1a2": [-0.2 * cut, 0, 0], "V1a3-V1n": [-cut, 0, 0]})
            res["cases"][f"bs{b}"] = {"paired_diff_us": pd, "timed_window_epoch": win, "median_us": {},
                                      "d3": {"replays_ok": d3_ok, "early_combine_bound_us": 0.3}}
            nA, nB = {1: (12, 6), 8: (19, 10), 16: (58, 29)}[b]
            cta[f"V1s_bs{b}"] = stamps(nA, nB, nA // 2, nB // 2, 0.0, 0.55, 0.0 if b == 1 else 1.8, b == 1)
            cta[f"V1ws_bs{b}"] = stamps(nA, nB, nA // 2, nB // 2, 0.0, 0.55, 0.0, False, cad=1.12)
            cta[f"V1rs_bs{b}"] = stamps(nA, nB, nA // 2, nB // 2, 0.0, 0.55, 0.0 if b == 1 else 1.8, b == 1, credit=1.0 - dcl)
            if b != 1:
                cta[f"V1ts_bs{b}"] = stamps(nA, nB, nA // 2, nB // 2, sw, tg_spin, 0.0, True, a_extra=a_extra, windows=windows)
        json.dump(res, open(os.path.join(out, f"r3_h200_p{k}.json"), "w"))
        np.savez_compressed(os.path.join(out, f"r3_cta_h200_p{k}.npz"), **cta)
    if clock:
        with open(os.path.join(out, "clocks_arms.csv"), "w") as fh:
            for i in range(400):
                ts = datetime.datetime.fromtimestamp(t0 + i * 0.2, tz=datetime.timezone.utc)
                fh.write(ts.strftime("%Y/%m/%d %H:%M:%S.%f")[:-3] + f", {1830 + (i % 3)} MHz, 400.00 W, 50, 0x0000000000000000\n")


def run(out):
    R.OUT = out
    buf = io.StringIO()
    with redirect_stdout(buf):
        R.decide()
    txt = buf.getvalue()
    get = lambda k: next((l.split()[1] for l in txt.splitlines() if l.startswith(k + " ")), None)  # noqa: E731
    return {k: get(k) for k in ("IDEA1", "IDEA2", "RELDIET", "ABLATION", "D3", "IDEA3_TRIGGER")}, txt


SECTIONS = ("IDEA1", "IDEA2", "RELDIET", "ABLATION", "D3")
ALL_GO = dict(IDEA1="GO", IDEA2="GO", RELDIET="GO", ABLATION="GO", D3="VALID")
CASES = [  # name, write_case kwargs, expected verdicts (sections not named stay as in ALL_GO)
    ("all_go", {}, {}),
    ("idea1_stop", dict(d16=-0.3), dict(IDEA1="STOP")),
    ("idea1_inconclusive", dict(d16=-1.0), dict(IDEA1="INCONCLUSIVE")),
    ("idea1_bs8_loss", dict(d18=0.6), dict(IDEA1="INCONCLUSIVE")),
    ("idea2_stop_slowA", dict(sw=0.0, a_extra=2.5), dict(IDEA2="STOP")),
    ("idea2_stop_spin", dict(tg_spin=2.35), dict(IDEA2="STOP")),
    ("idea2_inconclusive", dict(a_extra=1.2), dict(IDEA2="INCONCLUSIVE")),
    ("reldiet_fail", dict(dcl=0.05, dv=0.0), dict(RELDIET="FAIL")),
    ("reldiet_inconclusive", dict(dcl=0.3, dv=0.05), dict(RELDIET="INCONCLUSIVE")),
    ("ablation_fail", dict(cut16=0.3, cut8=0.1), dict(ABLATION="FAIL")),
    ("ablation_inconclusive", dict(cut16=1.0), dict(ABLATION="INCONCLUSIVE")),
    # ---- bad data + a would-be STOP / FAIL -> INVALID (the review's SHOULD-FIX)
    ("idea1_stop_ref", dict(d16=-0.3, ref_fail=("bs16 V1w: rel err 0.3",)), dict(IDEA1="INVALID")),
    ("idea1_stop_stamps", dict(d16=-0.3, stamp_missing=("bs8 V1ws: 120 / 150",)), dict(IDEA1="INVALID")),
    ("idea2_stop_ref", dict(sw=0.0, a_extra=2.5, ref_fail=("bs8 V1ts: rel err 0.3",)), dict(IDEA2="INVALID")),
    ("idea2_stop_stamps", dict(sw=0.0, a_extra=2.5, stamp_missing=("bs16 V1ts: 100 / 150",)), dict(IDEA2="INVALID")),
    ("idea2_stop_windows", dict(sw=0.0, a_extra=2.5, windows=False), dict(IDEA2="INVALID")),
    ("reldiet_fail_ref", dict(dcl=0.05, dv=0.0, ref_fail=("bs8 V1rs: rel err 0.3",)), dict(RELDIET="INVALID")),
    ("reldiet_fail_stamps", dict(dcl=0.05, dv=0.0, stamp_missing=("bs16 V1rs: 90 / 150",)), dict(RELDIET="INVALID")),
    ("ablation_fail_baseline_ref", dict(cut16=0.3, cut8=0.1, d16=-0.3, ref_fail=("bs16 V1n: rel err 0.3",)),
     dict(IDEA1="INVALID", IDEA2="INVALID", RELDIET="INVALID", ABLATION="INVALID", D3="INVALID")),
    ("d3_decode", dict(d3_ok=10), dict(D3="INVALID")),
    ("d3_ref", dict(ref_fail=("bs1 V1d: rel err 0.3",)), dict(D3="INVALID")),
    ("all_stop_noclock", dict(d16=-0.3, sw=0.0, a_extra=2.5, dcl=0.05, dv=0.0, cut16=0.3, cut8=0.1, clock=False),
     dict(IDEA1="INVALID", IDEA2="INVALID", RELDIET="INVALID", ABLATION="INVALID", D3="INVALID")),
    ("ref_fail_other_arm", dict(ref_fail=("bs16 V1w: rel err 0.3",)), dict(IDEA1="INVALID")),
]


def main():
    bad = 0
    for name, kw, exp in CASES:
        want = dict(ALL_GO, **exp)
        with tempfile.TemporaryDirectory() as td:
            write_case(td, **kw)
            got, txt = run(td)
        ok = all(got[s] == want[s] for s in SECTIONS)
        bad += not ok
        print(f"{'OK  ' if ok else 'FAIL'} {name:28s} " + "  ".join(f"{s} {got[s]}" + ("" if got[s] == want[s] else f" (want {want[s]})")
                                                          for s in SECTIONS))
        if not ok:
            print(txt)
    print(f"TEST_DECIDE {'OK' if not bad else f'{bad} FAILED'} ({len(CASES)} cases)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
