#!/usr/bin/env python3
"""CPU test of r3_run.py --decide on synthetic inputs (no GPU): IDEA1 GO / STOP / INCONCLUSIVE / clock-missing, IDEA2
GO (switch costs 0.8 us each) / STOP (switch costs ~0). Run: .venv/bin/python problems/moe_w4a16/round3/test_decide.py"""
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


def stamps(nA, nB, n0A, n0B, sw, ready_spin, b_start_extra, tg, cad=1.2, a_extra=0.0, credit=1.0):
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
        if tg:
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


def write_case(out, d16, d18, sw, clock=True, ref_fail=(), tg_spin=0.55, a_extra=0.0, dcl=0.4, dv=0.3, cut16=2.0, cut8=0.7):
    os.makedirs(out, exist_ok=True)
    t0 = 1.0e9
    for k in (1, 2):
        res = {"res_usage": {f"bs{b}_{a}": {"REG": 96 if a.startswith("V1w") else 145, "STACK": 0, "LOCAL": 0}
                             for b in (1, 8, 16) for a in ("V1n", "V1w")}, "cases": {}, "ref_fail": list(ref_fail), "stamp_missing": []}
        cta = {}
        for b in (1, 8, 16):
            win = [t0 + 10 * k + b, t0 + 10 * k + b + 2.0]
            pd = {"V1w-V1n": [d16 if b == 16 else d18, 0, 0], "V1z-V1n": [0.1, 0, 0], "V1w-V1z": [0.0, 0, 0],
                  "V1s-V1n": [1.0, 0, 0], "V1ws-V1w": [1.0, 0, 0]}
            pd["V1r-V1n"] = [-dv, 0, 0]
            if b != 1:
                pd["V1t-V1n"] = [1.5, 0, 0]
                cut = cut16 if b == 16 else cut8
                pd.update({"V1a1-V1n": [-0.3 * cut, 0, 0], "V1a2-V1a1": [-0.5 * cut, 0, 0], "V1a3-V1a2": [-0.2 * cut, 0, 0],
                           "V1a3-V1n": [-cut, 0, 0]})
            res["cases"][f"bs{b}"] = {"paired_diff_us": pd, "timed_window_epoch": win, "median_us": {}}
            nA, nB = {1: (12, 6), 8: (19, 10), 16: (58, 29)}[b]
            cta[f"V1s_bs{b}"] = stamps(nA, nB, nA // 2, nB // 2, 0.0, 0.55, 0.0 if b == 1 else 1.8, b == 1)
            cta[f"V1ws_bs{b}"] = stamps(nA, nB, nA // 2, nB // 2, 0.0, 0.55, 0.0, False, cad=1.12)
            cta[f"V1rs_bs{b}"] = stamps(nA, nB, nA // 2, nB // 2, 0.0, 0.55, 0.0 if b == 1 else 1.8, b == 1, credit=1.0 - dcl)
            if b != 1:
                cta[f"V1ts_bs{b}"] = stamps(nA, nB, nA // 2, nB // 2, sw, tg_spin, 0.0, True, a_extra=a_extra)
        json.dump(res, open(os.path.join(out, f"r3_h200_p{k}.json"), "w"))
        np.savez_compressed(os.path.join(out, f"r3_cta_h200_p{k}.npz"), **cta)
    if clock:
        with open(os.path.join(out, "clocks_arms.csv"), "w") as fh:
            for i in range(400):
                ts = datetime.datetime.fromtimestamp(t0 + i * 0.2)
                fh.write(ts.strftime("%Y/%m/%d %H:%M:%S.%f")[:-3] + f", {1830 + (i % 3)} MHz, 400.00 W, 50, 0x0000000000000000\n")


def run(out):
    R.OUT = out
    buf = io.StringIO()
    with redirect_stdout(buf):
        R.decide()
    txt = buf.getvalue()
    get = lambda k: next((l.split()[1] for l in txt.splitlines() if l.startswith(k + " ")), None)  # noqa: E731
    return get("IDEA1"), get("IDEA2"), get("IDEA3_TRIGGER"), txt, get("RELDIET"), get("ABLATION")


def main():
    cases = [  # name, d16, d18, sw, clock, ref_fail, TG first-entry spin, TG extra A time -> expected IDEA1, IDEA2
        ("go_go", -2.5, -0.2, 0.8, True, (), 0.55, 0.0, "GO", "GO"),
        ("stop_slowA", -0.3, -0.2, 0.0, True, (), 0.55, 2.5, "STOP", "STOP"),        # TG slower for a non-switch reason
        ("stop_spin", -2.5, -0.2, 0.8, True, (), 2.35, 0.0, "GO", "STOP"),          # TG B(G0) entry still readiness-gated
        ("inconc", -1.0, -0.2, 0.8, True, (), 0.55, 1.2, "INCONCLUSIVE", "INCONCLUSIVE"),  # bs8 gain in [0.5, 1.0)
        ("bs8_loss", -2.5, 0.6, 0.8, True, (), 0.55, 0.0, "INCONCLUSIVE", "GO"),
        ("noclock", -2.5, -0.2, 0.8, False, (), 0.55, 0.0, "INCONCLUSIVE", "INCONCLUSIVE"),
        ("reffail", -2.5, -0.2, 0.8, True, ("bs16 V1w: rel err",), 0.55, 0.0, "INVALID", "GO"),
    ]
    bad = 0
    for name, d16, d18, sw, clock, rf, tsp, aex, e1, e2 in cases:
        with tempfile.TemporaryDirectory() as td:
            write_case(td, d16, d18, sw, clock, rf, tsp, aex)
            v1, v2, trig, txt, vr, va = run(td)
        want3b = "GO" if clock else "INCONCLUSIVE"   # no clock samples -> no GO anywhere
        ok = v1 == e1 and v2 == e2 and vr == want3b and va == want3b
        bad += not ok
        print(f"{'OK  ' if ok else 'FAIL'} {name:10s} IDEA1 {v1} (want {e1})  IDEA2 {v2} (want {e2})  IDEA3_TRIGGER {trig}  RELDIET {vr}  ABLATION {va}")
        if not ok:
            print(txt)
    cases3b = [  # name, dcl, dV, cut16, cut8 -> expected RELDIET, ABLATION
        ("rd_fail_ab_fail", 0.05, 0.0, 0.3, 0.1, "FAIL", "FAIL"),
        ("rd_inc_ab_inc", 0.3, 0.05, 1.0, 0.7, "INCONCLUSIVE", "INCONCLUSIVE"),
        ("rd_go_ab_bs8", 0.4, 0.3, 2.0, 0.2, "GO", "INCONCLUSIVE"),
    ]
    for name, dcl, dv, c16, c8, er, ea in cases3b:
        with tempfile.TemporaryDirectory() as td:
            write_case(td, -2.5, -0.2, 0.8, True, (), 0.55, 0.0, dcl, dv, c16, c8)
            v1, v2, trig, txt, vr, va = run(td)
        ok = vr == er and va == ea
        bad += not ok
        print(f"{'OK  ' if ok else 'FAIL'} {name:15s} RELDIET {vr} (want {er})  ABLATION {va} (want {ea})")
        if not ok:
            print(txt)
    print("TEST_DECIDE " + ("OK" if not bad else f"{bad} FAILED"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
