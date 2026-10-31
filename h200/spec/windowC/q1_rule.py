#!/usr/bin/env python3
"""Which window-C variant? The pre-registered Q1 rule (power_merge.md D1 = b_energy_waste.md section 6 Q1 + KernelLab 31e, all written BEFORE any
H200 number) applied to window B's J2 output. Decision support only: it prints the verdict, a human decides and Yannic approves the window.
  python3 -I h200/spec/windowC/q1_rule.py [h200/results/power_cap_b/waitbench_h200.json]
POSITIVE (Hopper's hint-less try_wait SPINS HOT)  -> variant F (windowC_F_DATE.spec): the energy arms + the falsifier
NOT POSITIVE (it already suspends / no clear spin) -> variant S (windowC_S_DATE.spec): the falsifier only
All three must hold for POSITIVE (summary keys of waitbench.py: W_med / W_min / W_max over the 5 rounds, per mode):
  1. trywait - none  >= 3 x (trywait_h - none)          (W_med differences)
  2. trywait - none  >= 2 W in total
  3. trywait's lowest round W (W_min) > none's highest round W (W_max)          (KernelLab 31e)
Exit 0 always when readable (the verdict is the output); 2 when the file or a needed mode is missing.
Written by the window-C builder (Sonnet 5.5), 2026-10-31; tested on the local sm_120 waitbench_out.json and synthetic variants (test below, --selftest).
"""
import json
import sys


def q1(summary):
    n, t, h = summary["none"], summary["trywait"], summary["trywait_h"]
    d_t = t["W_med"] - n["W_med"]
    d_h = h["W_med"] - n["W_med"]
    c1 = d_t >= 3 * d_h
    c2 = d_t >= 2.0
    c3 = t["W_min"] > n["W_max"]
    return dict(d_trywait_W=d_t, d_trywait_h_W=d_h, c1_ratio_ge_3=c1, c2_ge_2W=c2, c3_min_gt_none_max=c3,
                trywait_W_min=t["W_min"], none_W_max=n["W_max"], positive=bool(c1 and c2 and c3))


def selftest():
    base = dict(none=dict(W_med=100.0, W_min=99.5, W_max=100.5), trywait_h=dict(W_med=100.2, W_min=99.9, W_max=100.6))
    ok = True
    for name, tw, want in (
        ("spins hot", dict(W_med=112.0, W_min=111.0, W_max=113.0), True),
        ("suspends (trywait == hinted)", dict(W_med=100.3, W_min=99.8, W_max=100.8), False),
        ("under 2 W total", dict(W_med=101.5, W_min=101.0, W_max=102.0), False),
        ("ratio ok, rounds overlap none", dict(W_med=104.0, W_min=100.2, W_max=106.0), False)):
        r = q1(dict(base, trywait=tw))
        good = r["positive"] == want
        ok &= good
        print(("ok   " if good else "FAIL ") + name, "->", "POSITIVE" if r["positive"] else "NOT positive")
    return ok


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        sys.exit(0 if selftest() else 1)
    path = sys.argv[1] if len(sys.argv) > 1 else "h200/results/power_cap_b/waitbench_h200.json"
    try:
        s = json.load(open(path))["summary"]
        r = q1(s)
    except (OSError, KeyError, ValueError) as e:
        print(f"Q1 UNREADABLE {path}: {e!r}")
        sys.exit(2)
    for k, v in r.items():
        print(f"  {k}: {v}")
    if r["positive"]:
        print("Q1 POSITIVE: the hint-less try_wait spins hot on this part -> variant F (windowC_F_DATE.spec)")
    else:
        print("Q1 NOT POSITIVE: -> variant S (windowC_S_DATE.spec). Per b's pre-registration the energy-by-hint idea is closed on this MEASUREMENT"
              " (it stays a free hygiene change only if J6 / J7 are clean); the falsifier still runs.")
