"""Copy, by script, the M0d eager / deferred configuration timings from the H200 qualification record (MEASURED).

usage: python3 -B small_t_extract.py <stage_timing.json> <out.md>

Source: h200/results/m0qual_20261104T001640Z/04_timing/run/stage_timing.json (one H200, synthetic weights, MoE op
only, CUDA-graph replay, event-timed, clean-clock rounds). Arms (serving/m0_20261103/box/m0_box.py:92, CONFIGS =
(main eager, small eager)): m0d = default (True, False) = the shipped split; m0d_on = (True, True) = eager everywhere =
the single-build option; m0d_off = (False, False); m0d_swapped = (False, True); m0d_aa = a second default arm.
Builds per T: SMALL_T = 4..32 runs the small build. So at T in 4..32, on (and swapped) run different code than default
(eager instead of deferred) and off runs the same code; outside 4..32, on runs the same code and off / swapped differ.
"""
import json
import sys

d = json.load(open(sys.argv[1]))
rows = ["| T | clean rounds | m0d median us | small build at this T | on / m0d | aa / m0d | off / m0d | swapped / m0d | which ratio is the eager-vs-deferred contrast |",
        "|---|---|---|---|---|---|---|---|---|"]
for s in d["shapes"]:
    if "m0d" not in s.get("median_ns", {}):  # T16384: no clean rounds (INVALID clocks), not a timing claim
        continue
    T = s["T"]
    pr = s["paired_ratio"]
    f = lambda k: "{:.4f} [{:.4f}, {:.4f}]".format(pr[k]["median"], pr[k]["p10"], pr[k]["p90"]) if k in pr else "n/a"
    small = 4 <= T <= 32
    rows.append(f"| {T} | {s.get('clean_rounds')} | {s['median_ns']['m0d'] / 1000:.2f} | {'yes' if small else 'no'} | "
                f"{f('m0d_on/m0d')} | {f('m0d_aa/m0d')} | {f('m0d_off/m0d')} | {f('m0d_swapped/m0d')} | "
                f"{'on, swapped (off = same code)' if small else 'off, swapped (on = same code)'} |")
open(sys.argv[2], "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
