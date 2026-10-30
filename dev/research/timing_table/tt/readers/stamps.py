"""In-graph %globaltimer stamp readers (phase µs from stamps: the only phase source that may carry a time-to-gain).

1. r3z  (h200/results/round3z_pad/r3z_h200_p*.json): c1b MoE, stamped arms V1s / V1zs / ..., cases bs8 / bs16.  Stamp values
   are the MEDIAN over replays of the CTA-median time (us) from the replay's earliest CTA start; a phase = the difference of
   two consecutive such medians (problems/moe_w4a16/round2/stp_run.py replay_metrics defines them).  Values across several
   process files are averaged.
2. v3p  (h200/results/v3p_2026-10-30/v3p_h200_p*.json): the fp_stream design (V3s) and pooled variants; coarser stamps.
3. generic "tt-phases-v1" JSON (expected window-B format, see README):
   {"format": "tt-phases-v1", "candidate": "...", "problem": "...", "source": "<path/job>",
    "shapes": [{"case": {...}, "kernel_role": "moe", "kernel_clean_us": 46.3,
                "phases": [{"phase": "routing", "us": 2.5, "method": "stamps", "floor_frac": {"bytes": 0, "flops": 0}}, ...]}]}
"""
import json
from pathlib import Path
import statistics

from ..model import PhaseObs

# c1b MoE phases = consecutive differences of the stamp medians.  floor_frac: share of the kernel's byte / FLOP floor the
# phase carries (phase A streams w13 = gate + up = 2/3 of the expert weights, phase B w2 = 1/3; the rest moves no weights).
C1B_PHASES = [
    # (phase label, from-stamp, to-stamp, floor share)
    ("routing prologue (to median CTA 'routed')", None, "routed", None),
    ("A first-load ramp (routed -> first A unit)", "routed", "first_a", None),
    ("A: gate/up weight stream + MMA (first_a -> a_done)", "first_a", "a_done", 2 / 3),
    ("A->B handoff / credit spin (a_done -> first_b)", "a_done", "first_b", None),
    ("B: down weight stream + MMA (first_b -> b_done)", "first_b", "b_done", 1 / 3),
    ("grid barrier wait (b_done -> pass)", "b_done", "pass", None),
    ("final combine / epilogue (pass -> exit, median CTA)", "pass", "exit", None),
    ("exit skew to the last CTA (exit -> exit_max)", "exit", "exit_max", None),
]


def read_r3z(paths, arm="V1s", clean_arm="V1n", cand="c1b (round3z V1s)"):
    """-> list of (bs, [PhaseObs], clean_kernel_us, info) one entry per bs case"""
    res = [json.loads(Path(p).read_text()) for p in paths]
    out = []
    for bs in res[0]["cases"]:
        per = [r["cases"][bs] for r in res if bs in r["cases"]]
        st = {k: statistics.fmean(c[arm][k] for c in per) for k in
              ("routed", "first_a", "a_done", "first_b", "b_done", "pass", "exit", "exit_max")}
        spread = {k: (min(c[arm][k] for c in per), max(c[arm][k] for c in per)) for k in st}
        clean = statistics.fmean(c["median_us"][clean_arm] for c in per)
        stamp_event = statistics.fmean(c["median_us"][arm] for c in per)
        src = ";".join(paths)
        phases = []
        for i, (lab, a, b, frac) in enumerate(C1B_PHASES):
            t0 = 0.0 if a is None else st[a]
            us = st[b] - t0
            lo = (0.0 if a is None else spread[a][0], spread[b][0])
            hi = (0.0 if a is None else spread[a][1], spread[b][1])
            note = (f"difference of stamp medians; mean of {len(per)} process(es); process range of the end stamp "
                    f"{spread[b][0]:.2f}-{spread[b][1]:.2f} us")
            phases.append(PhaseObs(candidate=cand, problem="moe_w4a16", case={"bs": int(bs[2:]), "sharding": "ep8"},
                                   kernel_role="moe", phase=lab, us=us, method="stamps", source=src,
                                   pass_name=f"stamps arm {arm}", note=note, order=i,
                                   floor_frac=None if frac is None else {"bytes": frac, "flops": frac},
                                   kernel_clean_us=clean))
        info = dict(clean_us=clean, clean_arm=clean_arm, stamped_event_us=stamp_event, stamp_exit_max_us=st["exit_max"],
                    stamp_overhead_us=stamp_event - clean, source=src)
        out.append((int(bs[2:]), phases, clean, info))
    return out


V3P_PHASES = [
    ("prologue to first A unit (median CTA)", None, "first_a_median", None),
    ("A stream (first_a -> last A unit, median CTA)", "first_a_median", "last_a_median", 2 / 3),
    ("B stream (last A -> last B unit, median CTA)", "last_a_median", "last_b_median", 1 / 3),
    ("epilogue (last B -> exit, median CTA)", "last_b_median", "exit_median", None),
    ("exit skew to the last CTA (exit -> exit_max)", "exit_median", "exit_max", None),
]


def read_v3p(paths, arm="V3s", clean_arm="V3", cand_prefix="v3p"):
    res = [json.loads(Path(p).read_text()) for p in paths]
    out = []
    for key in res[0]["cases"]:
        per = [r["cases"][key] for r in res]
        st = {k: statistics.fmean(c["stamps"][arm][k] for c in per) for k in
              ("first_a_median", "last_a_median", "last_b_median", "exit_median", "exit_max")}
        clean = statistics.fmean(c["median_us"][clean_arm] for c in per)
        phases = []
        for i, (lab, a, b, frac) in enumerate(V3P_PHASES):
            us = st[b] - (0.0 if a is None else st[a])
            phases.append(PhaseObs(candidate=f"{cand_prefix} fp_stream arm {arm} (NOT c1b)", problem="moe_w4a16",
                                   case={"bs": per[0]["stats"]["bs"], "sharding": "ep8"}, kernel_role="moe", phase=lab, us=us,
                                   method="stamps", source=";".join(paths), pass_name=f"stamps arm {arm}",
                                   note=f"difference of stamp medians; mean of {len(per)} process(es)", order=i,
                                   floor_frac=None if frac is None else {"bytes": frac, "flops": frac}, kernel_clean_us=clean))
        out.append((per[0]["stats"]["bs"], phases, clean, dict(clean_us=clean, clean_arm=clean_arm, source=";".join(paths))))
    return out


def read_generic(path):
    d = json.loads(Path(path).read_text())
    if d.get("format") != "tt-phases-v1":
        raise ValueError(f"{path}: expected format tt-phases-v1")
    out = []
    for s in d["shapes"]:
        for i, p in enumerate(s["phases"]):
            out.append(PhaseObs(candidate=d["candidate"], problem=d["problem"], case=s["case"], kernel_role=s["kernel_role"],
                                phase=p["phase"], us=p.get("us"), share=p.get("share"), method=p.get("method", "stamps"),
                                source=d.get("source", path), pass_name=p.get("pass", d.get("pass", "")), order=i,
                                floor_frac=p.get("floor_frac"), kernel_clean_us=s.get("kernel_clean_us"), note=p.get("note", ""),
                                kernel_pos=s.get("kernel_pos")))
    return out
