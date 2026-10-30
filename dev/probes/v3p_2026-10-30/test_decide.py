#!/usr/bin/env python3
"""Synthetic test of v3p_run.decide() / agree(): GO / FAIL / INCONCLUSIVE boundaries and every INVALID path. No GPU.
  .venv-judge/bin/python dev/probes/v3p_2026-10-30/test_decide.py --local"""
import copy
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0], "--local"]
sys.path.insert(0, HERE)
import v3p_run as V  # noqa: E402


def stamps(pooled, units, claims, replays=120):
    return {"replays": replays, "replays_with_all_stamps": replays, "units_consumed_per_replay": [units],
            "pool_claims_total_per_replay_set": [claims], "exit_max": 0.0, "exit_median": 0.0}


def case(units, pooled, d, q=None, v=None):
    return {"stats": {"units": units, "trace_ref_ok": True, "pool_job": {"pooled_units": pooled}, "pool_phase": {"pooled_units": pooled},
                      "equivalence": {"ok": True}},
            "stamps": {"V3s": stamps(0, units, 0), "Q0s": stamps(0, units, 0), "Ps": stamps(1, units, pooled), "Xs": stamps(1, units, pooled),
                   "Pc": stamps(1, units, pooled), "Xc": stamps(1, units, pooled)},
            "exit_max_diff_us": {"V3s-Ps (DECISION)": d, "Q0s-Ps (pool, structure held)": d if q is None else q,
                                 "V3s-Q0s (structure confound)": 0.0 if v is None else v, "V3s-Xs (cross-job rider)": 0.0}}


def res(d16, d8, **kw):
    return {"cases": {"bs8": case(3840, 264, d8, **kw), "bs16": case(11520, 264, d16, **kw)}}


n = 0


def check(name, got, want):
    global n
    n += 1
    ok = got == want
    print(("ok  " if ok else "FAIL"), name, "->", got, "" if ok else f"(want {want})")
    if not ok:
        sys.exit(1)


D = lambda r: V.decide(r)["decision"]  # noqa: E731
check("GO at the thresholds", D(res(0.6, 0.4)), "GO")
check("bs16 just below GO", D(res(0.59, 0.5)), "INCONCLUSIVE")
check("bs8 just below GO", D(res(0.7, 0.39)), "INCONCLUSIVE")
check("FAIL at 0.2 bs16", D(res(0.2, 5.0)), "FAIL")
check("bs16 0.21 is INCONCLUSIVE", D(res(0.21, 5.0)), "INCONCLUSIVE")
check("negative is FAIL", D(res(-1.0, -1.0)), "FAIL")
check("None difference is INVALID", D(res(None, 1.0)), "INVALID")
check("NaN difference is INVALID", D(res(float("nan"), 1.0)), "INVALID")
check("NaN at bs8 is INVALID", D(res(1.0, float("nan"))), "INVALID")
b = res(1.0, 1.0)
b["cases"]["bs16"]["stats"]["trace_ref_ok"] = False
check("trace != reference", D(b), "INVALID")
b = res(1.0, 1.0)
b["cases"]["bs8"]["stats"]["equivalence"]["ok"] = False
check("equivalence failed", D(b), "INVALID")
b = res(1.0, 1.0)
b["cases"]["bs8"]["stamps"]["Ps"]["replays_with_all_stamps"] = 119
check("one replay missing a stamp", D(b), "INVALID")
b = res(1.0, 1.0)
b["cases"]["bs16"]["stamps"]["Ps"]["units_consumed_per_replay"] = [11519, 11520]
check("units consumed differ", D(b), "INVALID")
b = res(1.0, 1.0)
b["cases"]["bs16"]["stamps"]["Ps"]["pool_claims_total_per_replay_set"] = [263, 264]
check("pool claims != pooled units", D(b), "INVALID")
b = res(1.0, 1.0)
b["cases"]["bs16"]["stamps"]["Pc"]["units_consumed_per_replay"] = [11519, 11520]
check("units consumed differ on the ulog arm", D(b), "INVALID")
b = res(1.0, 1.0)
b["cases"]["bs8"]["stamps"]["Xc"]["pool_claims_total_per_replay_set"] = [264, 265]
check("pool claims differ on the cross-job ulog arm", D(b), "INVALID")
b = res(1.0, 1.0)
del b["cases"]["bs8"]["stamps"]["Pc"]
check("Pc arm missing", D(b), "INVALID")
b = res(1.0, 1.0)
b["cases"]["bs8"]["stats"]["equivalence"]["ok"] = False   # carries the sink-XOR / per-replay ctr==0 / ulog multiset verdicts (v3p_run main)
check("sink XOR / counter / multiset check failed", D(b), "INVALID")
b = res(1.0, 1.0)
del b["cases"]["bs16"]["stamps"]["V3s"]
check("V3s arm missing", D(b), "INVALID")
b = res(1.0, 1.0)
del b["cases"]["bs8"]
check("bs8 missing", D(b), "INVALID")
check("confound flagged when structure-held disagrees", V.decide(res(1.0, 1.0, q=0.0))["confound"]["flag"] != "none", True)
check("no confound flag when consistent", V.decide(res(1.0, 1.0, q=0.9, v=0.1))["confound"]["flag"], "none")

# FAIL classes (README: what a FAIL closes)
check("FAIL + structure-held GO = implementation fail", V.decide(res(0.1, 0.1, q=1.0))["fail_class"].split(":")[0], "IMPLEMENTATION_FAIL")
check("FAIL + structure-held FAIL = feed-side fail", V.decide(res(0.1, 0.1, q=0.1))["fail_class"].split(":")[0], "FEED_SIDE_FAIL")
check("FAIL + structure-held in between", V.decide(res(0.1, 0.1, q=0.4))["fail_class"].split(":")[0], "FAIL_UNCLASSIFIED")
check("no fail class on GO", V.decide(res(1.0, 1.0))["fail_class"], None)
check("paired mean is carried", V.decide({"cases": {k: dict(c, paired_exit_max_us={"V3s-Ps": {"mean": 0.7}}) for k, c in res(1.0, 1.0)["cases"].items()}})["paired_mean_V3s_minus_Ps_bs16"], 0.7)

# agree(): INVALID beats FAIL, all-GO needed for GO
with tempfile.TemporaryDirectory() as td:
    V.OUT = td
    V.C.LOCAL = True

    def write(decs):
        for f in os.listdir(td):
            os.remove(os.path.join(td, f))
        for k, dd in enumerate(decs, 1):
            r = res(1.0, 1.0)
            r["decision"] = {"decision": dd, "invalid": ["x"] if dd == "INVALID" else [], "V3_minus_V3p_exit_max_bs16": 1.0,
                             "V3_minus_V3p_exit_max_bs8": 1.0, "confound": None}
            json.dump(r, open(os.path.join(td, f"v3p_local_p{k}.json"), "w"))
    V.C.LOCAL = True
    for decs, want in ((["GO"], "GO"), (["GO", "FAIL"], "FAIL"), (["INVALID", "FAIL"], "INVALID"), (["GO", "INCONCLUSIVE"], "INCONCLUSIVE")):
        write(decs)
        rc = V.agree()
        got = open(os.path.join(td, "v3p_agree.txt")).read().split()[1]
        check(f"agree {decs}", got, want)
print(f"test_decide: {n}/{n} ok")
