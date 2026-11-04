#!/usr/bin/env python3
"""Round 2 regression of the reviewers' adversarial fixtures (Sol RP-S1..S6, Kimi R1), stdlib only, CPU only.

  python3 -I serving/m0_20261104_realprobe/tests/reviewers_regress.py

Part 1 (ON MERIT): every adversarial mutation of tests/reviewers/realprobe_sol_adversarial.py, realprobe_sol_q5_oom.py
and realprobe_kimi_must_fail.py, re-applied to the GENUINELY COMPLETE positive control (fixtures_cpu.complete_tree), must
make the summary exit nonzero; the complete control itself must exit 0. (The verbatim scripts build on round 1's partial
control, which the round-2 summary rejects by itself, so their nonzero results alone would not prove each case.)
Kimi's last case ('every Q5 synthetic rank stock' expected 0 in round 1) is now expected NONZERO: T3 decision 4.
Part 2 (VERBATIM): the reviewers' files in tests/reviewers/ run unchanged (md5 in tests/reviewers/VERBATIM.md5):
Sol's adversarial set must report 0 unrejected; Sol's Q5-OOM case nonzero; Kimi's set fail-open only on the case T3's
decision 4 inverted; Sol's error-budget script must fail (its assertion encoded the round-1 over-read); Sol's
cleanup-bound script must show no overrun past HARD_END.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("fixtures_cpu", HERE / "fixtures_cpu.py")
fx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fx)
RES = []
DIRS = {"q1": "02_q1", "q2": "04_q2", "q3": "03_q3", "q4": "05_q4", "q5build": "01_q5build", "stockwarm": "01b_stockwarm"}


def check(name, ok, detail=""):
    RES.append((name, bool(ok)))
    print(f"{'OK  ' if ok else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def run(name, fn, base="complete", want_nonzero=True):
    d = Path(tempfile.mkdtemp(prefix="rp_rev_"))
    (fx.complete_tree if base == "complete" else fx.clean_tree)(d)
    fn(d)
    rc, s = fx.summarize(d)
    why = (s["blockers"] + s["invalid"] + s["stop_tell_t3"] + s["incomplete"])[:1]
    check(f"{name}: exit {rc}", (rc != 0) if want_nonzero else (rc == 0), str(why)[:160])
    shutil.rmtree(d, ignore_errors=True)


def m(d, name, fn):
    fx.mutate(d, DIRS[name], name, fn)


def part1():
    run("control: the genuinely complete record set passes", lambda d: None, want_nonzero=False)
    run("Sol provided_positive_is_already_partial (round 1's control)", lambda d: None, base="legacy")
    run("Sol q1_duplicate_offsets", lambda d: m(d, "q1", lambda r: r.update(items=[copy.deepcopy(r["items"][0]) for _ in range(32)])))
    run("Sol q1_missing_replay_and_forwards", lambda d: m(d, "q1", lambda r: [(i.pop("replay"), i.pop("forwards")) for i in r["items"]]))

    def badreplay(d):
        def f(r):
            r["items"][0]["replay"]["gates"][0].update(row=1.0, pass_=False)
            r["items"][0]["replay"]["gates"][0]["pass"] = False
            r["items"][0]["replay"]["all_pass"] = False
            r["items"][0]["replay_matches_module_log"] = False
        m(d, "q1", f)
    run("Sol q1_replay_bound_failure", badreplay)
    run("Sol q1_wrong_det_defines", lambda d: m(d, "q1", lambda r: r["items"][0].update(defines=[["-DOKC_DET=0"]], expected_build="LUT")))
    run("Sol q3_no_cases_or_layer_sums", lambda d: m(d, "q3", lambda r: ([i.update(cases=[]) for i in r["items"]], r.update(layer_sums=[]))))
    run("Sol q2_raw_guard_refusal", lambda d: m(d, "q2", lambda r: r["layers"][0].update(guards_pass_all_ranks=False, ranks=[dict(rank=0, refusal="global scales must be finite and positive")], any_outside_prmt=True)))
    run("Sol q2_zero_rows_claimed_60", lambda d: m(d, "q2", lambda r: r.update(layers=[])))
    run("Sol q4_no_rows_but_complete", lambda d: m(d, "q4", lambda r: r.update(cases=[], expected_inventory=[], soak=[], soak_complete=True)))

    def q4bad(d):
        def f(r):
            r.update(verdict="FAIL", numerics_verdict="FAIL", soak_verdict="FAIL")
            r["cases"][0].update(vs_oracle=1.0, indep_bit_equal=0.0)
            r["soak"][0].update(queued_bits_differ=1, fail=1)
        m(d, "q4", f)
    run("Sol q4_bad_raw_metrics_and_fail_verdict", q4bad)
    run("Sol q5_duplicate_rank_no_forwards", lambda d: m(d, "q5build", lambda r: r.update(ranks=[dict(rank=0, rc=0, verdict="OK", build="SC6", forwards=[]) for _ in range(8)])))
    run("Sol q5_giveup_not_in_derived_failures", lambda d: m(d, "q5build", lambda r: r["ranks"][0].update(verdict="NOT FAST", give_up=["extension build/load: OOM"], forwards=[])))

    def stockerror(d):
        (d / "01b_stockwarm/exitcode").write_text("4\n")
        (d / "01b_stockwarm/stockwarm.log").write_text("RuntimeError: CUDA error: an illegal memory access was encountered\n")
    run("Sol stockwarm_illegal_access", stockerror)
    run("Sol missing_fetch_state", lambda d: (d / "fetch/fetch_state.json").unlink())
    run("Sol control_q1_compute_timeout", lambda d: ((d / "02_q1/exitcode").write_text("124\n"), (d / "02_q1/run/progress.txt").write_text("gpu:q1:L59.r0\n")))
    run("Sol control_q1_wait_timeout", lambda d: ((d / "02_q1/exitcode").write_text("124\n"), (d / "02_q1/run/progress.txt").write_text("wait:q1:L59.r0\n")))
    run("Sol control_q4_skipped", lambda d: (d / "05_q4.skipped").write_text("no time"))

    def oom(d):
        def f(r):
            r.update(verdict="FAIL", build_failure_ranks=[])
            r["ranks"][0].update(verdict="NOT FAST", path="FALLBACK", give_up=[], forwards=[], reason="[fast-moe m0d] experts@0: stock Marlin (OutOfMemoryError: CUDA out of memory)",
                                 log=["[fast-moe m0d] experts@0: stock Marlin (OutOfMemoryError: CUDA out of memory)"])
        m(d, "q5build", f)
    run("Sol producer_consistent_q5_oom_fallback", oom)
    # ---- Kimi's 17
    def mj(d, dd, name, fn):
        fx.mutate(d, dd, name, fn)
    run("Kimi stockwarm OOM/crash", lambda d: ((d / "01b_stockwarm/exitcode").write_text("4\n"),
                                               mj(d, "01b_stockwarm", "stockwarm", lambda r: r.update(verdict="CRASH", error="torch.OutOfMemoryError: CUDA out of memory"))))
    run("Kimi stockwarm stage absent", lambda d: shutil.rmtree(d / "01b_stockwarm"))
    run("Kimi FAST Q3 rank has zero case rows", lambda d: mj(d, "03_q3", "q3", lambda r: r["items"][0].update(cases=[])))
    run("Kimi all 8-rank Q3 sums absent", lambda d: mj(d, "03_q3", "q3", lambda r: r.update(layer_sums=[])))

    def q1miss(d):
        def f(r):
            r["items"][0].pop("replay", None)
            r["items"][0]["forwards"] = []
        mj(d, "02_q1", "q1", f)
    run("Kimi FAST Q1 item has no replay or forward rows", q1miss)
    run("Kimi illegal access before the last 400000 log chars", lambda d: (d / "05_q4/q4.log").write_text(
        "RuntimeError: CUDA error: an illegal memory access was encountered\n" + "x" * 400_001))
    run("Kimi Q1 CUDA OOM item", lambda d: mj(d, "02_q1", "q1", lambda r: r["items"][0].update(path="ERROR", error="torch.OutOfMemoryError: CUDA out of memory")))
    run("Kimi Q3 CUDA OOM item", lambda d: mj(d, "03_q3", "q3", lambda r: r["items"][0].update(status="ERROR", error="torch.OutOfMemoryError: CUDA out of memory")))
    run("Kimi Q4 CUDA OOM stage", lambda d: ((d / "05_q4/exitcode").write_text("4\n"),
                                             mj(d, "05_q4", "q4", lambda r: r.update(verdict="CRASH", error="torch.OutOfMemoryError: CUDA out of memory"))))
    run("Kimi Q5 CUDA OOM rank", lambda d: mj(d, "01_q5build", "q5build", lambda r: r["ranks"][0].update(rc=4, verdict="CRASH", error="torch.OutOfMemoryError: CUDA out of memory")))
    run("Kimi real-layer stock fallback", lambda d: mj(d, "02_q1", "q1", lambda r: r["items"][0].update(path="FALLBACK", reason="stock Marlin (self-test)")))
    run("Kimi Q3 silently took stock", lambda d: mj(d, "03_q3", "q3", lambda r: r["items"][0].update(status="FALLBACK", prepare_log=["stock Marlin (self-test)"])))
    run("Kimi Q3 stage cap while computing", lambda d: ((d / "03_q3/exitcode").write_text("124\n"), (d / "03_q3/run/progress.txt").write_text("gpu:q3:L59.r0\n")))
    run("Kimi Q1 stage cap while waiting", lambda d: ((d / "02_q1/exitcode").write_text("124\n"), (d / "02_q1/run/progress.txt").write_text("wait:L59.r0\n")))
    run("Kimi partial Q4 sweep", lambda d: mj(d, "05_q4", "q4", lambda r: r.update(numerics_verdict="FAIL", numerics_why=["10 of 322 expected m0d cases missing"],
                                                                                  soak_complete=False, cases=r["cases"][:312])))
    run("Kimi fetch byte-cap abort", lambda d: (d / "fetch/FETCH_ABORT.json").write_text(json.dumps({"kind": "budget", "error": "cap exceeded"})))

    def allstock(d):
        def f(r):
            for rank in r["ranks"]:
                rank.update(verdict="NOT FAST", path="FALLBACK", reason="post_expert_norm gain refused", forwards=[])
            r["verdict"] = "FAIL"
            r["build_failure_ranks"] = []
        mj(d, "01_q5build", "q5build", f)
    run("Kimi every Q5 synthetic rank stock (round 1 expected 0; T3 decision 4: now NONZERO)", allstock)


def part2():
    rv = HERE / "reviewers"
    ver = {ln.split()[1].split("/")[-1]: ln.split()[0] for ln in (rv / "VERBATIM.md5").read_text().splitlines()}
    import hashlib
    check("V0 the reviewers' files are verbatim (md5)", all(hashlib.md5((rv / f).read_bytes()).hexdigest() == h for f, h in ver.items()))
    r = subprocess.run([sys.executable, "-B", "-I", str(rv / "realprobe_sol_adversarial.py")], capture_output=True, text=True, timeout=600)
    m_ = re.search(r"UNREJECTED (\d+) of (\d+)", r.stdout)
    check("V1 Sol's adversarial set, verbatim: 0 unrejected", m_ is not None and m_.group(1) == "0", m_.group(0) if m_ else r.stdout[-200:] + r.stderr[-300:])
    if Path("/tmp/realprobe_sol_adversarial.py").exists():
        r = subprocess.run([sys.executable, "-B", "-I", str(rv / "realprobe_sol_q5_oom.py")], capture_output=True, text=True, timeout=300)
        m_ = re.search(r"producer_consistent_q5_oom_fallback actual_exit=(\d+)", r.stdout)
        check("V2 Sol's Q5-OOM case, verbatim: nonzero", m_ is not None and m_.group(1) != "0", m_.group(0) if m_ else r.stdout[-200:])
    else:
        check("V2 Sol's Q5-OOM case, verbatim: SKIPPED (it execs /tmp/realprobe_sol_adversarial.py, absent here; part 1 covers it)", True)
    r = subprocess.run([sys.executable, "-B", "-I", str(rv / "realprobe_kimi_must_fail.py")], capture_output=True, text=True, timeout=600)
    fo = [ln for ln in r.stdout.splitlines() if ln.startswith("FAIL-OPEN")]
    check("V3 Kimi's set, verbatim: fail-open ONLY on 'every Q5 synthetic rank stock' (expected 0 in round 1; nonzero by T3 decision 4)",
          len(fo) == 1 and "every Q5 synthetic rank stock" in fo[0] and "rc=0" not in fo[0], f"{len(fo)} fail-open: {fo[:2]}")
    r = subprocess.run([sys.executable, "-B", "-I", str(rv / "realprobe_sol_error_budget.py")], capture_output=True, text=True, timeout=120)
    check("V4 Sol's error-budget script, verbatim: the round-1 over-read (65,536 B read past an 8 B cap) is gone: the 503 now raises a "
          "retryable FetchError with no body read, so the script never reaches its ERROR_BODY_CAP line or its assertion",
          r.returncode != 0 and "ERROR_BODY_CAP" not in r.stdout and "FetchError" in r.stderr, f"rc {r.returncode} {r.stderr.strip()[-160:]}")
    r = subprocess.run([sys.executable, "-B", "-I", str(rv / "realprobe_sol_cleanup_bound.py")], capture_output=True, text=True, timeout=120)
    m_ = re.search(r"hard_end_overrun=(-?\d+)", r.stdout)
    check("V5 Sol's cleanup-bound script, verbatim: cleanup ends by HARD_END (overrun <= 0)", m_ is not None and int(m_.group(1)) <= 0,
          r.stdout.strip()[-200:] + r.stderr.strip()[-200:])


def main():
    part1()
    part2()
    bad = [n for n, ok in RES if not ok]
    print(f"\nREVIEWERS_REGRESS {len(RES) - len(bad)}/{len(RES)} OK" + (f"; FAILED {bad}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
