#!/usr/bin/env python3
"""Round 2 + 3 regression of the reviewers' adversarial fixtures (round 1: Sol RP-S1..S6, Kimi R1; round 2: Sol RP2, Kimi R2).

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


# ---------------------------------------------------------------------------------------------- round 2 probes (round 3)
def part3():
    """The round-2 reviewers' probes (tests/reviewers2/, verbatim, md5 in VERBATIM.md5): run unchanged where they apply to
    round 3, and adapted to the producer-generated complete control where their fixture assumptions changed."""
    rv = HERE / "reviewers2"
    import hashlib
    ver = {ln.split()[1].split("/")[-1]: ln.split()[0] for ln in (rv / "VERBATIM.md5").read_text().splitlines()}
    check("W0 the round-2 reviewers' files are verbatim (md5)", ver and all(hashlib.md5((rv / f).read_bytes()).hexdigest() == h for f, h in ver.items()))
    # Kimi R2-1: verbatim, on the (now producer-generated) complete control
    r = subprocess.run([sys.executable, "-B", "-I", str(rv / "realprobe_kimi_r2_must_fail.py")], capture_output=True, text=True, timeout=900)
    m_ = re.search(r"NEW_MUST_FAIL (\d+)/(\d+) behaved as required; (\d+) fail-open", r.stdout)
    ok_ctrl = "OK  complete control passes: rc=0" in r.stdout
    check("W1 Kimi's 12 must-fail cases, verbatim: all behave (and the complete control passes, rc 0)",
          m_ is not None and m_.group(1) == m_.group(2) == "12" and m_.group(3) == "0" and ok_ctrl, (m_.group(0) if m_ else r.stdout[-300:]))
    # Sol RP2-S3: the admission probe, verbatim (it shows the round-2 reseed policy's false fallback) ...
    r = subprocess.run([sys.executable, "-B", "-I", str(rv / "realprobe_review2_sol_admission.py")], capture_output=True, text=True, timeout=120)
    serving = re.search(r"SERVING_PERSISTENT_CACHE (\[.*?\]) SWEEPS (\[.*?\])", r.stdout)
    check("W2 Sol's admission probe, verbatim: serving's persistent cache admits 1, 2, 31 (31 with the later-layer sweep); the round-2 "
          "reseed-layer-1-only policy falsely fell back on 31", serving is not None and serving.group(1) == "[(1, 'FAST'), (2, 'FAST'), (31, 'FAST')]"
          and "Q1_RESEED_LAYER1_ONLY [(1, 'FAST'), (2, 'FAST'), (31, 'FALLBACK')]" in r.stdout, r.stdout.strip()[-300:])
    # ... and the same harness (the frozen _prepare, exec'd from the module's AST exactly as Sol did) seeded by ROUND 3's
    # producer code (realprobe.q1_seed over this rank's processed layers, serving order) must reproduce serving exactly.
    import ast
    import time as _t
    import types
    spec_rp = importlib.util.spec_from_file_location("realprobe_r3", HERE.parent / "box/realprobe.py")
    rp = importlib.util.module_from_spec(spec_rp)
    spec_rp.loader.exec_module(rp)
    mp = HERE.parents[2] / "serving/m0_20261103/out_m0d/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py"
    node = next(n for n in ast.parse(mp.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "_prepare")

    def harness(policy):
        state, calls = set(), []

        def selftest(fast, layer, *, full, deadline):
            calls.append((layer.L, full))
            if layer.L == 31 and full:
                raise RuntimeError("self-test T1: planted full-only failure; short gates pass")
            return "full OK" if full else "short OK"
        g = dict(time=_t, _GIVE_UP=[], _FULL_TEST_PASSED=state, PRMT_SCALES=True, SC6_WGS=True, _check_layer=lambda *a: None,
                 _check_serving_mode=lambda: None, _kernel_norm_weight=lambda x: 1, _scales_prmt_exact=lambda *a: True, _sc6_ok=lambda a, b: a == "SC6",
                 _kernel_defines=lambda prmt, sc6: (("main", "SC6" if sc6 else "PRMT"), ("small", "SC6" if sc6 else "PRMT")),
                 _load_kernel=lambda *a: None, _build_weights=lambda *a, **k: [None], _shared=lambda *a: {},
                 FastMoe=lambda **kw: types.SimpleNamespace(**kw), torch=types.SimpleNamespace(cuda=types.SimpleNamespace(synchronize=lambda *a: None)),
                 _check_time=lambda *a: None, _self_test=selftest, logger=types.SimpleNamespace(warning=lambda *a: None, info=lambda *a: None),
                 _VARIANT="m0d", _arm_a=lambda: (True, False), _SMALL_T=(9, 32), _copy_gib=lambda *a: 0)
        mod = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node], type_ignores=[])
        exec(compile(ast.fix_missing_locations(mod), str(mp), "exec"), g)
        out, done = [], {}
        for L in (1, 2, 31):
            lay = types.SimpleNamespace(L=L, gate_up_proj_weight_scale="SC6" if L == 1 else "PRMT", down_proj_weight_scale=None,
                                        gate_up_proj=types.SimpleNamespace(device=types.SimpleNamespace(index=0)), local_expert_offset=0,
                                        _modules={"post_expert_norm": None})
            key = (0, *g["_kernel_defines"](prmt=True, sc6=L == 1))
            if policy == "round3":
                state.clear()
                state.update(rp.q1_seed(L, 0, done)["keys"])
            try:
                g["_prepare"](lay, group_size=16, deadline=_t.monotonic() + 100, where="test")
                path = "FAST"
            except RuntimeError:
                path = "FALLBACK"
            out.append((L, path))
            done[L] = (path, key if path == "FAST" else None)
        return out, calls
    serv = harness("serving")
    r3 = harness("round3")
    check("W3 Sol RP2-S3 closed: round 3's seed (realprobe.q1_seed: every key this rank's earlier sampled layers passed, serving order) "
          "reproduces serving's persistent cache exactly on Sol's harness (paths AND sweeps)", serv == r3 and r3[0] == [(1, "FAST"), (2, "FAST"), (31, "FAST")],
          f"serving {serv} | round 3 {r3}")
    # Sol's delta probe: its enrich() hand-patched round 2's hand-built control; the producer control already carries every
    # field, so its mutations are applied to it directly (expected outcome per T3 decisions 1 and 5)
    ctrl = fx.CONTROL
    q3case0 = json.loads((ctrl / "03_q3/run/stage_q3.json").read_text())["items"][0]["cases"][0]

    def run3(name, d_, stage, fn, want_zero=False, needle=None):
        d = Path(tempfile.mkdtemp(prefix="rp_rev2_"))
        fx.complete_tree(d)
        if stage:
            fx.mutate(d, stage[0], stage[1], fn)
        rc, x = fx.summarize(d)
        ok = (rc == 0) if want_zero else (rc != 0)
        if needle:
            ok &= any(needle in y for y in x["reports"])
        check(f"{name}: exit {rc}", ok, str((x["blockers"] + x["invalid"] + x["incomplete"])[:1])[:200])
        shutil.rmtree(d, ignore_errors=True)
    run3("W4 Sol delta: control", None, None, None, want_zero=True)
    run3("W4 Sol delta: q3_missing_oracles_density_isolation", None, ("03_q3", "q3"), lambda x: [c.pop(k, None) for i in x["items"] for c in i["cases"] for k in (
        "vs_oracle", "row_vs_oracle", "oracle_vs_marlin", "row_oracle_vs_marlin", "expert_vs_marlin", "local_routes", "tokens_routed")])
    run3("W4 Sol delta: q3_incomplete_sum_membership", None, ("03_q3", "q3"), lambda x: [c.update(ranks=[0]) for c in x["layer_sums"]])
    run3("W4 Sol delta: q1_FALSE_log_identity", None, ("02_q1", "q1"), lambda x: x["items"][0].update(selftest_logged="self-test FAILURE", replay_matches_module_log=True))
    run3("W4 Sol delta: q1_wrong_serving_mode", None, ("02_q1", "q1"), lambda x: x["items"][8].update(build="PRMT", expected_build="PRMT",
         scale_bytes={"bytes": 100663296, "below_0x40": 1, "outside_prmt": 0}, defines=[[v for v in d if v != "-DOKC_SC6W=1"] for d in fx.DEFS],
         admission_mode="short", admission_expected="short", admission_seed="layer 1 passed SC6"))
    run3("W4 Sol delta: q2_no_guard_outcomes", None, ("04_q2", "q2"), lambda x: [y.pop("refusal") for l in x["layers"] for y in l["ranks"]])
    run3("W4 Sol delta: q5_no_race_no_peak_samples", None, ("01_q5build", "q5build"), lambda x: x.update(ready_ranks=[0], memory_gate={"free_gib": 1, "need_gib": 48},
                                                                                                      memory={"peak_used_gib": 0, "samples": 0}))
    run3("W4 Sol delta: q4_failed_soak_path", None, ("05_q4", "q4"), lambda x: x.update(soak_prepares=[{"path_ok": False}], soak_complete=False, verdict="FAIL",
                                                                                         numerics_why=["path gate"]))
    run3("W4 Sol delta: q4_synced_oracle_bound_hidden", None, ("05_q4", "q4"), lambda x: x["soak"][0].update(synced_vs_oracle_max=1.0, synced_spread_max=1.0))

    def stock_nf(x):   # Sol's case as the producer would write it (stock A/A keeps its other fields)
        c = x["items"][0]["cases"][0]
        c["nonfinite"] = {"m0d": 0, "stock_a1": 1, "stock_a2": 0, "stock_b": 0}
        c.update(vs_marlin=float("nan"), row_vs_marlin=float("nan"))
        c["stock_aa"].update(batch=float("nan"), row=float("nan"))
    run3("W4 Sol delta: q3_stock_nonfinite_reportonly (T3 decision 5: REPORT only, named)", None, ("03_q3", "q3"), stock_nf, want_zero=True,
         needle="STOCK NONFINITE")

    def stock_nf_literal(x):   # Sol's literal mutation REPLACES stock_aa, deleting bit_routed_rows / max_abs, which cmp_case always writes
        x["items"][0]["cases"][0].update(nonfinite={"m0d": 0, "stock_a1": 1, "stock_a2": 0, "stock_b": 0}, vs_marlin=float("nan"),
                                         row_vs_marlin=float("nan"), stock_aa={"batch": float("nan"), "row": float("nan"), "bit": 0.995})
    run3("W4 Sol delta: q3_stock_nonfinite LITERAL (deletes producer fields: INVALID as a schema violation, not for the NaN)", None, ("03_q3", "q3"),
         stock_nf_literal)
    check("W4b the producer's Q3 case carries the fields Sol's literal mutation deleted", "bit_routed_rows" in q3case0["stock_aa"] or q3case0["tokens_routed"] == 0)
    # Sol RP2-S2 / RP2-S5: the docker probe, verbatim (stub ps hangs; the real daemon behind every other docker call)
    r = subprocess.run([sys.executable, "-B", "-I", str(rv / "realprobe_review2_sol_docker.py")], capture_output=True, text=True, timeout=180)
    out = r.stdout
    left = subprocess.run(["docker", "ps", "-a", "-q", "--filter", "name=rp_review2_sol_"], capture_output=True, text=True).stdout.strip()
    check("W5 Sol's docker probe, verbatim: with `docker ps` hanging, the cleanup still removes the REAL container BY NAME, removes the "
          "scratch and ends in time, but does NOT claim success (CLEANUP_DONE=no: it could not verify with the daemon); its watchdog call "
          "passes a bare pid (round 2's signature) and round 3's watchdog never signals a pid without its recorded start time, so the "
          "victim lives (the script then dies on its own victim.wait timeout); no container left",
          "CLEANUP_DONE=no" in out and "SCRATCH_PRESENT=no" in out and re.search(r"REAL_CONTAINER_STILL_RUNNING\s*$", out, re.M) is not None
          and "TimeoutExpired" in r.stderr and "sleep', '60'" in r.stderr and not left, out.strip().replace("\n", " | ")[-300:] + " || " + r.stderr.strip()[-120:])
    # Sol's mutation audit, verbatim: round 1's mutation list (part1 above) printed per case: every must-fail nonzero, the control 0
    r = subprocess.run([sys.executable, "-B", "-I", str(rv / "realprobe_review2_sol_mutation_audit.py")], capture_output=True, text=True, timeout=900)
    rows = [json.loads(ln) for ln in r.stdout.splitlines() if ln.startswith("{")]
    bad = [x["name"] for x in rows if (x["rc"] == 0) != x["name"].startswith("control")]
    check("W6 Sol's mutation audit, verbatim: every round-1 mutation of the producer control exits nonzero with a named reason, the control 0",
          rows and not bad and all(x["blockers"] or x["invalid"] or x["incomplete"] or x["stop"] for x in rows if x["rc"] != 0), f"{len(rows)} rows, wrong {bad}")


def main():
    part1()
    part2()
    part3()
    bad = [n for n, ok in RES if not ok]
    print(f"\nREVIEWERS_REGRESS {len(RES) - len(bad)}/{len(RES)} OK" + (f"; FAILED {bad}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
