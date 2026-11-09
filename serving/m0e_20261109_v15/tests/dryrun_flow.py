#!/usr/bin/env python3
"""CPU dry run of the v3 job's combined control flow (no VM, no GPU, no container).
  1. The real box/flow.sh under bash with stub steps that log their calls: every stage 2b failure point (setup, each arm,
     each arm gate, the final scorer, the stage 3 handoff) and the clean path; on any stage 2b failure nothing of stage 3
     starts (no s3_run: no fetch, container, warm-up or Part B; v13 has no Part A) and the cleanup and verdicts still run.
  2. The real box/stage2b_score.py and box/verdicts.py on fabricated records: STAGE 2 FAIL -> stage 3 NOT RUN, exit 20;
     every other verdict pairing and contradiction.
  3. Source checks (labelled): every stage 3 command in box/run_m0e.sh is inside s3_run; the launcher's only top-level
     action is flow_main; the operator session treats any launcher exit code as the end of the run and then stops the VM.
  v14 REPORT ONLY (Yannic, 2026-11-09; v15: Sol's re-check of v14): companion_report_only runs after verdicts.py and
  before the exit, and cannot change the exit code (S5); nothing report-only runs between stage 3 and the mandatory
  cleanup except decode_report_only, which sits in s3_run after Part B's stage and the fetcher stop (S6); no scorer reads
  25_decode/ or 40_companion/ (S7); box/report_only.sh has no exit, its decode process writes only 25_decode/run, and the
  companion's container mounts only its tree copy (read-only) and 40_companion/ (S8). tests/test_companion.py and
  tests/test_report_only_isolation.py drive report_only.sh itself with a stub docker and a file clock.
  python3 -I -B serving/m0e_20261109_v15/tests/dryrun_flow.py   -> tests/out/dryrun_flow.log"""
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
M0E = HERE.parent
RESULTS = []
STUBS = r'''
set -euo pipefail
source "$FLOW"
log() { echo "$*" >> "$LOG"; }
s2b_setup() { log s2b_setup; return "${SETUP_RC:-0}"; }
s2b_arm() { log "s2b_arm $1"; [[ "$1" == "${FAIL_ARM:-}" ]] && return 1; return 0; }
s2b_gate_arm() { log "s2b_gate_arm $1"; [[ "$1" == "${FAIL_GATE:-}" ]] && return 1; return 0; }
s2b_skip_rest() { log "s2b_skip_rest $1"; }
s2b_teardown() { log s2b_teardown; }
s2b_score_final() { log s2b_score_final; return "${SCORE_RC:-0}"; }
s3_handoff_ok() { log s3_handoff_ok; return "${HANDOFF_RC:-0}"; }
s3_run() { log s3_run; }
s3_not_run() { log s3_not_run; }
final_cleanup() { log final_cleanup; }
final_verdicts() { log "final_verdicts STAGE2B=$STAGE2B"; }
flow_main
'''


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def flow(td: Path, **env) -> list:
    log = td / f"calls_{len(list(td.glob('calls_*')))}.txt"
    script = td / "stubs.sh"
    script.write_text(STUBS)
    r = subprocess.run(["bash", str(script)], env={"PATH": "/usr/bin:/bin", "FLOW": str(M0E / "box/flow.sh"), "LOG": str(log),
                                                   **{k: str(v) for k, v in env.items()}}, capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        return [f"BASH EXIT {r.returncode}: {r.stderr[-200:]}"]
    return log.read_text().splitlines()


def main() -> int:
    arms = ["stock_a", "stock_b", "patched"]
    tail_fail = ["s2b_teardown", "s2b_score_final", "s3_not_run", "final_cleanup", "final_verdicts STAGE2B=FAIL"]
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        calls = flow(td)
        want = ["s2b_setup"] + [x for a in arms for x in (f"s2b_arm {a}", f"s2b_gate_arm {a}")] + [
            "s2b_teardown", "s2b_score_final", "s3_handoff_ok", "s3_run", "final_cleanup", "final_verdicts STAGE2B=PASS"]
        check("F1 clean path: setup, three arms each gated, teardown, 2b scorer, handoff, stage 3, cleanup, verdicts (v15: "
              "nothing between stage 3 and the cleanup)", calls == want, calls)
        calls = flow(td, SETUP_RC=1)
        check("F2 setup fails (make_tiny / verify_tiny / overlay): no arm, no stage 3, cleanup and verdicts run",
              calls == ["s2b_setup"] + tail_fail, calls)
        calls = flow(td, SETUP_RC=1, SCORE_RC=0)
        check("F2b setup fails even if a scorer wrongly said PASS: three arms are required, still no stage 3",
              "s3_run" not in calls and calls[-1] == "final_verdicts STAGE2B=FAIL", calls)
        for a in arms:
            calls = flow(td, FAIL_ARM=a)
            i = arms.index(a)
            want = ["s2b_setup"] + [x for b in arms[:i] for x in (f"s2b_arm {b}", f"s2b_gate_arm {b}")] + [f"s2b_arm {a}",
                                                                                                        f"s2b_skip_rest {a}"] + tail_fail
            check(f"F3 arm {a} fails (never healthy, client error): no later arm, no stage 3", calls == want, calls)
            calls = flow(td, FAIL_GATE=a)
            want = ["s2b_setup"] + [x for b in arms[:i] for x in (f"s2b_arm {b}", f"s2b_gate_arm {b}")] + [
                f"s2b_arm {a}", f"s2b_gate_arm {a}", f"s2b_skip_rest {a}"] + tail_fail
            check(f"F4 arm {a} gate fails (the scorer's per-arm checks): no later arm, no stage 3", calls == want, calls)
        calls = flow(td, SCORE_RC=1)
        check("F5 all arms ran but the 2b final scorer fails (agreement, handoff): no stage 3",
              "s3_run" not in calls and "s3_handoff_ok" not in calls and calls[-3:] == tail_fail[-3:], calls)
        calls = flow(td, HANDOFF_RC=1)
        check("F6 stage 2b PASS but the stage 3 handoff check refuses: no stage 3",
              "s3_run" not in calls and calls[-4:] == ["s3_handoff_ok", "s3_not_run", "final_cleanup", "final_verdicts STAGE2B=PASS"], calls)

        # ---- 2. the real scorer and verdicts on fabricated records
        spec = importlib.util.spec_from_file_location("fx", HERE / "fixtures_stage2b.py")
        FX = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(FX)

        def results(name, edit=None):
            root = td / name
            d, w = FX.build(root)
            if edit:
                edit(w)
            FX.write(d, w)
            return root

        def verdicts(root, s3):
            r = subprocess.run([sys.executable, "-I", "-B", str(M0E / "box/verdicts.py"), "--results", str(root), "--stage3-exit", s3],
                               capture_output=True, text=True, timeout=30)
            return r.returncode, r.stdout, json.loads((root / "verdicts.json").read_text())

        def never(w):
            r = w["arms"]["stock_a"]["rec"]
            r.update(health_s=None, never_healthy_within_s=600.0, clients={})
            r.pop("proof")
            for b in ("stock_b", "patched"):
                w["arms"][b]["not_run"] = "not run: arm stock_a failed its stage 2b checks"
        root = results("fail", never)
        rc2b = subprocess.run([sys.executable, "-I", "-B", str(M0E / "box/stage2b_score.py"), "final", "--results", str(root)],
                              capture_output=True, text=True, timeout=30)
        (root / "30_stage3").mkdir()
        (root / "30_stage3/not_run").write_text("not run: stage 2b did not pass\n")
        rc, out, v = verdicts(root, "none")
        check("V1 real scorer + verdicts: stage 2b FAIL -> 'STAGE 2 FAIL', stage 3 NOT RUN, job exit 20",
              rc2b.returncode == 1 and rc == 20 and v["stage2b"] == "STAGE 2 FAIL" and v["stage3"] == "NOT RUN"
              and "STAGE 2B STAGE 2 FAIL" in out and "STAGE 3 NOT RUN" in out and not (root / "fetch").exists(),
              (rc2b.returncode, rc, v))
        md = (root / "VERDICTS.md").read_text()
        check("V2 VERDICTS.md states both verdicts separately and the 2b findings as written",
              "STAGE 2B (tiny model): STAGE 2 FAIL" in md and "STAGE 3 (real weights): NOT RUN" in md and "never healthy" in md)

        def s3(root, verdict, code, warm=True):
            if warm:
                (root / "01_warm").mkdir(exist_ok=True)
            (root / "summary.json").write_text(json.dumps({"verdict": verdict, "exit": code}))

        root = results("pass")
        subprocess.run([sys.executable, "-I", "-B", str(M0E / "box/stage2b_score.py"), "final", "--results", str(root)], capture_output=True,
                       timeout=30)
        s3(root, "PASS", 0)
        rc, out, v = verdicts(root, "0")
        check("V3 stage 2b PASS and stage 3 PASS (smoke): exit 0, both verdicts printed",
              rc == 0 and v["stage2b"] == "STAGE 2 PASS" and v["stage3"] == "PASS", (rc, v))
        for verdict, code in (("FAIL", 1), ("INCOMPLETE", 3), ("FETCH FAILED CLOSED", 4), ("INVALID", 7)):
            s3(root, verdict, code)
            rc, out, v = verdicts(root, str(code))
            check(f"V4 stage 2b PASS, stage 3 {verdict}: exit {code}", rc == code and v["stage3"] == verdict, (rc, v))
        s3(root, "NOT SEPARABLE", 5)   # v13: Part A and its verdict are gone; such a record cannot come from this scorer
        rc, out, v = verdicts(root, "5")
        check("V4b v13: a stage 3 record NOT SEPARABLE (exit 5; the one-build job has no Part A) is INVALID (7)",
              rc == 7 and v["stage3"] == "INVALID", (rc, v))
        s3(root, "PASS", 0)
        rc, out, v = verdicts(root, "1")
        check("V5 a stage 3 record contradicting its exit code is INVALID (7)", rc == 7 and v["stage3"] == "INVALID", (rc, v))
        root2 = results("pass_notrun")
        subprocess.run([sys.executable, "-I", "-B", str(M0E / "box/stage2b_score.py"), "final", "--results", str(root2)], capture_output=True,
                       timeout=30)
        (root2 / "30_stage3").mkdir()
        (root2 / "30_stage3/not_run").write_text("not run: the stage 3 handoff checks refused (30_stage3/handoff.json)\n")
        rc, out, v = verdicts(root2, "none")
        check("V6 stage 2b PASS but stage 3 refused by its handoff: NOT RUN with the reason, exit 21",
              rc == 21 and v["stage3"] == "NOT RUN" and "handoff" in v["stage3_note"], (rc, v))
        root3 = results("fail_but_ran", never)
        subprocess.run([sys.executable, "-I", "-B", str(M0E / "box/stage2b_score.py"), "final", "--results", str(root3)], capture_output=True,
                       timeout=30)
        s3(root3, "PASS", 0)
        rc, out, v = verdicts(root3, "0")
        check("V7 stage 3 records although stage 2b failed: INVALID (7), never a PASS", rc == 7 and v["stage3"].startswith("INVALID"), (rc, v))
        def zero(w):  # stock never matches itself (the measured random-weight case)
            for ld in ("c1", "c4"):
                for k, v in w["arms"]["stock_b"]["ids"][ld].items():
                    w["arms"]["stock_b"]["ids"][ld][k] = [(v[0] + 1) % 8192] + v[1:]
        root4 = results("zero", zero)
        subprocess.run([sys.executable, "-I", "-B", str(M0E / "box/stage2b_score.py"), "final", "--results", str(root4)], capture_output=True,
                       timeout=30)
        (root4 / "30_stage3").mkdir()
        (root4 / "30_stage3/not_run").write_text("not run: test\n")
        rc, out, v = verdicts(root4, "none")
        md = (root4 / "VERDICTS.md").read_text()
        check("V9 stock never matched itself: VERDICTS.md and stdout say 'output match: not informative' and 'not agreement "
              "evidence'; nothing reads as an agreement pass",
              v["stage2b_output_match"] == "not informative" and "output match: not informative" in md
              and "not agreement evidence" in md and "not agreement evidence" in out and "agreement: pass" not in md.lower(),
              (v["stage2b"], v["stage2b_output_match"], md[:240]))
        (td / "empty").mkdir()
        rc, out, v = verdicts(td / "empty", "none")
        check("V8 no stage 2b record at all: STAGE 2 FAIL, exit 20", rc == 20 and v["stage2b"] == "STAGE 2 FAIL", (rc, v))

    # ---- 3. source checks
    sh = (M0E / "box/run_m0e.sh").read_text().splitlines()
    i0 = sh.index("s3_run() {")
    i1 = next(i for i in range(i0 + 1, len(sh)) if sh[i] == "}")
    inside, outside = "\n".join(sh[i0:i1 + 1]), "\n".join(sh[:i0] + sh[i1 + 1:])
    s3_cmds = ['box/hfrange.py" fetch', "--format=csv,noheader -lms 500", "m0e_stage 01_warm",
               "m0e_stage 20_part_b", 'm0e_score.py" warm', '--name "$CNAME" --gpus all']
    check("S1 run_m0e.sh (source check): every stage 3 command is inside s3_run and nowhere else",
          all(c in inside for c in s3_cmds) and not any(c in outside for c in s3_cmds),
          [c for c in s3_cmds if c not in inside or c in outside])
    gone = ["10_part_a", "part-a", "part_a", "--bounds", "small_bounds", "msfm_build_child", "sgl_msfm_m0d", "2db4a3d2"]
    check("S1b v13/v14 run_m0e.sh (source check): no Part A stage, no bounds hand-off, no old build names or CUDA pins; the "
          "one-build pins (CUDA b3a158ce, sgl_muse_wgs_moe_, wgs_build_child) are there",
          not [g for g in gone + ["2a541f34"] if g in "\n".join(sh)]
          and "b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9" in inside
          and "sgl_muse_wgs_moe_*" in inside and "pkill -9 -f wgs_build_child" in "\n".join(sh),
          [g for g in gone if g in "\n".join(sh)])
    top = [ln for ln in sh if ln.startswith(("s2b_", "s3_", "flow_main", "final_")) and not re.match(r"^[a-z0-9_]+\(\) \{", ln)]
    check("S2 run_m0e.sh (source check): its only top-level stage action is the last line, flow_main; flow.sh is sourced",
          top == ["flow_main"] and sh[-1] == "flow_main" and 'source "$M0E/box/flow.sh"' in "\n".join(sh), top)
    fl = (M0E / "box/flow.sh").read_text()
    check("S3 flow.sh (source check): s3_run only after STAGE 2 PASS and the handoff check",
          'if [[ "$STAGE2B" == PASS ]] && s3_handoff_ok; then' in fl and fl.count("s3_run") == 2)
    ses = (M0E / "box/operator/session.py").read_text()
    check("S4 session.py (source check): any launcher exit code ends the poll ('RC <n>'), then fetch, then the stop sequence",
          "rc_match=re.search(r'^RC (\\d+)$',txt,re.M);done=bool(rc_match)" in ses and "if done:break" in ses
          and "SP.stop_sequence(" in ses and ses.index("fetch_all(True)") < ses.index("SP.stop_sequence("))
    # ---- v14 REPORT ONLY: where the companion runs, and that nothing of it can reach a verdict or the exit code
    import ast
    fv0 = sh.index("final_verdicts() {")
    fv1 = next(i for i in range(fv0 + 1, len(sh)) if sh[i] == "}")
    fv = sh[fv0:fv1 + 1]
    code = [ln.strip() for ln in fv if ln.strip() and not ln.strip().startswith("#")]
    ic = code.index('companion_report_only "$vrc"') if 'companion_report_only "$vrc"' in code else -1
    check("S5 run_m0e.sh final_verdicts (source check): companion_report_only runs once, after verdicts.py and vrc are set, "
          "before the exit; nothing assigns vrc after it, and the exit is still `exit \"$vrc\"` (or 6 if cleanup failed)",
          ic > code.index("vrc=${PIPESTATUS[0]}") and "\n".join(sh).count("companion_report_only") == 1
          and not [c for c in code[ic + 1:] if c.startswith("vrc=") or "vrc=" in c.split("#")[0]]
          and code[-2] == 'exit "$vrc"' and "exit 6" in code[ic:], code[ic - 2:] if ic > 0 else code)
    code_fl = [re.sub(r"\s+#\s.*$", "", ln).strip() for ln in fl.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    s3 = sh[i0:i1 + 1]
    s3_code = [ln.strip() for ln in s3 if ln.strip() and not ln.strip().startswith("#")]
    ib = next(i for i, c in enumerate(s3_code) if c.startswith("m0e_stage 20_part_b"))
    isf = s3_code.index("stop_fetcher")
    idr = s3_code.index("decode_report_only") if "decode_report_only" in s3_code else -1
    check("S6 v15 (source check): nothing report-only between stage 3 and the cleanup in flow.sh (no companion or decode "
          "call), and decode_report_only runs once, in s3_run, after Part B's stage and the fetcher stop, before S3_RAN=1",
          not [c for c in code_fl if "companion" in c or "decode" in c] and "\n".join(sh).count("decode_report_only") == 1
          and idr > isf > ib and s3_code[idr + 1] == "S3_RAN=1", s3_code[ib:])
    def code_strings(path):
        t = ast.parse(path.read_text())
        doc = {id(n.body[0].value) for n in ast.walk(t) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body
               and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
        return [n.value for n in ast.walk(t) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc]
    readers = {f: [x for x in code_strings(M0E / "box" / f) if "40_companion" in x or re.search(r"companion\.(json|xml|rc|log)", x)]
               for f in ("m0e_score.py", "stage2b_score.py", "verdicts.py")}
    readers["stage2b_score.py, verdicts.py: 25_decode"] = [x for f in ("stage2b_score.py", "verdicts.py")
                                                            for x in code_strings(M0E / "box" / f) if "25_decode" in x]
    t = ast.parse((M0E / "box/m0e_score.py").read_text())
    verdict_fns = {"final", "score_part_b", "load_items", "warm", "fetch_state", "cleanup_state", "run_identity", "load_stage"}
    readers["m0e_score.py verdict functions: 25_decode"] = [f"{n.name}: {c.value}" for n in t.body if isinstance(n, ast.FunctionDef)
                                                           and n.name in verdict_fns for c in ast.walk(n)
                                                           if isinstance(c, ast.Constant) and isinstance(c.value, str) and "25_decode" in c.value]
    check("S7 no scorer reads a report-only output for a verdict (source check: no string naming 40_companion/ or a "
          "companion record in m0e_score.py, stage2b_score.py, verdicts.py; 25_decode only in m0e_score.py's report "
          "functions)", not any(readers.values()), readers)
    cs = (M0E / "box/report_only.sh").read_text()
    cs_code = [ln.split(" #")[0] for ln in cs.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    run = " ".join(ln.strip() for ln in cs.splitlines() if "-v " in ln or '"${DOCKER[@]}" run' in ln)
    dec = " ".join(ln.strip() for ln in cs.splitlines() if "m0e_probe.py" in ln)
    check("S8 box/report_only.sh (source check): no exit; the decode process writes only 25_decode/run (--out) and reads "
          "Part B read only; the companion's container mounts only its tree copy read-only and 40_companion/ (not the results "
          "dir, not the repo)", not [c for c in cs_code if re.search(r"(^|[;&|{ ])exit\b", c)]
          and 'decode --out "$d/run" --part-b "$RESULTS/20_part_b/run"' in dec and 'd="$RESULTS/25_decode"' in cs
          and '-v "$CTREE:$CTREE:ro" -v "$d:$d"' in run and "$RESULTS:" not in run and "$REPO:" not in run, (dec[:200], run[:200]))
    n = sum(RESULTS)
    print(f"M0E_FLOW_DRYRUN {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
