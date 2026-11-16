#!/usr/bin/env python3
"""CPU dry run of the v3 job's combined control flow (no VM, no GPU, no container).
  1. The real box/flow.sh under bash with stub steps that log their calls: every stage 2b failure point (setup, each arm,
     each arm gate, the final scorer, the stage 3 handoff) and the clean path; on any stage 2b failure nothing of stage 3
     starts (no s3_run: no fetch, container, warm-up or Part B; v13 has no Part A) and the cleanup and verdicts still run.
  2. The real box/stage2b_score.py and box/verdicts.py on fabricated records: STAGE 2 FAIL -> stage 3 NOT RUN, exit 20;
     every other verdict pairing and contradiction.
  3. Source checks (labelled): every stage 3 command in box/run_m0e.sh is inside s3_run; the launcher's only top-level
     action is flow_main; the operator session treats any launcher exit code as the end of the run and then stops the VM.
  python3 -I -B serving/m0e_20261116_v29/tests/dryrun_flow.py   -> tests/out/dryrun_flow.log"""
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
        check("F1 clean path: setup, three arms each gated, teardown, 2b scorer, handoff, stage 3, cleanup, verdicts", calls == want, calls)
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

        def verdicts(root, s3, ext=None):
            extra = ["--ext-exit", ext] if ext is not None else []
            r = subprocess.run([sys.executable, "-I", "-B", str(M0E / "box/verdicts.py"), "--results", str(root), "--stage3-exit", s3] + extra,
                               capture_output=True, text=True, timeout=30)
            return r.returncode, r.stdout, json.loads((root / "verdicts.json").read_text())

        def never(w):
            r = w["arms"]["stock_a"]["rec"]
            r.update(health_s=None, never_healthy_within_s=900.0, clients={})   # v17: the 900-s window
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
        def ext(root, verdict, code, speed="GO", exit_=None):   # v26: the extension's report (box/v2e_score.py's shape)
            (root / "50_v2e").mkdir(exist_ok=True)
            (root / "50_v2e" / "v2e_report.json").write_text(json.dumps({"extension": {"status": verdict}, "speed": {"status": speed},
                                                                         "exit": code if exit_ is None else exit_}))

        s3(root, "PASS", 0)
        ext(root, "PASS", 0)
        rc, out, v = verdicts(root, "0", "0")
        check("V3 stage 2b PASS and stage 3 PASS (smoke) with the v26 extension PASS: exit 0, the verdicts and SPEED printed",
              rc == 0 and v["stage2b"] == "STAGE 2 PASS" and v["stage3"] == "PASS" and v["speed"] == "GO" and "SPEED GO" in out, (rc, v))
        # v26: the extension folds into stage 3 (box/verdicts.py); a missing result fails closed
        cases = [("V3b Part B PASS, no extension result (no --ext-exit): INCOMPLETE (3)", None, None, 3, "INCOMPLETE"),
                 ("V3c Part B PASS, extension FAIL: stage 3 FAIL (1)", ("FAIL", 1), "1", 1, "FAIL"),
                 ("V3d Part B PASS, extension INCOMPLETE: 3", ("INCOMPLETE", 3), "3", 3, "INCOMPLETE"),
                 ("V3e Part B PASS, extension INVALID: 7", ("INVALID", 7), "7", 7, "INVALID"),
                 ("V3f Part B PASS, an extension record PASS with exit 1: INVALID (7)", ("PASS", 0), "1", 7, "INVALID"),
                 ("V3g Part B PASS, extension PASS, SPEED STOP: stage 3 PASS, exit 0 (the speed verdict never changes the exit)",
                  ("PASS", 0, "STOP"), "0", 0, "PASS")]
        for name, e, ee, want_rc, want_v in cases:
            r3 = results("ext_" + name.split()[0])
            subprocess.run([sys.executable, "-I", "-B", str(M0E / "box/stage2b_score.py"), "final", "--results", str(r3)],
                           capture_output=True, timeout=30)
            s3(r3, "PASS", 0)
            if e is not None:
                ext(r3, *e)
            rc, out, v = verdicts(r3, "0", ee)
            check(name, rc == want_rc and v["stage3"] == want_v, (rc, v.get("stage3"), v.get("stage3_note"), v.get("speed")))
        r3 = results("ext_V3h")
        subprocess.run([sys.executable, "-I", "-B", str(M0E / "box/stage2b_score.py"), "final", "--results", str(r3)], capture_output=True, timeout=30)
        s3(r3, "FAIL", 1)
        ext(r3, "PASS", 0)
        rc, out, v = verdicts(r3, "1", "0")
        check("V3h Part B FAIL, extension PASS: stage 3 stays FAIL (1)", rc == 1 and v["stage3"] == "FAIL", (rc, v.get("stage3")))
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
    # v24: the memory part's section (4m.) is reachable only through s3_run (S1m); it is excluded from "outside" and
    # checked on its own: no stage 3 command of v23's list but the fetcher, and that only with its own plan and state dir
    x0 = next(i for i, ln in enumerate(sh) if ln.startswith("# ------------------------------------------------------------------------------------------ 4x."))
    m0 = next(i for i, ln in enumerate(sh) if ln.startswith("# ------------------------------------------------------------------------------------------ 4m."))
    m1 = next(i for i, ln in enumerate(sh) if ln.startswith("# ------------------------------------------------------------------------------------------ 5. cleanup"))
    inside, outside = "\n".join(sh[i0:i1 + 1]), "\n".join(sh[:i0] + sh[i1 + 1:x0] + sh[m1:])
    memsec = "\n".join(sh[m0:m1])
    extsec = "\n".join(sh[x0:m0])
    s3_cmds = ['box/hfrange.py" fetch', "--format=csv,noheader -lms 500", "m0e_stage 01_warm",
               "m0e_stage 20_part_b", 'm0e_score.py" warm', '--name "$CNAME" --gpus all']
    check("S1 run_m0e.sh (source check): every stage 3 command is inside s3_run and nowhere else (v24 / v26: the memory and "
          "extension sections aside, S1m / S1x)", all(c in inside for c in s3_cmds) and not any(c in outside for c in s3_cmds),
          [c for c in s3_cmds if c not in inside or c in outside])
    calls = [i for i, ln in enumerate(sh) if re.search(r"\bmem_part\b", ln) and not ln.startswith(("mem_part() {", "#"))
             and not ln.lstrip().startswith("#")]
    xcalls = [i for i, ln in enumerate(sh) if re.search(r"\bext_part\b", ln) and not ln.startswith(("ext_part() {", "#"))
              and not ln.lstrip().startswith("#")]
    s3_lines = sh[i0:i1 + 1]
    k = s3_lines.index("  S3_RAN=1") if "  S3_RAN=1" in s3_lines else -1
    fetch_lines = [ln for ln in memsec.splitlines() if 'box/hfrange.py" fetch' in ln]
    xfetch = [ln for ln in extsec.splitlines() if 'box/hfrange.py" fetch' in ln]
    check("S1x v26 (source check): ext_part is called once, inside s3_run, on the line after S3_RAN=1, as `ext_part \"$wrc\" || "
          "true`; its section holds no stage 3 command but one fetch, with its own plan (fetch_plan_ext.json), state dir and scratch, "
          "the probe stages in the order jit, jit_forced (v28), jit_fast (v29), stock, num, three timing blocks each inside p4_start / p4_stop, nsys, "
          "and no exit",
          len(xcalls) == 1 and i0 < xcalls[0] < i1 and k >= 0 and xcalls[0] == i0 + k + 1
          and sh[xcalls[0]].split("#")[0].strip() == 'ext_part "$wrc" || true'
          and not any(c in extsec for c in s3_cmds[1:]) and len(xfetch) == 1 and "fetch_plan_ext.json" in xfetch[0]
          and '--state-dir "$DX/fetch"' in extsec and '--scratch "$SCRATCH/ext"' in extsec
          and extsec.index("ext_stage jit ") < extsec.index("ext_stage jit_forced ") < extsec.index("ext_stage jit_fast ")   # v28 / v29
          < extsec.index("ext_stage stock ")
          and extsec.index("ext_stage stock ") < extsec.index("ext_stage num ") < extsec.index('ext_stage "time_$b"') < extsec.index("ext_stage nsys ")
          and extsec.index('p4_start "$DX/time_$b/clk.csv"') < extsec.index('ext_stage "time_$b"') < extsec.index("    p4_stop")
          and 'EXT_BLOCKS="b1:L,G,H,G2,D b2:H,G2,D,L,G b3:D,L,G,H,G2"' in extsec   # v29: box/v2e_score.py BLOCKS
          and not re.search(r"(^\s*|(\|\||&&|;|\{|\bthen|\belse|\bdo)\s*)exit\b", extsec, re.M),
          {"calls": xcalls, "s3_run": (i0, i1), "S3_RAN": k, "fetch_lines": len(xfetch)})
    check("S1m v24 (source check): mem_part is called once, inside s3_run, after S3_RAN=1 and ext_part (v26), as `mem_part || true`; "
          "its section holds no stage 3 command but one fetch, with its own plan (fetch_plan_mem.json), and no exit",
          len(calls) == 1 and i0 < calls[0] < i1 and k >= 0 and calls[0] == i0 + k + 2
          and sh[calls[0]].split("#")[0].strip() == "mem_part || true"
          and not any(c in memsec for c in s3_cmds[1:]) and len(fetch_lines) == 1
          and 'fetch_plan_mem.json' in fetch_lines[0] and '--state-dir "$DM/fetch"' in memsec
          and '--scratch "$SCRATCH/mem"' in memsec and not re.search(r"(^\s*|(\|\||&&|;|\{|\bthen|\belse|\bdo)\s*)exit\b", memsec, re.M),
          {"calls": calls, "s3_run": (i0, i1), "S3_RAN": k, "fetch_lines": len(fetch_lines)})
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
    n = sum(RESULTS)
    print(f"M0E_FLOW_DRYRUN {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
