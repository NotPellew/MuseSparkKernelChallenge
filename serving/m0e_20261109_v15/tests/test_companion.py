#!/usr/bin/env python3
"""v14 REPORT ONLY (Yannic, 2026-11-09 ~09:55 UTC): the companion GPU test step, CPU only, no container, no GPU.

The real box/report_only.sh (its companion functions; v15: the companion builds its own tree copy after the verdicts with
the real box/companion_tree.sh) and box/companion.py run under bash with the pinned rp_lib.sh (clip,
bounded), a stub `docker` and a stub `python3` for the commands inside the container (pytest's outcome per scenario). The
results directory is a full passing job (fixtures_stage2b.py + fixtures_scorer.py, scored by the real stage2b_score.py,
m0e_score.py and verdicts.py), and the companion's tree copy is a real one (companion_tree.sh from this repo's
serving/sglang, as the launcher builds its tree: the a55ab7d5 file list, then the patch).
  E1-E5  eligibility (companion.py eligible): it runs only after STAGE 2 PASS and PASS with a verified cleanup.
  C1-C8  per scenario (pass, a GPU-test failure, a timeout, a missing JUnit file, no pytest in the image, a signal, stage 3
         FAIL, stage 2b FAIL): the function returns 0 and the shell goes on to `exit $VRC` with VRC unchanged; the verdict
         files (02b_tiny/score.json, summary.json, verdicts.json, VERDICTS.md) are byte-identical afterwards; re-scoring
         the directory with all three scorers gives byte-identical outputs and the same codes; the expected report-only
         finding is in 40_companion/companion.json and REPORT_ONLY.md; the container is removed and the tree copy deleted;
         the container mounts only the copy (read-only) and 40_companion/; the copied files carry the pinned md5s.
  python3 -I -B serving/m0e_20261109_v15/tests/test_companion.py   -> tests/out/test_companion.log"""
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
M0E = HERE.parent
REPO = M0E.parents[1]
REL = M0E.relative_to(REPO)
RESULTS = []


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


F3 = load("fx3", HERE / "fixtures_scorer.py")
F2 = load("fx2", HERE / "fixtures_stage2b.py")
C = load("companion", M0E / "box/companion.py")


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


FAKE_DOCKER = r'''#!/usr/bin/env bash
S="$FAKE_STATE"; cmd="$1"; shift
case "$cmd" in
  run) name=""; while (($#)); do case "$1" in --name) name="$2"; shift 2 ;; -v|-w|-e) echo "$1 $2" >> "$S/run_args"; shift 2 ;; *) shift ;; esac; done
       echo "run $name" >> "$S/log"; [[ "${FAKE_RUN_RC:-0}" == 0 ]] || exit 1; echo "$name" > "$S/container"; echo "fakeid"; exit 0 ;;
  exec) name="$1"; shift; [[ -f "$S/container" && "$(cat "$S/container")" == "$name" ]] || { echo "no such container" >&2; exit 1; }
        echo "exec $*" >> "$S/log"; echo $$ >> "$S/exec_pids"; export PATH="$FAKE_BIN:$PATH"; exec "$@" ;;
  rm) [[ "$1" == -f ]] && shift; echo "rm $1" >> "$S/log"; rm -f "$S/container"
      while read -r p; do kill -KILL -- "-$p" 2>/dev/null; kill -KILL "$p" 2>/dev/null; done < "$S/exec_pids" 2>/dev/null; exit 0 ;;
  ps) [[ -f "$S/container" ]] && echo fakeid; exit 0 ;;
esac
exit 2
'''
FAKE_PY = r'''#!/usr/bin/env bash
if [[ "$1" == -c && "$2" == *"import pytest"* ]]; then
  [[ "$FAKE_SCENARIO" == no_pytest ]] && { echo "ModuleNotFoundError: No module named 'pytest'" >&2; exit 1; }; echo 8.3.4; exit 0
fi
if [[ "$1" == -m && "$2" == pytest ]]; then
  junit=""; gpu=0
  for a in "$@"; do case "$a" in --junitxml=*) junit="${a#--junitxml=}" ;; *test_muse_spark_wgs.py) gpu=1 ;; esac; done
  echo "$*" >> "$FAKE_STATE/pytest_calls"
  if ((gpu)); then n=141; else n=72; fi
  if ((gpu)) && [[ "$FAKE_SCENARIO" == timeout || "$FAKE_SCENARIO" == signal ]]; then echo "collected 141 items"; touch "$FAKE_STATE/gpu_started"; exec sleep 60; fi
  if ((gpu)) && [[ "$FAKE_SCENARIO" == no_junit ]]; then echo "141 passed"; exit 0; fi
  failed=""; rc=0
  if ((gpu)) && [[ "$FAKE_SCENARIO" == gpu_fail ]]; then failed="5,90"; rc=1; fi
  "$REAL_PY" -I -B "$FAKE_HELPER" "$junit" "$n" "$failed"
  echo "$n cases ($failed failed)"; exit $rc
fi
exec "$REAL_PY" "$@"
'''
WRAPPER = r'''set -euo pipefail
cd "$REPO_DIR"
source serving/m0_20261104_realprobe/box/rp_lib.sh
M0E="$M0E_REL"; REPO="$REPO_DIR"; RESULTS="$RES"; IMAGE=fake/image; DOCKER=("$FAKE_DOCKER_BIN")
HARD_END=$(( $(date +%s) + 300 )); CLEANUP_VERIFIED="$CV"
source "$M0E/box/report_only.sh"
COMP_GPU_CAP="$GPU_CAP" COMP_CPU_CAP=30 COMP_PROBE_CAP=10 COMP_GPU_MIN=2 COMP_RESERVE=20 COMP_TREE_CAP="$TREE_CAP"
companion_report_only "$VRC"
echo "AFTER_COMPANION rc=$?"
exit "$VRC"
'''


def job_dir(root: Path, s3="PASS", s2b="pass") -> tuple:
    """A full job's results: stage 2b (fixtures_stage2b) and stage 3 (fixtures_scorer) records, scored by the real scorers."""
    d, w = F2.build(root)
    if s2b == "fail":
        r = w["arms"]["stock_a"]["rec"]
        r.update(health_s=None, never_healthy_within_s=600.0, clients={})
        r.pop("proof")
        for b in ("stock_b", "patched"):
            w["arms"][b]["not_run"] = "not run: arm stock_a failed its stage 2b checks"
    F2.write(d, w)
    w3, a3, b3 = F3.warm_record(), F3.part_a_items(), F3.part_b_items()
    if s3 == "FAIL":
        b3[F3.B[2]]["clean"]["t32"]["excess"][9] = 0.01
    if s2b != "fail":
        F3.write(root, w3, a3, b3)
    with open(os.devnull, "w") as dn:
        r2 = subprocess.run([sys.executable, "-I", "-B", str(M0E / "box/stage2b_score.py"), "final", "--results", str(root)], stdout=dn, stderr=dn)
        r3 = subprocess.run([sys.executable, "-I", "-B", str(M0E / "box/m0e_score.py"), "final", "--results", str(root)], stdout=dn, stderr=dn) \
            if s2b != "fail" else None
        if s2b == "fail":
            (root / "30_stage3").mkdir(exist_ok=True)
            (root / "30_stage3/not_run").write_text("not run: stage 2b did not pass\n")
        rv = subprocess.run([sys.executable, "-I", "-B", str(M0E / "box/verdicts.py"), "--results", str(root), "--stage3-exit",
                             str(r3.returncode) if r3 else "none"], stdout=dn, stderr=dn)
    return r2.returncode, (r3.returncode if r3 else None), rv.returncode


VERDICT_FILES = ("02b_tiny/score.json", "summary.json", "verdicts.json", "VERDICTS.md")


def snapshot(root: Path) -> dict:
    return {f: (root / f).read_bytes() if (root / f).exists() else None for f in VERDICT_FILES}


def rescore(root: Path, s3_ran: bool) -> dict:
    """All three scorers again IN PLACE after the companion (the stage 2b records name absolute paths, so a copy would not
    score): their codes and the verdict files they rewrite. The caller compares them with the bytes before the companion."""
    if True:
        c = root
        with open(os.devnull, "w") as dn:
            r2 = subprocess.run([sys.executable, "-I", "-B", str(M0E / "box/stage2b_score.py"), "final", "--results", str(c)], stdout=dn, stderr=dn)
            r3 = subprocess.run([sys.executable, "-I", "-B", str(M0E / "box/m0e_score.py"), "final", "--results", str(c)], stdout=dn, stderr=dn) \
                if s3_ran else None
            rv = subprocess.run([sys.executable, "-I", "-B", str(M0E / "box/verdicts.py"), "--results", str(c), "--stage3-exit",
                                 str(r3.returncode) if r3 else "none"], stdout=dn, stderr=dn)
        return {"codes": (r2.returncode, r3.returncode if r3 else None, rv.returncode), **snapshot(c)}


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # ---- E: eligibility
        e = td / "elig"
        job_dir(e)
        (e / "40_companion").mkdir()
        check("E1 cleanup not verified: not run", C.eligible(e, "0", "0").startswith("not run: the launcher's cleanup"))
        check("E2 job exit 20 (stage 2b failed): not run", C.eligible(e, "20", "1").startswith("not run: the job exit is 20"))
        v = json.loads((e / "verdicts.json").read_text())
        (e / "verdicts.json").write_text(json.dumps({**v, "stage3": "FAIL"}))
        check("E3 exit 0 but verdicts.json says stage 3 FAIL: not run", C.eligible(e, "0", "1").startswith("not run: verdicts.json says"))
        (e / "verdicts.json").unlink()
        check("E4 no verdicts.json: not run", C.eligible(e, "0", "1") == "not run: no readable verdicts.json")
        (e / "verdicts.json").write_text(json.dumps(v))
        check("E5 STAGE 2 PASS, PASS, exit 0, cleanup verified: RUN (v15: the companion builds its own tree copy next)",
              C.eligible(e, "0", "1") == "RUN")

        # ---- C: the real report_only.sh companion functions and companion_tree.sh, with stubs
        fb = td / "fakebin"
        fb.mkdir()
        (fb / "docker").write_text(FAKE_DOCKER)
        (fb / "python3").write_text(FAKE_PY)
        helper = td / "junit_helper.py"
        helper.write_text("import sys, importlib.util\n"
                          f"spec = importlib.util.spec_from_file_location('fx3', {str(HERE / 'fixtures_scorer.py')!r})\n"
                          "F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)\n"
                          "failed = tuple(int(x) for x in sys.argv[3].split(',') if x)\n"
                          "open(sys.argv[1], 'w').write(F.junit_xml(int(sys.argv[2]), failed=failed))\n")
        for f in (fb / "docker", fb / "python3"):
            f.chmod(0o755)
        wrapper = td / "wrapper.sh"
        wrapper.write_text(WRAPPER)
        pins = C.pinned_md5s()
        scen = [("pass", "PASS", "pass", 0, None), ("gpu_fail", "PASS", "pass", 0, "companion GPU test FAILED: pytest exit 1"),
                ("timeout", "PASS", "pass", 0, "companion GPU test TIMED OUT"), ("no_junit", "PASS", "pass", 0, "no JUnit file (gpu_companion.xml missing)"),
                ("no_pytest", "PASS", "pass", 0, "pytest is not importable"), ("signal", "PASS", "pass", 0, "interrupted by a signal"),
                ("pass", "FAIL", "pass", 1, None), ("pass", "PASS", "fail", 20, None),
                ("tree_cut", "PASS", "pass", 0, "tree copy was not built and verified")]
        for i, (sc, s3, s2b, vrc, finding) in enumerate(scen, 1):
            root = td / f"job{i}"
            state = td / f"state{i}"
            state.mkdir()
            codes = job_dir(root, s3=s3, s2b=s2b)
            before = snapshot(root)
            env = {"PATH": f"{fb}:/usr/bin:/bin", "HOME": str(td), "REPO_DIR": str(REPO), "M0E_REL": str(REL), "RES": str(root),
                   "FAKE_DOCKER_BIN": str(fb / "docker"), "FAKE_STATE": str(state), "FAKE_BIN": str(fb),
                   "TREE_CAP": "2" if sc == "tree_cut" else "180",
                   "FAKE_SCENARIO": sc, "FAKE_HELPER": str(helper), "REAL_PY": sys.executable, "CV": "1", "VRC": str(vrc),
                   "GPU_CAP": "6" if sc == "timeout" else "40"}
            # the launcher's own python3 calls (companion.py, the scorers) must be the real interpreter, not the stub
            env["PATH"] = f"{td / 'realpy'}:/usr/bin:/bin"
            if sc == "tree_cut":   # a slow copy (5 s) against a 2-s tree cap: the build must be cut, not waited for
                (td / "slowbin").mkdir(exist_ok=True)
                (td / "slowbin/cp").write_text("#!/bin/bash\nsleep 5\nexec /usr/bin/cp \"$@\"\n")
                (td / "slowbin/cp").chmod(0o755)
                env["PATH"] = f"{td / 'slowbin'}:{env['PATH']}"
            (td / "realpy").mkdir(exist_ok=True)
            rp = td / "realpy/python3"
            if not rp.exists():
                rp.symlink_to(sys.executable)
            t0 = time.time()
            p = subprocess.Popen(["bash", str(wrapper)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if sc == "signal":
                for _ in range(300):
                    if (state / "gpu_started").exists():
                        break
                    time.sleep(0.1)
                time.sleep(0.5)
                p.send_signal(signal.SIGTERM)
            out, _ = p.communicate(timeout=180)
            dt = time.time() - t0
            c = root / "40_companion"
            comp = json.loads((c / "companion.json").read_text()) if (c / "companion.json").exists() else {}
            rep = (root / "REPORT_ONLY.md").read_text() if (root / "REPORT_ONLY.md").exists() else ""
            after = snapshot(root)
            re_ = rescore(root, s3_ran=(s2b != "fail"))   # rewrites the verdict files in place; compared with `before`
            ran = s3 == "PASS" and s2b == "pass"
            label = f"C{i} {sc} (stage 3 {s3}, stage 2b {s2b}, VRC {vrc})"
            check(f"{label}: the function returns, the shell reaches `exit $VRC` with VRC unchanged",
                  "AFTER_COMPANION rc=0" in out and p.returncode == vrc, (p.returncode, out[-400:]))
            check(f"{label}: the verdict files are byte-identical afterwards, and re-scoring with all three scorers gives the "
                  f"same bytes and codes {codes}", before == after and re_["codes"] == codes and all(re_[f] == before[f] for f in VERDICT_FILES),
                  (codes, re_["codes"], [f for f in VERDICT_FILES if re_[f] != before[f]]))
            if ran:
                fs = comp.get("findings", [])
                want_ok = (not fs) if finding is None else any(finding in x for x in fs)
                check(f"{label}: companion.json and REPORT_ONLY.md carry the expected report-only finding ({finding or 'none'})",
                      want_ok and (finding is None or finding in rep) and rep.startswith("# REPORT-ONLY FINDINGS"), fs)
                runargs = (state / "run_args").read_text() if (state / "run_args").exists() else ""
                started = (state / "log").exists() and "run m0e_comp_" in (state / "log").read_text()
                if sc == "tree_cut":
                    check(f"{label}: the tree build hit its cap (2 s): no container, no pytest, the copy deleted",
                          not started and not (state / "pytest_calls").exists() and comp.get("tree_rc") in ("124", "137")
                          and comp.get("tree_removed") == "removed", (comp.get("tree_rc"), comp.get("tree_removed")))
                    continue
                want_list = (M0E / "manifest/a55ab7d5_files.txt").read_text()
                check(f"{label}: the companion built its own tree copy by the launcher's steps after the verdicts (the a55ab7d5 "
                      "file list before the patch, then tree_m0e.md5 and patch 8c74d628)",
                      comp.get("tree_rc") == "0" and (c / "tree_files_before_patch.txt").read_text() == want_list
                      and (c / "tree_patch_md5.txt").read_text().strip() == "8c74d628c594bf6cc44854312005b360",
                      (comp.get("tree_rc"), (c / "tree.log").read_text()[-300:] if (c / "tree.log").exists() else None))
                check(f"{label}: the container mounts only the tree copy (read-only) and 40_companion/, and is removed; the copy is deleted",
                      started and f"-v {c}:{c}" in runargs and ":ro" in runargs and str(root) + ":" not in runargs.replace(f"{c}:{c}", "")
                      and not (state / "container").exists() and comp.get("container_final") == "absent"
                      and comp.get("tree_removed") == "removed", (runargs[-300:], comp.get("container_final"), comp.get("tree_removed")))
                if sc != "no_pytest":
                    check(f"{label}: the copied files carry the pinned md5s (8 companion files + test/pytest.ini)",
                          comp.get("files_md5_ok") is True and len(comp.get("files_md5", {})) == 9 == len(pins), comp.get("files_md5"))
                if sc == "timeout":
                    g = comp["runs"]["gpu_companion"]
                    check(f"{label}: the GPU run hit its own hard timeout (exit 124, cap 6 s) and the step ended in {dt:.0f} s",
                          g["rc"] == "124" and g["timed_out"] and g["cap_s"] == "6" and dt < 90, g)
            else:
                st = (state / "log").read_text() if (state / "log").exists() else ""
                check(f"{label}: not run after a failed stage: no container, no pytest, a not_run reason, no finding",
                      "run " not in st and not (state / "pytest_calls").exists() and (c / "not_run").exists()
                      and comp.get("findings") == [] and comp.get("expected") is False, (st[:200], comp))
    n = sum(RESULTS)
    print(f"M0E_COMPANION_TESTS {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
