#!/usr/bin/env python3
"""Negative controls for tools/seal_companion.py: on a scratch copy of this packet, each hidden drift must be REFUSED by the
seal tool's proofs, and the unmodified copy must pass them. No write outside the scratch copy.
  python3 -I -B serving/m0e_companion_20261109_v3/tests/test_seal_rules.py"""
import contextlib
import importlib.util
import io
import os
import shutil
import sys
import tempfile
from pathlib import Path

PKT = Path(__file__).resolve().parents[1]
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail and not cond else ""), flush=True)


def load(copy: Path):
    spec = importlib.util.spec_from_file_location("seal_companion", PKT / "tools/seal_companion.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.PKT = copy
    return m


def proofs(m) -> str:
    """'PASS' or the refusal message (the tool exits 1 with 'SEAL REFUSED: ...' on stderr)."""
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            m.classify()
            d = {}
            m.prove_run(d)
            m.prove_stop_plan(d)
            m.prove_session(d)
            m.prove_docs_and_tests(d)
            m.prove_v2({})
        return "PASS"
    except SystemExit:
        return err.getvalue().strip()[:200]


def edit(rel, a, b):
    def f(c: Path):
        p = c / rel
        t = p.read_text()
        assert t.count(a) >= 1, (rel, a)
        p.write_text(t.replace(a, b, 1))
    return f


CASES = [
    ("NC1 a v16-bytes file (remote_preflight.sh) with one more change", edit("box/operator/remote_preflight.sh", "5368709120", "5368709121")),
    ("NC2 run_m0e.sh: a change inside v16's cleanup", edit("box/run_m0e.sh", 'c="$(clip 40)"', 'c="$(clip 41)"')),
    ("NC3 run_m0e.sh: a change inside v16's tree build", edit("box/run_m0e.sh", "git apply --whitespace=error-all", "git apply")),
    ("NC4 run_m0e.sh: a change inside v16's preflight", edit("box/run_m0e.sh", "((FREE_GB >= 30))", "((FREE_GB >= 3))")),
    ("NC5 run_m0e.sh: the CUDA pin dropped from the step", edit("box/run_m0e.sh", "b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9 ]]", "* ]]")),
    ("NC6 stop_plan.py: an offset after the box hard end changed", edit("box/operator/stop_plan.py", "BOX_HARD_END + 30 ", "BOX_HARD_END + 40 ")),
    ("NC7 run_m0e.sh's COMP_CAP changed without stop_plan.py", edit("box/run_m0e.sh", "COMP_CAP=1050", "COMP_CAP=1100")),
    ("NC8 stop_plan.py: COMP_CAP raised past the 30 GPU-min ceiling (with run_m0e.sh)",
     lambda c: (edit("box/operator/stop_plan.py", "COMP_CAP = 1050", "COMP_CAP = 1200")(c), edit("box/run_m0e.sh", "COMP_CAP=1050", "COMP_CAP=1200")(c))),
    ("NC9 an unlisted extra file", lambda c: (c / "box/extra.sh").write_text("#!/bin/bash\n")),
    ("NC10 a companion test file changed", edit("companion/test/registered/unit/layers/moe/muse_spark_wgs/test_packing.py", "import", "import  ")),
    ("NC11 SESSION_DIFF.md changed outside section 17", edit("box/operator/SESSION_DIFF.md", "Three local exclusive locks.", "Two local exclusive locks.")),
    ("NC12 PREREG without decision G2's text", edit("PREREG_m0e.md", "(G2) Drop the decode rows.", "(G2) Keep the decode rows.")),
    ("NC13 test_idle_guard.py: a second change beside the marker", edit("tests/test_idle_guard.py", "105", "104")),
    ("NC14 flow.sh: a step added to flow_main", edit("box/flow.sh", "  final_cleanup\n", "  comp_run\n  final_cleanup\n")),
    ("NC15 a v16 file missing (detached.sh)", lambda c: (c / "box/detached.sh").unlink()),
    # companion v2
    ("NC16 session.py changed outside the three v3 regions (retry's back-off)", edit("box/operator/session.py", "[5,10,20,30]", "[5,10,20,31]")),
    ("NC17 session.py: the fuse's stop bound 200 s instead of 180 s",
     edit("box/operator/session.py", "'fuse_call '+str(SP.FUSE_STOP_TIMEOUT)+' stop", "'fuse_call '+str(SP.FUSE_STOP_TIMEOUT+20)+' stop")),
    ("NC18 session.py: a new helper beyond the listed ones", edit("box/operator/session.py", "def cmd(label,args,timeout=30,data=None):",
                                                                   "def helper5():\n    return 0\ndef cmd(label,args,timeout=30,data=None):")),
    ("NC19 session.py: cmd() no longer through run_scoped()", edit("box/operator/session.py", "try:rc,out,err=run_scoped(label,args,data,timeout)",
                                                                     "try:rc,out,err=run_scoped(label,args,data,timeout*2)")),
    ("NC20 a companion-v2 file changed in v3 (check_prep_permissions.py)", edit("tests/check_prep_permissions.py", "o+rx", "o+x")),
    ("NC21 a real pytest recording changed", edit("tests/fixtures/real_pytest/cpu/cpu.log", "72 passed", "71 passed")),
    ("NC22 PREREG without v3's decision A", edit("PREREG_m0e.md", "The desk verdict comes ONLY from the JUnit XML", "The desk verdict comes from the JUnit XML")),
    ("NC23 the cleanup split changes a step (inside the cleanup region)", edit("box/operator/session.py", "mark('stop.requested')", "mark('stop.asked')")),
    ("NC24 the runner signals a PID (os.kill inside end_scope)", edit("box/operator/session.py", "    seen=cg_procs(cg)\n", "    seen=cg_procs(cg)\n    [os.kill(q,9) for q in seen]\n")),
    ("NC25 cleanup() without the stop in finally", edit("box/operator/session.py", "        finally:cleanup_stop()\n", "        cleanup_stop()\n")),
    ("NC26 the fuse's scope loses its RuntimeMaxSec", edit("box/operator/session.py", "--property=RuntimeMaxSec=$((bound - 5)) ", "")),
]


def main() -> int:
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        base = Path(td) / "pkt"
        shutil.copytree(PKT, base, ignore=shutil.ignore_patterns("out", "__pycache__"))
        m = load(base)
        r = proofs(m)
        check("NC0 the unmodified copy passes every proof", r == "PASS", r)
        (base / "REVIEW_sol.md").write_text("FIX FIRST\n")
        r = proofs(load(base))
        check("NC0b a reviewer's REVIEW_*.md beside the packet is outside the seal and accepted (Sol's note on v1)", r == "PASS", r)
        (base / "REVIEW_sol.md").unlink()
        for name, fn in CASES:
            c = Path(td) / f"c{len(RESULTS)}"
            shutil.copytree(base, c)
            fn(c)
            r = proofs(load(c))
            check(f"{name}: REFUSED", r != "PASS" and "SEAL REFUSED" in r, r)
            print(f"     -> {r}")
            shutil.rmtree(c)
    n = sum(RESULTS)
    print(f"M0E_SEAL_RULES_TESTS {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
