#!/usr/bin/env python3
"""Fail-first for the v3 fix round (Sol's re-check of v2: serving/m0e_reportonly_20261109_v2/REVIEW_sol.md, FIX FIRST).

  python3 -I -B serving/m0e_reportonly_20261109_v3/tests/fail_first_v3.py --packet serving/m0e_reportonly_20261109_v2   (must FAIL)
  python3 -I -B serving/m0e_reportonly_20261109_v3/tests/fail_first_v3.py --packet serving/m0e_reportonly_20261109_v3   (must pass)
  python3 -I -B serving/m0e_reportonly_20261109_v3/tests/fail_first_v3.py --mutants

Part A: Sol's v2 reproductions (his ART/independent_recheck.py), run against the named packet's own code on private copies:
  issue 1  the four summary cases (a final sweep reporting a survivor; the session ledger garbage / empty; contradictory sweep
           totals, written to the sweep record that packet's summary reads) and his late-survivor control flow (the real
           ro_cleanup, a summary process that leaves a child, an ineffective kill). Contract: INCOMPLETE; for the control
           flow additionally no .cleanup_done and the watchdog not stopped.
  issue 2  his sweep_deadline (END reached, three real processes, the kill failing, a slow sudo). Contract: back in <= 1.5 s.
  issue 3  his empty done list with a garbage decode log. Contract: INCOMPLETE.
Part B (--mutants): one or more mutants per v3 class on a copy of v3's code, each caught by its named fixture:
  rule P / strict summary  M29-M32 (tests/test_summary.py fixtures)      rule D  M25-M28 (tests/test_deadlines.py)
(The launcher-side mutants M23 / M24 of rule P, and M1-M13, are in tests/test_ro_lib.py; v1's reproductions and the
mutants M15-M22 run through tests/fail_first_v2.py.)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
V3 = HERE.parent
REPO = V3.parents[1]
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'PASS' if cond else 'FAIL'} {name}" + (f"  [{str(detail)[:400]}]" if detail else ""), flush=True)
    return bool(cond)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def scratch() -> Path:
    return Path(tempfile.mkdtemp(prefix="ff_v3_", dir=os.environ.get("TMPDIR")))


def part_a(pk: Path) -> int:
    print(f"== Part A: Sol's v2 reproductions on {pk.relative_to(REPO)}")
    os.environ.pop("RO_SUMMARY", None)
    ts = load(f"ts3_{pk.name}", pk / "tests/test_summary.py")
    sweep_rec = "host_sessions_final.txt" if "host_sessions_final.txt" in (pk / "box/ro_summary.py").read_text() else "host_sessions_main.txt"
    rows = {}
    D = scratch()
    try:
        base = D / "base"
        base.mkdir()
        ts.make_complete(base)

        def case(name, mut):
            d = D / name
            shutil.copytree(base, d)
            for f in ("report.json", "REPORT_ONLY.md"):
                (d / f).unlink(missing_ok=True)
            mut(d)
            rc, rep, _, _ = ts.summarize(d)
            return dict(rc=rc, status=rep["status"], findings=len(rep["findings"]), cleanup_verified=rep.get("cleanup", {}).get("verified"))

        r = case("control", lambda d: None)
        r["holds"] = r["status"] == "COMPLETE"
        rows["control (the unchanged fixture)"] = r
        cases = {
            "issue 1 final_failure": lambda d: (d / "host_sessions_final.txt").write_text(
                "sessions=5 live=1 killed=1 still_running=1 ok=0\n4104 python3 killed=1 result=still_running pids=4105\n"),
            "issue 1 corrupt_session_list": lambda d: (d / "host_sessions.txt").write_text("garbage\n"),
            "issue 1 empty_session_list": lambda d: (d / "host_sessions.txt").write_text(""),
            "issue 1 contradictory_sweep_totals": lambda d: (d / sweep_rec).write_text("sessions=1 live=999 killed=0 still_running=0 ok=1\n"),
            "issue 3 empty_done_and_garbage_decode_log": lambda d: (
                (d / "10_decode/run/stage_decode.json").write_text(json.dumps({**json.loads((d / "10_decode/run/stage_decode.json").read_text()), "items_done": []})),
                (d / "10_decode/probe.log").write_text("not a decode run\n")),
        }
        for k, mut in cases.items():
            r = case(k.split()[-1], mut)
            r["holds"] = r["status"] == "INCOMPLETE"
            rows[k] = r
        rows["issue 1 late_survivor (control flow)"] = late_survivor(pk)
        rows["issue 2 sweep_expired_deadline"] = sweep_deadline(pk)
    finally:
        shutil.rmtree(D, ignore_errors=True)
    for k, v in rows.items():
        check(f"{k}: {'the v3 contract holds' if v['holds'] else 'the v3 contract is BROKEN'}", v["holds"], {x: y for x, y in v.items() if x != "holds"})
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / f"sol_v2_repros_{pk.name}.json").write_text(json.dumps(rows, indent=1, default=str) + "\n")
    rep_ = {k: v for k, v in rows.items() if "control (" not in k}
    broken = [k for k, v in rows.items() if not v["holds"]]
    print(f"SOL_V2_REPROS on {pk.name}: {sum(v['holds'] for v in rep_.values())}/{len(rep_)} reproductions hold the v3 contract, "
          f"the control {'holds' if rows['control (the unchanged fixture)']['holds'] else 'FAILS'}; broken: {broken}")
    return 0 if not broken else 1


def late_survivor(pk: Path) -> dict:
    """Sol's late_survivor, as he wrote it: the real ro_cleanup, docker / guard stand-ins, a python3 wrapper that runs the
    summary and leaves an owned sleep child, and a kill that is ineffective for that child. On v3 the summary runs in a
    container (here DOCKER is /usr/bin/true, as in his script), so the wrapper is never reached; the contract is judged the
    same way: no COMPLETE, no .cleanup_done, the watchdog not stopped, unless the child is gone."""
    d = scratch()
    try:
        bindir = d / "bin"
        bindir.mkdir()
        (bindir / "python3").write_text('#!/bin/bash\ncase "$*" in *ro_summary.py*)\n"' + sys.executable + '" "$@"; rc=$?\n'
                                        '/usr/bin/sleep 120 &\necho $! > "$RESULTS/late_child.pid"\nexit "$rc";;\n*) exit 0;; esac\n')
        (bindir / "python3").chmod(0o755)
        res = d / "res"
        load(f"ts_ls_{pk.name}", pk / "tests/test_summary.py").make_complete(res) if not res.exists() else None
        script = f'''#!/bin/bash
set -uo pipefail
source "{REPO}/serving/m0_20261104_realprobe/box/rp_lib.sh"
source "{pk}/box/ro_lib.sh"
export RESULTS
PK="{pk.relative_to(REPO)}"; REPO="{REPO}"; IMAGE=img
RO_SESS_FILE="$RESULTS/sessions_live.txt"
echo '999999999 1 initial' > "$RO_SESS_FILE"
HARD_END=$(( $(rp_now) + 60 ))
DEC_NAME=m0e_ro_dec_1_2
COMP_NAME=m0e_ro_comp_1_3
DOCKER=(/usr/bin/true)
SCRATCH=""; TREE=""; WD_PID=""; WD_START=""; WD_STATE="$RESULTS/wd"; : > "$WD_STATE"
ro_fetch_stop() {{ :; }}
ro_scratch_remove() {{ :; }}
rp_verify_cleanup() {{ touch "$RESULTS/.cleanup_done"; return 0; }}
stop_watchdog() {{ echo stopped > "$RESULTS/watchdog_was_stopped"; }}
kill() {{
  local child=""
  [[ -e "$RESULTS/late_child.pid" ]] && read -r child < "$RESULTS/late_child.pid"
  [[ -n "$child" && "${{@: -1}}" == "$child" ]] && return 0
  builtin kill "$@"
}}
ro_cleanup
echo "$CLEANUP_VERIFIED" > "$RESULTS/final_flag"
'''
        (d / "exercise.sh").write_text(script)
        p = subprocess.run(["bash", str(d / "exercise.sh")], env=dict(os.environ, RESULTS=str(res), PATH=f"{bindir}:/usr/bin:/bin"),
                           capture_output=True, text=True, timeout=60)
        child = int((res / "late_child.pid").read_text()) if (res / "late_child.pid").exists() else None
        alive = bool(child) and Path(f"/proc/{child}/stat").exists() and Path(f"/proc/{child}/stat").read_text().rsplit(") ", 1)[1].split()[0] != "Z"
        try:
            rep = json.loads((res / "report.json").read_text())
        except (OSError, ValueError):
            rep = {}
        out = dict(child_alive=alive, final_flag=(res / "final_flag").read_text().strip() if (res / "final_flag").exists() else None,
                   report_status=rep.get("status"), watchdog_stopped=(res / "watchdog_was_stopped").exists(), cleanup_done=(res / ".cleanup_done").exists(),
                   rc=p.returncode)
        out["holds"] = (not alive) or (out["report_status"] != "COMPLETE" and not out["watchdog_stopped"] and not out["cleanup_done"])
        if child:
            try:
                os.kill(child, signal.SIGKILL)
            except ProcessLookupError:
                pass
        return out
    finally:
        shutil.rmtree(d, ignore_errors=True)


def sweep_deadline(pk: Path) -> dict:
    """Sol's sweep_expired_deadline, as he wrote it: three real processes in one session, the kill made to fail, a slow
    sudo (sleep 6) on PATH, `ro_sweep main END` with END already reached (v3's sweep label is `final`; both are called)."""
    d = scratch()
    bd = d / "bin"
    bd.mkdir()
    (bd / "sudo").write_text("#!/bin/bash\nexec /usr/bin/sleep 6\n")
    (bd / "sudo").chmod(0o755)
    owner = subprocess.Popen([sys.executable, "-I", "-B", "-c",
                              'import subprocess,time; a=subprocess.Popen(["/usr/bin/sleep","120"]); b=subprocess.Popen(["/usr/bin/sleep","120"]); time.sleep(120)'],
                             start_new_session=True)
    try:
        time.sleep(0.2)
        (d / "sessions").write_text(f"{owner.pid} 0 test\n")
        label = "final" if "ro_sweep final" in (pk / "box/ro_lib.sh").read_text() else "main"
        script = f'''set -uo pipefail
source "{REPO}/serving/m0_20261104_realprobe/box/rp_lib.sh"
source "{pk}/box/ro_lib.sh"
same_proc() {{ return 0; }}
kill() {{ return 1; }}
end=$(rp_now)
ro_sweep {label} "$end"
'''
        t0 = time.monotonic()
        subprocess.run(["bash", "-c", script], env=dict(os.environ, RESULTS=str(d), RO_SESS_FILE=str(d / "sessions"), PATH=f"{bd}:/usr/bin:/bin"),
                       capture_output=True, text=True, timeout=60)
        dt = time.monotonic() - t0
        rec = (d / f"host_sessions_{label}.txt").read_text() if (d / f"host_sessions_{label}.txt").exists() else ""
        return dict(seconds=round(dt, 2), receipt=rec.splitlines()[:1], holds=dt <= 1.5 and "ok=0" in rec)
    finally:
        os.killpg(owner.pid, signal.SIGKILL)
        owner.wait()
        shutil.rmtree(d, ignore_errors=True)


# ------------------------------------------------------------------------------------------ Part B: v3 mutants
def mutant_copy(edits: list) -> Path:
    D = scratch()
    for sub in ("box", "manifest", "tests", "tools"):
        shutil.copytree(V3 / sub, D / sub, ignore=shutil.ignore_patterns("out", "__pycache__"))
    for f, a, b in edits:
        p = D / f
        s = p.read_text()
        assert s.count(a) >= 1, (f, a[:70])
        p.write_text(s.replace(a, b))
    return D


def summary_fixtures(D: Path) -> dict:
    env = dict(os.environ, RO_SUMMARY=str(D / "box/ro_summary.py"), RO_SUMMARY_FIXTURES_ONLY="1", PYTHONDONTWRITEBYTECODE="1")
    try:
        r = subprocess.run([sys.executable, "-I", "-B", str(V3 / "tests/test_summary.py")], env=env, capture_output=True, text=True, timeout=900)
    finally:
        shutil.rmtree(D, ignore_errors=True)
    return {ln[5:].split(":")[0]: ln.startswith("OK") for ln in r.stdout.splitlines() if ln.startswith(("OK  ", "FAIL"))}


def deadline_fixtures(D: Path) -> dict:
    try:
        r = subprocess.run([sys.executable, "-I", "-B", str(V3 / "tests/test_deadlines.py"), "--lib", str(D / "box/ro_lib.sh")],
                           capture_output=True, text=True, timeout=900, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    finally:
        shutil.rmtree(D, ignore_errors=True)
    return {ln[5:].split(" ")[0]: ln.startswith("OK") for ln in r.stdout.splitlines() if ln.startswith(("OK  ", "FAIL"))}


SUMMARY_MUTANTS = {   # strict summary order (Sol's v2 issues 1 and 3)
    "M29 the decode log is checked against the producer's done list, not the sealed plan (issue 3)": (
        [("box/ro_summary.py", "    tags = [it[\"tag\"] for it in plan()]\n    if isinstance(s, dict) and s.get(\"status\") == \"DONE\":",
          "    tags = list(s.get(\"items_done\") or []) if isinstance(s, dict) and isinstance(s.get(\"items_done\"), list) else []\n"
          "    if False:")], ["SOL2-empty_done_and_garbage_decode_log"]),
    "M30 the host-session ledger is not required (issue 1)": (
        [("box/ro_summary.py", "    if not lines:\n        F.append(\"the host-session ledger (host_sessions.txt) is missing or empty\")\n        ok = False",
          "    if False:\n        pass"),
         ("box/ro_summary.py", "        if not m:\n            F.append(f\"the host-session ledger has a malformed line {ln[:60]!r}\")\n            ok = False\n            continue",
          "        if not m:\n            continue"),
         ("box/ro_summary.py", "            or not set(r[0] for r in rows) <= set(sids):", "            and False:")],
        ["SOL2-corrupt_session_list", "SOL2-empty_session_list"]),
    "M31 the sweep's totals are not reconciled with its rows and the ledger (issue 1)": (
        [("box/ro_summary.py", "    if (total, live, killed, still, notsw) != want or okf != implied_ok or len(per) != len(set(per)) \\",
          "    if False and (total, live, killed, still, notsw) != want or okf != implied_ok and False or len(per) != len(set(per)) and False \\")],
        ["SOL2-contradictory_sweep_totals", "V4 a sweep that says ok"]),
    "M32 the publication record is not required (issue 1, rule P)": (
        [("box/ro_summary.py", "    out[\"ok\"] = provisional or (", "    out[\"ok\"] = True or (")],
        ["V5 the summary was withheld", "V7 no publication record", "V6 the summary container not confirmed gone"]),
}
DEADLINE_MUTANTS = {   # one absolute end (Sol's v2 issue 2)
    "M25 a fresh per-call kill fallback (v2's sudo kill with its own 5-s timeout)": (
        [("box/ro_lib.sh", '  for p in $(ro_sess_live "$1"); do kill -KILL "$p" 2>/dev/null; done',
          '  for p in $(ro_sess_live "$1"); do kill -KILL "$p" 2>/dev/null || timeout --signal=KILL 5 sudo -n kill -KILL "$p" 2>/dev/null; done')], ["S1b"]),
    "M26 the container's gone-poll ignores its end (a fresh count of polls)": (
        [("box/ro_lib.sh", '    while [[ "$st" != absent ]] && (( $(ro_left "$end") >= 3 )); do\n      ro_nap "$end" 1',
          '    local q=0\n    while [[ "$st" != absent ]] && (( q++ < 15 )); do\n      ro_nap $(( $(rp_now) + 2 )) 1')], ["F4"]),
    "M27 the sweep's wait ignores its end (a fresh count of naps)": (
        [("box/ro_lib.sh", '      while [[ -n "$(ro_sess_live "$sid")" ]] && (( $(ro_left "$end") >= 2 )); do ro_nap "$end" 1; done',
          '      local w=0; while [[ -n "$(ro_sess_live "$sid")" ]] && (( w++ < 10 )); do ro_nap $(( $(rp_now) + 2 )) 1; done')], ["F7"]),
    "M28 ro_t is not clipped to its end (a per-call cap only)": (
        [("box/ro_lib.sh", '  c=$(( end - $(rp_now) - 1 ))\n  (( c > cap )) && c=$cap\n  (( c >= 1 )) || return 124\n  setsid timeout --signal=KILL "$c" "$@" &',
          '  c=$cap\n  setsid timeout --signal=KILL "$c" "$@" &')], ["F1a", "F1b"]),
}


def part_b() -> int:
    print("== Part B: v3 mutants (each must be caught)")
    real_s = summary_fixtures(mutant_copy([]))
    real_d = deadline_fixtures(mutant_copy([]))
    table = []
    for label, (edits, fixtures) in SUMMARY_MUTANTS.items():
        res = summary_fixtures(mutant_copy(edits))
        caught = [f for f in fixtures if any(k.startswith(f) and not v for k, v in res.items())]
        real_ok = all(any(k.startswith(f) and v for k, v in real_s.items()) for f in fixtures)
        table.append((label, caught))
        check(f"FAIL-FIRST {label}: caught by {caught}; the real bytes pass {fixtures}", bool(caught) and real_ok)
    for label, (edits, fixtures) in DEADLINE_MUTANTS.items():
        res = deadline_fixtures(mutant_copy(edits))
        caught = [f for f in fixtures if any(k == f and not v for k, v in res.items())]
        real_ok = all(real_d.get(f) for f in fixtures)
        table.append((label, caught))
        check(f"FAIL-FIRST {label}: caught by {caught}; the real bytes pass {fixtures}", bool(caught) and real_ok, {f: res.get(f) for f in fixtures})
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out/fail_first_v3_mutants.json").write_text(json.dumps(table, indent=1) + "\n")
    return 0 if all(RESULTS) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packet")
    ap.add_argument("--mutants", action="store_true")
    a = ap.parse_args()
    rc = 0
    if a.packet:
        rc |= part_a((REPO / a.packet).resolve())
    if a.mutants:
        rc |= part_b()
    print(f"FAIL_FIRST_V3 {sum(RESULTS)}/{len(RESULTS)} PASS")
    return rc


if __name__ == "__main__":
    sys.exit(main())
