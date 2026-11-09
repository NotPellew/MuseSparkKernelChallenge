#!/usr/bin/env python3
"""Rule D (one absolute end per phase) and rule P (publication last), path by path, on the REAL box/ro_lib.sh.

  python3 -I -B serving/m0e_reportonly_20261109_v3/tests/test_deadlines.py [--lib PATH]   (--lib: a mutant copy, fail-first)

Part F (fake clock; tests/test_ro_lib.py's stub world): every bounded host path is driven with its END already reached,
and with END a few fake seconds away while the thing it waits for never ends. Each must return by END (fake), start
nothing once END is reached, and say so in its record:
  F1 ro_t: no process once END is reached; a hanging command is cut at END.
  F2 ro_docker, plain and through sudo: the same.
  F3 ro_nap: never past END.
  F4 ro_ctr_end: a container that never goes away and whose kill does nothing: back by END, state present.
  F5 ro_fetch_stop: a fetcher that ignores TERM: back by END, its session KILLed.
  F6 ro_sweep, END reached at entry: every session not_swept, ok=0, nothing killed or waited for.
  F7 ro_sweep, END 4 s away, a survivor the shell's kill cannot end (an injected kill that does nothing): the wait ends by
     END, the receipt says still_running, ok=0.
  F8 ro_cleanup with no time left at all (HARD_END reached): back by CL_JOB_END, nothing published, watchdog not stopped.
Part S (real processes, real GNU timeout): Sol's two v2 control-flow reproductions (serving/m0e_reportonly_20261109_v2/
REVIEW_sol.md, issues 1 and 2), adapted only to v3's names:
  S1 his sweep_deadline: one session of three real processes, the kill made to fail, a slow sudo (sleep 6) on PATH, END
     already reached. v2 spent 15.14 s; the contract is: back within 1.5 s, the processes reported, ok=0.
  S2 his late_survivor: the real ro_cleanup with stand-ins for docker and the guard, a recorded host session whose child
     the kill cannot end. The contract (rule P): nothing published as COMPLETE, report.json the launcher's INCOMPLETE one,
     no .cleanup_done, the watchdog NOT stopped, cleanup_verified 0.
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
PK = HERE.parent
REPO = PK.parents[1]
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{str(detail)[:400]}]" if detail and not cond else ""), flush=True)
    return bool(cond)


def load_tl():
    spec = importlib.util.spec_from_file_location("tl_dl", HERE / "test_ro_lib.py")
    tl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tl)
    return tl


def fake_world(tl, lib: Path):
    td = Path(tempfile.mkdtemp(prefix="ro_dl_", dir=os.environ.get("TMPDIR")))
    fake = tl.build_world(td)
    shutil.copy2(lib, fake / tl.PKREL / "box/ro_lib.sh")
    env = {"PATH": f"{td / 'bin'}:/usr/bin:/bin", "HOME": str(td), "LC_ALL": "C", "PYTHONDONTWRITEBYTECODE": "1",
           "FAKE_CLOCK": str(td / "clock"), "FAKE_LOG": str(td / "timeouts.log"), "FAKE_ROOT": str(td), "FAKE_SCEN": "", "FAKE_SLOW": "",
           "FAKE_COMMON": str(td / "common.sh"), "FAKE_PY": sys.executable}
    return td, fake, env


PRELUDE = '''set -uo pipefail
source serving/m0_20261104_realprobe/box/rp_lib.sh
source {pk}/box/ro_lib.sh
RESULTS="$FAKE_ROOT/res"; mkdir -p "$RESULTS/fetch"
RO_SESS_FILE="$RESULTS/sess.txt"; : > "$RO_SESS_FILE"
DOCKER=(docker); PK={pk}; RPB=serving/m0_20261104_realprobe; WD_STATE="$FAKE_ROOT/wd"; : > "$WD_STATE"
'''


def drive(td, fake, env, tl, body: str, scen="", slow="", timeout=60):
    e = dict(env, FAKE_SCEN=scen, FAKE_SLOW=slow)
    (td / "clock").write_text(str(tl.T0))
    t0 = time.monotonic()
    p = subprocess.run(["bash", "-c", PRELUDE.format(pk=tl.PKREL) + body], cwd=fake, env=e, capture_output=True, text=True, timeout=timeout)
    return p, time.monotonic() - t0, int((td / "clock").read_text())


def part_f(lib: Path):
    tl = load_tl()
    td, fake, env = fake_world(tl, lib)
    T0 = tl.T0
    try:
        p, _, now = drive(td, fake, env, tl, 'end=$(rp_now); ro_t "$end" 30 bash -c "echo STARTED > $FAKE_ROOT/f1"; echo "rc=$?"')
        check("F1a ro_t with END reached: rc 124, the command never starts", "rc=124" in p.stdout and not (td / "f1").exists() and now == T0, p.stdout)
        p, _, now = drive(td, fake, env, tl, 'end=$(( $(rp_now) + 4 )); ro_t "$end" 30 bash -c "source $FAKE_COMMON; sim 100000"; echo "rc=$? now=$(rp_now)"')
        check("F1b ro_t, END 4 s away, a command that never ends: cut by END", "rc=137" in p.stdout and now <= T0 + 4, (p.stdout, now - T0))
        for label, dock in (("plain", "docker"), ("through sudo", "sudo -n docker")):
            p, _, now = drive(td, fake, env, tl, f'DOCKER=({dock}); end=$(( $(rp_now) + 4 )); ro_docker "$end" 30 ps -a -q; echo "rc=$? now=$(rp_now)"',
                              slow="docker_ps:100000")
            check(f"F2 ro_docker {label}, END 4 s away, a daemon that never answers: back by END", now <= T0 + 4 and "rc=" in p.stdout, (p.stdout, now - T0))
            p, _, now = drive(td, fake, env, tl, f'DOCKER=({dock}); end=$(rp_now); ro_docker "$end" 30 ps -a -q; echo "rc=$?"')
            check(f"F2b ro_docker {label} with END reached: rc 124, no client started", "rc=124" in p.stdout and now == T0, p.stdout)
        p, _, now = drive(td, fake, env, tl, 'end=$(( $(rp_now) + 3 )); ro_nap "$end" 10; echo "now=$(rp_now)"')
        check("F3 ro_nap 10 s with END 3 s away: back by END", now <= T0 + 3, now - T0)
        (td / "docker").mkdir(exist_ok=True)
        (td / "docker/m0e_ro_dec_1_2").write_text("up\n")
        p, _, now = drive(td, fake, env, tl, 'end=$(( $(rp_now) + 12 )); st=$(ro_ctr_end m0e_ro_dec_1_2 "$(rp_now)" "$end"); echo "st=$st now=$(rp_now)"',
                          scen="dec_kill_fails", slow="docker_ps:2,docker_kill:3")
        check("F4 ro_ctr_end: a container that never goes and whose kill does nothing: back by END, state present", now <= T0 + 12 and "st=present" in p.stdout,
              (p.stdout, now - T0))
        p, real, now = drive(td, fake, env, tl, '''
setsid bash -c 'trap "" TERM; echo "$$ $(awk "{print \\$22}" /proc/$$/stat)" > "$RESULTS/fetch/fetcher.pid"; exec sleep 300' &
FETCH_SUB_PID=$!; FETCH_SUB_START="$(proc_start "$FETCH_SUB_PID")"; /usr/bin/sleep 0.3
end=$(( $(rp_now) + 3 )); ro_fetch_stop "$end"; echo "now=$(rp_now) stopped=$(cat "$RESULTS/fetch/stopped.txt")"
/usr/bin/sleep 0.5; [[ -z "$(ro_sess_live "$FETCH_SUB_PID")" ]] && echo SESSION_EMPTY   # a KILLed process needs a moment to be gone''')
        check("F5 ro_fetch_stop: a fetcher that ignores TERM: back by END, its whole session KILLed", now <= T0 + 3 and "SESSION_EMPTY" in p.stdout
              and "stopped=stopped" in p.stdout, (p.stdout, now - T0, real))
        p, real, now = drive(td, fake, env, tl, '''
setsid /usr/bin/sleep 300 & s=$!; ro_sess_rec "$s" sleeper; /usr/bin/sleep 0.2
end=$(rp_now); ro_sweep final "$end"; cat "$RESULTS/host_sessions_final.txt"; echo "ok=$SESS_OK"
kill -KILL "$s" 2>/dev/null''')
        check("F6 ro_sweep with END reached at entry: the session not_swept, ok=0, nothing waited for", "result=not_swept" in p.stdout and "ok=0" in p.stdout
              and "not_swept=1" in p.stdout and now == T0 and real < 5, (p.stdout, real))
        p, real, now = drive(td, fake, env, tl, '''
setsid /usr/bin/sleep 300 & s=$!; ro_sess_rec "$s" survivor; /usr/bin/sleep 0.2
kill() { [[ "${@: -1}" == "$s" ]] && return 0; builtin kill "$@"; }   # Sol's injected ineffective kill
end=$(( $(rp_now) + 4 )); ro_sweep final "$end"; cat "$RESULTS/host_sessions_final.txt"; echo "ok=$SESS_OK now=$(rp_now)"
builtin kill -KILL "$s" 2>/dev/null''')
        check("F7 ro_sweep, END 4 s away, a survivor the kill cannot end: the wait ends by END, still_running, ok=0",
              "result=still_running" in p.stdout and "ok=0" in p.stdout and now <= T0 + 4 and real < 10, (p.stdout, now - T0, real))
        p, real, now = drive(td, fake, env, tl, '''
HARD_END=$(( $(rp_now) + 20 )); TREE=""; SCRATCH=""; IMAGE=img; REPO="$PWD"; WD_PID=""; WD_START=""
stop_watchdog() { echo stopped > "$RESULTS/watchdog_was_stopped"; }
ro_cleanup; echo "verified=$CLEANUP_VERIFIED now=$(rp_now) pub=$(cat "$RESULTS/publication.txt")"''')
        check("F8 ro_cleanup with no time left (HARD_END - 20 = now): back by CL_JOB_END, the summary withheld, the watchdog NOT stopped",
              now <= T0 + 0 and "verified=0" in p.stdout and "pub=withheld" in p.stdout and not (td / "res/watchdog_was_stopped").exists()
              and not (td / "res/.cleanup_done").exists(), (p.stdout[-300:], p.stderr[-300:], now - T0))
    finally:
        shutil.rmtree(td, ignore_errors=True)


def part_s(lib: Path):
    # S1: Sol's sweep_deadline, real processes and real timeout; only his names adapted to v3 (`final`, its record path)
    d = Path(tempfile.mkdtemp(prefix="ro_s1_", dir=os.environ.get("TMPDIR")))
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
        script = f'''set -uo pipefail
source "{REPO}/serving/m0_20261104_realprobe/box/rp_lib.sh"
source "{lib}"
same_proc() {{ return 0; }}
kill() {{ return 1; }}
end=$(rp_now)
ro_sweep final "$end"
'''
        t0 = time.monotonic()
        p = subprocess.run(["bash", "-c", script], env=dict(os.environ, RESULTS=str(d), RO_SESS_FILE=str(d / "sessions"), PATH=f"{bd}:/usr/bin:/bin"),
                           capture_output=True, text=True, timeout=60)
        dt = time.monotonic() - t0
        rec = (d / "host_sessions_final.txt").read_text() if (d / "host_sessions_final.txt").exists() else ""
        check(f"S1 Sol's sweep_deadline (END reached, the kill failing, a slow sudo): back in {dt:.2f} s (v2: 15.14 s; contract <= 1.5 s), ok=0",
              dt <= 1.5 and "ok=0" in rec, (dt, rec, p.stderr[-200:]))
        # S1b: the same with END 2 s away, so that any per-kill fallback would actually run (and be timed)
        t0 = time.monotonic()
        p = subprocess.run(["bash", "-c", script.replace("end=$(rp_now)", "end=$(( $(rp_now) + 2 ))")],
                           env=dict(os.environ, RESULTS=str(d), RO_SESS_FILE=str(d / "sessions"), PATH=f"{bd}:/usr/bin:/bin"),
                           capture_output=True, text=True, timeout=60)
        dt = time.monotonic() - t0
        rec = (d / "host_sessions_final.txt").read_text() if (d / "host_sessions_final.txt").exists() else ""
        check(f"S1b the same with END 2 s away (every kill path reached): back in {dt:.2f} s (contract <= 3.5 s), still_running, ok=0",
              dt <= 3.5 and "ok=0" in rec and "still_running" in rec, (dt, rec, p.stderr[-200:]))
    finally:
        os.killpg(owner.pid, signal.SIGKILL)
        owner.wait()
        shutil.rmtree(d, ignore_errors=True)
    # S2: Sol's late_survivor, on v3's ro_cleanup: a recorded host session whose child the kill cannot end
    d = Path(tempfile.mkdtemp(prefix="ro_s2_", dir=os.environ.get("TMPDIR")))
    child = None
    try:
        child_p = subprocess.Popen(["/usr/bin/sleep", "120"], start_new_session=True)
        child = child_p.pid
        script = f'''set -uo pipefail
source "{REPO}/serving/m0_20261104_realprobe/box/rp_lib.sh"
source "{lib}"
export RESULTS
RO_SESS_FILE="$RESULTS/live.txt"; echo "{child} $(proc_start {child}) late_child" > "$RO_SESS_FILE"
HARD_END=$(( $(rp_now) + 60 ))
DEC_NAME=m0e_ro_dec_1_2; COMP_NAME=m0e_ro_comp_1_3
DOCKER=(/usr/bin/true); IMAGE=img; REPO=/nonexistent; PK=pk
SCRATCH=""; TREE=""; WD_PID=""; WD_START=""; WD_STATE="$RESULTS/wd"; : > "$WD_STATE"
ro_fetch_stop() {{ :; }}
ro_ctr_state() {{ echo absent; }}
stop_watchdog() {{ echo stopped > "$RESULTS/watchdog_was_stopped"; }}
kill() {{ [[ "${{@: -1}}" == "{child}" ]] && return 0; builtin kill "$@"; }}
ro_cleanup
echo "$CLEANUP_VERIFIED" > "$RESULTS/final_flag"
'''
        p = subprocess.run(["bash", "-c", script], env=dict(os.environ, RESULTS=str(d)), capture_output=True, text=True, timeout=90)
        rep = json.loads((d / "report.json").read_text()) if (d / "report.json").exists() else {}
        alive = Path(f"/proc/{child}/stat").exists() and Path(f"/proc/{child}/stat").read_text().rsplit(") ", 1)[1].split()[0] != "Z"
        out = dict(child_alive=alive, final_flag=(d / "final_flag").read_text().strip() if (d / "final_flag").exists() else None,
                   status=rep.get("status"), watchdog_stopped=(d / "watchdog_was_stopped").exists(), cleanup_done=(d / ".cleanup_done").exists(),
                   publication=(d / "publication.txt").read_text().strip() if (d / "publication.txt").exists() else None)
        check("S2 Sol's late survivor on v3's cleanup: report INCOMPLETE (the launcher's), no .cleanup_done, the watchdog NOT stopped, "
              "cleanup_verified 0", alive and out["final_flag"] == "0" and out["status"] == "INCOMPLETE" and not out["watchdog_stopped"]
              and not out["cleanup_done"] and str(out["publication"]).startswith("withheld"), (out, p.stderr[-300:]))
    finally:
        if child:
            try:
                os.kill(child, signal.SIGKILL)
            except ProcessLookupError:
                pass
        shutil.rmtree(d, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default=str(PK / "box/ro_lib.sh"))
    a = ap.parse_args()
    lib = Path(a.lib).resolve()
    part_f(lib)
    part_s(lib)
    n = sum(RESULTS)
    print(f"RO_DEADLINE_TESTS {n}/{len(RESULTS)} OK ({lib.name if lib == PK / 'box/ro_lib.sh' else lib})")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
