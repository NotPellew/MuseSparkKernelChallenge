#!/usr/bin/env python3
"""J1b v5 / J3 v5 outer wrapper (Grok Bot / KernelLab 2026-10-31, stack10r6). Replaces j1b_v4/j1b_run.sh (review F1:
rnx5w_j1b_j3_v4_review_sol.md). stdlib only; reuses root's reviewed XP1 v2 subreaper / settlement design by importing the
PINNED dev/research/h200_explore_2026-10-31/xp1_warm_v2/xp1_warm_launcher.py (md5 b99d7eb73536804e2844ad6baf9c07ca;
set_subreaper, _pdeathsig, contain) -- no second shell trap loop.

  python3 dev/research/portable_jobs_2026-10-31/j1b_v5/j1b_run_v5.py [ARGS...]                (j1b_v5/j1b_job.sh)
  J1B_RUN_JOB=dev/research/portable_jobs_2026-10-31/j3_cold_v5/j3_job.sh J1B_RUN_TAG=J3 J1B_RUN_DEADLINE_S=3600 \
    python3 dev/research/portable_jobs_2026-10-31/j1b_v5/j1b_run_v5.py [ARGS...]
Env: J1B_RUN_DEADLINE_S (default 2400), J1B_RUN_TAG (J1B), J1B_RUN_JOB (job script), J1B_RUN_LOG (job log; default
     $TMPDIR/j1b_run_v5_<pid>.joblog, created O_EXCL), J1B_RUN_TAIL_BYTES (bytes of the job log forwarded; default 32768).

F1 repairs (v4 sites j1b_run.sh:18-29 / :39-43):
  * TERM / INT / HUP handlers are installed BEFORE anything is launched; a signal is LATCHED (never lost, never undone):
    before launch -> INVALID without launching; during the job -> settle + INVALID "cancelled"; after the verdict is
    fixed -> publication is abandoned and the exit status is 3 (the sidecar records the verdict and the cancellation).
  * The wrapper is a child SUBREAPER (prctl PR_SET_CHILD_SUBREAPER): orphans, double forks and setsid'd descendants
    re-parent to it, so "owned work" = the /proc ppid closure of the wrapper, independent of sessions / process groups.
    The job additionally runs in its own session with PR_SET_PDEATHSIG=SIGKILL.
  * ONE absolute monotonic clock starts BEFORE launch. Supervision runs until the job exits, a signal, or start + DL.
    Then contain() (CONT+TERM, 4 s grace, then KILL rounds, reaping) settles EVERY descendant BEFORE the log is read or
    forwarded; any process that had to be killed after a normal job exit, or survives, makes the run INVALID.
  * The verdict is decided and written to a sidecar <log>.verdict (O_EXCL) before stdout is touched. Final output is
    BOUNDED: at most J1B_RUN_TAIL_BYTES of the job log plus the verdict line, written by a writer thread; if stdout
    blocks (backpressure) past the hard end (start + DL + 30 s) the wrapper exits 3 without waiting further (os._exit).
    Hence the wrapper itself ends by DL + 30 s + scheduling (contain needs <= ~24.5 s), owned work never outlives it
    on any of these paths, and it never blocks on output while owned work is alive.
Verdict mapping (unchanged from v4): job rc 0 needs a last '<TAG> VERDICT ... (exit 0;' line -> that verdict, exit 0; job
rc 3 needs '(exit 3' -> exit 3; anything else (other rc, signal, missing line, deadline, cancellation, killed or
surviving descendants, launcher pin mismatch, wrapper exception) -> '<TAG> RUN VERDICT INVALID ...' and exit 3.
NOT CLOSED (declared, not claimed): (a) if the wrapper itself is SIGKILLed / OOM-killed, only its direct child dies
(PDEATHSIG); grandchildren then re-parent to the next subreaper / init and are NOT killed. (b) No cgroup: a process
that leaves the ppid tree by other means (handed to systemd / another subreaper, a daemon started over IPC, a
PID-namespace trick) is not seen; a fork storm racing contain() for > 6 rounds could survive -> reported INVALID, not
hidden. (c) A signal that arrives after the verdict is fixed cannot change the verdict text in the sidecar, only the
exit status (3). Containment is therefore "every descendant in the ppid closure", NOT unrestricted containment.
"""
import hashlib
import importlib.util
import os
import signal
import subprocess
import sys
import threading
import time

T_START = time.monotonic()
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
LAUNCHER = os.path.join(ROOT, "dev/research/h200_explore_2026-10-31/xp1_warm_v2/xp1_warm_launcher.py")
LAUNCHER_MD5 = "b99d7eb73536804e2844ad6baf9c07ca"
HARD_EXTRA_S = 30.0
SIG = []
LMOD = []   # the pinned launcher module once imported (the last-resort handler settles owned work with it)


def _latch(signum, frame):   # noqa: ARG001
    SIG.append(signum)


for _s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    signal.signal(_s, _latch)


def _md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def _out(b, hard_end):
    """bounded publication: a writer thread does the (possibly blocking) write; the main thread waits until hard_end
    or a latched signal, never longer."""
    done = []

    def w():
        mv = memoryview(b)
        while mv:
            n = os.write(1, mv)
            mv = mv[n:]
        done.append(True)
    t = threading.Thread(target=w, daemon=True)
    t.start()
    while t.is_alive() and time.monotonic() < hard_end and not SIG:
        t.join(0.05)
    return bool(done)


def main():
    tag = os.environ.get("J1B_RUN_TAG", "J1B")
    job = os.environ.get("J1B_RUN_JOB", os.path.join(HERE, "j1b_job.sh"))
    dl_s = os.environ.get("J1B_RUN_DEADLINE_S", "2400")
    tail_s = os.environ.get("J1B_RUN_TAIL_BYTES", "32768")

    def say(v, rc, hard_end):
        ok = _out(f"{tag} RUN VERDICT {v}\n".encode(), hard_end)
        os._exit(rc if ok and not SIG else 3)
    if not dl_s.isdigit() or not tail_s.isdigit() or int(dl_s) < 1:
        say(f"INVALID bad J1B_RUN_DEADLINE_S {dl_s!r} / J1B_RUN_TAIL_BYTES {tail_s!r} (exit 3)", 3, T_START + 5)
    DL, TAIL = int(dl_s), int(tail_s)
    T_END, H_END = T_START + DL, T_START + DL + HARD_EXTRA_S
    log = os.environ.get("J1B_RUN_LOG") or os.path.join(os.environ.get("TMPDIR", "/tmp"), f"j1b_run_v5_{os.getpid()}.joblog")
    try:
        if _md5(LAUNCHER) != LAUNCHER_MD5:
            say(f"INVALID pinned launcher {LAUNCHER} md5 != {LAUNCHER_MD5} (exit 3)", 3, H_END)
        spec = importlib.util.spec_from_file_location("xp1_warm_launcher_pinned", LAUNCHER)
        L = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(L)
        L.set_subreaper()
        LMOD.append(L)
        fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except Exception as ex:  # noqa: BLE001
        say(f"INVALID wrapper setup: {type(ex).__name__}: {str(ex)[:160]} (exit 3)", 3, H_END)
    if SIG:
        os.close(fd)
        say(f"INVALID cancelled by signal {SIG[0]} before launch (nothing started) (exit 3)", 3, H_END)
    inner = DL - 120 if DL > 240 else DL // 2
    env = dict(os.environ, J1B_V5_WRAPPED="1", J1B_V5_INNER_DEADLINE_S=str(inner), J3_V5_INNER_DEADLINE_S=str(inner))
    events, why, jrc = [], None, None
    try:
        p = subprocess.Popen(["bash", job, *sys.argv[1:]], cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=fd,
                             stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=L._pdeathsig)
    except Exception as ex:  # noqa: BLE001
        p, why = None, f"launch failed: {type(ex).__name__}: {str(ex)[:120]}"
    os.close(fd)
    while p is not None and why is None:
        jrc = p.poll()   # waitpid(job, WNOHANG) only: the status is taken BEFORE any waitpid(-1) reaping
        if jrc is not None:
            break
        if SIG:
            why = f"cancelled by signal {SIG[0]} while the job ran"
        elif time.monotonic() >= T_END:
            why = f"outer deadline {DL}s reached"
        else:
            time.sleep(0.1)
    try:
        left = L.contain(events, why or "after job exit")   # settle ALL owned work before reading / forwarding output
    except Exception as ex:  # noqa: BLE001
        left, why = ["?"], why or f"contain raised {type(ex).__name__}: {ex}"
    killed = sorted({k for e in events for k in e.get("killed", [])})
    size = os.path.getsize(log)
    with open(log, "rb") as fh:   # bounded read: only the last max(TAIL, 1 MiB) bytes are ever loaded
        fh.seek(max(0, size - max(TAIL, 1 << 20)))
        data = fh.read()
    v_line = [l for l in data.decode("utf-8", "replace").splitlines() if l.startswith(f"{tag} VERDICT ")]
    v = v_line[-1] if v_line else ""
    if left:
        verdict, rc = f"INVALID {len(left)} owned process(es) survived containment {left[:8]}", 3
    elif why:
        verdict, rc = f"INVALID {why} ({len(killed)} owned process(es) killed)", 3
    elif killed:
        verdict, rc = f"INVALID {len(killed)} owned process(es) still alive after the job exited (killed)", 3
    elif jrc == 0 and "(exit 0;" in v:
        verdict, rc = v[len(tag) + len(" VERDICT "):], 0
    elif jrc == 3 and "(exit 3" in v:
        verdict, rc = v[len(tag) + len(" VERDICT "):], 3
    else:
        verdict, rc = f"INVALID job rc {jrc} with last verdict line {v[:200]!r}", 3
    tail = data[-TAIL:] if TAIL else b""
    line = (f"{verdict} (wrapper v5: job rc {jrc}, {len(killed)} killed, {len(left)} survivors, "
            f"tail {len(tail)}/{size} bytes; full log {log})")
    if rc == 3 and "(exit 3" not in line:
        line += " (exit 3)"
    try:
        with open(log + ".verdict", "x") as fh:
            fh.write(f"{tag} RUN VERDICT {line}\nrc {rc}\nsignals {SIG}\nevents {events}\n")
    except Exception as ex:  # noqa: BLE001
        line, rc = f"INVALID verdict sidecar not written ({type(ex).__name__}) (exit 3)", 3
    hdr = f"[{tag} wrapper v5] job log tail {len(tail)}/{size} bytes ({log}):\n".encode()
    ok = _out(hdr + tail + (b"" if not tail or tail.endswith(b"\n") else b"\n") + f"{tag} RUN VERDICT {line}\n".encode(),
              H_END)
    if not ok or SIG:
        try:
            with open(log + ".verdict", "a") as fh:
                fh.write(f"publication {'complete' if ok else 'NOT complete by the hard end'}; signals {SIG}; exit 3\n")
        except OSError:
            pass
        os._exit(3)
    sys.stdout.flush()
    os._exit(rc)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException as ex:  # noqa: BLE001
        try:
            if LMOD:
                LMOD[0].contain([], "wrapper exception")   # settle owned work before any output
        finally:
            # Root B1 delta: last-resort diagnostics must never wait on the output sink.
            # The process rc=3 is authoritative even if no diagnostic/sidecar can be published.
            try:
                os.set_blocking(1, False)
                tag = os.environ.get("J1B_RUN_TAG", "J1B")
                os.write(1, f"{tag} RUN VERDICT INVALID wrapper exception {type(ex).__name__} (exit 3)\n".encode())
            except BaseException:
                pass
            os._exit(3)
