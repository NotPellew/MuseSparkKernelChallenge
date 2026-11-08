#!/usr/bin/env python3
"""The box's own idle auto-shutdown against box/idle_guard.sh, on CPU (no VM, no GPU, nothing outside a temp dir).
Runs the REAL okc-idle-check script text in both versions:
  live       h200/h100_cloud_init.yaml (IDLE_MIN=20 GRACE_MIN=15 FLAG_MAX_MIN=90; applied to the live VM, NOTES.md:699)
  creation   the VM's creation-time user data, from its API record (IDLE_MIN=45 GRACE_MIN=60, flag without age limit)
with only these substitutions: D -> a temp okc_dev, /sbin/shutdown -> a stub that records SHUTDOWN, and stubs first on PATH
for nvidia-smi (no compute process unless asked), who (no login) and logger. Boot time is this PC's (/proc/uptime), so the
grace period must already be over (checked).
  python3 -I -B serving/m0e_20261105_v5/tests/test_idle_guard.py   -> tests/out/test_idle_guard.log"""
import fcntl
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
M0E = HERE.parent
REPO = M0E.parents[1]
GUARD = M0E / "box/idle_guard.sh"
API = REPO / "h200/results/rintv4_p7_i4obsv4_20261101T174647Z_control/api_final_close.stdout"
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def script_from_yaml(text: str) -> str:
    """The okc-idle-check body: the indented block after 'path: /usr/local/sbin/okc-idle-check' ... 'content: |'."""
    lines = text.splitlines()
    i = next(k for k, ln in enumerate(lines) if "path: /usr/local/sbin/okc-idle-check" in ln)
    j = next(k for k in range(i, len(lines)) if lines[k].strip() == "content: |")
    body = []
    for ln in lines[j + 1:]:
        if ln.startswith("  - path:") or (ln and not ln.startswith(" ")):
            break
        body.append(ln[6:] if ln.startswith("      ") else ln.strip())
    return "\n".join(body).strip() + "\n"


def kill_guard_children(flag: Path) -> None:
    """Every guard process this test started (refreshers, expiry releasers) carries IDLE_FLAG=<this test's flag>: end them."""
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            if f"IDLE_FLAG={flag}".encode() in (d / "environ").read_bytes().split(b"\0"):
                os.kill(int(d.name), 9)
        except (OSError, ProcessLookupError):
            pass


def b3_guard_paths(td, flag, res, genv, g, run_check, live, creation) -> None:
    """Sol B3 (v3 review): the guard's own expiry must hand the flag back when nobody else does, on both idle-check
    variants. Contract (PREREG section 7, idle_guard.sh): the flag stays fresh through the session's fetch (UNTIL + the
    900-s grace on the box; 2 s here), then the guard releases it by itself: removed if this job created it, its prior
    mtime restored if it existed. Short test clock: UNTIL = now + 3 to 4 s, grace 2 s."""
    state = Path(str(flag) + ".m0e3")
    env = {**genv, "IDLE_GUARD_GRACE": "2"}
    gg = lambda *a: subprocess.run(["bash", str(GUARD), *a], env=env, capture_output=True, text=True, timeout=60)  # noqa: E731
    both = (("live", live), ("creation", creation))
    for p in (flag, state):
        p.unlink(missing_ok=True)
    # B3a: an early preflight failure (the early EXIT trap runs only `stop`) and the operator's one release call fails
    t0 = time.time()
    r = gg("start", str(res), str(int(t0) + 4))
    gg("stop", str(res))
    time.sleep(max(0.0, t0 + 1.5 - time.time()))
    up = [not run_check(sc) for _, sc in both]
    time.sleep(max(0.0, t0 + 9 - time.time()))
    down = [run_check(sc) for _, sc in both]
    check("B3a early EXIT (stop only) + a failed operator release: the flag keeps both variants up through the fetch grace, "
          "then the guard's own expiry releases it and both real checks power the idle box off",
          r.returncode == 0 and all(up) and all(down) and not flag.exists() and not state.exists(),
          (r.stdout.strip(), up, down, flag.exists(), state.exists()))
    # B3b: the launcher is killed (its whole process group, so the refresher dies too); no cleanup, no release call
    for p in (flag, state):
        p.unlink(missing_ok=True)
    t0 = time.time()
    launcher = subprocess.Popen(["bash", "-c", f'bash "{GUARD}" start "{res}" {int(t0) + 4}; sleep 300'], env=env,
                                start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(50):
        if state.exists() and (res / "idle_guard.json").exists():
            break
        time.sleep(0.1)
    os.killpg(launcher.pid, 9)
    launcher.wait(timeout=10)
    time.sleep(max(0.0, t0 + 1.5 - time.time()))
    up = [not run_check(sc) for _, sc in both]
    time.sleep(max(0.0, t0 + 9 - time.time()))
    down = [run_check(sc) for _, sc in both]
    check("B3b launcher killed with its process group (no cleanup, no release): both variants stay up until the guard "
          "expires, then the expiry releaser (its own session) has removed the flag and both power the idle box off",
          all(up) and all(down) and not flag.exists() and not state.exists(), (up, down, flag.exists(), state.exists()))
    # B3c: a flag that existed before the job (2 h old) and nobody releases: the expiry restores its prior state
    flag.touch()
    old = time.time() - 2 * 3600
    os.utime(flag, (old, old))
    t0 = time.time()
    gg("start", str(res), str(int(t0) + 3))
    gg("stop", str(res))
    time.sleep(max(0.0, t0 + 8 - time.time()))
    kept = flag.exists() and abs(flag.stat().st_mtime - old) < 1.5
    check("B3c a pre-existing 2-h-old flag, no release call: after the expiry it still exists with its prior mtime, so the "
          "live check powers off (as before the job) and the creation check stays up (as before the job)",
          kept and not state.exists() and run_check(live) and not run_check(creation),
          (kept, state.exists(), round(time.time() - flag.stat().st_mtime) if flag.exists() else None))
    flag.unlink(missing_ok=True)
    # B3d: an older guard's expiry never releases a newer guard's flag (identity-bound releaser)
    t0 = time.time()
    gg("start", str(res), str(int(t0) + 1))         # guard A: its launcher dies, A's releaser fires at about t0 + 3
    gg("start", str(res), str(int(t0) + 60))        # guard B over A's leftover state (keeps A's 'created' record)
    time.sleep(max(0.0, t0 + 6 - time.time()))
    still = flag.exists() and state.exists() and state.read_text().strip() == "created"
    gg("release")
    check("B3d an older guard's expiry releaser leaves a newer guard's flag alone; the newer guard's release still restores "
          "the original state", still and not flag.exists() and not state.exists(), still)
    # B3e/B3f (v4, parent): the VM is stopped (operator release failed) before the expiry. A guest shutdown sends SIGTERM
    # to every process; the expiry releaser must then hand the flag back, or the flag survives on /home into the next boot,
    # where the creation-time check honours it forever (Sol B3). Simulated: TERM to this test's guard processes.
    def shutdown_term() -> None:
        for d in Path("/proc").iterdir():
            try:
                if d.name.isdigit() and f"IDLE_FLAG={flag}".encode() in (d / "environ").read_bytes().split(b"\0"):
                    os.kill(int(d.name), 15)
            except (OSError, ProcessLookupError):
                pass
        time.sleep(1.5)
    for p in (flag, state):
        p.unlink(missing_ok=True)
    gg("start", str(res), str(int(time.time()) + 600))
    gg("stop", str(res))
    held = [not run_check(sc) for _, sc in both]
    shutdown_term()
    down = [run_check(sc) for _, sc in both]
    check("B3e guest shutdown (SIGTERM) before the expiry, operator release failed: the expiry releaser hands back the flag "
          "this job created, so neither variant boots again with it", all(held) and all(down) and not flag.exists()
          and not state.exists(), (held, down, flag.exists(), state.exists()))
    flag.touch()
    old = time.time() - 2 * 3600
    os.utime(flag, (old, old))
    gg("start", str(res), str(int(time.time()) + 600))
    gg("stop", str(res))
    shutdown_term()
    kept = flag.exists() and abs(flag.stat().st_mtime - old) < 1.5
    check("B3f guest shutdown with a pre-existing 2-h-old flag: its prior state is restored (the live check powers off, the "
          "creation check stays up, both as before the job)", kept and not state.exists() and run_check(live)
          and not run_check(creation), (kept, state.exists()))
    flag.unlink(missing_ok=True)
    kill_guard_children(flag)
    nopid = td / "results_nopid"
    nopid.mkdir()
    r = gg("stop", str(nopid))
    check("Q1 idle_guard.sh stop with no pid file (a guard that never started its refresher): nothing on stderr, exit 0",
          r.returncode == 0 and r.stderr == "", r.stderr.strip())


def guard_releasers(flag: Path) -> list:
    """Running expiry releasers (idle_guard.sh expire ...) of this test's flag."""
    out = []
    for d in Path("/proc").iterdir():
        try:
            if (d.name.isdigit() and b"idle_guard.sh\0expire\0" in (d / "cmdline").read_bytes()
                    and f"IDLE_FLAG={flag}".encode() in (d / "environ").read_bytes().split(b"\0")):
                out.append(int(d.name))
        except (OSError, ProcessLookupError):
            pass
    return out


def v5_acquisition(td, flag, run_check, live, creation, genv) -> None:
    """Kimi's v4 harness review, blocker 1 (2026-11-06): guard acquisition must be transactional. Contract (Kimi's required
    fix; PREREG section 1): an acquisition that fails at ANY step exits non-zero, and with NO operator release it leaves no
    flag or state of this job and no running expiry releaser; a flag that existed before keeps its prior mtime. UNTIL =
    now + 1 and a 1-s grace, so anything a failed acquisition left would still be there at + 4 s, when this checks."""
    state, owner = Path(str(flag) + ".m0e3"), Path(str(flag) + ".m0e3.guard")
    env = {**genv, "IDLE_GUARD_GRACE": "1"}
    both = (live, creation)
    stub = td / "stub_setsid_fails"
    stub.mkdir()
    (stub / "setsid").write_text("#!/bin/sh\nexit 1\n")
    (stub / "setsid").chmod(0o755)

    def clean():
        kill_guard_children(flag)
        for p in (flag, state, owner):
            if p.is_dir() and not p.is_symlink():
                p.rmdir()
            else:
                p.unlink(missing_ok=True)

    def attempt(name, setup=None, *, prior=None, path_stub=False, owner_planted=False):
        clean()
        res = td / f"res_{name}"
        res.mkdir()
        if prior is not None:
            flag.touch()
            os.utime(flag, (prior, prior))
        if setup:
            setup(res)
        e = {**env, "PATH": f"{stub}:{env.get('PATH', '')}"} if path_stub else env
        t0 = time.time()
        r = subprocess.run(["bash", str(GUARD), "start", str(res), str(int(t0) + 1)], env=e, capture_output=True, text=True,
                           timeout=60)
        time.sleep(max(0.0, t0 + 4 - time.time()))
        rel = guard_releasers(flag)
        if prior is None:
            flag_ok = not flag.exists() and all(run_check(sc) for sc in both)
        else:  # as before the job: the 2-h-old flag is stale for the live check and honoured by the creation-time one
            flag_ok = flag.exists() and abs(flag.stat().st_mtime - prior) < 1.5 and run_check(live) and not run_check(creation)
        owner_ok = owner_planted or not owner.exists()
        ok = r.returncode != 0 and flag_ok and not state.exists() and owner_ok and not rel
        return ok, {"rc": r.returncode, "flag": flag.exists(), "state": state.exists(), "owner": owner.exists(),
                    "releasers": rel, "stderr": r.stderr.strip()[-160:]}

    old = time.time() - 2 * 3600
    ok, det = attempt("owner_dir", lambda res: owner.mkdir(), owner_planted=True)
    check("B3g Kimi: OWNER is a directory, no operator release: start fails and leaves no flag, state or releaser", ok, det)
    ok, det = attempt("owner_devfull", lambda res: owner.symlink_to("/dev/full"), owner_planted=True)
    check("B3h Kimi: OWNER write hits ENOSPC (/dev/full), no operator release: start fails and leaves nothing", ok, det)
    ok, det = attempt("state_write", lambda res: state.symlink_to(td / "no_such_dir" / "state"))
    check("B3i a failed state write, no operator release: start fails and leaves no flag or releaser", ok, det)
    ok, det = attempt("pidfile_prior", lambda res: (res / "idle_guard.pid").mkdir(), prior=old)
    check("B3j a failed pid-file write after the flag was touched, pre-existing 2-h-old flag, no operator release: start "
          "fails, the flag keeps its prior mtime, no state or releaser", ok, det)
    ok, det = attempt("pidfile_created", lambda res: (res / "idle_guard.pid").mkdir())
    check("B3j2 a failed pid-file write after the flag was created, no operator release: start fails, no flag, state or "
          "releaser; both checks power the idle box off", ok, det)
    ok, det = attempt("no_releaser", path_stub=True)
    check("B3k the expiry releaser never starts (setsid fails), no operator release: start fails and leaves nothing", ok, det)
    clean()


def main() -> int:
    live = script_from_yaml((REPO / "h200/h100_cloud_init.yaml").read_text())
    raw = API.read_text()
    k = raw.index('"cloud_init_user_data"')
    creation = script_from_yaml(json.loads("{" + raw[k:raw.index('",\n', k) + 1] + "}")["cloud_init_user_data"])
    check("I0 both real check scripts extracted (live 20/15/90, creation 45/60)",
          "IDLE_MIN=20 GRACE_MIN=15 FLAG_MAX_MIN=90" in live and "IDLE_MIN=45 GRACE_MIN=60" in creation
          and "/sbin/shutdown -h now" in live and "/sbin/shutdown -h now" in creation)
    check("I0b neither script reads run.lock", "run.lock" not in live and "run.lock" not in creation)
    uptime = float(Path("/proc/uptime").read_text().split()[0])
    check("I0c this PC booted more than 60 min ago, so both grace periods are over (the checks reach the shutdown line)",
          uptime > 3700, f"uptime {uptime:.0f} s")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        d, stub = td / "okc_dev", td / "bin"
        d.mkdir()
        stub.mkdir()
        (stub / "who").write_text("#!/bin/sh\nexit 0\n")
        (stub / "logger").write_text("#!/bin/sh\nexit 0\n")
        (stub / "nvidia-smi").write_text('#!/bin/sh\n[ -n "$FAKE_GPU_APP" ] && echo 4242\nexit 0\n')
        (stub / "shutdown").write_text(f"#!/bin/sh\necho SHUTDOWN >> {td}/shutdowns\n")
        for f in stub.iterdir():
            f.chmod(0o755)
        env = {"PATH": f"{stub}:/usr/bin:/bin", "HOME": str(td)}

        def run_check(script: str, **extra) -> bool:
            """True if the real check would power the VM off now."""
            s = script.replace("D=/home/okc/okc_dev", f"D={d}").replace("/sbin/shutdown", str(stub / "shutdown"))
            (td / "check.sh").write_text("#!/bin/bash\n" + s.split("\n", 1)[1] if s.startswith("#!") else s)
            (td / "shutdowns").unlink(missing_ok=True)
            subprocess.run(["bash", str(td / "check.sh")], env={**env, **extra}, capture_output=True, timeout=30)
            return (td / "shutdowns").exists()

        flag = d / "NO_IDLE_SHUTDOWN"
        for name, sc in (("live", live), ("creation", creation)):
            flag.unlink(missing_ok=True)
            check(f"I1 {name}: nothing keeps the box up -> the real check powers it off", run_check(sc))
            with open(d / "run.lock", "w") as lk:
                fcntl.flock(lk, fcntl.LOCK_EX)
                check(f"I2 {name}: a HELD /home/okc/okc_dev/run.lock does NOT keep the box up", run_check(sc))
            check(f"I3 {name}: a GPU compute process at that instant keeps it up", not run_check(sc, FAKE_GPU_APP="1"))
            flag.touch()
            check(f"I4 {name}: a fresh NO_IDLE_SHUTDOWN keeps it up", not run_check(sc))
            old = time.time() - 91 * 60
            os.utime(flag, (old, old))
            check(f"I5 {name}: a 91-min-old flag " + ("no longer keeps it up (FLAG_MAX_MIN=90)" if name == "live"
                                                       else "still keeps it up (no age limit)"),
                  run_check(sc) == (name == "live"))
            flag.unlink()

        # ---- the guard itself (IDLE_FLAG and IDLE_GUARD_EVERY point it at the temp dir, 1-s refresh)
        res = td / "results"
        res.mkdir()
        genv = {**os.environ, "IDLE_FLAG": str(flag), "IDLE_GUARD_EVERY": "1"}
        g = lambda *a: subprocess.run(["bash", str(GUARD), *a], env=genv, capture_output=True, text=True, timeout=60)  # noqa: E731
        r = g("start", str(res), str(int(time.time()) + 60))
        state = Path(str(flag) + ".m0e3")
        check("G1 start: flag created, prior state 'created' recorded, refresher pid recorded",
              r.returncode == 0 and flag.exists() and state.read_text().strip() == "created" and (res / "idle_guard.pid").exists(),
              r.stdout + r.stderr)
        old = time.time() - 2 * 3600
        os.utime(flag, (old, old))
        time.sleep(2.5)
        check("G2 the refresher re-touches the flag (2-h-old mtime is fresh again within 2.5 s at a 1-s period)",
              time.time() - flag.stat().st_mtime < 3, round(time.time() - flag.stat().st_mtime, 1))
        check("G3 with the guard running, the live check does not power the box off even 2 h into the run", not run_check(live))
        pid = int((res / "idle_guard.pid").read_text().split()[0])
        r = g("stop", str(res))
        time.sleep(0.5)
        check("G4 stop: refresher gone, flag still there and fresh (the session's fetch stays protected)",
              not Path(f"/proc/{pid}").exists() and flag.exists() and time.time() - flag.stat().st_mtime < 3 and not run_check(live),
              r.stdout + r.stderr)
        r = g("release")
        check("G5 release: the flag this job created is removed, the state too; the real check works again",
              not flag.exists() and not state.exists() and run_check(live) and "released (created)" in r.stdout, r.stdout)
        r = g("release")
        check("G6 a second release (session + delayed release) is a no-op", "nothing to release" in r.stdout, r.stdout)
        # a flag that existed before the job keeps its own old mtime afterwards
        flag.touch()
        t0 = time.time() - 600
        os.utime(flag, (t0, t0))
        r = g("start", str(res), str(int(time.time()) + 60))
        time.sleep(1.5)
        g("release")
        check("G7 a pre-existing flag: kept, and its prior mtime restored on release",
              flag.exists() and abs(flag.stat().st_mtime - t0) < 1.5 and not state.exists(), (flag.exists(), r.stdout))
        flag.unlink()
        # a release while the refresher still runs (session release before the launcher's own stop): nothing re-creates it
        r = g("start", str(res), str(int(time.time()) + 60))
        g("release")
        time.sleep(2.5)
        pid = int((res / "idle_guard.pid").read_text().split()[0])
        check("G8 release while the refresher runs: the flag is not re-created and the refresher ends by itself",
              not flag.exists() and not Path(f"/proc/{pid}").exists())
        b3_guard_paths(td, flag, res, genv, g, run_check, live, creation)
        v5_acquisition(td, flag, run_check, live, creation, genv)
        kill_guard_children(flag)
    sh = (M0E / "box/run_m0e.sh").read_text()
    ses = (M0E / "box/operator/session.py").read_text()
    i_guard, i_2b = sh.index('idle_guard.sh" start "$RESULTS" "$HARD_END"'), sh.index("# ---- 3. stage 2b steps") if "# ---- 3. stage 2b steps" in sh else sh.index("3. stage 2b steps")
    check("S1 run_m0e.sh (source check): the guard starts before stage 2b, until HARD_END, and the launcher refuses without it",
          i_guard < i_2b and "refusing to run without it" in sh)
    check("S2 run_m0e.sh (source check): cleanup and the early EXIT trap stop the refresher; cleanup starts the delayed release",
          sh.count('idle_guard.sh" stop "$RESULTS"') == 2 and 'idle_guard.sh" release 900' in sh)
    check("S3 session.py (source check): one bounded release call after the final fetch and before the stop sequence",
          ses.count("idle_guard.sh')+' release'") == 1 and ses.index("release_idle_flag") < ses.index("SP.stop_sequence(")
          and ses.index("fetch_all(True)") < ses.index("release_idle_flag"))
    early = next((ln for ln in sh.splitlines() if ln.startswith("trap ") and 'rm -rf "$TREE" "$SCRATCH"' in ln), "")
    check("S4 run_m0e.sh (source check): the early EXIT trap (tree, base, patch failures) also starts the 900-s delayed "
          "release, as cleanup does", 'idle_guard.sh" stop "$RESULTS"' in early and 'idle_guard.sh" release 900' in early, early)
    gsrc = GUARD.read_text()
    spec = importlib.util.spec_from_file_location("stop_plan", M0E / "box/operator/stop_plan.py")
    sp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sp)
    st = gsrc[gsrc.index("start() {"):gsrc.index("\n}\n", gsrc.index("start() {"))]
    check("S5 idle_guard.sh (source check): acquisition (start) launches the expiry releaser in its own session at UNTIL + "
          "GRACE; the default grace (900 s) covers the session's recovery after the box hard end (stop_plan: 90 s)",
          "setsid" in st and "expire" in st and "until + GRACE" in st and 'GRACE="${IDLE_GUARD_GRACE:-900}"' in gsrc
          and 900 >= sp.RECOVERY_END - sp.BOX_HARD_END, st[-300:])
    n = sum(RESULTS)
    print(f"M0E_IDLE_GUARD_TESTS {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
