#!/usr/bin/env python3
"""The v7 minimal idle guard (box/idle_guard.py) against its contract and the box's own idle check, on CPU (no VM, no GPU,
nothing outside temp dirs). The contract is Yannic's decision A (2026-11-08, AskUserQuestion): "refuse if any flag already
exists; create its own regular file; refresh it while the job runs; delete it at the end; no owner, state or releaser
machinery", with T3's design notes (lstat refusal before any write, no-follow / noclobber create with its inode recorded,
refresh only while the path is that inode, delete only if it is still that inode, one lock). Every expected outcome below is
written from that contract and PREREG_m0e.md section 1, never from the guard's code.

The real okc-idle-check script runs in both versions:
  live       h200/h100_cloud_init.yaml (IDLE_MIN=20 GRACE_MIN=15 FLAG_MAX_MIN=90; applied to the live VM, NOTES.md:699)
  creation   the VM's creation-time user data, from its API record (IDLE_MIN=45 GRACE_MIN=60, flag without age limit)
with only these substitutions: D -> a temp okc_dev, /sbin/shutdown -> a stub that records SHUTDOWN, and stubs first on PATH
for nvidia-smi (no compute process unless asked), who (no login) and logger.

M0E_GUARD_IMPL=v6 runs the same contract against v6's sealed guard (serving/m0e_20261105_v6/box/idle_guard.sh) through an
adapter (start RES UNTIL JOB -> start RES UNTIL; release RES -> release), for the fail-first table; cases that need v7's
interface (the record, the kill-at-step hook) are reported N/A there.
  python3 -I -B serving/m0e_20261105_v7/tests/test_idle_guard.py   -> tests/out/test_idle_guard.log"""
import ast
import fcntl
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
M0E = HERE.parent
REPO = M0E.parents[1]
GUARD = M0E / "box/idle_guard.py"
V6_GUARD = REPO / "serving/m0e_20261105_v6/box/idle_guard.sh"
IMPL = os.environ.get("M0E_GUARD_IMPL", "v7")
API = REPO / "h200/results/rintv4_p7_i4obsv4_20261101T174647Z_control/api_final_close.stdout"
RESULTS = []
EVERY, CHECK = 0.5, 0.1


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def na(name, why):
    print(f"N/A  {name}  [{why}]", flush=True)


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


def procs_with_flag(flag: Path) -> list:
    """Every live process (not a zombie) whose environment names this test's flag: the guard and its refresher."""
    out = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            if f"IDLE_FLAG={flag}".encode() in (d / "environ").read_bytes().split(b"\0"):
                if (d / "stat").read_text().rsplit(") ", 1)[1].split()[0] != "Z":
                    out.append(int(d.name))
        except (OSError, IndexError):
            pass
    return out


def kill_all(flag: Path) -> None:
    for pid in procs_with_flag(flag):
        try:
            os.kill(pid, 9)
        except ProcessLookupError:
            pass
    time.sleep(0.05)


class World:
    """One case: a fresh okc_dev (the flag's directory), a results dir and a fake job process (the launcher)."""
    n = 0

    def __init__(self, root: Path):
        World.n += 1
        self.d = root / f"case{World.n}"
        self.okc = self.d / "okc_dev"
        self.okc.mkdir(parents=True)
        self.res = self.d / "res"
        self.res.mkdir()
        self.flag = self.okc / "NO_IDLE_SHUTDOWN"
        self.job = subprocess.Popen(["sleep", "600"])
        self.env = {**os.environ, "IDLE_FLAG": str(self.flag), "IDLE_GUARD_EVERY": str(EVERY), "IDLE_GUARD_CHECK": str(CHECK),
                    "IDLE_GUARD_LOCK_WAIT": "3", "IDLE_GUARD_GRACE": "3600", "IDLE_GUARD_RETRY": "3600"}

    def run(self, *args, env=None, timeout=30):
        if IMPL == "v6":
            a = list(args)
            if a[0] == "start":
                a = a[:3]                         # v6: start RESULTS UNTIL
            elif a[0] == "release":
                a = ["release"]                   # v6: release (no RESULTS)
            cmd = ["bash", str(V6_GUARD), *map(str, a)]
        else:
            cmd = [sys.executable, "-I", str(GUARD), *map(str, args)]
        return subprocess.run(cmd, env={**self.env, **(env or {})}, capture_output=True, text=True, timeout=timeout)

    def start(self, res=None, until=None, job=None, env=None):
        return self.run("start", res or self.res, int(until or time.time() + 600), job or self.job.pid, env=env)

    def stop(self, res=None, env=None):
        return self.run("stop", res or self.res, env=env)

    def release(self, res=None, env=None):
        return self.run("release", res or self.res, env=env)

    def ino(self):
        try:
            st = os.lstat(self.flag)
            return (st.st_ino, stat.S_IFMT(st.st_mode))
        except FileNotFoundError:
            return None

    def close(self):
        kill_all(self.flag)
        self.job.kill()
        self.job.wait()


def wait_until(cond, t=5.0):
    end = time.monotonic() + t
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.05)
    return cond()


def record(w):
    try:
        return json.loads((w.res / "idle_guard.json").read_text())
    except (OSError, ValueError):
        return None


# ----------------------------------------------------------------------------------------------------- the contract
def c1_refuse_existing(root):
    """C1: a flag that already exists in ANY form refuses the start before anything is written; the existing entry, its
    bytes, mtime and (for a link) its target are untouched; no process is left."""
    for kind in ("regular file", "regular file 3 days old", "symlink to a file", "dangling symlink", "directory", "FIFO"):
        w = World(root)
        tgt = w.d / "target"
        tgt.write_text("sentinel")
        old = time.time() - 7200
        os.utime(tgt, (old, old))
        if kind.startswith("regular"):
            w.flag.write_text("someone else's")
            if "3 days" in kind:
                os.utime(w.flag, (time.time() - 3 * 86400,) * 2)
        elif kind == "symlink to a file":
            w.flag.symlink_to(tgt)
        elif kind == "dangling symlink":
            w.flag.symlink_to(w.d / "nowhere")
        elif kind == "directory":
            w.flag.mkdir()
        else:
            os.mkfifo(w.flag)
        before = os.lstat(w.flag)
        r = w.start()
        time.sleep(0.2)
        after = os.lstat(w.flag)
        same = (before.st_ino, before.st_mtime_ns, before.st_mode) == (after.st_ino, after.st_mtime_ns, after.st_mode)
        tgt_ok = tgt.read_text() == "sentinel" and abs(tgt.stat().st_mtime - old) < 1
        content_ok = not kind.startswith("regular") or w.flag.read_text() == "someone else's"
        left = sorted(p.name for p in w.res.iterdir())
        check(f"C1 a pre-existing {kind}: start refuses (rc != 0), the entry, its bytes/mtime and any link target are "
              "untouched, nothing is written to the results dir, no process is left",
              r.returncode != 0 and same and tgt_ok and content_ok and left == [] and not dangling_target(w)
              and procs_with_flag(w.flag) == [], (r.returncode, same, tgt_ok, content_ok, left, r.stderr.strip()[-160:]))
        w.close()


def dangling_target(w):
    return (w.d / "nowhere").exists()


def c2_normal_life(root, run_check, live, creation):
    """C2: start creates a regular file (its inode recorded), the refresher keeps it fresh while the job runs, both real
    checks stay up; stop ends only the refresher (the flag stays for the session's fetch); release deletes it, both checks
    power the idle box off; a second release is a harmless no-op."""
    w = World(root)
    r = w.start()
    st = os.lstat(w.flag) if w.flag.exists() or w.flag.is_symlink() else None
    rec = record(w)
    check("C2a start: rc 0, the flag is a new regular file, the results dir records its inode and the job",
          r.returncode == 0 and st is not None and stat.S_ISREG(st.st_mode) and (IMPL == "v6" or (
              rec and rec.get("ino") == st.st_ino and rec.get("dev") == st.st_dev and rec.get("job_pid") == w.job.pid)),
          (r.returncode, rec, r.stderr.strip()[-200:]))
    old = time.time() - 2 * 3600
    if w.flag.exists():
        os.utime(w.flag, (old, old))
    time.sleep(EVERY * 3)
    fresh = w.flag.exists() and time.time() - w.flag.stat().st_mtime < EVERY * 3
    check("C2b the refresher re-touches the flag (2-h-old mtime fresh again) and both real checks keep the box up",
          fresh and not run_check(live) and not run_check(creation))
    r = w.stop()
    time.sleep(EVERY * 3)
    gone = not [p for p in procs_with_flag(w.flag)]
    check("C2c stop: rc 0, the refresher is gone, the flag is still there and not deleted (the session's fetch stays "
          "protected)", r.returncode == 0 and gone and w.flag.exists() and not run_check(live), (r.stdout + r.stderr)[-200:])
    r = w.release()
    check("C2d release: rc 0, the flag is deleted, both real checks power the idle box off",
          r.returncode == 0 and not w.flag.exists() and not w.flag.is_symlink() and run_check(live) and run_check(creation),
          (r.stdout + r.stderr)[-200:])
    r = w.release()
    check("C2e a second release: rc 0, nothing re-created", r.returncode == 0 and not w.flag.exists(), (r.stdout + r.stderr)[-200:])
    r = w.start()
    check("C2f after the release the next start succeeds again (nothing of the guard is left behind)",
          r.returncode == 0 and w.flag.exists(), r.stderr[-200:])
    w.release()
    w.close()


def c3_symlink_swap(root):
    """C3 (Sol's v6 finding 4): the flag is replaced by a symlink to a regular target after the start. The refresher must
    never touch the target (it touches only its own inode, only while the path is that inode) and stops; release must not
    delete the link or touch the target (rc 3: not this job's flag)."""
    w = World(root)
    tgt = w.d / "target"
    tgt.write_text("sentinel")
    old = time.time() - 7200
    os.utime(tgt, (old, old))
    r = w.start()
    if w.flag.exists():
        os.unlink(w.flag)
    w.flag.symlink_to(tgt)
    time.sleep(EVERY * 4)
    t_mt = tgt.stat().st_mtime
    refreshers = procs_with_flag(w.flag)
    r2 = w.release()
    ok = r.returncode == 0 and abs(t_mt - old) < 1 and w.flag.is_symlink() and tgt.read_text() == "sentinel" \
        and abs(tgt.stat().st_mtime - old) < 1 and r2.returncode == 3 and refreshers == []
    check("C3 FLAG swapped to a symlink after start: the target's mtime and bytes are untouched by the refresher and by "
          "release, the link stays, release says rc 3 (not this job's flag), the refresher has stopped",
          ok, (r.returncode, round(t_mt - old, 1), refreshers, r2.returncode, (r2.stdout + r2.stderr).strip()[-160:]))
    w.close()


def c4_replaced_by_other(root):
    """C4: another regular file takes the flag's path while the job runs (someone deleted ours and made theirs). The
    refresher must not touch the newcomer; release must leave it (rc 3)."""
    w = World(root)
    r = w.start()
    if w.flag.exists():
        os.unlink(w.flag)
    w.flag.write_text("theirs")
    old = time.time() - 3600
    os.utime(w.flag, (old, old))
    ino = os.lstat(w.flag).st_ino
    time.sleep(EVERY * 4)
    mt = w.flag.stat().st_mtime
    r2 = w.release()
    check("C4 the path now holds another regular file: neither the refresher nor release touches it (mtime, bytes, "
          "inode), release rc 3", r.returncode == 0 and abs(mt - old) < 1 and w.flag.read_text() == "theirs"
          and os.lstat(w.flag).st_ino == ino and r2.returncode == 3, (round(mt - old, 1), r2.returncode, r2.stderr[-160:]))
    w.close()


def c5_two_guards(root):
    """C5 (Sol's v6 finding 1, the two-guard race): eight starts at once on one flag path: exactly one succeeds, the others
    refuse and leave the winner's flag (inode, mtime) alone; a loser's later release cannot remove it either."""
    w = World(root)
    resd = [w.d / f"res{i}" for i in range(8)]
    for p in resd:
        p.mkdir()
    cmd = (lambda p: ["bash", str(V6_GUARD), "start", str(p), str(int(time.time()) + 600)]) if IMPL == "v6" else \
        (lambda p: [sys.executable, "-I", str(GUARD), "start", str(p), str(int(time.time()) + 600), str(w.job.pid)])
    ps = [subprocess.Popen(cmd(p), env=w.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE) for p in resd]
    rcs = [p.wait(timeout=30) for p in ps]
    for p in ps:
        p.stdout.close()
        p.stderr.close()
    winner = [i for i, rc in enumerate(rcs) if rc == 0]
    st = os.lstat(w.flag) if w.flag.exists() else None
    ok = len(winner) == 1 and st is not None
    if ok and IMPL != "v6":
        rec = json.loads((resd[winner[0]] / "idle_guard.json").read_text())
        ok = rec["ino"] == st.st_ino and all(not (resd[i] / "idle_guard.json").exists() for i in range(8) if i != winner[0])
    check("C5a eight concurrent starts: exactly one rc 0, one flag, the winner's record names its inode, the losers wrote "
          "nothing", ok, rcs)
    if st is not None:
        loser = next((i for i in range(8) if i not in winner), 0)
        r = w.release(res=resd[loser])
        st2 = os.lstat(w.flag) if w.flag.exists() else None
        check("C5b a loser's release (no record of its own) leaves the winner's flag exactly as it was",
              st2 is not None and (st2.st_ino, st2.st_mtime_ns) == (st.st_ino, st.st_mtime_ns) and r.returncode != 0,
              (r.returncode, (r.stdout + r.stderr).strip()[-160:]))
    w.close()


def c6_release_failures(root):
    """C6 (Sol's v6 finding 2, Kimi's v5 finding 1): release cannot verify ownership (the start record unreadable, truncated,
    of the wrong shape, or naming another flag): it must say so (rc != 0) and remove nothing: never report a release it
    did not make."""
    for name, spoil in (("unreadable (mode 000)", lambda p: p.chmod(0)),
                        ("truncated to a partial record", lambda p: p.write_text(p.read_text()[:9])),
                        ("a different shape (ino as a string)", lambda p: p.write_text(json.dumps({**json.loads(p.read_text()), "ino": "1"}))),
                        ("a bool inode", lambda p: p.write_text(json.dumps({**json.loads(p.read_text()), "ino": True}))),
                        ("a duplicate key", lambda p: p.write_text(p.read_text().rstrip().rstrip("}") + ', "ino": 1}')),
                        ("deleted", lambda p: p.unlink())):
        w = World(root)
        if IMPL == "v6" and name != "deleted":
            na(f"C6 release with the start record {name}", "v6 has no start record (it keeps STATE beside the flag)")
            w.close()
            continue
        r = w.start()
        w.stop()
        ino = w.ino()
        if IMPL != "v6":
            spoil(w.res / "idle_guard.json")
        r2 = w.release()
        check(f"C6 release with the start record {name}: rc != 0, the flag is NOT removed and not reported released",
              r.returncode == 0 and r2.returncode != 0 and w.ino() == ino and "released" not in r2.stdout
              and "removed" not in r2.stdout, (r2.returncode, (r2.stdout + r2.stderr).strip()[-160:]))
        (w.res / "idle_guard.json").chmod(0o644) if (w.res / "idle_guard.json").exists() else None
        w.close()


def c7_write_failures(root):
    """C7 (Kimi's v4 finding 1 and v5 finding 2, write faults): a failure after the create rolls the flag back (only that
    inode) and refuses; a failure before it writes nothing."""
    if IMPL == "v6":
        na("C7 write faults", "v7 interface (the start record and its .tmp)")
        return
    w = World(root)
    (w.res / "idle_guard.json.tmp").symlink_to("/dev/full")      # the record cannot be written (no-follow, exclusive)
    r = w.start()
    check("C7a the record cannot be written: start rc 1, the flag it created is removed again, no refresher",
          r.returncode == 1 and w.ino() is None and procs_with_flag(w.flag) == [], r.stderr.strip()[-200:])
    w.close()
    w = World(root)
    (w.res / "idle_guard.pid.tmp").mkdir()                       # the refresher cannot be recorded
    r = w.start()
    time.sleep(0.3)
    check("C7b the refresher cannot be recorded: start rc 1, the refresher is killed, the flag is removed",
          r.returncode == 1 and w.ino() is None and procs_with_flag(w.flag) == [], r.stderr.strip()[-200:])
    w.close()
    w = World(root)
    w.okc.chmod(0o500)                                           # the flag cannot be created
    r = w.start()
    w.okc.chmod(0o755)
    check("C7c the flag cannot be created (directory not writable): start rc 1, nothing written anywhere",
          r.returncode == 1 and w.ino() is None and list(w.res.iterdir()) == [], r.stderr.strip()[-200:])
    w.close()
    w = World(root)
    w.okc.chmod(0o000)                                           # the directory cannot be opened or searched
    r = w.start()
    w.okc.chmod(0o755)
    check("C7d the flag's directory cannot be read: start rc 1, nothing written", r.returncode == 1 and w.ino() is None
          and list(w.res.iterdir()) == [], r.stderr.strip()[-200:])
    w.close()
    w = World(root)
    r1 = w.start()
    os.chmod(w.okc, 0o500)                                       # release cannot unlink: rc 1, the flag stays, no false claim
    r2 = w.release()
    os.chmod(w.okc, 0o755)
    check("C7e release cannot unlink (directory not writable): rc 1, the flag is still there and not reported removed",
          r1.returncode == 0 and r2.returncode == 1 and w.ino() is not None and "removed" not in r2.stdout,
          (r2.stdout + r2.stderr).strip()[-200:])
    w.release()
    w.close()


def c8_kill_at_every_step(root):
    """C8: SIGKILL at every step of start and of release. Contract (PREREG section 1, residual table): no step leaves a
    refresher running for a dead job, a later release removes every flag that has a record, a flag without a record is
    reported by the next start (refused) and by release (rc 1: cannot verify) and left for the PC-side stop plan."""
    if IMPL == "v6":
        na("C8 kill at every step", "the step hook is v7's interface")
        return
    want = {"locked": ("no flag, nothing written", False, False),
            "created": ("a flag without a record: release cannot verify it (rc 1), the next start refuses", True, False),
            "recorded": ("flag + record, no refresher: release removes it", True, True),
            "forked": ("flag + record + a refresher without its pid file: release removes the flag, the refresher ends", True, True),
            "pidfile": ("a complete start killed before it returned: release removes the flag and stops the refresher", True, True)}
    for step, (what, flag_left, record_left) in want.items():
        w = World(root)
        r = w.start(env={"IDLE_GUARD_TEST_KILL_AT": step})
        killed = r.returncode == -9
        has_flag, has_rec = w.ino() is not None, (w.res / "idle_guard.json").exists()
        r2 = w.release()
        gone_after = wait_until(lambda: procs_with_flag(w.flag) == [], EVERY + 2)
        if not record_left:
            ok = killed and has_flag == flag_left and not has_rec and (not flag_left or (r2.returncode == 1 and w.ino() is not None
                                                                                         and w.start().returncode == 1))
        else:
            ok = killed and has_flag and has_rec and r2.returncode == 0 and w.ino() is None
        check(f"C8 start killed at '{step}': {what}", ok and gone_after,
              (r.returncode, has_flag, has_rec, r2.returncode, w.ino(), gone_after))
        w.close()
    for step, what in (("release_locked", "nothing changed: a later release removes the flag"),
                       ("release_stopped", "the refresher is stopped, the flag stays: a later release removes it"),
                       ("release_done", "the flag is gone: a later release is a no-op")):
        w = World(root)
        w.start()
        r = w.release(env={"IDLE_GUARD_TEST_KILL_AT": step})
        mid = w.ino() is not None
        r2 = w.release()
        check(f"C8 release killed at '{step}': {what}", r.returncode == -9 and mid == (step != "release_done")
              and r2.returncode == 0 and w.ino() is None and wait_until(lambda: procs_with_flag(w.flag) == [], EVERY + 2),
              (r.returncode, mid, r2.returncode))
        w.close()


def c9_refresher_outliving(root, run_check, live, creation):
    """C9: the refresher never outlives its job. (a) The launcher is SIGKILLed: the refresher stops within its check period
    and the flag ages (no further touch); release still removes it. (b) UNTIL passes: the refresher stops. (c) The flag is
    released while it runs: it stops and nothing re-creates the flag. (d) Its pid record is unreadable: stop signals
    nothing, but the refresher still ends with its job."""
    w = World(root)
    w.start()
    w.job.kill()
    w.job.wait()
    stopped = wait_until(lambda: procs_with_flag(w.flag) == [], CHECK * 10 + 1)
    if w.flag.exists():
        old = time.time() - 600
        os.utime(w.flag, (old, old))
    time.sleep(EVERY * 3)
    aged = w.flag.exists() and time.time() - w.flag.stat().st_mtime > 500
    check("C9a the launcher (job) is SIGKILLed: the refresher stops within its check period and no longer touches the flag",
          stopped and aged, (stopped, aged))
    check("C9a' residual, as written (PREREG section 1): with no release the creation-time check keeps the box up on this "
          "flag (any age) and the live one after 90 min does not; the PC-side stop plan and fuse cover it",
          not run_check(creation) and (os.utime(w.flag, (time.time() - 91 * 60,) * 2) or run_check(live)))
    r = w.release()
    check("C9a'' release afterwards still removes the flag (its record is intact)", r.returncode == 0 and w.ino() is None,
          (r.stdout + r.stderr).strip()[-160:])
    w.close()
    w = World(root)
    w.start(until=time.time() + 1.5)
    check("C9b UNTIL passes: the refresher stops by itself", wait_until(lambda: procs_with_flag(w.flag) == [], 4))
    w.release()
    w.close()
    w = World(root)
    w.start()
    w.release()
    time.sleep(EVERY * 3)
    check("C9c release while the refresher runs: the flag stays gone, the refresher is gone",
          w.ino() is None and procs_with_flag(w.flag) == [])
    w.close()
    w = World(root)
    w.start()
    if (w.res / "idle_guard.pid").exists():
        (w.res / "idle_guard.pid").write_text("garbage\n")
    r = w.stop()
    alive = procs_with_flag(w.flag) != []
    w.job.kill()
    w.job.wait()
    check("C9d the refresher's pid record is unreadable: stop signals nothing (rc 0, says so); the refresher still ends "
          "when its job ends", r.returncode == 0 and alive and wait_until(lambda: procs_with_flag(w.flag) == [], CHECK * 10 + 1),
          (r.stdout + r.stderr).strip()[-160:])
    w.release()
    w.close()


def c10_lock(root):
    """C10: the one lock. While another holder has the flag's directory locked, start and release wait their bounded time
    and then refuse having done nothing; once it is free they work."""
    if IMPL == "v6":
        na("C10 the guard lock", "v6 has no lock")
        return
    w = World(root)
    fd = os.open(w.okc, os.O_RDONLY | os.O_DIRECTORY)
    fcntl.flock(fd, fcntl.LOCK_EX)
    t0 = time.monotonic()
    r = w.start(env={"IDLE_GUARD_LOCK_WAIT": "0.5"})
    waited = time.monotonic() - t0
    check("C10a start while the lock is held: rc 1 after its bounded wait, nothing written",
          r.returncode == 1 and w.ino() is None and list(w.res.iterdir()) == [] and 0.4 < waited < 5, round(waited, 2))
    os.close(fd)
    r = w.start()
    fd = os.open(w.okc, os.O_RDONLY | os.O_DIRECTORY)
    fcntl.flock(fd, fcntl.LOCK_EX)
    r2 = w.release(env={"IDLE_GUARD_LOCK_WAIT": "0.5"})
    check("C10b release while the lock is held: rc 1, the flag stays", r.returncode == 0 and r2.returncode == 1 and w.ino() is not None)
    os.close(fd)
    check("C10c once the lock is free, release removes the flag", w.release().returncode == 0 and w.ino() is None)
    w.close()


def c11_sources():
    """C11: the launcher and the session use exactly the contract's three calls."""
    sh = (M0E / "box/run_m0e.sh").read_text()
    ses = (M0E / "box/operator/session.py").read_text()
    i_guard = sh.find('box/idle_guard.py" start "$RESULTS" "$HARD_END" "$$"')
    i_2b = sh.find("3. stage 2b steps")
    check("S1 run_m0e.sh: the guard starts before stage 2b, until HARD_END, bound to the launcher's own pid, and the launcher "
          "refuses (exit 2) without it", 0 < i_guard < i_2b and "refusing to run without it" in sh[i_guard:i_guard + 300])
    early = next((ln for ln in sh.splitlines() if ln.startswith("trap ") and 'rm -rf "$TREE" "$SCRATCH"' in ln), "")
    check("S2 run_m0e.sh: cleanup and the early EXIT trap only stop the refresher; nothing deletes or delays a release on the "
          "box (no 'release 900', no expiry releaser, no idle_guard.sh)",
          sh.count('box/idle_guard.py" stop "$RESULTS"') == 2 and 'idle_guard.py" stop "$RESULTS"' in early
          and "release 900" not in sh and "idle_guard.sh" not in sh and "expire" not in sh, early)
    tree = ast.parse(ses)
    cleanup = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "cleanup")
    seg = ast.get_source_segment(ses, cleanup)
    check("S3 session.py: one bounded release call naming the results dir, after the final fetch and before the stop sequence",
          seg.count("box/idle_guard.py')+' release '") == 1 and "' release '+shlex.quote(remote+'/'+newresult)" in seg
          and seg.index("fetch_all(True)") < seg.index("release_idle_flag") < seg.index("SP.stop_sequence(")
          and "idle_guard.sh" not in ses, seg[seg.find("release_idle_flag") - 200:seg.find("release_idle_flag") + 120])
    g = GUARD.read_text()
    check("S4 idle_guard.py: the create is exclusive and no-follow; the refresher touches through its fd (futimens), never a "
          "path; no owner, state or releaser files; no subprocess", "os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW" in g
          and "os.utime(fd)" in g and "os.utime(FLAG" not in g and ".m0e3" not in g and "expire" not in g
          and "subprocess" not in g)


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
    print(f"guard under test: {IMPL} ({V6_GUARD if IMPL == 'v6' else GUARD})", flush=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        stub = root / "bin"
        stub.mkdir()
        (stub / "who").write_text("#!/bin/sh\nexit 0\n")
        (stub / "logger").write_text("#!/bin/sh\nexit 0\n")
        (stub / "nvidia-smi").write_text('#!/bin/sh\n[ -n "$FAKE_GPU_APP" ] && echo 4242\nexit 0\n')
        (stub / "shutdown").write_text(f"#!/bin/sh\necho SHUTDOWN >> {root}/shutdowns\n")
        for f in stub.iterdir():
            f.chmod(0o755)
        cur = {"okc": None}

        def run_check(script: str, **extra) -> bool:
            """True if the real check would power the VM off now (D = the current case's okc_dev)."""
            s = script.replace("D=/home/okc/okc_dev", f"D={cur['okc']}").replace("/sbin/shutdown", str(stub / "shutdown"))
            (root / "check.sh").write_text("#!/bin/bash\n" + s.split("\n", 1)[1] if s.startswith("#!") else s)
            (root / "shutdowns").unlink(missing_ok=True)
            subprocess.run(["bash", str(root / "check.sh")], env={"PATH": f"{stub}:/usr/bin:/bin", "HOME": str(root), **extra},
                           capture_output=True, timeout=30)
            return (root / "shutdowns").exists()

        d0 = root / "okc_base"
        d0.mkdir()
        cur["okc"] = d0
        flag0 = d0 / "NO_IDLE_SHUTDOWN"
        for name, sc in (("live", live), ("creation", creation)):
            check(f"I1 {name}: nothing keeps the box up -> the real check powers it off", run_check(sc))
            with open(d0 / "run.lock", "w") as lk:
                fcntl.flock(lk, fcntl.LOCK_EX)
                check(f"I2 {name}: a HELD /home/okc/okc_dev/run.lock does NOT keep the box up", run_check(sc))
            check(f"I3 {name}: a GPU compute process at that instant keeps it up", not run_check(sc, FAKE_GPU_APP="1"))
            flag0.touch()
            check(f"I4 {name}: a fresh NO_IDLE_SHUTDOWN keeps it up", not run_check(sc))
            old = time.time() - 91 * 60
            os.utime(flag0, (old, old))
            check(f"I5 {name}: a 91-min-old flag " + ("no longer keeps it up (FLAG_MAX_MIN=90)" if name == "live"
                                                       else "still keeps it up (no age limit)"),
                  run_check(sc) == (name == "live"))
            flag0.unlink()

        class Hooked(World):   # every case's okc_dev becomes the one the real checks look at
            def __init__(self, r):
                super().__init__(r)
                cur["okc"] = self.okc
        globals()["World"] = Hooked
        c1_refuse_existing(root)
        c2_normal_life(root, run_check, live, creation)
        c3_symlink_swap(root)
        c4_replaced_by_other(root)
        c5_two_guards(root)
        c6_release_failures(root)
        c7_write_failures(root)
        c8_kill_at_every_step(root)
        c9_refresher_outliving(root, run_check, live, creation)
        c10_lock(root)
    if IMPL == "v7":
        c11_sources()
    n = sum(RESULTS)
    print(f"M0E_IDLE_GUARD_TESTS {n}/{len(RESULTS)} OK ({IMPL})")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
