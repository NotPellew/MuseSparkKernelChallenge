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

v8 adds decision D (Yannic, 2026-11-08, AskUserQuestion): "Before the guard starts, delete the flag only if it is a
regular file last modified before the VM's current boot, so no process alive now can own it, and log that. In every
other case it still refuses, as now." Its cases (D1-D10) take their expected outcomes from that text and T3's spec. Every
case runs against a fake /proc/stat (IDLE_GUARD_PROC_STAT) whose btime is one day ago unless the case sets its own.

v9 (Sol's v8 review, findings 1 and 2) adds E1-E10 and S1a: every move, put-back and delete step of D, with entries
planted at the private names, the flag path swapped, the put-back target taken, renameat2 unavailable and a SIGKILL at each
new step. Expected outcomes from the contract: nothing the job did not create is ever overwritten, replaced or deleted;
anything unexpected refuses. M0E_GUARD_IMPL=v8 runs the cases against v8's sealed guard (the D interface); v7 against v7's
(serving/m0e_20261105_v7/box/idle_guard.py, the same interface; the fail-first table for D); M0E_GUARD_IMPL=v6 against v6's (serving/m0e_20261105_v6/box/idle_guard.sh) through
an adapter (start RES UNTIL JOB -> start RES UNTIL; release RES -> release). Cases that need the newer interface (the
record, the kill / pause hooks) are reported N/A there.
  python3 -I -B serving/m0e_20261105_v9/tests/test_idle_guard.py   -> tests/out/test_idle_guard.log"""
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
IMPL = os.environ.get("M0E_GUARD_IMPL", "v9")
GUARD = {"v7": REPO / "serving/m0e_20261105_v7/box/idle_guard.py",
         "v8": REPO / "serving/m0e_20261105_v8/box/idle_guard.py"}.get(IMPL, M0E / "box/idle_guard.py")
V6_GUARD = REPO / "serving/m0e_20261105_v6/box/idle_guard.sh"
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
        self.stat = self.d / "proc_stat"
        self.set_btime(int(time.time()) - 86400)     # v8: a fake /proc/stat, this "boot" one day ago
        self.env = {**os.environ, "IDLE_FLAG": str(self.flag), "IDLE_GUARD_EVERY": str(EVERY), "IDLE_GUARD_CHECK": str(CHECK),
                    "IDLE_GUARD_LOCK_WAIT": "3", "IDLE_GUARD_GRACE": "3600", "IDLE_GUARD_RETRY": "3600",
                    "IDLE_GUARD_PROC_STAT": str(self.stat)}

    def set_btime(self, bt):
        self.btime = bt
        self.stat.write_text(f"cpu  1 2 3 4\nintr 5\nctxt 6\nbtime {bt}\nprocesses 7\n")

    def run(self, *args, env=None, timeout=30):
        if IMPL == "v6":
            a = list(args)
            if a[0] == "start":
                a = a[:3]                         # v6: start RESULTS UNTIL
            elif a[0] == "release":
                a = ["release"]                   # v6: release (no RESULTS)
            cmd = ["bash", str(V6_GUARD), *map(str, a)]
        else:
            cmd = [sys.executable, "-I", "-B", str(GUARD), *map(str, args)]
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
    # v8: "regular file 3 days old" (older than the boot) is decision D's case D1 now; the old-but-this-boot case stays here
    for kind in ("regular file", "regular file 2 h old (this boot)", "symlink to a file", "dangling symlink", "directory", "FIFO"):
        w = World(root)
        tgt = w.d / "target"
        tgt.write_text("sentinel")
        old = time.time() - 7200
        os.utime(tgt, (old, old))
        if kind.startswith("regular"):
            w.flag.write_text("someone else's")
            if "2 h old" in kind:
                os.utime(w.flag, (time.time() - 2 * 3600,) * 2)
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
        (lambda p: [sys.executable, "-I", "-B", str(GUARD), "start", str(p), str(int(time.time()) + 600), str(w.job.pid)])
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


def c12_decision_d(root, run_check, live, creation):
    """Decision D (v8). Expected outcomes from its text and T3's spec: only a REGULAR file whose mtime is strictly earlier
    than the current boot (btime) is deleted, inode-bound and logged, and the start then proceeds; everything else at the
    path still refuses exactly as v7: a file of this boot, a symlink, a directory, a FIFO, an unreadable btime, a swap
    between the check and the unlink."""
    new_iface = IMPL in ("v7", "v8", "v9")

    def stale(w, age=3 * 86400, text="left by an earlier boot"):
        w.flag.write_text(text)
        t = time.time() - age
        os.utime(w.flag, (t, t))
        return os.lstat(w.flag)

    def leftovers(w):
        return sorted(p.name for p in w.okc.iterdir() if ".m0e8-stale-" in p.name or ".m0e9-q-" in p.name)

    # D1: a stale regular file is deleted, logged, then the start proceeds (a new flag of its own)
    w = World(root)
    st0 = stale(w)
    r = w.start()
    st1 = os.lstat(w.flag) if w.ino() else None
    log = None
    try:
        log = json.loads((w.res / "idle_guard_stale.json").read_text())
    except (OSError, ValueError):
        pass
    ok = r.returncode == 0 and st1 is not None and stat.S_ISREG(st1.st_mode) and st1.st_ino != st0.st_ino \
        and leftovers(w) == [] and log is not None and log.get("ino") == st0.st_ino and log.get("path") == str(w.flag) \
        and log.get("btime") == w.btime and abs(log.get("mtime", 0) - st0.st_mtime) < 1e-3 and "deleted_utc" in log \
        and "stale flag removed" in r.stdout and (new_iface and record(w) and record(w)["ino"] == st1.st_ino)
    check("D1 a regular file last modified 3 days ago (before this boot's btime): deleted, logged (path, inode, mtime, btime, "
          "UTC) in idle_guard_stale.json and as a plain line, then the start proceeds with a new flag of its own",
          ok, (r.returncode, log, r.stdout.strip()[-200:], r.stderr.strip()[-200:]))
    check("D1b with that new flag both real checks keep the box up", ok and not run_check(live) and not run_check(creation))
    w.release()
    w.close()
    # D2: a regular file modified after btime (this boot) is refused and untouched; the boundary mtime == btime too
    for name, age_after_boot in (("modified 1 h after this boot", 3600), ("modified exactly at btime (not strictly earlier)", 0)):
        w = World(root)
        w.flag.write_text("this boot's")
        t = w.btime + age_after_boot
        os.utime(w.flag, (t, t))
        st0 = os.lstat(w.flag)
        r = w.start()
        st1 = os.lstat(w.flag)
        check(f"D2 a regular file {name}: refused, untouched (inode, mtime, bytes), nothing written, nothing moved aside",
              r.returncode != 0 and (st1.st_ino, st1.st_mtime_ns) == (st0.st_ino, st0.st_mtime_ns)
              and w.flag.read_text() == "this boot's" and list(w.res.iterdir()) == [] and leftovers(w) == [],
              (r.returncode, r.stderr.strip()[-160:]))
        w.close()
    # D3-D5: a symlink, a directory, a FIFO, each with an mtime older than the boot: refused, untouched
    for name in ("symlink (to an old regular file)", "directory", "FIFO"):
        w = World(root)
        old = time.time() - 3 * 86400
        if name.startswith("symlink"):
            tgt = w.d / "target"
            tgt.write_text("keep")
            os.utime(tgt, (old, old))
            w.flag.symlink_to(tgt)
            os.utime(w.flag, (old, old), follow_symlinks=False)
        elif name == "directory":
            w.flag.mkdir()
            os.utime(w.flag, (old, old))
        else:
            os.mkfifo(w.flag)
            os.utime(w.flag, (old, old))
        st0 = os.lstat(w.flag)
        r = w.start()
        st1 = os.lstat(w.flag)
        tgt_ok = not name.startswith("symlink") or ((w.d / "target").read_text() == "keep" and abs((w.d / "target").stat().st_mtime - old) < 1)
        label = {"directory": "D4", "FIFO": "D5"}.get(name, "D3")
        check(f"{label} a {name} older than the boot: refused, the entry (and a link's target) untouched, nothing written",
              r.returncode != 0 and (st1.st_ino, st1.st_mode, st1.st_mtime_ns) == (st0.st_ino, st0.st_mode, st0.st_mtime_ns)
              and tgt_ok and list(w.res.iterdir()) == [] and leftovers(w) == [], (r.returncode, r.stderr.strip()[-160:]))
        w.close()
    # D6: btime unreadable, missing, or malformed, with a stale regular file present: refused, the file left
    for name, content in (("the stat file missing", None), ("no btime line", "cpu  1 2 3\nprocesses 7\n"),
                          ("a malformed btime", "btime 17a9\n"), ("two btime lines", "btime 1\nbtime 2\n")):
        w = World(root)
        st0 = stale(w)
        if content is None:
            w.stat.unlink()
        else:
            w.stat.write_text(content)
        r = w.start()
        st1 = os.lstat(w.flag)
        check(f"D6 btime unreadable ({name}) beside a stale regular file: refused, the file left untouched",
              r.returncode != 0 and (st1.st_ino, st1.st_mtime_ns) == (st0.st_ino, st0.st_mtime_ns) and list(w.res.iterdir()) == []
              and leftovers(w) == [], (r.returncode, r.stderr.strip()[-160:]))
        w.close()
    # D7: the path changes between the check and the unlink: no deletion, the newcomer is put back, refused
    if IMPL not in ("v8", "v9"):
        na("D7 a swap between the check and the unlink (three variants)", "needs v8's pause hook")
    else:
        for name in ("a new regular file (another inode)", "a symlink", "the same inode touched to this boot"):
            w = World(root)
            st0 = stale(w)
            paused, cont = w.d / "paused", w.d / "continue"
            env = {"IDLE_GUARD_TEST_PAUSE_AT": "stale_checked", "IDLE_GUARD_TEST_PAUSED": str(paused),
                   "IDLE_GUARD_TEST_CONTINUE": str(cont)}
            cmd = [sys.executable, "-I", "-B", str(GUARD), "start", str(w.res), str(int(time.time()) + 600), str(w.job.pid)]
            if IMPL == "v9":   # v9's hook names its markers <file>.<step>
                paused, cont = Path(str(paused) + ".stale_checked"), Path(str(cont) + ".stale_checked")
            p = subprocess.Popen(cmd, env={**w.env, **env}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            got = wait_until(paused.exists, 10)
            if name.startswith("a new regular"):
                os.unlink(w.flag)
                w.flag.write_text("a newcomer")
            elif name == "a symlink":
                os.unlink(w.flag)
                (w.d / "target").write_text("keep")
                w.flag.symlink_to(w.d / "target")
            else:
                os.utime(w.flag)                 # touched now: this boot
            want = os.lstat(w.flag)
            cont.touch()
            out, err = p.communicate(timeout=30)
            st1 = os.lstat(w.flag) if os.path.lexists(w.flag) else None
            check(f"D7 swap between the check and the unlink ({name}): nothing deleted, the entry at the path is the one "
                  "put there (same inode and type), nothing moved aside is left, the start refuses",
                  got and p.returncode == 1 and st1 is not None and (st1.st_ino, stat.S_IFMT(st1.st_mode)) ==
                  (want.st_ino, stat.S_IFMT(want.st_mode)) and leftovers(w) == [] and not (w.res / "idle_guard_stale.json").exists()
                  and not (w.res / "idle_guard.json").exists(), (p.returncode, err.strip()[-200:]))
            w.close()
    # D8: killed between moving the stale file aside and unlinking it: the stale file stays under its quarantine name (the
    # idle check never reads that name); the flag path is free; the next start proceeds
    if IMPL not in ("v8", "v9"):
        na("D8 killed after the stale file was moved aside", "needs v8's step hook")
    else:
        w = World(root)
        stale(w)
        r = w.start(env={"IDLE_GUARD_TEST_KILL_AT": "stale_renamed" if IMPL == "v8" else "stale_moved"})
        left = leftovers(w)
        r2 = w.start()
        check("D8 killed after the stale file was moved aside: the flag path is free, the stale file stays under its "
              "quarantine name (litter the idle check ignores), and the next start proceeds",
              r.returncode == -9 and len(left) == 1 and r2.returncode == 0 and w.ino() is not None, (r.returncode, left, r2.returncode))
        w.release()
        w.close()
    # D9: the stale flag is removed but its log cannot be written: the start refuses (and says so); no flag of ours
    if IMPL not in ("v8", "v9"):
        na("D9 the stale log cannot be written", "v8's log")
    else:
        w = World(root)
        stale(w)
        (w.res / "idle_guard_stale.json.tmp").symlink_to("/dev/full")
        r = w.start()
        check("D9 the stale flag is removed but its log cannot be written: start refuses (exit 1) and says so; no flag, "
              "record or refresher of ours", r.returncode == 1 and w.ino() is None and not (w.res / "idle_guard.json").exists()
              and procs_with_flag(w.flag) == [] and "could not be written" in r.stderr, r.stderr.strip()[-200:])
        w.close()
    # D10: no flag at all and an unreadable btime: btime is not needed, the start proceeds as v7
    w = World(root)
    w.stat.unlink()
    r = w.start()
    check("D10 control: no flag and an unreadable btime: the start proceeds as v7 (btime is read only beside a regular file)",
          r.returncode == 0 and w.ino() is not None and not (w.res / "idle_guard_stale.json").exists(), r.stderr.strip()[-160:])
    w.release()
    w.close()


def c13_no_replace(root):
    """v9 (Sol's v8 review, findings 1 and 2): decision D's move, put-back and delete. Contract (decision A, T3's fix
    direction): no step overwrites or replaces an existing entry; nothing is deleted except the guard's own private name
    whose inode it verified after the move; anything unexpected leaves the entry, reports it and refuses. Writer
    assumption, stated: nothing writes inside the guard's freshly created private directory (E8 shows what happens if
    something does: detected and reported, not prevented)."""
    if IMPL != "v9":
        na("E1-E10, S1a no-replace moves, put-back and delete", "v9's private directory, renameat2 and step hooks")
        return

    def stale(w, text="left by an earlier boot"):
        w.flag.write_text(text)
        t = time.time() - 3 * 86400
        os.utime(w.flag, (t, t))
        return os.lstat(w.flag)

    def qdirs(w):
        return sorted(p for p in w.okc.iterdir() if ".m0e9-q-" in p.name)

    def paused_start(w, at, extra=None):
        """Start the guard pausing at the step(s) `at` (comma-separated); returns (process, paused-at-the-first, continue
        marker of the first step). Further steps: wait for <w.d>/paused.<step>, release with <w.d>/continue.<step>."""
        paused, cont = w.d / "paused", w.d / "continue"
        env = {**w.env, "IDLE_GUARD_TEST_PAUSE_AT": at, "IDLE_GUARD_TEST_PAUSED": str(paused),
               "IDLE_GUARD_TEST_CONTINUE": str(cont), **(extra or {})}
        cmd = [sys.executable, "-I", "-B", str(GUARD), "start", str(w.res), str(int(time.time()) + 600), str(w.job.pid)]
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        first = at.split(",")[0]
        got = wait_until(Path(f"{paused}.{first}").exists, 10)
        return p, got, Path(f"{cont}.{first}")

    # E1 (Sol 1a, inside the private namespace): the private slot is occupied before the move
    w = World(root)
    st0 = stale(w)
    p, got, cont = paused_start(w, "stale_qdir")
    q = qdirs(w)
    planted = q[0] / "stale"
    planted.write_text("planted")
    pino = os.lstat(planted).st_ino
    cont.touch()
    out, err = p.communicate(timeout=30)
    check("E1 the private slot is occupied before the move: renameat2(RENAME_NOREPLACE) refuses; the flag and the planted "
          "entry are both untouched (inode, bytes); start refuses", got and p.returncode == 1 and os.lstat(w.flag).st_ino == st0.st_ino
          and planted.read_text() == "planted" and os.lstat(planted).st_ino == pino and not (w.res / "idle_guard.json").exists(),
          (p.returncode, err.strip()[-200:]))
    w.close()
    # E2 (Sol 1b, the shared path): a regular newcomer replaces the flag path before the move: it is moved, fails the
    # inode check and is put back without replacing anything; nothing is deleted
    w = World(root)
    stale(w)
    p, got, cont = paused_start(w, "stale_qdir")
    os.unlink(w.flag)
    w.flag.write_text("a newcomer")
    nfd = os.open(w.flag, os.O_RDONLY)
    nino = os.fstat(nfd).st_ino
    cont.touch()
    out, err = p.communicate(timeout=30)
    check("E2 a regular newcomer at the flag path before the move: it is moved, fails the check, and is put back (same inode, "
          "bytes, link count 1); nothing deleted; no private directory left; start refuses",
          got and p.returncode == 1 and os.lstat(w.flag).st_ino == nino and w.flag.read_text() == "a newcomer"
          and os.fstat(nfd).st_nlink == 1 and qdirs(w) == [], (p.returncode, err.strip()[-200:]))
    os.close(nfd)
    w.close()
    # E3 (Sol 2): a directory replaces the flag before the move; another empty directory appears at the path before the
    # put-back: the put-back must not replace it; both directories survive
    w = World(root)
    stale(w)
    p, got, cont = paused_start(w, "stale_checked,stale_putback")
    os.unlink(w.flag)
    w.flag.mkdir()
    moved_ino = os.lstat(w.flag).st_ino
    cont.touch()
    got2 = wait_until((w.d / "paused.stale_putback").exists, 10)
    w.flag.mkdir()                                   # the newcomer, after the move and before the put-back
    newcomer_ino = os.lstat(w.flag).st_ino
    hold = os.open(w.flag, os.O_RDONLY | os.O_DIRECTORY)
    (w.d / "continue.stale_putback").touch()
    out, err = p.communicate(timeout=30)
    q = qdirs(w)
    inside = list(q[0].iterdir()) if q else []
    check("E3 (Sol 2) a directory replaces the flag before the move and another directory appears at the path before the "
          "put-back: nothing is replaced; the newcomer stays at the path (same inode, still linked), the moved directory stays "
          "in the private directory (same inode), reported; start refuses", got and got2 and p.returncode == 1
          and os.lstat(w.flag).st_ino == newcomer_ino and os.fstat(hold).st_nlink >= 2 and len(inside) == 1
          and os.lstat(inside[0]).st_ino == moved_ino and "LEFT at" in err,
          (p.returncode, [x.name for x in inside], err.strip()[-220:]))
    os.close(hold)
    w.close()
    # E4 the same directory swap with the path free at the put-back: the directory goes back (same inode)
    w = World(root)
    stale(w)
    p, got, cont = paused_start(w, "stale_checked")
    os.unlink(w.flag)
    w.flag.mkdir()
    dino = os.lstat(w.flag).st_ino
    cont.touch()
    out, err = p.communicate(timeout=30)
    check("E4 a directory replaces the flag before the move, the path is free at the put-back: it goes back (same inode); "
          "nothing deleted; no private directory left; start refuses", got and p.returncode == 1 and os.lstat(w.flag).st_ino == dino
          and stat.S_ISDIR(os.lstat(w.flag).st_mode) and qdirs(w) == [], (p.returncode, err.strip()[-200:]))
    w.close()
    # E5 the stale flag disappears before the move: the move fails, nothing is created at the path, start refuses
    w = World(root)
    stale(w)
    p, got, cont = paused_start(w, "stale_qdir")
    os.unlink(w.flag)
    cont.touch()
    out, err = p.communicate(timeout=30)
    check("E5 the flag disappears before the move: renameat2 fails, nothing is created, no private directory left; start "
          "refuses", got and p.returncode == 1 and not os.path.lexists(w.flag) and qdirs(w) == [], (p.returncode, err.strip()[-160:]))
    w.close()
    # E6 the flag's own inode is touched (this boot) between the check and the move: moved, fails the re-check, put back
    w = World(root)
    st0 = stale(w)
    p, got, cont = paused_start(w, "stale_qdir")
    os.utime(w.flag)
    cont.touch()
    out, err = p.communicate(timeout=30)
    check("E6 the flag touched to this boot between the check and the move: put back (same inode), nothing deleted; start "
          "refuses", got and p.returncode == 1 and os.lstat(w.flag).st_ino == st0.st_ino and qdirs(w) == [],
          (p.returncode, err.strip()[-160:]))
    w.close()
    # E7 renameat2(RENAME_NOREPLACE) unavailable: no move at all, no replacing fallback; start refuses
    w = World(root)
    st0 = stale(w)
    r = w.start(env={"IDLE_GUARD_TEST_NO_RENAMEAT2": "1"})
    check("E7 renameat2 unavailable (as on a kernel or filesystem without RENAME_NOREPLACE): nothing moved, the flag left "
          "(same inode), no private directory left; start refuses", r.returncode == 1 and os.lstat(w.flag).st_ino == st0.st_ino
          and qdirs(w) == [] and "without replacing" in r.stderr, r.stderr.strip()[-200:])
    w.close()
    # E8 (Sol 1b, moved inside the private namespace): the private slot's entry replaced after the verification and before
    # the unlink. A name-based unlink cannot be bound to an inode; this is outside the stated writer assumption (nothing
    # writes inside the guard's fresh private directory). Shown, not counted: residual R12.
    w = World(root)
    stale(w)
    p, got, cont = paused_start(w, "stale_verified")
    q = qdirs(w)
    slot = q[0] / "stale"
    os.unlink(slot)
    slot.write_text("planted after the check")
    vfd = os.open(slot, os.O_RDONLY)
    cont.touch()
    out, err = p.communicate(timeout=30)
    print(f"RESIDUAL R12 shown (not a pass, not a fail): an entry planted in the guard's private slot between its check and "
          f"its unlink is deleted: guard rc {p.returncode}, planted entry's link count after {os.fstat(vfd).st_nlink}, "
          f"paused {got}", flush=True)
    os.close(vfd)
    w.release()
    w.close()
    # E9 SIGKILL at each new step: what is left, and that the next start recovers
    for at, want_flag, want_inside in (("stale_qdir", True, 0), ("stale_moved", False, 1), ("stale_verified", False, 1),
                                       ("stale_unlinked", False, 0)):
        w = World(root)
        st0 = stale(w)
        r = w.start(env={"IDLE_GUARD_TEST_KILL_AT": at})
        q = qdirs(w)
        inside = len(list(q[0].iterdir())) if q else -1
        has_flag = os.path.lexists(w.flag) and os.lstat(w.flag).st_ino == st0.st_ino
        r2 = w.start()
        check(f"E9 killed at '{at}': the flag {'still at' if want_flag else 'gone from'} its path, one private directory left "
              f"holding {want_inside} entr{'y' if want_inside == 1 else 'ies'} (litter no idle check reads); the next start "
              "proceeds", r.returncode == -9 and has_flag == want_flag and len(q) == 1 and inside == want_inside
              and r2.returncode == 0 and w.ino() is not None, (r.returncode, has_flag, len(q), inside, r2.returncode))
        w.release()
        w.close()
    # E10 a clean stale deletion leaves no private directory and logs it
    w = World(root)
    st0 = stale(w)
    r = w.start()
    log = json.loads((w.res / "idle_guard_stale.json").read_text()) if (w.res / "idle_guard_stale.json").exists() else {}
    check("E10 a clean stale deletion: logged with its private directory and the no-replace move; no private directory left",
          r.returncode == 0 and qdirs(w) == [] and log.get("ino") == st0.st_ino and log.get("private_dir_left") is None
          and log.get("move") == "renameat2(RENAME_NOREPLACE)", (r.returncode, log))
    w.release()
    w.close()
    # S1a (Sol 1a, in process, at the syscall boundary): an entry appears at the private directory's name between the
    # name's choice and its mkdir: mkdir is exclusive, so the guard refuses and the entry is untouched
    import importlib.util
    import unittest.mock
    w = World(root)
    st0 = stale(w)
    spec = importlib.util.spec_from_file_location("guard_inproc", GUARD)
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    G.FLAG, G.PROC_STAT = str(w.flag), str(w.stat)
    real_mkdir = os.mkdir
    victim = {}

    def mkdir_after_plant(name, mode=0o777, *, dir_fd=None):
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644, dir_fd=dir_fd)
        os.write(fd, b"another owner")
        victim["fd"] = os.open(name, os.O_RDONLY, dir_fd=dir_fd)
        os.close(fd)
        victim["name"] = name
        return real_mkdir(name, mode, dir_fd=dir_fd)
    lk = G.lock()
    try:
        with unittest.mock.patch.object(G.os, "mkdir", mkdir_after_plant):
            why = G.stale_flag(str(w.res), lk)
    finally:
        os.close(lk)
    vpath = w.okc / victim.get("name", "?")
    check("S1a (Sol 1a) another owner's file appears at the private directory's name before mkdir: mkdir is exclusive, the "
          "guard refuses, that file keeps its bytes and its link; the flag is untouched",
          why is not None and "could not be created" in why and os.fstat(victim["fd"]).st_nlink == 1
          and vpath.read_text() == "another owner" and os.lstat(w.flag).st_ino == st0.st_ino, why)
    os.close(victim["fd"])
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
    st = g[g.index("def start("):g.index("def stop_refresher(")]
    sf = g[g.index("def stale_flag("):g.index("def start(")]
    check("S5 idle_guard.py: decision D runs in start, under the lock (after step 'locked'), before v7's refusal lstat; boot "
          "time from /proc/stat btime; v9: every move of D is renameat2(RENAME_NOREPLACE) (no os.rename, os.link or "
          "os.replace in D), the only unlink is the private slot after its fd-verified check, never the flag path",
          st.index('step("locked")') < st.index("why = stale_flag(res, lk)") < st.index("st = os.lstat(FLAG)")
          and 'PROC_STAT = os.environ.get("IDLE_GUARD_PROC_STAT", "/proc/stat")' in g and "btime " in g
          and 'rename_noreplace(pfd, base, qfd, "stale")' in sf and 'rename_noreplace(qfd, "stale", pfd, base)' in sf
          and sf.count("os.unlink(") == 1 and 'os.unlink("stale", dir_fd=qfd)' in sf and "os.rename(" not in sf
          and "os.link(" not in sf and "os.replace(" not in sf and "RENAME_NOREPLACE = 1" in g)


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
        c12_decision_d(root, run_check, live, creation)
        c13_no_replace(root)
    if IMPL == "v9":
        c11_sources()
    n = sum(RESULTS)
    print(f"M0E_IDLE_GUARD_TESTS {n}/{len(RESULTS)} OK ({IMPL})")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
