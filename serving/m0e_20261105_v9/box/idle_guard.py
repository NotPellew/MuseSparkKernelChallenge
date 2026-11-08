#!/usr/bin/env python3
"""Keep the box's own idle auto-shutdown away while the M0e v9 job runs (standard library only). v7: the MINIMAL guard
(Yannic, 2026-11-08, AskUserQuestion, decision A): refuse if any flag already exists; create its own regular file;
refresh it while the job runs; delete it at the end; no owner, state or releaser machinery. v8 (Yannic, 2026-11-08,
AskUserQuestion, decision D): "Before the guard starts, delete the flag only if it is a regular file last modified before
the VM's current boot, so no process alive now can own it, and log that. In every other case it still refuses, as now."

Why a flag at all: the box's check (/usr/local/sbin/okc-idle-check, every 5 min) powers the VM off after IDLE_MIN idle
minutes (GRACE_MIN after boot) unless ~/okc_dev/NO_IDLE_SHUTDOWN exists (the live yaml version honours it only while its
mtime is < 90 min old; the creation-time version at any age), a ~/okc_dev/jobs/*/state says queued/running, a GPU compute
process exists at that instant, or a tty login exists. It never reads run.lock. This job has GPU-free gaps of minutes.
Sources: h200/h100_cloud_init.yaml (IDLE_MIN=20 GRACE_MIN=15 FLAG_MAX_MIN=90; NOTES.md:699) and the VM's creation-time
user data (IDLE_MIN=45 GRACE_MIN=60, no age limit; h200/results/rintv4_p7_i4obsv4_20261101T174647Z_control/).

  python3 -I idle_guard.py start RESULTS UNTIL_EPOCH JOB_PID   the launcher, right after its results dir exists
  python3 -I idle_guard.py stop RESULTS                        the launcher's cleanup / early EXIT: stop the refresher only
  python3 -I idle_guard.py release RESULTS                     the operator session, after its final fetch: delete the flag

start: under one lock (flock on the flag's directory; every start and release takes it), first decision D: a REGULAR
  file at the flag path whose mtime is strictly earlier than this boot (/proc/stat btime) is deleted: v9 moves it with
  renameat2(RENAME_NOREPLACE) into a fresh private directory, verifies the moved inode through a held fd, and only then
  unlinks that private slot; nothing is ever overwritten or replaced, a mismatch is put back with RENAME_NOREPLACE or left
  in the private directory, reported, and start refuses (stale_flag's docstring).
  The deletion is logged (RESULTS/idle_guard_stale.json and a plain line in idle_guard.log). Then, as v7: refuse if the
  flag path exists in ANY form (lstat: a file of this boot, symlink, directory, FIFO, device), before anything is written. Create the flag with
  O_CREAT|O_EXCL|O_NOFOLLOW (never through a link, never over an existing entry) and record its (st_dev, st_ino) in
  RESULTS/idle_guard.json. Fork the refresher, record its pid and start time in RESULTS/idle_guard.pid. Any failure after
  the create removes the flag again (only while it is still that inode) and refuses.
refresher: holds an fd of the flag. Every IDLE_GUARD_EVERY s (120) it touches the flag through that fd (futimens: only that
  inode, never a path), and only while the path is still that same regular-file inode (lstat). It exits at UNTIL_EPOCH,
  when JOB_PID (with its start time) is gone, when the path is not its inode any more, or on SIGTERM. It never creates,
  deletes or follows anything.
stop: stops the refresher (identity-bound by pid and start time: TERM, then KILL). The flag stays, fresh, for the
  session's fetch: removing it here would let the next 5-min check power the box off during that fetch (the check counts
  idle time from boot, and the job runs for more than IDLE_MIN).
release: under the lock: stop the refresher, then delete the flag only if the path is still the recorded inode.

Exit codes: 0 done; 1 refused or failed (the message says what is left); 3 (release) the path holds something that is
not this job's flag, left untouched. Residual cases and their fallbacks: PREREG_m0e.md section 1.
IDLE_FLAG, IDLE_GUARD_EVERY, IDLE_GUARD_CHECK, IDLE_GUARD_LOCK_WAIT, IDLE_GUARD_PROC_STAT and IDLE_GUARD_TEST_* exist for
tests/test_idle_guard.py only; the launcher sets none of them.
"""
import errno
import fcntl
import json
import os
import signal
import stat
import sys
import time

FLAG = os.environ.get("IDLE_FLAG", "/home/okc/okc_dev/NO_IDLE_SHUTDOWN")
EVERY = float(os.environ.get("IDLE_GUARD_EVERY", "120"))       # refresh period (the yaml check honours < 90 min)
CHECK = float(os.environ.get("IDLE_GUARD_CHECK", "5"))         # how often the refresher looks at its job and its clock
LOCK_WAIT = float(os.environ.get("IDLE_GUARD_LOCK_WAIT", "10"))
PROC_STAT = os.environ.get("IDLE_GUARD_PROC_STAT", "/proc/stat")   # decision D's boot time (tests point it at a fake)
RECORD, PIDFILE, STALE = "idle_guard.json", "idle_guard.pid", "idle_guard_stale.json"


def say(msg, err=False):
    print("IDLE_GUARD " + msg, file=sys.stderr if err else sys.stdout, flush=True)


def step(name):
    """Tests only: SIGKILL this process at a named step (tests/test_idle_guard.py, 'kill at every step'), or pause there
    until the test lets it go on (IDLE_GUARD_TEST_PAUSE_AT, a marker file, at most 20 s)."""
    if os.environ.get("IDLE_GUARD_TEST_KILL_AT") == name:
        os.kill(os.getpid(), signal.SIGKILL)
    if name in os.environ.get("IDLE_GUARD_TEST_PAUSE_AT", "").split(","):   # v9: several steps; markers <file>.<step>
        open(os.environ["IDLE_GUARD_TEST_PAUSED"] + "." + name, "w").close()
        end = time.monotonic() + 20
        while not os.path.exists(os.environ["IDLE_GUARD_TEST_CONTINUE"] + "." + name) and time.monotonic() < end:
            time.sleep(0.02)


def utc(t=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def proc_start(pid):
    """Field 22 of /proc/<pid>/stat (start time in clock ticks), or None if there is no such process."""
    try:
        with open("/proc/%d/stat" % pid) as fh:
            s = fh.read()
    except OSError:
        return None
    rest = s.rsplit(") ", 1)[-1].split()
    return rest[19] if len(rest) > 19 and rest[0] != "Z" else None


def lock():
    """flock on the flag's directory (no extra file is created). Every start and release holds it, so two guards never
    interleave their check-and-create or check-and-delete. Returns the fd, or None if it could not be had in time."""
    parent = os.path.dirname(FLAG) or "."
    try:
        os.makedirs(parent, exist_ok=True)
        fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as exc:
        say("cannot open the flag's directory %s: %s" % (parent, exc), err=True)
        return None
    end = time.monotonic() + LOCK_WAIT
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except OSError as exc:
            if exc.errno not in (errno.EAGAIN, errno.EACCES) or time.monotonic() >= end:
                os.close(fd)
                say("the guard lock on %s was not free within %.0f s: %s" % (parent, LOCK_WAIT, exc), err=True)
                return None
            time.sleep(0.05)


def ours(dev, ino):
    """True only if the flag path is, right now, the regular file (dev, ino); never follows a link."""
    try:
        st = os.lstat(FLAG)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and (st.st_dev, st.st_ino) == (dev, ino)


def remove_if_ours(dev, ino):
    """Delete the flag only if it is still (dev, ino). (True, why) when nothing of ours is left at the path."""
    try:
        st = os.lstat(FLAG)
    except FileNotFoundError:
        return True, "already absent"
    except OSError as exc:
        return False, "lstat failed: %s" % exc
    if not (stat.S_ISREG(st.st_mode) and (st.st_dev, st.st_ino) == (dev, ino)):
        return None, "the path holds something else (mode %o, inode %d), not this job's flag (inode %d): left untouched" % (
            st.st_mode, st.st_ino, ino)
    try:
        os.unlink(FLAG)
    except OSError as exc:
        return False, "unlink failed: %s" % exc
    try:
        os.lstat(FLAG)
    except FileNotFoundError:
        return True, "removed"
    except OSError as exc:
        return False, "removal not verified: %s" % exc
    return False, "the path exists again after the unlink"


def write_atomic(path, text):
    tmp = path + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o644)
    try:
        os.write(fd, text.encode())
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)


def refresher(fd, dev, ino, until, job_pid, job_start):
    """The forked child. Touches only its own inode, only while the path is still that inode; never creates or deletes."""
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    null = os.open(os.devnull, os.O_RDWR)
    for k in (0, 1, 2):
        os.dup2(null, k)
    os.closerange(3, fd)            # nothing of the launcher's (run.lock, pipes, the guard lock) is held by the refresher
    os.closerange(fd + 1, 65536)
    nxt = time.monotonic() + EVERY
    while True:
        if time.time() >= until or proc_start(job_pid) != job_start:
            os._exit(0)
        if time.monotonic() >= nxt:
            if not ours(dev, ino):
                os._exit(0)
            try:
                os.utime(fd)        # futimens on the inode this process holds: never a path, never a link target
            except OSError:
                pass                # a failed touch only lets the flag age; the checks above still end this process
            nxt += EVERY
        time.sleep(max(0.05, min(CHECK, nxt - time.monotonic(), until - time.time())))


def boot_time():
    """The current boot's wall-clock time in whole seconds: the kernel's btime line of /proc/stat (it is the realtime clock
    minus the time since boot, so it follows any clock correction made since; floored to the second). None if unreadable."""
    try:
        with open(PROC_STAT) as fh:
            rows = [ln.split() for ln in fh if ln.startswith("btime ")]
        if len(rows) == 1 and len(rows[0]) == 2 and rows[0][1].isdigit() and int(rows[0][1]) > 0:
            return int(rows[0][1])
    except OSError:
        pass
    return None


RENAME_NOREPLACE = 1      # <linux/fs.h>: renameat2 fails with EEXIST instead of replacing the destination


def rename_noreplace(olddirfd, old, newdirfd, new):
    """v9: renameat2(olddirfd, old, newdirfd, new, RENAME_NOREPLACE). The kernel looks up and renames under the directories'
    locks in one operation, so it either moves the entry or fails with EEXIST: it never replaces anything at `new`, and it
    never follows a symlink at `old`. A kernel or filesystem without the flag fails (ENOSYS / EINVAL) and moves nothing;
    there is no replacing fallback. Raises OSError."""
    import ctypes
    import platform
    if os.environ.get("IDLE_GUARD_TEST_NO_RENAMEAT2") == "1":   # tests only: as on a kernel or filesystem without the flag
        raise OSError(errno.ENOSYS, "renameat2 unavailable (test)")
    libc = ctypes.CDLL(None, use_errno=True)
    fn = getattr(libc, "renameat2", None)                        # glibc >= 2.28
    if fn is not None:
        fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
        r = fn(olddirfd, os.fsencode(old), newdirfd, os.fsencode(new), RENAME_NOREPLACE)
    else:
        nr = {"x86_64": 316, "aarch64": 276}.get(platform.machine())   # SYS_renameat2
        if nr is None:
            raise OSError(errno.ENOSYS, "renameat2 is not available on %s" % platform.machine())
        libc.syscall.restype = ctypes.c_long
        r = libc.syscall(ctypes.c_long(nr), ctypes.c_int(olddirfd), ctypes.c_char_p(os.fsencode(old)), ctypes.c_int(newdirfd),
                         ctypes.c_char_p(os.fsencode(new)), ctypes.c_uint(RENAME_NOREPLACE))
    if r != 0:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))


def remove_private_dir(pfd, qname, qfd):
    """Remove the guard's own private directory: only if the name still holds the inode it created, and only if empty
    (rmdir never removes a non-empty directory). A description, or None when it is gone."""
    try:
        if os.stat(qname, dir_fd=pfd, follow_symlinks=False).st_ino != os.fstat(qfd).st_ino:
            return "the private directory name %s holds another entry now: left" % qname
        os.rmdir(qname, dir_fd=pfd)
        return None
    except OSError as exc:
        return "the private directory %s is left (%s)" % (qname, exc)


def stale_flag(res, pfd):
    """Decision D, under the lock (pfd: the flag's directory, held open and locked) and before v7's refusal. Returns None to
    go on (nothing there, or a stale flag removed and logged) or a refusal message. v9 (Sol's v8 review, findings 1 and 2):
    no step overwrites or replaces an entry, and nothing is deleted but a private name whose inode was verified after the
    move.
      1. lstat the flag (relative to pfd): only a regular file with mtime strictly before btime goes on.
      2. mkdir a fresh private directory <flag>.m0e9-q-<pid>-<random>, mode 0700 (exclusive: fails if the name exists),
         and hold it open (O_DIRECTORY|O_NOFOLLOW); it must be ours and empty.
      3. renameat2(RENAME_NOREPLACE) the flag into its slot "stale": it moves exactly the entry at the path, or fails.
      4. open the slot O_PATH|O_NOFOLLOW and verify through that fd: the very inode of step 1, still regular, still older
         than the boot. On a mismatch, put it back with renameat2(RENAME_NOREPLACE): it never replaces anything at the path;
         if anything is there now, the moved entry stays in the private directory, reported, and start refuses.
      5. unlink the slot, then rmdir the private directory (only if the name still holds it and it is empty).
    Writer assumption (stated; Sol's fix direction): nothing else writes inside the guard's freshly created private
    directory. A name-based unlink cannot be bound to an inode, so a same-user process that replaces the slot between step
    4 and step 5 would have its entry deleted, undetected (residual R12; tests/test_idle_guard.py shows it)."""
    base = os.path.basename(FLAG)
    try:
        st = os.stat(base, dir_fd=pfd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    except OSError:
        return None                                   # v7's own lstat below refuses on the error
    if not stat.S_ISREG(st.st_mode):
        return None                                   # a symlink, directory, FIFO, device: v7 refuses below
    bt = boot_time()
    if bt is None:
        return "a regular flag exists and the boot time (btime in %s) is unreadable: refusing (the flag is left)" % PROC_STAT
    limit = bt * 1_000_000_000
    if not st.st_mtime_ns < limit:
        return None                                   # modified in this boot: v7 refuses below
    step("stale_checked")
    qname = "%s.m0e9-q-%d-%s" % (base, os.getpid(), os.urandom(6).hex())
    try:
        os.mkdir(qname, 0o700, dir_fd=pfd)            # exclusive: never replaces an existing entry
    except OSError as exc:
        return "the private directory %s could not be created (%s): refusing (the flag is left)" % (qname, exc)
    try:
        qfd = os.open(qname, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=pfd)
    except OSError as exc:
        return "the private directory %s could not be opened (%s): refusing (the flag is left; that name is left)" % (qname, exc)
    try:
        qst = os.fstat(qfd)
        if not (stat.S_ISDIR(qst.st_mode) and qst.st_uid == os.geteuid() and os.listdir(qfd) == []):
            return "the private directory %s is not the guard's empty directory: refusing (the flag is left; it is left)" % qname
        step("stale_qdir")
        try:
            rename_noreplace(pfd, base, qfd, "stale")
        except OSError as exc:
            left = remove_private_dir(pfd, qname, qfd)
            return "the stale flag could not be moved without replacing anything (%s): refusing (the flag is left%s)" % (
                exc, "; " + left if left else "")
        step("stale_moved")
        try:
            hfd = os.open("stale", os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=qfd)
        except OSError as exc:
            return "the moved entry %s/stale cannot be opened (%s): refusing, LEFT there" % (qname, exc)
        try:
            sq = os.fstat(hfd)
            if not (stat.S_ISREG(sq.st_mode) and (sq.st_dev, sq.st_ino) == (st.st_dev, st.st_ino) and sq.st_mtime_ns < limit):
                step("stale_putback")
                try:
                    rename_noreplace(qfd, "stale", pfd, base)
                    left = remove_private_dir(pfd, qname, qfd)
                    where = "put back at the flag path" + ("; " + left if left else "")
                except OSError as exc:
                    where = "LEFT at %s/stale (the flag path is taken or the move failed: %s)" % (qname, exc)
                return "the flag path changed during the stale check (inode %d, mode %o, found inode %d, mode %o): nothing " \
                       "deleted; the moved entry was %s; refusing" % (st.st_ino, st.st_mode, sq.st_ino, sq.st_mode, where)
            step("stale_verified")
            try:
                os.unlink("stale", dir_fd=qfd)    # the private name, after its inode was verified through hfd
            except OSError as exc:
                return "the stale flag could not be deleted (%s): refusing, LEFT at %s/stale" % (exc, qname)
        finally:
            os.close(hfd)
        step("stale_unlinked")
        left = remove_private_dir(pfd, qname, qfd)
    finally:
        os.close(qfd)
    rec = {"path": FLAG, "dev": st.st_dev, "ino": st.st_ino, "mtime": st.st_mtime, "mtime_utc": utc(st.st_mtime),
           "btime": bt, "btime_utc": utc(bt), "deleted_utc": utc(), "private_dir": qname, "private_dir_left": left,
           "move": "renameat2(RENAME_NOREPLACE)", "rule": "decision D: a regular file last modified before the current boot"}
    say("stale flag removed (decision D): path %s, inode %d, mtime %s UTC, before this boot's btime %s UTC; removed %s UTC%s"
        % (FLAG, st.st_ino, rec["mtime_utc"], rec["btime_utc"], rec["deleted_utc"], "; " + left if left else ""))
    try:
        write_atomic(os.path.join(res, STALE), json.dumps(rec, sort_keys=True) + "\n")
    except OSError as exc:
        return "the stale flag was removed but its log %s could not be written (%s): refusing" % (STALE, exc)
    return None


def start(res, until, job_pid):
    job_start = proc_start(job_pid)
    if job_start is None:
        say("job pid %d is not running: refusing (nothing written)" % job_pid, err=True)
        return 1
    if not os.path.isdir(res):
        say("results dir %s is not a directory: refusing (nothing written)" % res, err=True)
        return 1
    lk = lock()
    if lk is None:
        say("refusing (nothing written)", err=True)
        return 1
    try:
        step("locked")
        why = stale_flag(res, lk)                     # v8, decision D (v9: no-replace moves, private namespace)
        if why is not None:
            say(why, err=True)
            return 1
        try:
            st = os.lstat(FLAG)
            say("a flag already exists at %s (mode %o, inode %d, mtime %s UTC): refusing (nothing written, the flag is "
                "left as it is)" % (FLAG, st.st_mode, st.st_ino, utc(st.st_mtime)), err=True)
            return 1
        except FileNotFoundError:
            pass
        except OSError as exc:
            say("cannot lstat %s (%s): refusing (nothing written)" % (FLAG, exc), err=True)
            return 1
        try:
            fd = os.open(FLAG, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o644)
        except OSError as exc:
            say("cannot create %s exclusively (%s): refusing (nothing of ours written)" % (FLAG, exc), err=True)
            return 1
        st = os.fstat(fd)
        dev, ino = st.st_dev, st.st_ino
        step("created")

        def undo(why):
            gone, how = remove_if_ours(dev, ino)
            say("%s: refusing; the flag this guard created: %s%s" % (why, how, "" if gone else " (LEFT ON THE BOX)"), err=True)
            return 1

        rec = {"flag": FLAG, "dev": dev, "ino": ino, "created_utc": utc(), "until_epoch": until, "refresh_s": EVERY,
               "job_pid": job_pid, "job_start": job_start}
        try:
            write_atomic(os.path.join(res, RECORD), json.dumps(rec, sort_keys=True) + "\n")
        except OSError as exc:
            os.close(fd)
            return undo("the record %s could not be written (%s)" % (RECORD, exc))
        step("recorded")
        try:
            pid = os.fork()
        except OSError as exc:
            os.close(fd)
            return undo("the refresher could not be forked (%s)" % exc)
        if pid == 0:
            try:
                refresher(fd, dev, ino, until, job_pid, job_start)
            finally:
                os._exit(0)
        os.close(fd)
        step("forked")
        rstart = proc_start(pid)    # our own unreaped child: the pid cannot have been reused
        try:
            if rstart is None:
                raise OSError("the refresher %d is not running" % pid)
            write_atomic(os.path.join(res, PIDFILE), "%d %s\n" % (pid, rstart))
        except OSError as exc:
            try:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
            except OSError:
                pass
            return undo("the refresher could not be started or recorded (%s)" % exc)
        step("pidfile")
        say("started: created %s (inode %d), refresher %d every %.0f s until %s UTC" % (FLAG, ino, pid, EVERY, utc(until)))
        return 0
    finally:
        os.close(lk)


def stop_refresher(pid, start_ticks):
    """Identity-bound: signals pid only while its start time is the recorded one. True if it is gone afterwards."""
    if start_ticks is None or proc_start(pid) != start_ticks:
        return True
    for sig, wait in ((signal.SIGTERM, 5.0), (signal.SIGKILL, 2.0)):
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            return True
        end = time.monotonic() + wait
        while time.monotonic() < end:
            if proc_start(pid) != start_ticks:
                return True
            time.sleep(0.05)
    return proc_start(pid) != start_ticks


def read_pidfile(res):
    try:
        with open(os.path.join(res, PIDFILE)) as fh:
            parts = fh.read().split()
        if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit() or int(parts[0]) < 1:
            return None
        return int(parts[0]), parts[1]
    except OSError:
        return None


def stop(res):
    p = read_pidfile(res)
    if p is None:
        say("stop: no readable refresher record (%s): nothing signalled" % PIDFILE)
        return 0
    if stop_refresher(*p):
        say("stop: refresher %d not running (stopped now or before); the flag is left for the session's fetch" % p[0])
        return 0
    say("stop: refresher %d could not be stopped" % p[0], err=True)
    return 1


def read_record(res):
    """The start record, strictly: exactly the keys start writes, exact types (bool is not int), this guard's flag path."""
    with open(os.path.join(res, RECORD), "rb") as fh:
        def pairs(kv):
            d = {}
            for k, v in kv:
                if k in d:
                    raise ValueError("duplicate key %r" % k)
                d[k] = v
            return d
        rec = json.loads(fh.read().decode("utf-8"), object_pairs_hook=pairs)
    want = {"flag": str, "dev": int, "ino": int, "created_utc": str, "until_epoch": int, "refresh_s": float, "job_pid": int,
            "job_start": str}
    if not isinstance(rec, dict) or set(rec) != set(want) or any(type(rec[k]) is not t for k, t in want.items()):
        raise ValueError("not the start record's keys and types")
    if rec["flag"] != FLAG:
        raise ValueError("record names flag %r, this guard's is %r" % (rec["flag"], FLAG))
    return rec


def release(res):
    lk = lock()
    if lk is None:
        say("release: nothing removed", err=True)
        return 1
    try:
        step("release_locked")
        try:
            rec = read_record(res)
        except (OSError, ValueError) as exc:
            say("release: the start record is missing or unreadable (%s): ownership cannot be verified, nothing removed"
                % exc, err=True)
            return 1
        p = read_pidfile(res)
        if p is not None and not stop_refresher(*p):
            say("release: the refresher %d could not be stopped; the flag is still deleted if it is ours" % p[0], err=True)
        step("release_stopped")
        gone, how = remove_if_ours(rec["dev"], rec["ino"])
        step("release_done")
        if gone is None:
            say("release: " + how, err=True)
            return 3
        say("release: %s (inode %d)" % (how, rec["ino"]), err=not gone)
        return 0 if gone else 1
    finally:
        os.close(lk)


def main(argv):
    try:
        if len(argv) == 5 and argv[1] == "start":
            return start(argv[2], int(argv[3]), int(argv[4]))
        if len(argv) == 3 and argv[1] in ("stop", "release"):
            return stop(argv[2]) if argv[1] == "stop" else release(argv[2])
    except ValueError:
        pass
    print("usage: idle_guard.py start RESULTS UNTIL_EPOCH JOB_PID | stop RESULTS | release RESULTS", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
