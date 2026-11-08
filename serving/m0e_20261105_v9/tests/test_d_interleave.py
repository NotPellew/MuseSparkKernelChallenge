#!/usr/bin/env python3
"""Decision D's moves, put-back and delete under competing writers, in process (stdlib only, no root, no GPU).

  python3 -I -B serving/m0e_20261105_v9/tests/test_d_interleave.py           # v9's guard (this packet)
  M0E_GUARD_IMPL=v8 python3 -I -B .../test_d_interleave.py                   # the same cases on v8's sealed guard

v9 (Sol's v8 re-check, findings 1 and 2; serving/m0e_20261105_v8/REVIEW_v8_sol.md). Each case imports a fresh copy of the
guard module with its own flag, a fake /proc/stat (btime one day ago) and a stale regular flag (three days old), then calls
its stale_flag and does ONE competing filesystem action of another owner at a named instant. The action is the same on
both versions; only the hook that reaches the instant differs (v9: the guard's own step hooks and module functions; v8:
a wrapper around the module's os functions, as in Sol's reproductions). The victim is held open, so a deletion or a
replacement shows as its link count dropping, whatever names are left.

Expected outcomes come from the contract (decision A; T3's fix direction for v9), never from either guard's return value:
  - no step overwrites or replaces an existing entry;
  - nothing is deleted except the guard's own private name whose inode it verified after the move (the stale flag);
  - anything unexpected leaves the entry where it is, reports it and refuses.
Writer assumption (stated): nothing writes INSIDE the guard's fresh private directory (v9). A writer there is residual
R12 (tests/test_idle_guard.py E8), not a case here. The competing writers below act only on the shared flag directory.
"""
import importlib.util
import os
import sys
import tempfile
import time
from pathlib import Path

M0E = Path(__file__).resolve().parents[1]
REPO = M0E.parents[1]
IMPL = os.environ.get("M0E_GUARD_IMPL", "v9")
GUARD = {"v8": REPO / "serving/m0e_20261105_v8/box/idle_guard.py"}.get(IMPL, M0E / "box/idle_guard.py")
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def na(name, why):
    print(f"N/A  {name}  [{why}]", flush=True)


class World:
    """A private flag directory, a results dir, a fake /proc/stat and a stale regular flag; a fresh guard module."""
    n = 0

    def __init__(self, root):
        World.n += 1
        self.d = Path(tempfile.mkdtemp(prefix="w", dir=root))
        self.okc = self.d / "okc_dev"
        self.okc.mkdir()
        self.res = self.d / "results"
        self.res.mkdir()
        self.flag = self.okc / "NO_IDLE_SHUTDOWN"
        (self.d / "stat").write_text("cpu  1 2 3 4\nbtime %d\nprocesses 9\n" % int(time.time() - 86400))
        self.flag.write_text("left by an earlier boot")
        t = time.time() - 3 * 86400
        os.utime(self.flag, (t, t))
        self.stale = os.lstat(self.flag)
        self.stale_fd = os.open(self.flag, os.O_RDONLY)
        self.fds = [self.stale_fd]
        os.environ["IDLE_FLAG"] = str(self.flag)
        os.environ["IDLE_GUARD_PROC_STAT"] = str(self.d / "stat")
        spec = importlib.util.spec_from_file_location(f"guard_{IMPL}_{World.n}", GUARD)
        self.G = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.G)
        assert self.G.FLAG == str(self.flag)

    def hold(self, path, directory=False):
        fd = os.open(path, os.O_RDONLY | (os.O_DIRECTORY if directory else 0))
        self.fds.append(fd)
        return fd

    def run(self):
        """stale_flag as start calls it (v9: with the locked directory fd)."""
        if IMPL == "v8":
            return self.G.stale_flag(str(self.res))
        pfd = os.open(self.okc, os.O_RDONLY | os.O_DIRECTORY)
        try:
            return self.G.stale_flag(str(self.res), pfd)
        finally:
            os.close(pfd)

    def private_names(self):
        return sorted(p.name for p in self.okc.iterdir() if p.name != "NO_IDLE_SHUTDOWN")

    def close(self):
        for fd in self.fds:
            os.close(fd)


class OsProxy:
    """v8 only: the module's `os`, with chosen calls wrapped (the instant just before the real call)."""

    def __init__(self, before):
        self._before = before

    def __getattr__(self, name):
        real = getattr(os, name)
        if name in self._before:
            def wrapped(*a, **k):
                self._before[name](*a, **k)
                return real(*a, **k)
            return wrapped
        return real


def nlink(fd):
    return os.fstat(fd).st_nlink


def victim_file(path, text="another owner's file"):
    Path(path).write_text(text)


def main() -> int:
    print(f"guard under test: {IMPL} ({GUARD})", flush=True)
    root = tempfile.mkdtemp(prefix="d_interleave_", dir=os.environ.get("TMPDIR"))

    # X0 control: no competing writer: the stale flag is deleted (its inode's link count 0) and logged; nothing else left
    w = World(root)
    why = w.run()
    check("X0 control: a stale regular flag with no competing writer is deleted and logged; no private name left",
          why is None and nlink(w.stale_fd) == 0 and not os.path.lexists(w.flag) and w.private_names() == []
          and (w.res / "idle_guard_stale.json").exists(), (why, w.private_names()))
    w.close()

    # X1 (move, Sol 1a): another owner's entry appears at the guard's private destination name in the shared directory
    # just before the guard takes it (v8: its quarantine file name, after its existence check, before the rename; v9: its
    # private directory name, before the exclusive mkdir)
    w = World(root)
    seen = {}

    def plant(name):
        victim_file(name)
        seen["fd"] = w.hold(name)
        seen["ino"] = os.lstat(name).st_ino
    if IMPL == "v8":
        w.G.os = OsProxy({"rename": lambda src, dst, **k: plant(dst) if src == str(w.flag) else None})
    else:
        w.G.os = OsProxy({"mkdir": lambda name, *a, **k: plant(os.path.join(w.okc, name))})
    why = w.run()
    w.G.os = os
    names = w.private_names()
    vpath = w.okc / names[0] if names else None
    check("X1 another owner's file appears at the private destination name before the guard takes it: it is neither "
          "overwritten nor deleted (link count 1, same name, bytes); the stale flag stays; start refuses",
          "fd" in seen and nlink(seen["fd"]) == 1 and vpath is not None and os.lstat(vpath).st_ino == seen["ino"]
          and vpath.read_text() == "another owner's file" and os.lstat(w.flag).st_ino == w.stale.st_ino and why is not None,
          (why, names, nlink(seen["fd"]) if "fd" in seen else None))
    w.close()

    # X2 (move): another owner's regular file replaces the flag path just before the move (v8: at stale_checked, the
    # instant before its quarantine; v9: at stale_qdir, the instant before renameat2)
    w = World(root)
    seen = {}

    def swap_file(name):
        if name != ("stale_checked" if IMPL == "v8" else "stale_qdir"):
            return
        os.unlink(w.flag)
        victim_file(w.flag)
        seen["fd"] = w.hold(w.flag)
        seen["ino"] = os.lstat(w.flag).st_ino
    w.G.step = swap_file
    why = w.run()
    check("X2 another owner's file replaces the flag path just before the move: it ends at the flag path (same inode, "
          "link count 1); nothing deleted; start refuses",
          "fd" in seen and nlink(seen["fd"]) == 1 and os.lstat(w.flag).st_ino == seen["ino"] and why is not None,
          (why, w.private_names()))
    w.close()

    # X3 (put-back, Sol 2): another owner's directory replaces the flag path before the move (so the moved entry fails the
    # check); then an unrelated empty directory of a third owner appears at the flag path just before the put-back move
    # (v8: after put_back's lexists, before its rename; v9: at stale_putback, before renameat2)
    w = World(root)
    seen = {}

    def swap_dir(name):
        if name != ("stale_checked" if IMPL == "v8" else "stale_qdir"):
            return
        os.unlink(w.flag)
        os.mkdir(w.flag)
        seen["moved_fd"] = w.hold(w.flag, directory=True)
        seen["moved_ino"] = os.lstat(w.flag).st_ino

    def third_dir():
        os.mkdir(w.flag)
        seen["fd"] = w.hold(w.flag, directory=True)
        seen["ino"] = os.lstat(w.flag).st_ino
    w.G.step = lambda name: (swap_dir(name), third_dir() if IMPL == "v9" and name == "stale_putback" else None)
    if IMPL == "v8":
        w.G.os = OsProxy({"rename": lambda src, dst, **k: third_dir() if dst == str(w.flag) else None})
    why = w.run()
    w.G.os = os
    check("X3 a directory swapped in before the move, then a third owner's empty directory at the flag path just before "
          "the put-back: the third directory stays at the flag path (same inode, link count 2); the moved directory is not "
          "deleted (link count 2) and is reported; start refuses",
          "fd" in seen and nlink(seen["fd"]) == 2 and os.lstat(w.flag).st_ino == seen["ino"]
          and nlink(seen["moved_fd"]) == 2 and why is not None,
          (why, nlink(seen["fd"]) if "fd" in seen else None, nlink(seen["moved_fd"]) if "moved_fd" in seen else None))
    w.close()

    # X4 (put-back cleanup, Sol 2's note on the non-directory rollback): another owner's file replaces the flag path before
    # the move; the guard moves it, rejects it and puts it back; just before the guard cleans up its private name, that
    # name in the shared directory is swapped for a fourth owner's entry (v8: its quarantine name, between put_back's link
    # and unlink; v9: its private directory name, before remove_private_dir)
    w = World(root)
    seen = {}
    w.G.step = lambda name: swap_file(name) or None

    def swap_private(name):
        os.rename(name, name + ".moved-by-other")
        if IMPL == "v8":
            victim_file(name, "a fourth owner's file")
            seen["v_fd"] = w.hold(name)
        else:
            os.mkdir(name)
            victim_file(os.path.join(name, "stale"), "a fourth owner's file")
            seen["v_fd"] = w.hold(os.path.join(name, "stale"))
        seen["v_name"] = name
    if IMPL == "v8":
        state = {"linked": False}

        def before_link(src, dst, **k):
            state["linked"] = dst == str(w.flag)

        def before_unlink(path, **k):
            if state["linked"] and path != str(w.flag) and "v_fd" not in seen:
                swap_private(path)
        w.G.os = OsProxy({"link": before_link, "unlink": before_unlink})
    else:
        real_remove = w.G.remove_private_dir

        def remove(pfd, qname, qfd):
            if "v_fd" not in seen:
                swap_private(os.path.join(w.okc, qname))
            return real_remove(pfd, qname, qfd)
        w.G.remove_private_dir = remove
    why = w.run()
    w.G.os = os
    check("X4 the private name in the shared directory is swapped for another owner's entry just before the put-back's "
          "cleanup: that entry is not deleted (link count 1); the put-back newcomer is at the flag path (same inode); "
          "start refuses",
          "v_fd" in seen and nlink(seen["v_fd"]) == 1 and "fd" in seen and os.lstat(w.flag).st_ino == seen["ino"]
          and why is not None,
          (why, nlink(seen["v_fd"]) if "v_fd" in seen else None))
    w.close()

    # X5 (delete, Sol 1b): the stale flag is moved and verified; just before the guard deletes it, the guard's private
    # name in the shared directory is swapped for another owner's entry (v8: its quarantine name, before unlink; v9: its
    # private directory name, at stale_verified)
    w = World(root)
    seen = {}
    if IMPL == "v8":
        w.G.os = OsProxy({"unlink": lambda path, **k: swap_private(path) if path != str(w.flag) and "v_fd" not in seen
                          else None})
    else:
        def at_verified(name):
            if name == "stale_verified":
                q = [p for p in w.okc.iterdir() if ".m0e9-q-" in p.name]
                swap_private(str(q[0]))
        w.G.step = at_verified
    why = w.run()
    w.G.os = os
    check("X5 the private name in the shared directory is swapped for another owner's entry just before the delete: that "
          "entry is not deleted (link count 1); the stale flag's inode is the one deleted",
          "v_fd" in seen and nlink(seen["v_fd"]) == 1 and nlink(w.stale_fd) == 0 and not os.path.lexists(w.flag),
          (why, nlink(seen["v_fd"]) if "v_fd" in seen else None, nlink(w.stale_fd)))
    w.close()

    # X6 (private directory removal): after the delete, another owner's file appears INSIDE the guard's private directory
    # just before its removal (a writer inside the private directory, so outside the writer assumption; included because
    # rmdir must still never delete it)
    if IMPL == "v8":
        na("X6 an entry inside the private directory before its removal", "v8 has no private directory")
    else:
        w = World(root)
        seen = {}
        real_remove = w.G.remove_private_dir

        def remove_after(pfd, qname, qfd):
            p = os.path.join(w.okc, qname, "late")
            victim_file(p)
            seen["v_fd"] = w.hold(p)
            return real_remove(pfd, qname, qfd)
        w.G.remove_private_dir = remove_after
        why = w.run()
        check("X6 another owner's file inside the private directory just before its removal: rmdir refuses (not empty); the "
              "file is intact (link count 1); the stale flag is deleted; the directory is reported as left",
              "v_fd" in seen and nlink(seen["v_fd"]) == 1 and nlink(w.stale_fd) == 0
              and "left" in Path(w.res / "idle_guard_stale.json").read_text(), (why, w.private_names()))
        w.close()

    # X7 (move with the flag gone): the flag disappears just before the move: nothing is created at the flag path,
    # nothing deleted, start refuses (v9: and its private directory is removed again)
    w = World(root)

    def vanish(name):
        if name == ("stale_checked" if IMPL == "v8" else "stale_qdir"):
            os.rename(w.flag, w.d / "elsewhere")
    w.G.step = vanish
    why = w.run()
    check("X7 the flag vanishes just before the move: nothing at the flag path, the moved-away file intact (link count 1), "
          "no private name left; start refuses",
          not os.path.lexists(w.flag) and nlink(w.stale_fd) == 1 and w.private_names() == [] and why is not None,
          (why, w.private_names()))
    w.close()

    ok, n = sum(RESULTS), len(RESULTS)
    print(f"{ok}/{n} OK ({IMPL})", flush=True)
    return 0 if ok == n else 1


if __name__ == "__main__":
    sys.exit(main())
