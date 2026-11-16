#!/usr/bin/env python3
"""Fake-clock fixtures for box/operator/stop_plan.py (v3 deadlines): slow, failing, raising and never-stopping fake vmctl,
hanging status, early and late cleanup; the retry deadline; the envelope; how session.py and run_m0e.sh are wired, including
the stage 2b cap sum (source checks, labelled).
v17: every deadline is v16's; the 3520 s is now stop_plan.LAUNCH_WINDOW, the launcher's window for its section 2a (image
pull by digest, base tree from the image) and stage 2b, whose caps (4420 s with Yannic's 900-s health cap) no longer fit
inside it: C2/C3/W3 check that wiring, C2b that the deadlines equal v16's, C3b that section 2a cannot reach stage 3's 960 s.
v26: S3_WINDOW 1500 (stage 3's window, was 960), LAUNCH_WINDOW 1350 and IMG_PULL 120: BOX_HARD_END = 90 + 1350 + 1500 =
2940 is v24's, so every deadline is; C2 / C2b / C3 / C3b / W3 check the new wiring (S3_WINDOW replaces the 960).
v24: LAUNCH_WINDOW 1890 (was 3520) and IMG_PULL 600 (was 900), for Yannic's 60-GPU-min cap (2026-11-13): C1 / C2b / E1 /
E2 / W1 carry the new numbers (every offset after the box hard end is v2's, C2, unchanged); C3b holds with the 600-s pull.
No VM, no subprocess, no network.   python3 -I -B serving/m0e_20261116_v28/tests/test_stop_plan.py"""
import ast
import importlib.util
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
spec = importlib.util.spec_from_file_location("stop_plan", V2 / "box/operator/stop_plan.py")
SP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SP)
RESULTS = []
S = 1_800_000_000


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


class World:
    """One fake VM, fake clock and fake vmctl. stops: per attempt 'ok' (29 s, the measured latency), 'hang' (runs to its
    timeout, not accepted), 'fail' (rc 1 after 2 s), 'raise'. fuse_ok: the independent fuse stops the VM at FUSE_AT + 29."""

    def __init__(self, rel_start, stops, fuse_ok=True, status_hang=False):
        self.t, self.stops, self.fuse_ok, self.status_hang = S + rel_start, stops, fuse_ok, status_hang
        self.stopped_at, self.cmds, self.events = None, [], []

    def clock(self):
        return self.t

    def sleep(self, d):
        assert d >= 0
        self.t += d

    def _cloud_stopped(self):
        if self.fuse_ok and self.t >= S + SP.FUSE_AT + SP.MEASURED_STOP_S and self.stopped_at is None:
            self.stopped_at = S + SP.FUSE_AT + SP.MEASURED_STOP_S
        return self.stopped_at is not None and self.t >= self.stopped_at

    def stop(self, n, timeout):
        b = self.stops[n - 1] if n - 1 < len(self.stops) else "fail"
        t0 = self.t
        if b == "raise":
            self.cmds.append(("stop", t0, t0, timeout))
            raise OSError("vmctl missing")
        if b == "ok" and SP.MEASURED_STOP_S <= timeout:
            self.t += SP.MEASURED_STOP_S
            self.stopped_at = self.stopped_at or self.t
            rc = 0
        elif b in ("ok", "hang"):
            self.t += timeout
            rc = 124
        else:
            self.t += 2
            rc = 1
        self.cmds.append(("stop", t0, self.t, timeout))
        return rc

    def status(self, n, timeout):
        t0 = self.t
        if self.status_hang:
            self.t += timeout
            st = "UNKNOWN"
        else:
            self.t += 0.2
            st = "STOPPED" if self._cloud_stopped() else "RUNNING"
        self.cmds.append(("status", t0, self.t, timeout))
        return st

    def event(self, e, **kw):
        self.events.append((e, kw))

    def run(self):
        return SP.stop_sequence(S, self.clock, self.sleep, self.stop, self.status, self.event)


def rel(x):
    return round(x - S, 1)


class Expired(Exception):
    """The fake subprocess module's TimeoutExpired (session.cmd catches subprocess.TimeoutExpired)."""

    def __init__(self, cmd, timeout):
        super().__init__(cmd)
        self.stdout, self.stderr = b"", b""


class SessionWorld:
    """Sol B4 (v3 review): drive session.py's ENCLOSING cleanup(), not only the helper. The real session.py functions are
    AST-extracted and executed with this object as their `time` and `subprocess` modules: a fake clock, a fake box over
    ssh / rsync ('ok' 0.5 s, or 'hang' to each command's own timeout), the idle-flag release call ('ok' or 'hang') and the
    fake vmctl of World (stop 'ok' takes the measured 29 s; status 0.2 s; the fuse stops the VM at FUSE_AT + 29)."""
    TimeoutExpired = Expired

    def __init__(self, entry_rel, ssh="ok", release="ok", stops=("ok",), fuse_ok=True):
        self.t, self.ssh, self.release, self.stops, self.fuse_ok = float(S + entry_rel), ssh, release, list(stops), fuse_ok
        self.cmds, self.n_stop, self.stopped_at = [], 0, None

    def time(self):
        return self.t

    def monotonic(self):
        return self.t - S + 77_000.0

    def sleep(self, d):
        assert d >= 0
        self.t += d

    def _stopped(self):
        if self.fuse_ok and self.stopped_at is None and self.t >= S + SP.FUSE_AT + SP.MEASURED_STOP_S:
            self.stopped_at = S + SP.FUSE_AT + SP.MEASURED_STOP_S
        return self.stopped_at is not None and self.t >= self.stopped_at

    def run(self, args, input=None, capture_output=False, timeout=None, stdout=None, check=False):  # noqa: A002
        t0 = self.t
        kind, rc, out = "local", 0, b""
        if args[0] in ("ssh", "rsync"):
            # v7: the release call is `python3 -I .../box/idle_guard.py release <results dir>` (the minimal guard's interface)
            kind = "release" if "box/idle_guard.py" in args[-1] and " release " in args[-1] else args[0]
            mode = self.release if kind == "release" else self.ssh
            if mode == "hang":
                self.t += timeout
                self.cmds.append((kind, t0, self.t, timeout))
                raise Expired(args, timeout)
            self.t += 0.5
        elif args[:2] == ["bash", "h200/vmctl.sh"] and args[2] == "stop":
            kind = "stop"
            b = self.stops[self.n_stop] if self.n_stop < len(self.stops) else "fail"
            self.n_stop += 1
            if b == "ok" and SP.MEASURED_STOP_S <= timeout:
                self.t += SP.MEASURED_STOP_S
                self.stopped_at = self.stopped_at or self.t
            elif b in ("ok", "hang"):
                self.t += timeout
                self.cmds.append((kind, t0, self.t, timeout))
                raise Expired(args, timeout)
            else:
                self.t += 2
                rc = 1
        elif args[:2] == ["bash", "h200/vmctl.sh"] and args[2] == "status":
            kind = "status"
            self.t += 0.2
            out = b"state STOPPED\n" if self._stopped() else b"state RUNNING\n"
        self.cmds.append((kind, t0, self.t, timeout))
        return type("P", (), {"returncode": rc, "stdout": out, "stderr": b""})()

    def of(self, *kinds):
        return [(rel(a), rel(b)) for k, a, b, _ in self.cmds if k in kinds]


def session_cleanup(td: Path, w: SessionWorld, final_verified=True):
    """Execute session.py's real cleanup() and the helpers it calls in a namespace whose time/subprocess are `w`."""
    import contextlib
    import hashlib
    import io
    import json
    import shlex
    import shutil
    from datetime import datetime, timezone
    src = (V2 / "box/operator/session.py").read_text()
    want = {"utc", "mark", "event", "cmd", "cloud", "retry", "fetch_result", "pull_operator", "fetch_all",
            "cleanup_remote_operator", "cleanup"}
    code = "\n\n".join(ast.get_source_segment(src, n) for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in want)
    root, ops = td / "repo", td / "ops"
    for p in (root / "h200", ops, td / "dest"):
        p.mkdir(parents=True, exist_ok=True)
    (ops / "hold_original").write_text("hold\n")
    ns = {"Path": Path, "datetime": datetime, "timezone": timezone, "json": json, "re": re, "shlex": shlex, "hashlib": hashlib,
          "shutil": shutil, "SP": SP, "subprocess": w, "time": w, "root": root, "ops": ops, "dest": td / "dest",
          "remote": "/home/okc/MuseSparkKernelChallenge", "remoteop": "/home/okc/m0e_ops_T3st01", "fuse": "m0e-stop-t",
          "ssh": ["ssh", "okc-h200p"], "ssh_e": "ssh", "started": True, "armed": True, "hold": True, "start_epoch": S,
          "attempts": 0, "locks": [], "newresult": "h200/results/m0e_20261106T000000Z_Ab12", "recovery_failed": False,
          "final_verified": final_verified, "remote_cleaned": False}
    exec(compile(code, "session.py(extracted)", "exec"), ns)
    with contextlib.redirect_stdout(io.StringIO()):
        ns["cleanup"]()
    return ns, ops


def stops_of(w):
    return [(rel(a), rel(b)) for k, a, b, _ in w.cmds if k == "stop"]


def main() -> int:
    c = SP
    check("C1 deadline order: box hard end < poll end < recovery end; attempt 1 timeout ends before attempt 2; attempt 2 ends "
          "before the fuse", c.BOX_HARD_END < c.POLL_END < c.RECOVERY_END
          and c.RECOVERY_END + 1 + c.STOP1_TIMEOUT <= c.STOP2_AT < c.STOP_SESSION_END < c.FUSE_AT and c.CONFIRM_END == 3450)  # v24 (v3-v23: 5080; v2: 1560)

    R, A2, E, F, CE = c.RECOVERY_END, c.STOP2_AT, c.STOP_SESSION_END, c.FUSE_AT, c.CONFIRM_END
    m29 = c.MEASURED_STOP_S
    w = World(R + 1, ["ok"])
    st, n = w.run()
    check(f"F1 normal: one attempt at S+{R + 1}, STOPPED observed by S+{R + 1 + m29 + 6:.0f}",
          st == "STOPPED" and n == 1 and rel(w.t) <= R + 1 + m29 + 6, (st, n, rel(w.t), stops_of(w)))

    w = World(R + 1, ["hang", "ok"])
    st, n = w.run()
    s = stops_of(w)
    check(f"F2 slow vmctl: attempt 1 runs to its 120 s timeout, attempt 2 starts by S+{A2} and ends by S+{E}, STOPPED",
          st == "STOPPED" and n == 2 and s[0][1] <= R + 1 + 120.1 and s[1][0] <= A2 + 0.3 and s[1][1] <= E, (st, s, rel(w.t)))

    w = World(R + 1, ["fail", "fail"])
    st, n = w.run()
    s = stops_of(w)
    check(f"F3 failing vmctl: two attempts, none running at or after S+{E}; the fuse's stop is seen by S+{F + m29 + 6:.0f}",
          st == "STOPPED" and n == 2 and all(b < E for _, b in s) and rel(w.t) <= F + m29 + 6, (st, s, rel(w.t)))

    w = World(R + 1, ["fail", "fail"], fuse_ok=False)
    st, n = w.run()
    check(f"F4 cloud never stops: STOP_NOT_CONFIRMED, the session stops watching by S+{CE}, still exactly two attempts",
          st != "STOPPED" and n == 2 and rel(w.t) <= CE and [e for e, _ in w.events].count("STOP_NOT_CONFIRMED") == 1,
          (st, n, rel(w.t)))

    w = World(R + 1, ["hang", "hang"], fuse_ok=False, status_hang=True)
    st, n = w.run()
    reads = [b - a for k, a, b, _ in w.cmds if k == "status"]
    check(f"F5 hanging status and hanging stop: every status read <= 20 s, returns by S+{CE}", st != "STOPPED" and
          max(reads) <= c.STATUS_TIMEOUT and rel(w.t) <= CE, (len(reads), rel(w.t)))

    w = World(400, ["hang", "ok"])
    st, n = w.run()
    s = stops_of(w)
    check("F6 early cleanup (exception at S+400, e.g. a stage 2b failure path): attempt 2 at attempt 1 + 130 s",
          st == "STOPPED" and n == 2 and s[1][0] <= 530.3, (st, s))

    w = World(E - 15, ["ok"], fuse_ok=True)
    st, n = w.run()
    s = stops_of(w)
    check(f"F7 late cleanup at S+{E - 15} (not reachable by the deadlines; defensive): attempt cut at S+{E}, no second, fuse "
          "stop observed", st == "STOPPED" and n == 1 and s[0][1] <= E, (st, s, rel(w.t)))

    w = World(R + 1, ["raise", "ok"])
    st, n = w.run()
    check("F8 a raising vmctl call does not end the sequence; attempt 2 still runs", st == "STOPPED" and n == 2,
          (st, n, [e for e in w.events if e[0] == "STOP_ATTEMPT"]))

    w = World(R + 1, ["fail", "fail"])
    w.run()
    over = [(rel(a), rel(b)) for k, a, b, _ in w.cmds if k == "stop" and b > S + E]
    check("F9 no session stop command overlaps the fuse window", not over, over)

    # ---- v4 (Sol B4): the absolute stop and watch deadlines also hold on ENTRY (PREREG s. 7: no session stop command at
    # or after S+STOP_SESSION_END; watching ends at S+CONFIRM_END)
    w = World(E + 1, ["ok"])
    st, n = w.run()
    late = [(rel(a), rel(b)) for k, a, b, _ in w.cmds if k == "stop"]
    check(f"F10 entry at S+{E + 1}, after STOP_SESSION_END: no session stop command (the fuse owns the stop); the fuse's stop "
          f"is observed by S+{F + m29 + 6:.0f}", st == "STOPPED" and not late and rel(w.t) <= F + m29 + 6, (st, late, rel(w.t)))
    w = World(CE + 10, ["ok"])
    st, n = w.run()
    check(f"F11 entry at S+{CE + 10}, after CONFIRM_END: no stop command and no status read at all; STOP_NOT_CONFIRMED",
          not w.cmds and st != "STOPPED" and [e for e, _ in w.events].count("STOP_NOT_CONFIRMED") == 1, (st, w.cmds[:3]))
    w = World(CE - 10, ["ok"], fuse_ok=False, status_hang=True)
    st, n = w.run()
    after = [(rel(a), rel(b)) for k, a, b, _ in w.cmds if b > S + CE]
    check(f"F12 entry at S+{CE - 10} with a hanging status: no stop command; every status read ends by S+{CE}",
          not [x for x in w.cmds if x[0] == "stop"] and not after and rel(w.t) <= CE, (after, rel(w.t)))
    # ---- v4: the enclosing cleanup (session.py's cleanup() and the helpers it calls, executed with a fake clock)
    import tempfile
    for name, entry, kw, fv in (
            ("C10 Sol's case: the launcher at its hard end, the box unreachable from S+4600 (every recovery command runs to its "
             "deadline) and the idle-flag release hanging to its cap", c.POLL_END, {"ssh": "hang", "release": "hang"}, True),
            ("C11 entry after STOP_SESSION_END (S+E+1), box reachable", E + 1, {}, False),
            ("C12 entry after CONFIRM_END (S+CE+10), box reachable", CE + 10, {}, False),
            ("C13 normal early cleanup at S+600 (regression)", 600, {}, True)):
        with tempfile.TemporaryDirectory() as td:
            w = SessionWorld(entry, **kw)
            ns, ops = session_cleanup(Path(td), w, final_verified=fv)
            box = w.of("ssh", "rsync", "release")
            stops, reads = w.of("stop"), w.of("status")
            rel_ = w.of("release")
            ok = (all(b <= R for a, b in box if a < R) and not [a for a, b in box if a >= R]   # recovery and release end by S+R
                  and all(a <= R + 1 for a, _ in stops[:1]) and not [a for a, b in stops if a >= E or b > E]
                  and not [b for a, b in reads if b > CE])
            if name.startswith("C10"):
                ok = ok and len(stops) >= 1 and stops[0][0] <= R + 1
            if name.startswith("C13"):
                ok = ok and len(rel_) == 1 and stops and stops[0][0] <= rel_[0][1] + 1 and (ops / "final_vm_state.log").read_text().strip() == "STOPPED"
            if name.startswith("C12"):
                ok = ok and not stops and not reads and (ops / "STOP_NOT_CONFIRMED").exists()
            check(name + f": box commands end by S+{R}, attempt 1 by S+{R + 1}, no stop at/after S+{E}, no read past S+{CE}", ok,
                  {"box": box[-3:], "release": rel_, "stops": stops, "reads": (len(reads), reads[-1:] if reads else None)})

    mono = 9000.0
    r = [c.retry_end(S, mono, S + R - 40, "poll_x") - mono, c.retry_end(S, mono, S + R - 0.5, "fetch") - mono,
         c.retry_end(S, mono, S + R + 60, "fetch") - mono, c.retry_end(S, mono, S + 200, "remote_pins") - mono,
         c.retry_end(S, mono, S + 10, "ssh_ready") - mono, c.retry_end(None, mono, 0, "x") - mono]
    check(f"R1 retry deadline: 40 s left at S+{R - 40}, 0.5 at S+{R - 0.5}, 0 after S+{R}, pre-launch steps by S+290, 180 s per step",
          r == [40.0, 0.5, 0.0, 90.0, 180.0, 180.0], r)
    try:
        r2 = [c.retry_end(S, mono, S + R - 40, "poll_x", 20) - mono, c.retry_end(S, mono, S + R - 10, "fetch", 20) - mono]
    except TypeError as e:  # v3: retry_end has no reserve
        r2 = f"TypeError: {e}"
    check("R2 retry deadline with the idle-release reserve (v4): retries end by S+R-20, so the release fits before S+R",
          r2 == [20.0, 0.0] and getattr(c, "RELEASE_TIMEOUT", None) == 20, r2)
    rt = [c.release_timeout(S, S + R - 30), c.release_timeout(S, S + R - 5), c.release_timeout(S, S + R), c.release_timeout(None, 0)] \
        if hasattr(c, "release_timeout") else None
    check("R3 the release call's cap is 20 s, clipped to end by S+R; 0 (skip) at or after S+R; 20 before any start",
          rt == [20, 5, 0, 20], rt)

    # v3: every deadline is v2's offset after the box hard end, which moves out by exactly the launcher's window (v17:
    # LAUNCH_WINDOW, v16's STAGE2B_CAP, the same 3520 s)
    check("C2 v26: deadlines are v2's offsets after BOX_HARD_END = 90 + LAUNCH_WINDOW + S3_WINDOW",
          (c.BOX_HARD_END, c.POLL_END - c.BOX_HARD_END, R - c.BOX_HARD_END, A2 - c.BOX_HARD_END, E - c.BOX_HARD_END,
           F - c.BOX_HARD_END, CE - F) == (90 + c.LAUNCH_WINDOW + c.S3_WINDOW, 30, 90, 220, 265, 270, 240))
    # v17: the deadlines are v16's numbers (a literal: v16's stop_plan.py, serving/m0e_20261109_v16, had these values)
    check("C2b v26: LAUNCH_WINDOW 1350, S3_WINDOW 1500 and every deadline v24's (2940 / 2970 / 3030 / 3160 / 3205 / 3210 / 3450)",
          (c.LAUNCH_WINDOW, c.S3_WINDOW, c.BOX_HARD_END, c.POLL_END, R, A2, E, F, CE) == (1350, 1500, 2940, 2970, 3030, 3160, 3205, 3210, 3450)
          and not hasattr(c, "STAGE2B_CAP"))
    sh = (V2 / "box/run_m0e.sh").read_text()
    caps = {k: int(v) for k, v in re.findall(r"\b(S2B_[A-Z_0-9]+)=(\d+)\b", sh)}
    setup = sum(caps[k] for k in ("S2B_SNAP", "S2B_RUN", "S2B_PROBE", "S2B_MAKE", "S2B_VERIFY", "S2B_MD5", "S2B_OVERLAY"))
    arm = caps["S2B_HEALTH"] + 2 * caps["S2B_CLIENT"] + caps["S2B_PROOF"] + caps["S2B_STOP"]
    td = sum(caps[k] for k in ("S2B_TD_MD5", "S2B_TD_RM", "S2B_TD_DOCKER", "S2B_TD_SCRATCH", "S2B_TD_CHECK"))
    total = setup + 3 * (arm + caps["S2B_ARM_MARGIN"] + caps["S2B_GATE"]) + td + caps["S2B_SCORE"]
    win = {k: int(v) for k, v in re.findall(r"\b(LAUNCH_WINDOW|S3_WINDOW)=(\d+)\b", sh)}
    check("C3 run_m0e.sh (source check): LAUNCH_WINDOW and S3_WINDOW = stop_plan's; HARD_END = launch + LAUNCH_WINDOW + S3_WINDOW; its "
          "stage 2b step caps sum, with v16's formula, to 4420 (S2B_HEALTH 900, Yannic 2026-11-10); stage 2b is clipped to "
          "HARD_END - S3_WINDOW and an arm with less than its minimum is not run",
          win == {"LAUNCH_WINDOW": c.LAUNCH_WINDOW, "S3_WINDOW": c.S3_WINDOW} and total == 4420 and caps["S2B_HEALTH"] == 900
          and "STAGE2B_CAP=$(( S2B_SETUP + 3 * (S2B_ARM + S2B_ARM_MARGIN + S2B_GATE) + S2B_TEARDOWN + S2B_SCORE ))" in sh
          and "S2B_ARM=$(( S2B_HEALTH + 2 * S2B_CLIENT + S2B_PROOF + S2B_STOP ))" in sh
          and "(( T2B_END > HARD_END - S3_WINDOW )) && T2B_END=$(( HARD_END - S3_WINDOW ))" in sh
          and "(( s >= S2B_ARM_MARGIN + 2 * S2B_CLIENT + S2B_PROOF + S2B_STOP + 60 ))" in sh, (total, win, caps))
    # v17: section 2a's commands are each bounded (rp_lib's `bounded`, clipped to HARD_END) and their caps sum to well below
    # the window, so even a launch at the S+300 cutoff with every section 2a step at its cap ends before HARD_END - 960:
    # stage 3's 960 s are never touched; what section 2a uses comes out of stage 2b's part of the window.
    img = {k: int(v) for k, v in re.findall(r"\b(IMG_[A-Z_0-9]+)=(\d+)\b", sh)}
    sec = sh[sh.index("# ---- 2a." if "# ---- 2a." in sh else "2a. v17: the image and the base tree"):sh.index('echo "[m0e] image and base tree ready')]
    # inspect calls at run time: img_ok (its one bounded inspect) before and after the pull, plus the environment read
    n_insp = sec.count('bounded "$IMG_INSPECT"') - 1 + sec.count("img_ok before") + sec.count("img_ok after")
    # v18 (Sol's v17 B1): each of the two helpers is followed by helper_gone, at most 5 x (rm 20 + ps 10 + 1 s)
    gone = sh[sh.index("helper_gone() {"):sh.index("run_helper() {")]
    n_help = sec.count('run_helper "$C2B" ')   # v19: both helpers under the stage 2b name; cleanup() is v17's again
    per_gone = 5 * (20 + 10 + 1) if ("for i in 1 2 3 4 5; do" in gone and 'clip 20' in gone and 'clip 10' in gone) else 10**6
    worst = n_insp * img["IMG_INSPECT"] + img["IMG_PULL"] + img["IMG_WRITE"] + img["IMG_TREE"] + img["IMG_TREE_MD5"] + 60 + 60 \
        + n_help * per_gone
    unbounded = [ln.strip() for ln in sec.splitlines() if re.search(r'"\$\{DOCKER\[@\]\}" (pull|run|image)', ln)
                 and "bounded " not in ln]
    check("C3b v17 section 2a: every docker call bounded; its caps sum (worst case, every step at its cap) leaves stage 3's S3_WINDOW s "
          "untouched even for a launch at S+300",
          not unbounded and n_insp == 3 and n_help == 2 and 300 + worst + 120 < 90 + c.LAUNCH_WINDOW and img["IMG_PULL"] == 120
          and 'timeout --signal=KILL "$s" "${DOCKER[@]}" run --rm --pull=never --network none --name "$name"' in sh
          and 'timeout --signal=KILL $(( s - 5 )) "$@"' in sh and "helper_gone" not in sh[sh.index("\ncleanup() {"):sh.index("on_signal()")],
          (worst, n_insp, n_help, unbounded[:3], img))

    env = c.envelope()
    vals = [round(v, 2) for v in env.values()]
    check("E1 envelope rows a-e (billed minutes from S)", vals == [51.08, 53.23, 53.98, 56.5, 57.5], vals)
    check("E2 v24: the bounded watching bound 57.5 and the session's last local command (S + CONFIRM_END + 90 = S+3540, "
          "59.0) are below Yannic's 60-GPU-min cap for this start",
          round(max(env.values()), 2) == 57.5 and c.CONFIRM_END + 90 == 3540 and (c.CONFIRM_END + 90) / 60 < 60.0,
          (round(max(env.values()), 2), c.CONFIRM_END + 90))

    src = (V2 / "box/operator/session.py").read_text()
    tree = ast.parse(src)
    old = (1080, 1140, 1200, 1270, 1320, 1560, 4570, 4600, 4660, 4790, 4835, 4840, 5080,
           1890, 1350, 1500, 2940, 2970, 3030, 3160, 3205, 3210, 3450, 3540)   # v24 / v26: and none of theirs
    nums = sorted({n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and n.value in old})
    check("W1 session.py (source check): no hard-coded v2, v3 or v24 deadline number", not nums, nums)
    check("W2 session.py (source check): the launch passes --hard-end-epoch S+BOX_HARD_END, retries use SP.retry_end, cleanup "
          "uses SP.stop_sequence, the fuse uses SP.FUSE_AT and its timeouts; the launcher is v3's",
          "--hard-end-epoch '+str(start_epoch+SP.BOX_HARD_END)" in src and "SP.retry_end(" in src and "SP.stop_sequence(" in src
          and "start_epoch+SP.FUSE_AT" in src and "str(SP.FUSE_STOP_TIMEOUT)" in src and "str(SP.FUSE_STATUS_TIMEOUT)" in src
          and "serving/m0e_20261116_v28/box/detached.sh" in src and "m0e_20261105_v2" not in src and "m0e_20261105_v3" not in src and "m0e_20261105_v4" not in src and "m0e_20261105_v5" not in src and "m0e_20261105_v6" not in src and "m0e_20261105_v7" not in src and "m0e_20261105_v8" not in src)
    check("W3 run_m0e.sh (source check): --hard-end-epoch only lowers HARD_END = launch + LAUNCH_WINDOW + S3_WINDOW; stages end "
          "120 s before it; stage 3 gets min(its start + S3_WINDOW, HARD_END)",
          bool(re.search(r"\(\( HARD_END_ARG > 0 && HARD_END_ARG < HARD_END \)\) && HARD_END=\$HARD_END_ARG", sh))
          and "HARD_END=$(( START + LAUNCH_WINDOW + S3_WINDOW ))" in sh and "STAGE_END=$(( HARD_END - 120 ))" in sh
          and "H3=$(( T3S + S3_WINDOW ))" in sh and "(( H3 < HARD_END )) && HARD_END=$H3" in sh)
    n = sum(RESULTS)
    print(f"M0E_STOP_PLAN_TESTS {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
