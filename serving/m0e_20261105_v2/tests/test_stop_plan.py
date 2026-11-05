#!/usr/bin/env python3
"""Fake-clock fixtures for box/operator/stop_plan.py: slow, failing, raising and never-stopping fake vmctl, hanging status,
early and late cleanup; the retry deadline; the envelope; how session.py and run_m0e.sh are wired (source checks, labelled).
No VM, no subprocess, no network.   python3 -I -B serving/m0e_20261105_v2/tests/test_stop_plan.py"""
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


def stops_of(w):
    return [(rel(a), rel(b)) for k, a, b, _ in w.cmds if k == "stop"]


def main() -> int:
    c = SP
    check("C1 deadline order: box hard end < poll end < recovery end; attempt 1 timeout ends before attempt 2; attempt 2 ends "
          "before the fuse", c.BOX_HARD_END < c.POLL_END < c.RECOVERY_END
          and c.RECOVERY_END + 1 + c.STOP1_TIMEOUT <= c.STOP2_AT < c.STOP_SESSION_END < c.FUSE_AT and c.CONFIRM_END == 1560)

    w = World(c.RECOVERY_END + 1, ["ok"])
    st, n = w.run()
    check("F1 normal: one attempt at S+1141, STOPPED observed by S+1176", st == "STOPPED" and n == 1 and rel(w.t) <= 1176,
          (st, n, rel(w.t), stops_of(w)))

    w = World(c.RECOVERY_END + 1, ["hang", "ok"])
    st, n = w.run()
    s = stops_of(w)
    check("F2 slow vmctl: attempt 1 runs to its 120 s timeout, attempt 2 starts by S+1270 and ends by S+1315, STOPPED",
          st == "STOPPED" and n == 2 and s[0][1] <= 1261.1 and s[1][0] <= 1270.3 and s[1][1] <= 1315, (st, s, rel(w.t)))

    w = World(c.RECOVERY_END + 1, ["fail", "fail"])
    st, n = w.run()
    s = stops_of(w)
    check("F3 failing vmctl: two attempts, none running at or after S+1315; the fuse's stop is seen by S+1355",
          st == "STOPPED" and n == 2 and all(b < c.STOP_SESSION_END for _, b in s) and rel(w.t) <= 1355, (st, s, rel(w.t)))

    w = World(c.RECOVERY_END + 1, ["fail", "fail"], fuse_ok=False)
    st, n = w.run()
    check("F4 cloud never stops: STOP_NOT_CONFIRMED, the session stops watching by S+1560, still exactly two attempts",
          st != "STOPPED" and n == 2 and rel(w.t) <= 1560 and [e for e, _ in w.events].count("STOP_NOT_CONFIRMED") == 1,
          (st, n, rel(w.t)))

    w = World(c.RECOVERY_END + 1, ["hang", "hang"], fuse_ok=False, status_hang=True)
    st, n = w.run()
    reads = [b - a for k, a, b, _ in w.cmds if k == "status"]
    check("F5 hanging status and hanging stop: every status read <= 20 s, returns by S+1560", st != "STOPPED" and
          max(reads) <= c.STATUS_TIMEOUT and rel(w.t) <= 1560, (len(reads), rel(w.t)))

    w = World(400, ["hang", "ok"])
    st, n = w.run()
    s = stops_of(w)
    check("F6 early cleanup (exception at S+400): attempt 2 at attempt 1 + 130 s", st == "STOPPED" and n == 2 and s[1][0] <= 530.3,
          (st, s))

    w = World(1300, ["ok"], fuse_ok=True)
    st, n = w.run()
    s = stops_of(w)
    check("F7 late cleanup at S+1300 (not reachable by the deadlines; defensive): attempt cut at S+1315, no second, fuse "
          "stop observed", st == "STOPPED" and n == 1 and s[0][1] <= 1315, (st, s, rel(w.t)))

    w = World(c.RECOVERY_END + 1, ["raise", "ok"])
    st, n = w.run()
    check("F8 a raising vmctl call does not end the sequence; attempt 2 still runs", st == "STOPPED" and n == 2,
          (st, n, [e for e in w.events if e[0] == "STOP_ATTEMPT"]))

    w = World(c.RECOVERY_END + 1, ["fail", "fail"])
    w.run()
    over = [(rel(a), rel(b)) for k, a, b, _ in w.cmds if k == "stop" and b > S + c.STOP_SESSION_END]
    check("F9 no session stop command overlaps the fuse window", not over, over)

    m = 5000.0
    r = [c.retry_end(S, m, S + 1100, "poll_x") - m, c.retry_end(S, m, S + 1139.5, "fetch") - m,
         c.retry_end(S, m, S + 1200, "fetch") - m, c.retry_end(S, m, S + 200, "remote_pins") - m,
         c.retry_end(S, m, S + 10, "ssh_ready") - m, c.retry_end(None, m, 0, "x") - m]
    check("R1 retry deadline: 40 s left at S+1100, 0.5 at S+1139.5, 0 after S+1140, pre-launch steps by S+290, 180 s per step",
          r == [40.0, 0.5, 0.0, 90.0, 180.0, 180.0], r)

    env = c.envelope()
    vals = [round(v, 2) for v in env.values()]
    check("E1 envelope rows a-e (billed minutes from S)", vals == [19.58, 21.73, 22.48, 25.0, 26.0], vals)
    check("E2 the watching bound fits the remaining budget: 11.72 + 26.0 <= 45", 11.72 + max(env.values()) <= 45.0,
          round(11.72 + max(env.values()), 2))

    src = (V2 / "box/operator/session.py").read_text()
    tree = ast.parse(src)
    nums = sorted({n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and n.value in (1080, 1140, 1200, 1270, 1320, 1560)})
    check("W1 session.py (source check): no hard-coded 1080 / 1140 / 1200 / 1270 / 1320 / 1560 deadline left", not nums, nums)
    check("W2 session.py (source check): the launch passes --hard-end-epoch S+BOX_HARD_END, retries use SP.retry_end, cleanup "
          "uses SP.stop_sequence, the fuse uses SP.FUSE_AT and its timeouts",
          "--hard-end-epoch '+str(start_epoch+SP.BOX_HARD_END)" in src and "SP.retry_end(" in src and "SP.stop_sequence(" in src
          and "start_epoch+SP.FUSE_AT" in src and "str(SP.FUSE_STOP_TIMEOUT)" in src and "str(SP.FUSE_STATUS_TIMEOUT)" in src)
    sh = (V2 / "box/run_m0e.sh").read_text()
    check("W3 run_m0e.sh (source check): --hard-end-epoch only lowers HARD_END = launch + 960; stages end 120 s before it",
          bool(re.search(r"\(\( HARD_END_ARG > 0 && HARD_END_ARG < HARD_END \)\) && HARD_END=\$HARD_END_ARG", sh))
          and "STAGE_END=$(( HARD_END - 120 ))" in sh)
    n = sum(RESULTS)
    print(f"M0E_STOP_PLAN_TESTS {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
