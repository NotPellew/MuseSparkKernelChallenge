#!/usr/bin/env python3
"""Real-process fixtures for the operator session's command wrapper and the independent fuse (Sol's re-check of
companion v1, findings 2 and 3; both inherited from v16). No VM, no cloud tool, no network: every command is a local
bash / python3 script under the test's own scratch; the real h200/vmctl.sh is never run.

  python3 -I -B serving/m0e_companion_20261109_v2/tests/test_operator_procs.py [--json OUT]     (run inside dev-job)

The code under test is EXTRACTED from session.py (AST) and executed with a private ops dir and event list:
  v2: members, kill_left, end_group, run_group, cmd        (this packet)
  v1: cmd                                                  (serving/m0e_companion_20261109, = v16's code)
and the fuse script is produced by session.py's own `emergency.write_text(...)` statement with a private root, a private
hold file, a fake vmctl.sh and small fuse constants (v2: fuse_call TERM at FUSE_*_TIMEOUT - 10 / - 5 s, KILL at
FUSE_*_TIMEOUT, to each call's own session and group).
P* command wrapper, F* fuse. Fail-first: the P1-P7 / P10 and F1-F2 reproductions must BREAK on v1 and HOLD on v2.
Every process a fixture starts is killed by the fixture afterwards (owned session / pid), whatever the result.
"""
import ast
import json
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKT = HERE.parent
REPO = PKT.parents[1]
V1 = REPO / "serving/m0e_companion_20261109"
RESULTS, ROWS = [], []
EPS = 0.15   # allowed lateness past a command's timeout (scheduling; MEASURED values are printed)


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{str(detail)[:300]}]" if detail else ""), flush=True)


def alive(pid):
    try:
        st = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
        return st[0] != "Z"
    except (FileNotFoundError, ProcessLookupError, IndexError):
        return False


def kill_hard(pid):
    for f in (lambda: os.killpg(pid, signal.SIGKILL), lambda: os.kill(pid, signal.SIGKILL)):
        try:
            f()
        except (ProcessLookupError, PermissionError):
            pass


def load(pkt: Path, names, td: Path):
    src = (pkt / "box/operator/session.py").read_text()
    code = "\n\n".join(ast.get_source_segment(src, n) for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in names)
    ops = td / f"ops_{pkt.name}"
    ops.mkdir(exist_ok=True)
    events = []
    ns = {"Path": Path, "os": os, "signal": signal, "subprocess": subprocess, "time": time, "ops": ops,
          "event": lambda label, **kw: events.append({"event": label, **kw})}   # session.py's signature: event(label, **kw)
    exec(compile(code, f"{pkt.name}/session.py(extracted)", "exec"), ns)
    return ns, events


def script(td: Path, name: str, body: str) -> Path:
    p = td / name
    p.write_text("#!/usr/bin/env bash\n" + body)
    p.chmod(0o755)
    return p


PY_SLEEP = "python3 -c 'import time; time.sleep(30)'"
PY_IGN = "python3 -c 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)'"
CASES = {  # name -> (script body writing the descendant's pid to $1, timeout, expectation on v2)
    "P1": ("Sol's case: a shell whose python child sleeps (no TERM handler), timeout 0.3 s",
           f"{PY_SLEEP} &\necho $! > \"$1\"\nwait\n", 0.3, "group"),
    "P2": ("a shell and a child that both ignore TERM, timeout 2 s",
           f"trap '' TERM\n{PY_IGN} &\necho $! > \"$1\"\nwait\n", 2.0, "group"),
    "P3": ("a grandchild that left the process group (setpgid), keeping session and environment",
           "python3 -c 'import os, time; os.setpgid(0, 0); time.sleep(30)' &\necho $! > \"$1\"\nwait\n", 1.5, "found"),
    "P4": ("a grandchild that left the session (setsid), keeping the environment",
           "python3 -c 'import os, time; os.setsid(); time.sleep(30)' &\necho $! > \"$1\"\nwait\n", 1.5, "found"),
    "P6": ("a normal exit (rc 0) that leaves a background child with its descriptors closed",
           "sleep 30 > /dev/null 2>&1 < /dev/null &\necho $! > \"$1\"\nexit 0\n", 5.0, "found_normal"),
}


def run_case(ns, events, cid, td: Path):
    desc, body, timeout, _ = CASES[cid]
    s = script(td, f"{cid}_{len(events)}_{time.monotonic_ns()}.sh", body)
    pidf = td / f"{s.name}.pid"
    t0 = time.monotonic()
    rc, out, err = ns["cmd"](cid, ["bash", str(s), str(pidf)], timeout)
    el = time.monotonic() - t0
    time.sleep(0.2)   # let a KILLed process disappear from /proc before looking
    child = int(pidf.read_text()) if pidf.exists() and pidf.read_text().strip() else None
    a = bool(child) and alive(child)
    if child:
        kill_hard(child)
    surv = [e for e in events if e["event"] == "OPERATOR_COMMAND_SURVIVORS" and e["command"] == cid]
    return {"rc": rc, "elapsed": round(el, 3), "timeout": timeout, "child_alive": a, "survivor_events": surv, "child": child}


def p5_escapee(ns, td: Path, hold_pipe: bool, timeout: float):
    """setsid + an emptied environment: neither the group, the session nor the token can find it (the stated residual);
    the wrapper must still return by its deadline, also when the escapee keeps the output pipe open."""
    redir = "" if hold_pipe else " > /dev/null 2>&1 < /dev/null"
    s = script(td, f"P5_{int(hold_pipe)}.sh",
               f"setsid env -i /usr/bin/python3 -c 'import time; time.sleep(30)'{redir} &\necho $! > \"$1\"\nsleep 30\n")
    pidf = td / f"{s.name}.pid"
    t0 = time.monotonic()
    rc, _, _ = ns["cmd"]("P5", ["bash", str(s), str(pidf)], timeout)
    el = time.monotonic() - t0
    child = int(pidf.read_text()) if pidf.exists() else None
    a = bool(child) and alive(child)
    if child:
        kill_hard(child)
    return rc, el, a


def p7_interrupt(ns, events, td: Path):
    """The session's SIGTERM/SIGINT handler raises inside a running command (session.py interrupt()); here a timer does."""
    s = script(td, f"P7_{time.monotonic_ns()}.sh", f"{PY_SLEEP} &\necho $! > \"$1\"\nwait\n")
    pidf = td / f"{s.name}.pid"

    def boom(sig, frame):
        raise RuntimeError("OPERATOR_SIGNAL_15")
    old = signal.signal(signal.SIGALRM, boom)
    signal.setitimer(signal.ITIMER_REAL, 0.6)
    raised = None
    t0 = time.monotonic()
    try:
        ns["cmd"]("P7", ["bash", str(s), str(pidf)], 20)
    except RuntimeError as e:
        raised = str(e)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    el = time.monotonic() - t0
    time.sleep(0.2)
    child = int(pidf.read_text()) if pidf.exists() else None
    a = bool(child) and alive(child)
    if child:
        kill_hard(child)
    return raised, el, a, [e for e in events if e["event"] == "P7"]


def p10_stop_callback(ns, td: Path, timeout: float):
    """Sol's stop-callback path: session.py runs `cmd('stop_attemptN', ['bash','h200/vmctl.sh','stop'], t)` from the repo
    root. A fake vmctl.sh whose cloud-CLI child ignores TERM; the real vmctl.sh is never involved."""
    root = td / f"root_{time.monotonic_ns()}"
    (root / "h200").mkdir(parents=True)
    pidf = root / "cli.pid"
    script(root / "h200", "vmctl.sh", f"{PY_IGN} &\necho $! > {shlex.quote(str(pidf))}\nwait\n")
    cwd = os.getcwd()
    os.chdir(root)
    try:
        t0 = time.monotonic()
        rc, _, _ = ns["cmd"]("stop_attempt1", ["bash", "h200/vmctl.sh", "stop"], timeout)
        el = time.monotonic() - t0
    finally:
        os.chdir(cwd)
    time.sleep(0.2)
    child = int(pidf.read_text()) if pidf.exists() else None
    a = bool(child) and alive(child)
    if child:
        kill_hard(child)
    return rc, el, a


# ------------------------------------------------------------------------------------------ the fuse
class FakeSP:
    FUSE_STOP_TIMEOUT = 11
    FUSE_STATUS_TIMEOUT = 6


def fuse_script(pkt: Path, td: Path, stop_body: str, status_body: str):
    src = (pkt / "box/operator/session.py").read_text()
    node = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == "write_text"
                and isinstance(n.value.func.value, ast.Name) and n.value.func.value.id == "emergency")
    root, ops = td / "root", td / "ops"
    (root / "h200").mkdir(parents=True)
    ops.mkdir()
    (ops / "hold_original").write_text("hold\n")
    script(root / "h200", "vmctl.sh", f'case "$1" in\n stop) {stop_body} ;;\n status) {status_body} ;;\nesac\n')
    em = td / "emergency_stop.sh"
    exec(compile(ast.Module(body=[node], type_ignores=[]), "session.py(emergency)", "exec"),
         {"emergency": em, "root": root, "ops": ops, "shlex": shlex, "str": str, "SP": FakeSP})
    return em, ops / "emergency_stop.log", root


def run_fuse(pkt: Path, td: Path, stop_body: str, status_body: str, watch: float):
    em, log, root = fuse_script(pkt, td, stop_body, status_body)
    t0 = time.monotonic()
    token = f"M0E_FUSE_TEST={os.getpid()}.{time.monotonic_ns()}"
    p = subprocess.Popen(["bash", str(em)], start_new_session=True, env=dict(os.environ, M0E_FUSE_TEST=token.split("=", 1)[1]))
    try:
        p.wait(timeout=watch)
        done = True
    except subprocess.TimeoutExpired:
        done = False
    el = time.monotonic() - t0
    text = log.read_text() if log.exists() else ""
    time.sleep(0.3)
    sid_left = []   # every process the fuse started, wherever its session went (setsid keeps the environment token)
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                st = (d / "stat").read_text().rsplit(") ", 1)[1].split()
                if st[0] != "Z" and (int(st[3]) == p.pid or token.encode() in (d / "environ").read_bytes().split(b"\0")):
                    sid_left.append(int(d.name))
            except (OSError, IndexError, ValueError):
                pass
    kill_hard(p.pid)
    for q in sid_left:
        kill_hard(q)
    try:
        p.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    return {"done": done, "elapsed": round(el, 2), "status_reached": "state STOPPED" in text,
            "stop_entered": "STOP_ENTERED" in text, "final_date": text.count("UTC") >= 2, "left_in_session": sid_left,
            "script": em.read_text().splitlines()[6:8]}


def main() -> int:
    out_json = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    rep = {}
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tds:
        td = Path(tds)
        v2, ev2 = load(PKT, {"members", "kill_left", "end_group", "run_group", "cmd"}, td)
        v1, ev1 = load(V1, {"cmd"}, td)
        # ---- P1-P4, P6: each on v1 (must break) and v2 (must hold)
        for cid, (desc, _, timeout, kind) in CASES.items():
            r1, r2 = run_case(v1, ev1, cid, td), run_case(v2, ev2, cid, td)
            hold = (not r2["child_alive"] and r2["elapsed"] <= timeout + EPS
                    and (r2["rc"] == 124 if kind != "found_normal" else r2["rc"] == 0)
                    and (bool(r2["survivor_events"]) if kind in ("found", "found_normal") else not r2["survivor_events"]))
            broke = r1["child_alive"]
            check(f"{cid} {desc}: v1 leaves it running ({'BROKEN' if broke else 'not reproduced'}); v2 rc {r2['rc']}, gone, "
                  f"{'logged as a survivor' if kind != 'group' else 'killed with its group'}, back in {r2['elapsed']} s "
                  f"(timeout {timeout})", broke and hold, {"v1": r1, "v2": r2})
            ROWS.append({"id": cid, "case": desc, "v1": "BROKEN: descendant alive" if broke else "held",
                         "v2": f"rc {r2['rc']}, descendant gone, {r2['elapsed']} s of {timeout}"
                               + (", survivor logged" if r2["survivor_events"] else "")})
        # ---- P5: the stated residual (setsid + empty environment)
        for hold_pipe in (False, True):
            rc, el, a = p5_escapee(v2, td, hold_pipe, 1.5)
            check(f"P5{'b' if hold_pipe else 'a'} stated residual: a setsid child with an emptied environment"
                  f"{' holding the output pipe' if hold_pipe else ''} is not found (it is still alive: {a}); the wrapper "
                  f"still returns by its deadline ({el:.3f} s of 1.5)", rc == 124 and el <= 1.5 + EPS, (rc, el, a))
            ROWS.append({"id": f"P5{'b' if hold_pipe else 'a'}", "case": "setsid + env -i escapee (residual, stated)",
                         "v1": "n/a", "v2": f"rc {rc}, back in {el:.3f} s of 1.5; escapee alive={a} (not detectable)"})
        # ---- P7: interruption
        r1, r2 = p7_interrupt(v1, ev1, td), p7_interrupt(v2, ev2, td)
        check("P7 an interruption (the session's signal handler raising) during a command: v1 leaves the grandchild running "
              "(BROKEN); v2 kills the group, logs 'interrupted' and re-raises", r1[0] and r1[2] and r2[0] and not r2[2]
              and r2[3] and r2[3][-1].get("rc") == "interrupted", {"v1": r1[:3], "v2": r2})
        ROWS.append({"id": "P7", "case": "interruption during a command", "v1": "BROKEN: grandchild alive" if r1[2] else "held",
                     "v2": f"re-raised after {r2[1]:.2f} s, grandchild gone, 'interrupted' logged"})
        # ---- P10: Sol's stop-callback path
        a1, a2 = p10_stop_callback(v1, td, 1.0), p10_stop_callback(v2, td, 1.0)
        check(f"P10 the stop callback's form (bash h200/vmctl.sh stop, a TERM-ignoring CLI child, timeout 1 s): v1 leaves the "
              f"CLI running (BROKEN); v2 rc {a2[0]}, gone, back in {a2[1]:.3f} s", a1[2] and a2[0] == 124 and not a2[2]
              and a2[1] <= 1.0 + EPS, {"v1": a1, "v2": a2})
        ROWS.append({"id": "P10", "case": "stop callback with a TERM-ignoring CLI child", "v1": "BROKEN: CLI alive" if a1[2] else "held",
                     "v2": f"rc {a2[0]}, gone, {a2[1]:.3f} s of 1.0"})
        # ---- P8: the deadline holds at several timeouts, also with TERM ignored everywhere and an escapee on the pipe
        lat = []
        for t in (1.0, 3.0, 6.0):
            s = script(td, f"P8_{t}.sh", f"trap '' TERM\n{PY_IGN} &\necho $! > \"$1\"\nwait\n")
            pidf = td / f"P8_{t}.pid"
            t0 = time.monotonic()
            rc, _, _ = v2["cmd"]("P8", ["bash", str(s), str(pidf)], t)
            el = time.monotonic() - t0
            time.sleep(0.2)
            c = int(pidf.read_text())
            gone = not alive(c)
            kill_hard(c)
            lat.append((t, round(el, 3), rc, gone))
        check("P8 v2 returns by its timeout (+0.15 s) at 1, 3 and 6 s with TERM ignored by the whole tree, and leaves nothing",
              all(el <= t + EPS and rc == 124 and g for t, el, rc, g in lat), lat)
        # ---- P9: normal behaviour unchanged
        rc, out, err = v2["cmd"]("P9a", ["bash", "-c", "echo out; echo err >&2; exit 3"], 10)
        rc2, out2, _ = v2["cmd"]("P9b", ["cat"], 10, b"abc\n")
        rc3, out3, _ = v1["cmd"]("P9a", ["bash", "-c", "echo out; echo err >&2; exit 3"], 10)
        files = (v2["ops"] / "P9a.stdout").read_bytes() == b"out\n" and (v2["ops"] / "P9a.stderr").read_bytes() == b"err\n"
        evs = [e for e in ev2 if e["event"] == "P9a"]
        check("P9 a normal command: the same rc / stdout / stderr as v1, stdin data passed, outputs written, one event with rc",
              (rc, out, err) == (3, b"out\n", b"err\n") == (rc3, out3, b"err\n") and (rc2, out2) == (0, b"abc\n") and files
              and evs and evs[-1]["rc"] == 3, ((rc, out, err), (rc2, out2), evs[-1:]))
        t0 = time.monotonic()
        for _ in range(20):
            v2["members"](0, b"M0E_OPERATOR_CMD=0.none")
        scan = (time.monotonic() - t0) / 20
        check(f"P11 one leftover scan of /proc costs {scan * 1000:.1f} ms (MEASURED; one per command)", scan < 0.5, scan)
        rep["scan_s"] = round(scan, 4)
        # ---- F: the fuse, from session.py's own write_text statement (small constants: stop 11 s, status 6 s)
        hang = "trap '' TERM; echo STOP_ENTERED; " + PY_IGN + " & while :; do sleep 0.2; done"
        ok_status = "echo 'state STOPPED'"
        hang_status = "trap '' TERM; " + PY_IGN + " & while :; do sleep 0.2; done"
        res = {}

        def fz(key, pkt, stop, status, watch):
            d = td / f"fuse_{key}"
            d.mkdir()
            res[key] = run_fuse(pkt, d, stop, status, watch)
        th = [threading.Thread(target=fz, args=a) for a in (
            ("F1_v1", V1, hang, ok_status, 21), ("F1_v2", PKT, hang, ok_status, 21),
            ("F2_v1", V1, hang, hang_status, 21), ("F2_v2", PKT, hang, hang_status, 21),
            ("F3_v2", PKT, "echo STOP_ENTERED", ok_status, 21),
            ("F5_v1", V1, "echo STOP_ENTERED; " + PY_SLEEP + " > /dev/null 2>&1 & exit 0", ok_status, 21),
            ("F5_v2", PKT, "echo STOP_ENTERED; " + PY_SLEEP + " > /dev/null 2>&1 & exit 0", ok_status, 21))]
        for t in th:
            t.start()
        for t in th:
            t.join()
        f1, f2 = res["F1_v1"], res["F1_v2"]
        check(f"F1 Sol's case: the fuse's stop ignores TERM (with a TERM-ignoring child): v1 still running after 21 s, status "
              f"never reached (BROKEN); v2 KILLs the stop at 11 s and the status call runs; done in {f2['elapsed']} s; nothing "
              "left in its session", not f1["done"] and not f1["status_reached"] and f2["done"] and f2["stop_entered"]
              and f2["status_reached"] and f2["elapsed"] <= 11 + 2 and not f2["left_in_session"] and f2["final_date"], {"v1": f1, "v2": f2})
        g1, g2 = res["F2_v1"], res["F2_v2"]
        check(f"F2 both fuse calls ignore TERM: v1 still running after 21 s (BROKEN); v2 ends both by their fixed times (11 + 6 "
              f"s): done in {g2['elapsed']} s, its last line written, nothing left", not g1["done"] and g2["done"]
              and g2["elapsed"] <= 11 + 6 + 2 and g2["final_date"] and not g2["left_in_session"], {"v1": g1, "v2": g2})
        h = res["F3_v2"]
        check(f"F3 control: a stop that returns at once, then status: done in {h['elapsed']} s, status reached",
              h["done"] and h["status_reached"] and h["elapsed"] < 3, h)
        k1, k2 = res["F5_v1"], res["F5_v2"]
        check(f"F5 the stop's leader exits at once but leaves its CLI child running: v1 leaves the child behind (BROKEN); v2 kills "
              f"what is left of the call's group, runs status, done in {k2['elapsed']} s, nothing left",
              k1["done"] and k1["left_in_session"] and k2["done"] and k2["status_reached"] and not k2["left_in_session"], {"v1": k1, "v2": k2})
        ROWS.append({"id": "F5", "case": "fuse stop exits, its CLI child stays", "v1": "BROKEN: child left" if k1["left_in_session"] else "held",
                     "v2": f"child killed with the call's group, status reached={k2['status_reached']}, {k2['elapsed']} s"})
        src = (PKT / "box/operator/session.py").read_text()
        check("F4 source: the fuse's KILL times are the stop plan's allocations (stop: TERM 170, KILL 180 = FUSE_STOP_TIMEOUT; "
              "status: TERM 55, KILL 60 = FUSE_STATUS_TIMEOUT), so CONFIRM_END = FUSE_AT + 240 still bounds the fuse; no "
              "timeout(1) group semantics relied on; it stays armed before the start by the same systemd-run call",
              "'fuse_call '+str(SP.FUSE_STOP_TIMEOUT-10)+' '+str(SP.FUSE_STOP_TIMEOUT)+' bash h200/vmctl.sh stop" in src
              and "fuse_call '+str(SP.FUSE_STATUS_TIMEOUT-5)+' '+str(SP.FUSE_STATUS_TIMEOUT)+' bash h200/vmctl.sh status" in src
              and "timeout " not in src[src.index("emergency.write_text("):src.index("must('fuse_syntax'")]
              and "must('fuse_arm',['systemd-run','--user','--unit='+fuse,'--on-calendar='+deadline" in src
              and src.index("must('fuse_arm'") < src.index("must('start',"))
        for k, (v, w) in {"F1": (f1, f2), "F2": (g1, g2)}.items():
            ROWS.append({"id": k, "case": "fuse stop ignores TERM" + (", status too" if k == "F2" else ""),
                         "v1": "BROKEN: still running after 21 s, status never reached" if not v["done"] else "held",
                         "v2": f"done in {w['elapsed']} s (bound {11 if k == 'F1' else 17} s), status reached={w['status_reached']}"})
        rep["fuse"] = res
    rep["rows"] = ROWS
    n = sum(RESULTS)
    print(f"M0E_OPERATOR_PROCS_TESTS {n}/{len(RESULTS)} OK")
    if out_json:
        Path(out_json).write_text(json.dumps(rep, indent=1, default=str) + "\n")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
