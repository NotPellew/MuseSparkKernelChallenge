#!/usr/bin/env python3
"""Real-process, real-systemd fixtures for the operator command runner, the cleanup and the independent fuse (companion v3,
T3 decision B: one transient systemd user scope = one cgroup per command). No VM, no cloud tool, no network: every command
is a local bash / python3 script in the test's scratch; the real h200/vmctl.sh is never run. Run inside dev-job:

  python3 -I -B serving/m0e_companion_20261109_v3/tests/test_operator_procs.py [--json OUT]

The code under test is EXTRACTED from each packet's session.py (AST) and run with a private ops dir and event list:
  v3: CG_ROOT / UNIT_N, cg_root, cg_state, cg_procs, end_scope, run_scoped, cmd        (this packet)
  v2: members, kill_left, end_group, run_group, cmd                                   (serving/m0e_companion_20261109_v2)
  v1: cmd = v16's code                                                                (serving/m0e_companion_20261109)
The cleanup case runs each packet's real cleanup() (v3: with cleanup_recover / _hold / _stop / deferred) with local stubs
for the remote steps and a fake h200/vmctl.sh; the fuse cases render each packet's own `emergency.write_text(...)`.
Fail-first: every reproduction from Sol's re-checks of companion v1 (P1, P10, F1) and v2 (N1, N2, I1, C1, F6) must BREAK
on the old code and HOLD on v3. A bystander unit and a plain sleeper outside every unit of the job must survive everything.
Every process a fixture starts is killed by the fixture afterwards (its own pid, unit or scope), whatever the result.
"""
import ast
import json
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKT = HERE.parent
REPO = PKT.parents[1]
V1 = REPO / "serving/m0e_companion_20261109"
V2 = REPO / "serving/m0e_companion_20261109_v2"
RESULTS, ROWS = [], []
EPS = 0.25   # allowed lateness past a command's timeout (scheduling, one systemctl call); MEASURED values are printed
STAMP = "T" + os.urandom(4).hex()
PY_SLEEP = "/usr/bin/python3 -c 'import time; time.sleep(60)'"
PY_IGN = "/usr/bin/python3 -c 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'"
V3_NAMES = {"cg_root", "cg_state", "cg_procs", "end_scope", "run_scoped", "cmd"}
V2_NAMES = {"members", "kill_left", "end_group", "run_group", "cmd"}


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{str(detail)[:400]}]" if detail else ""), flush=True)


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[0] != "Z"
    except (FileNotFoundError, ProcessLookupError, IndexError, TypeError):
        return False


def kill_own(pid):
    """The fixture's own recorded process (a v1 / v2 leftover): KILL it so nothing outlives the test."""
    if pid and alive(pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def units(pattern):
    r = subprocess.run(["systemctl", "--user", "list-units", "--all", "--plain", "--no-legend", pattern], capture_output=True, text=True, timeout=10)
    return [ln.split()[0] for ln in r.stdout.splitlines() if ln.strip()]


def load(pkt: Path, names: set, td: Path, label: str):
    src = (pkt / "box/operator/session.py").read_text()
    nodes = [n for n in ast.parse(src).body if (isinstance(n, ast.FunctionDef) and n.name in names)
             or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("CG_ROOT", "UNIT_N") for t in n.targets))]
    code = "\n\n".join(ast.get_source_segment(src, n) for n in nodes)
    ops = td / f"ops_{label}"
    ops.mkdir(exist_ok=True)
    events = []
    import re
    ns = {"Path": Path, "os": os, "signal": signal, "subprocess": subprocess, "time": time, "re": re, "ops": ops, "stamp": STAMP + label,
          "event": lambda lab, **kw: events.append({"event": lab, **kw})}   # session.py's signature: event(label, **kw)
    exec(compile(code, f"{label}/session.py(extracted)", "exec"), ns)
    return ns, events


def script(d: Path, name: str, body: str) -> Path:
    p = d / name
    p.write_text("#!/usr/bin/env bash\n" + body)
    p.chmod(0o755)
    return p


CASES = {  # id -> (description, script body writing the descendant's pid to $1, timeout, expected rc on v3, v3 logs a finding)
    "P1": ("Sol v1: a shell whose python child sleeps (no TERM handler), timeout 0.3 s", f"{PY_SLEEP} &\necho $! > \"$1\"\nwait\n", 0.3, 124, False),
    "P2": ("a shell and a child that both ignore TERM, timeout 2 s", f"trap '' TERM\n{PY_IGN} &\necho $! > \"$1\"\nwait\n", 2.0, 124, False),
    "P3": ("a child that left the process group (setpgid)", "/usr/bin/python3 -c 'import os, time; os.setpgid(0, 0); time.sleep(60)' &\necho $! > \"$1\"\nwait\n", 1.5, 124, False),
    "P4": ("a child that left the session (setsid), environment kept", "setsid /usr/bin/python3 -c 'import time; time.sleep(60)' &\necho $! > \"$1\"\nwait\n", 1.5, 124, False),
    "P5": ("a child that left the session AND emptied its environment (setsid env -i): v2's stated residual",
           "setsid env -i /usr/bin/python3 -c 'import time; time.sleep(60)' > /dev/null 2>&1 < /dev/null &\necho $! > \"$1\"\nsleep 60\n", 1.5, 124, False),
    "D1": ("a double-forked grandchild that writes its own pid, timeout 1.5 s",
           "( ( /usr/bin/python3 -c 'import os, sys, time; open(sys.argv[1], \"w\").write(str(os.getpid())); time.sleep(60)' \"$1\" > /dev/null 2>&1 < /dev/null & ) & )\nsleep 60\n", 1.5, 124, False),
    "P6": ("a normal exit (rc 0) leaving a background child, environment kept", "sleep 60 > /dev/null 2>&1 < /dev/null &\necho $! > \"$1\"\nexit 0\n", 5.0, 0, True),
    "N1": ("Sol v2: a normal exit leaving an environment-cleared child in the same session",
           f"env -i {PY_SLEEP} > /dev/null 2>&1 < /dev/null &\necho $! > \"$1\"\nsleep 0.2\nexit 0\n", 2.0, 0, True),
    "N2": ("Sol v2: a normal exit leaving a setsid + env -i child (v2's P5 on the successful path)",
           f"setsid env -i {PY_SLEEP} > /dev/null 2>&1 < /dev/null &\necho $! > \"$1\"\nsleep 0.2\nexit 0\n", 2.0, 0, True),
    "D2": ("a normal exit leaving a double-forked setsid + env -i grandchild",
           "( ( setsid env -i /usr/bin/python3 -c 'import os, sys, time; open(sys.argv[1], \"w\").write(str(os.getpid())); time.sleep(60)' \"$1\" > /dev/null 2>&1 < /dev/null & ) & )\nsleep 0.3\nexit 0\n", 2.0, 0, True),
}
OLD_BREAKS = {"P1": ("v1",), "P2": ("v1",), "P3": ("v1",), "P4": ("v1",), "P5": ("v1", "v2"), "D1": ("v1",), "P6": ("v1",),
              "N1": ("v1", "v2"), "N2": ("v1", "v2"), "D2": ("v1", "v2")}


def run_case(ns, events, cid, td: Path):
    desc, body, timeout, _, _ = CASES[cid]
    s = script(td, f"{cid}_{time.monotonic_ns()}.sh", body)
    pidf = td / f"{s.name}.pid"
    n0 = len(events)
    t0 = time.monotonic()
    rc, out, err = ns["cmd"](cid, ["bash", str(s), str(pidf)], timeout)
    el = time.monotonic() - t0
    time.sleep(0.3)   # the double fork writes its pid a moment later; a KILLed process leaves /proc
    child = None
    for _ in range(20):
        if pidf.exists() and pidf.read_text().strip():
            child = int(pidf.read_text().strip())
            break
        time.sleep(0.05)
    a = alive(child)
    kill_own(child)
    found = [e for e in events[n0:] if e["event"] == "OPERATOR_COMMAND_SURVIVORS"]
    return {"rc": rc, "elapsed": round(el, 3), "timeout": timeout, "child_alive": a, "findings": found, "child": child}


def sender(delay, sig=signal.SIGTERM):
    """An outside process that sends the session's interrupt to this (single-threaded) test process after `delay` s."""
    return subprocess.Popen(["bash", "-c", f"sleep {delay}; kill -{int(sig)} {os.getpid()}"])


def interrupt_case(ns, events, td: Path, delay, timeout, label):
    """The session's raising handler (session.py interrupt()) on SIGTERM; the signal arrives `delay` s into the command."""
    s = script(td, f"{label}_{time.monotonic_ns()}.sh", f"trap '' TERM\n{PY_IGN} &\necho $! > \"$1\"\nwait\n")
    pidf = td / f"{s.name}.pid"

    def interrupt(sig, frame):
        raise RuntimeError("OPERATOR_SIGNAL_" + str(sig))
    old = signal.signal(signal.SIGTERM, interrupt)
    snd = sender(delay)
    raised, t0 = None, time.monotonic()
    try:
        ns["cmd"](label, ["bash", str(s), str(pidf)], timeout)
    except RuntimeError as e:
        raised = str(e)
    finally:
        snd.wait()
        time.sleep(0.05)
        signal.signal(signal.SIGTERM, old)
    el = time.monotonic() - t0
    time.sleep(0.3)
    child = int(pidf.read_text()) if pidf.exists() and pidf.read_text().strip() else None
    a = alive(child)
    kill_own(child)
    return {"raised": raised, "elapsed": round(el, 3), "child_alive": a, "events": [e for e in events if e["event"] == label]}


def cleanup_case(pkt: Path, td: Path, label: str):
    """Sol's companion-v2 cleanup case: the session's real cleanup(), interrupted (SIGTERM, the session's raising handler)
    while its idle-flag release command runs. Remote steps are local stubs; ssh is a fake that hangs with a TERM-ignoring
    child; h200/vmctl.sh is a fake (stop: logs; status: STOPPED). Does the stop sequence still run?"""
    import hashlib
    import re
    import shutil
    from datetime import datetime, timezone
    spec = __import__("importlib.util").util.spec_from_file_location("sp_" + label, pkt / "box/operator/stop_plan.py")
    SPm = __import__("importlib.util").util.module_from_spec(spec)
    spec.loader.exec_module(SPm)
    src = (pkt / "box/operator/session.py").read_text()
    names = {"utc", "mark", "event", "cmd", "cloud", "cleanup", "cleanup_recover", "cleanup_hold", "cleanup_stop", "deferred"} | V3_NAMES | V2_NAMES
    nodes = [n for n in ast.parse(src).body if (isinstance(n, ast.FunctionDef) and n.name in names)
             or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("CG_ROOT", "UNIT_N") for t in n.targets))]
    code = "\n\n".join(ast.get_source_segment(src, n) for n in nodes)
    root, ops, bin_ = td / f"root_{label}", td / f"cops_{label}", td / f"bin_{label}"
    for d in (root / "h200", ops, bin_):
        d.mkdir(parents=True)
    (ops / "hold_original").write_text("hold\n")
    ssh_child = td / f"ssh_child_{label}.pid"
    script(bin_, "ssh", f"trap '' TERM\n{PY_IGN} &\necho $! > {shlex.quote(str(ssh_child))}\nwait\n")
    calls = td / f"vmctl_{label}.log"
    script(root / "h200", "vmctl.sh", f'echo "$1" >> {shlex.quote(str(calls))}\n[[ "$1" == status ]] && echo "state STOPPED"\nexit 0\n')
    S = int(time.time()) + 3 - SPm.RECOVERY_END            # the release call gets 3 s (SP.release_timeout)
    stubs = []
    ns = {"Path": Path, "datetime": datetime, "timezone": timezone, "json": json, "re": re, "shlex": shlex, "hashlib": hashlib,
          "shutil": shutil, "SP": SPm, "subprocess": subprocess, "time": time, "os": os, "signal": signal, "root": root, "ops": ops,
          "remote": "/home/okc/MuseSparkKernelChallenge", "remoteop": "/home/okc/m0e_ops_T3st", "fuse": "m0e-stop-" + STAMP.lower(),
          "ssh": ["ssh", "okc-h200p"], "started": True, "armed": False, "hold": True, "start_epoch": S, "stamp": STAMP + label,
          "newresult": "h200/results/m0e_20261109T000000Z_Ab12", "final_verified": True, "remote_cleaned": False,
          "fetch_all": lambda final=True: stubs.append("fetch_all"), "cleanup_remote_operator": lambda: stubs.append("cleanup_remote_operator")}
    exec(compile(code, f"{label}/session.py(cleanup)", "exec"), ns)
    env_path = os.environ["PATH"]
    os.environ["PATH"] = f"{bin_}:{env_path}"
    cwd = os.getcwd()
    os.chdir(root)

    def interrupt(sig, frame):
        raise RuntimeError("OPERATOR_SIGNAL_" + str(sig))
    old, old_int = signal.signal(signal.SIGTERM, interrupt), signal.getsignal(signal.SIGINT)
    snd = sender(1.0)
    raised = None
    t0 = time.monotonic()
    try:
        ns["cleanup"]()
    except RuntimeError as e:
        raised = str(e)
    finally:
        snd.wait()
        time.sleep(0.05)
        signal.signal(signal.SIGTERM, old)
        signal.signal(signal.SIGINT, old_int)   # v3's cleanup() installs its deferring handlers for both
        os.chdir(cwd)
        os.environ["PATH"] = env_path
    el = time.monotonic() - t0
    time.sleep(0.3)
    child = int(ssh_child.read_text()) if ssh_child.exists() and ssh_child.read_text().strip() else None
    a = alive(child)
    kill_own(child)
    evs = [json.loads(x)["event"] for x in (ops / "events.jsonl").read_text().splitlines()] if (ops / "events.jsonl").exists() else []
    return {"raised": raised, "elapsed": round(el, 2), "release_child_alive": a,
            "vmctl_calls": calls.read_text().split() if calls.exists() else [],
            "final_state": (ops / "final_vm_state.log").read_text().strip() if (ops / "final_vm_state.log").exists() else None,
            "hold_restored": (root / "h200/HOLD_START").exists(), "deferred": evs.count("INTERRUPT_DEFERRED"), "stubs": stubs}


class FakeSP:
    FUSE_STOP_TIMEOUT = 10    # v3: RuntimeMaxSec 5 s, systemd KILL by 7 s, the call over by 10 s
    FUSE_STATUS_TIMEOUT = 8   # v3: RuntimeMaxSec 3 s, KILL by 5 s, over by 8 s


def fuse_start(pkt: Path, td: Path, key: str, stop_body: str, status_body: str, fake_systemctl=False):
    src = (pkt / "box/operator/session.py").read_text()
    node = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == "write_text"
                and isinstance(n.value.func.value, ast.Name) and n.value.func.value.id == "emergency")
    d = td / f"fuse_{key}"
    root, ops = d / "root", d / "ops"
    (root / "h200").mkdir(parents=True)
    ops.mkdir()
    (ops / "hold_original").write_text("hold\n")
    stop_body = stop_body.replace("PIDFILE", shlex.quote(str(d / "escapee.pid")))
    script(root / "h200", "vmctl.sh", f'case "$1" in\n stop) {stop_body} ;;\n status) {status_body} ;;\nesac\n')
    em = d / "emergency_stop.sh"
    exec(compile(ast.Module(body=[node], type_ignores=[]), "session.py(emergency)", "exec"),
         {"emergency": em, "root": root, "ops": ops, "shlex": shlex, "str": str, "SP": FakeSP, "stamp": STAMP + key})
    token = f"{os.getpid()}.{key}"
    env = dict(os.environ, M0E_FUSE_TEST=token)
    if fake_systemctl:   # the user manager "does not answer": only the fuse's own probe sees this systemctl
        b = d / "bin"
        b.mkdir()
        script(b, "systemctl", "exit 1\n")
        env["PATH"] = f"{b}:{env['PATH']}"
    p = subprocess.Popen(["bash", str(em)], start_new_session=True, env=env)
    return {"p": p, "t0": time.monotonic(), "log": ops / "emergency_stop.log", "token": token, "key": key, "em": em, "esc": d / "escapee.pid"}


def fuse_finish(f, ended, watch):
    """`ended`: the fuse script's own exit time (s after its start, None = still running at `watch`)."""
    p = f["p"]
    done = ended is not None
    el = ended if done else watch
    time.sleep(0.5)
    text = f["log"].read_text() if f["log"].exists() else ""
    left = []
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                st = (d / "stat").read_text().rsplit(") ", 1)[1].split()
                if st[0] != "Z" and (f"M0E_FUSE_TEST={f['token']}".encode() in (d / "environ").read_bytes().split(b"\0")):
                    left.append(int(d.name))
            except (OSError, IndexError, ValueError):
                pass
    if f["esc"].exists() and f["esc"].read_text().strip() and alive(int(f["esc"].read_text())):
        left.append(int(f["esc"].read_text()))
    for q in left + [p.pid]:
        kill_own(q)
    for u in units(f"m0e-fuse-{(STAMP + f['key']).lower()}-*"):
        subprocess.run(["systemctl", "--user", "kill", "--signal=SIGKILL", u], capture_output=True, timeout=10)
    try:
        p.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    return {"done": done, "elapsed": round(el, 2), "status_reached": "state STOPPED" in text, "stop_entered": "STOP_ENTERED" in text,
            "final_date": text.count("UTC") >= 2, "left": left}


def no_pid_signals(pkt: Path) -> list:
    """R1 structural: the v3 runner signals no process by PID (only its own unreaped child via Popen.kill(), the scope via
    systemctl kill <unit>, and the cgroup via cgroup.kill)."""
    src = (pkt / "box/operator/session.py").read_text()
    bad = []
    for n in ast.parse(src).body:
        if isinstance(n, ast.FunctionDef) and n.name in V3_NAMES:
            for c in ast.walk(n):
                if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute):
                    owner = ast.unparse(c.func.value)
                    if (owner, c.func.attr) in (("os", "kill"), ("os", "killpg"), ("os", "pidfd_send_signal"), ("signal", "pthread_kill")):
                        bad.append(f"{n.name}: {owner}.{c.func.attr}")
    return bad


def main() -> int:
    out_json = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    rep = {}
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tds:
        td = Path(tds)
        # ---- U1: bystanders outside every unit of the job, started first, checked last
        by_unit = f"m0e-test-bystander-{STAMP.lower()}"
        subprocess.run(["systemd-run", "--user", "--quiet", "--collect", "--unit=" + by_unit, "/usr/bin/sleep", "900"], check=True, timeout=10)
        by_plain = subprocess.Popen(["/usr/bin/sleep", "900"])
        time.sleep(0.2)
        by_unit_pid = int(subprocess.run(["systemctl", "--user", "show", "--property=MainPID", "--value", by_unit + ".service"],
                                         capture_output=True, text=True, timeout=10).stdout.strip() or 0)
        v3, ev3 = load(PKT, V3_NAMES, td, "v3")
        v2, ev2 = load(V2, V2_NAMES, td, "v2")
        v1, ev1 = load(V1, {"cmd"}, td, "v1")
        # ---- the command cases on v1, v2 and v3
        for cid, (desc, _, timeout, rc3, logged) in CASES.items():
            r = {"v1": run_case(v1, ev1, cid, td), "v2": run_case(v2, ev2, cid, td), "v3": run_case(v3, ev3, cid, td)}
            hold = (not r["v3"]["child_alive"] and r["v3"]["rc"] == rc3 and r["v3"]["elapsed"] <= timeout + EPS
                    and bool(r["v3"]["findings"]) == logged and all(f.get("state_at_end") in ("gone", "empty") for f in r["v3"]["findings"]))
            broke = all(r[v]["child_alive"] for v in OLD_BREAKS[cid])
            check(f"{cid} {desc}: {'/'.join(OLD_BREAKS[cid])} leave it running (BROKEN); v3 rc {r['v3']['rc']}, gone with its scope, "
                  f"{'logged as left after the exit' if logged else 'no finding'}, back in {r['v3']['elapsed']} s (timeout {timeout})",
                  broke and hold, {k: {x: y for x, y in v.items() if x != "findings"} for k, v in r.items()})
            ROWS.append({"id": cid, "case": desc, **{v: ("BROKEN: alive" + ("" if r[v]["findings"] else ", no finding") if r[v]["child_alive"]
                                                        else "gone") for v in ("v1", "v2")},
                         "v3": f"rc {r['v3']['rc']}, gone, {r['v3']['elapsed']} s of {timeout}" + (", finding logged" if r["v3"]["findings"] else "")})
        # ---- P7 / I1 / I2: interruptions (the session's raising handler), delivered from outside this process
        r7 = {"v1": interrupt_case(v1, ev1, td, 0.6, 20, "P7"), "v3": interrupt_case(v3, ev3, td, 0.6, 20, "P7")}
        check("P7 an interruption during a command: v1 leaves the grandchild running (BROKEN); v3 empties the scope, logs "
              "'interrupted', re-raises", r7["v1"]["raised"] and r7["v1"]["child_alive"] and r7["v3"]["raised"]
              and not r7["v3"]["child_alive"] and r7["v3"]["events"] and r7["v3"]["events"][-1].get("rc") == "interrupted", r7)
        ri = {"v2": interrupt_case(v2, ev2, td, 1.55, 2.0, "I1"), "v3": interrupt_case(v3, ev3, td, 1.55, 2.0, "I1")}
        check(f"I1 Sol v2: the interrupt lands at 1.55 s, inside the timeout cleanup's grace (TERM-ignoring tree, timeout 2 s): v2 "
              f"aborts its cleanup, child alive (BROKEN); v3 holds the signal until the scope is empty, then re-raises at "
              f"{ri['v3']['elapsed']} s, child gone", ri["v2"]["raised"] and ri["v2"]["child_alive"] and ri["v3"]["raised"]
              and not ri["v3"]["child_alive"] and ri["v3"]["elapsed"] <= 2.0 + EPS, ri)
        ROWS.append({"id": "I1", "case": "Sol v2: interrupt inside the cleanup's TERM grace", "v1": "n/a",
                     "v2": "BROKEN: child alive" if ri["v2"]["child_alive"] else "gone",
                     "v3": f"held, child gone, re-raised at {ri['v3']['elapsed']} s"})
        snd2 = [sender(1.55), sender(1.6)]
        i2 = interrupt_case(v3, ev3, td, 1.58, 2.0, "I2")
        for s_ in snd2:
            s_.wait()
        check("I2 three interrupts in 50 ms during v3's cleanup: the cleanup still completes, child gone, one re-raise",
              i2["raised"] and not i2["child_alive"], i2)
        # ---- P10: Sol v1's stop-callback path, from a fake repo root
        root = td / "p10root"
        (root / "h200").mkdir(parents=True)
        p10 = {}
        for v, ns in (("v1", v1), ("v3", v3)):
            pidf = root / f"cli_{v}.pid"
            script(root / "h200", "vmctl.sh", f"{PY_IGN} &\necho $! > {shlex.quote(str(pidf))}\nwait\n")
            cwd = os.getcwd()
            os.chdir(root)
            try:
                t0 = time.monotonic()
                rc, _, _ = ns["cmd"]("stop_attempt1", ["bash", "h200/vmctl.sh", "stop"], 1.0)
                el = time.monotonic() - t0
            finally:
                os.chdir(cwd)
            time.sleep(0.3)
            c = int(pidf.read_text()) if pidf.exists() else None
            p10[v] = (rc, round(el, 3), alive(c))
            kill_own(c)
        check(f"P10 Sol v1: the stop callback (bash h200/vmctl.sh stop, a TERM-ignoring CLI child, 1 s): v1 leaves the CLI running "
              f"(BROKEN); v3 rc {p10['v3'][0]}, gone, {p10['v3'][1]} s", p10["v1"][2] and p10["v3"][0] == 124 and not p10["v3"][2]
              and p10["v3"][1] <= 1.0 + EPS, p10)
        ROWS.append({"id": "P10", "case": "Sol v1: stop callback with a TERM-ignoring CLI child", "v1": "BROKEN: CLI alive" if p10["v1"][2] else "gone",
                     "v2": "n/a", "v3": f"rc {p10['v3'][0]}, gone, {p10['v3'][1]} s of 1.0"})
        # ---- C1: Sol v2's cleanup case on v2 and v3
        c2, c3 = cleanup_case(V2, td, "c2"), cleanup_case(PKT, td, "c3")
        check("C1 Sol v2: an interrupt during cleanup's idle-flag release: v2 lets it escape, no stop call (BROKEN); v3 records it, "
              "kills the release's scope, restores HOLD and runs the stop sequence (stop called, STOPPED)",
              c2["raised"] and "stop" not in c2["vmctl_calls"] and not c3["raised"] and c3["deferred"] >= 1
              and not c3["release_child_alive"] and "stop" in c3["vmctl_calls"] and c3["final_state"] == "STOPPED" and c3["hold_restored"],
              {"v2": c2, "v3": c3})
        ROWS.append({"id": "C1", "case": "Sol v2: interrupt during cleanup's release", "v1": "n/a",
                     "v2": f"BROKEN: escaped, vmctl calls {c2['vmctl_calls']}, release child alive={c2['release_child_alive']}",
                     "v3": f"recorded, stop sequence ran ({c3['vmctl_calls']}), {c3['final_state']}, HOLD restored, release child gone"})
        # ---- H1: the session process dies mid-command: the scope's RuntimeMaxSec still ends it inside the deadline
        drv = td / "h1_driver.py"
        cmdsrc = "\n\n".join(ast.get_source_segment((PKT / "box/operator/session.py").read_text(), n) for n in ast.parse(
            (PKT / "box/operator/session.py").read_text()).body if (isinstance(n, ast.FunctionDef) and n.name in V3_NAMES)
            or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("CG_ROOT", "UNIT_N") for t in n.targets)))
        h1s = script(td, "h1.sh", f"trap '' TERM\n{PY_IGN} &\necho $! > \"$1\"\nwait\n")
        drv.write_text("import os, re, signal, subprocess, sys, time\nfrom pathlib import Path\nops = Path(sys.argv[1]); stamp = sys.argv[2]\n"
                       "def event(label, **kw): pass\n" + cmdsrc + "\ncmd('H1', ['bash', sys.argv[3], sys.argv[4]], 3.0)\n")
        (td / "ops_h1").mkdir()
        pidf = td / "h1.pid"
        t0 = time.monotonic()
        d = subprocess.Popen([sys.executable, "-I", "-B", str(drv), str(td / "ops_h1"), STAMP + "h1", str(h1s), str(pidf)])
        time.sleep(1.0)
        d.kill()
        d.wait()
        c = int(pidf.read_text()) if pidf.exists() else None
        mid = alive(c)
        while alive(c) and time.monotonic() - t0 < 6:
            time.sleep(0.05)
        gone_at = round(time.monotonic() - t0, 2)
        kill_own(c)
        left_units = units(f"m0e-op-{(STAMP + 'h1').lower()}-*")
        check(f"H1 the session process is KILLed 1 s into a 3-s command (TERM-ignoring tree): its child lives on in the scope ({mid}), "
              f"and the scope's RuntimeMaxSec ends it at {gone_at} s, inside the 3-s deadline; no unit left",
              mid and not alive(c) and gone_at <= 3.0 + EPS and not left_units, (mid, gone_at, left_units))
        # ---- S1: the scope cannot be created (its exact name is taken): the command never runs
        n_next = v3["UNIT_N"][0] + 1
        taken = f"m0e-op-{(STAMP + 'v3').lower()}-{n_next}"
        blocker = subprocess.Popen(["systemd-run", "--user", "--scope", "--quiet", "--collect", "--unit=" + taken, "/usr/bin/sleep", "30"])
        time.sleep(0.4)
        marker = td / "s1_ran"
        n0 = len(ev3)
        rc, out, err = v3["cmd"]("S1", ["bash", "-c", f"touch {shlex.quote(str(marker))}"], 5)
        blocker.kill()
        blocker.wait()
        nc = [e for e in ev3[n0:] if e["event"] == "OPERATOR_COMMAND_NOT_CONTAINED"]
        check("S1 a scope that cannot be created (its exact unit name is taken): the command never runs, rc 125, logged NOT_CONTAINED",
              rc == 125 and not marker.exists() and nc, (rc, err[-120:], nc))
        # ---- P8: the deadline at 1, 3 and 6 s with the whole tree ignoring TERM
        lat = []
        for t in (1.0, 3.0, 6.0):
            s = script(td, f"P8_{t}.sh", f"trap '' TERM\n{PY_IGN} &\necho $! > \"$1\"\nwait\n")
            pidf = td / f"P8_{t}.pid"
            t0 = time.monotonic()
            rc, _, _ = v3["cmd"]("P8", ["bash", str(s), str(pidf)], t)
            el = time.monotonic() - t0
            time.sleep(0.2)
            c = int(pidf.read_text())
            lat.append((t, round(el, 3), rc, not alive(c)))
            kill_own(c)
        check("P8 v3 returns by its timeout at 1, 3 and 6 s with TERM ignored by the whole tree, and leaves nothing",
              all(el <= t + EPS and rc == 124 and g for t, el, rc, g in lat), lat)
        rep["deadlines"] = lat
        # ---- P9: normal behaviour unchanged (the scope's announcement line is not part of the command's stderr)
        r3 = v3["cmd"]("P9a", ["bash", "-c", "echo out; echo err >&2; exit 3"], 10)
        r1 = v1["cmd"]("P9a", ["bash", "-c", "echo out; echo err >&2; exit 3"], 10)
        rs = v3["cmd"]("P9b", ["cat"], 10, b"abc\n")
        ev = [e for e in ev3 if e["event"] == "P9a"]
        check("P9 a normal command: v3's rc / stdout / stderr equal v1's, stdin data passed, outputs written, one event with rc",
              r3 == r1 == (3, b"out\n", b"err\n") and rs == (0, b"abc\n", b"") and ev and ev[-1]["rc"] == 3
              and (v3["ops"] / "P9a.stderr").read_bytes() == b"err\n", (r3, r1, rs))
        t0 = time.monotonic()
        for _ in range(20):
            v3["cmd"]("O1", ["true"], 10)
        o3 = (time.monotonic() - t0) / 20
        t0 = time.monotonic()
        for _ in range(20):
            v1["cmd"]("O1", ["true"], 10)
        o1 = (time.monotonic() - t0) / 20
        check(f"O1 the scope costs {1000 * (o3 - o1):.1f} ms per command (MEASURED: v3 {1000 * o3:.1f} ms, v1 {1000 * o1:.1f} ms)", o3 < 0.5, (o3, o1))
        rep["overhead_s"] = {"v3": round(o3, 4), "v1": round(o1, 4)}
        # ---- F: the fuse, from each packet's own write_text statement (scaled bounds: stop 10 s, status 8 s)
        hang = "trap '' TERM; echo STOP_ENTERED; " + PY_IGN + " & while :; do sleep 0.2; done"
        ok_status = "echo 'state STOPPED'"
        hang_status = "trap '' TERM; " + PY_IGN + " & while :; do sleep 0.2; done"
        escape = ("echo STOP_ENTERED; setsid env -i /usr/bin/python3 -c 'import os, signal, sys, time; signal.signal(signal.SIGTERM, "
                  "signal.SIG_IGN); open(sys.argv[1], \"w\").write(str(os.getpid())); time.sleep(60)' PIDFILE > /dev/null 2>&1 < /dev/null & "
                  "sleep 0.3; exit 0")
        leftover = "echo STOP_ENTERED; " + PY_SLEEP + " > /dev/null 2>&1 & exit 0"
        runs = {k: fuse_start(pkt, td, k, a, b, fake) for k, pkt, a, b, fake in (
            ("F1v1", V1, hang, ok_status, False), ("F1v3", PKT, hang, ok_status, False),
            ("F2v3", PKT, hang, hang_status, False), ("F5v3", PKT, leftover, ok_status, False),
            ("F6v2", V2, escape, ok_status, False), ("F6v3", PKT, escape, ok_status, False),
            ("F7v3", PKT, hang, ok_status, True))}
        ends, stop_at = {}, time.monotonic() + 22
        while len(ends) < len(runs) and time.monotonic() < stop_at:   # all fuses at once: each one's own exit time
            for k, f in runs.items():
                if k not in ends and f["p"].poll() is not None:
                    ends[k] = round(time.monotonic() - f["t0"], 2)
            time.sleep(0.05)
        res = {k: fuse_finish(f, ends.get(k), 22) for k, f in runs.items()}
        f1, f3 = res["F1v1"], res["F1v3"]
        check(f"F1 Sol v1: the fuse's stop ignores TERM (with a TERM-ignoring child): v1 still running after 22 s, status never reached "
              f"(BROKEN); v3's scope ends the stop by its bound, status runs: done in {f3['elapsed']} s (bounds 10 + 8), nothing left",
              not f1["done"] and not f1["status_reached"] and f3["done"] and f3["status_reached"] and f3["elapsed"] <= 10 + 1
              and not f3["left"] and f3["final_date"], {"v1": f1, "v3": f3})
        g = res["F2v3"]
        check(f"F2 both fuse calls ignore TERM: v3 ends both within their bounds, done in {g['elapsed']} s (<= 18), nothing left",
              g["done"] and g["elapsed"] <= 18 + 1 and g["final_date"] and not g["left"], g)
        h = res["F5v3"]
        check(f"F5 the stop's leader exits at once, its CLI child stays: v3 kills it with the scope, status runs ({h['elapsed']} s)",
              h["done"] and h["status_reached"] and not h["left"], h)
        k2, k3 = res["F6v2"], res["F6v3"]
        check(f"F6 Sol v2's note: the stop's child leaves the session and empties its environment, ignoring TERM: v2 leaves it alive "
              f"after the fuse ends (BROKEN); v3 kills it with the scope ({k3['elapsed']} s), status runs",
              k2["done"] and k2["left"] and k3["done"] and k3["status_reached"] and not k3["left"], {"v2": k2, "v3": k3})
        m = res["F7v3"]
        check(f"F7 the user manager does not answer (the fuse's probe fails): the calls run under timeout(1), still bounded: done in "
              f"{m['elapsed']} s, status runs. Stated residual of this degraded path: timeout(1) here (uutils 0.10.0) KILLs only "
              f"its direct child, so a TERM-ignoring descendant outlives the call ({len(m['left'])} left, killed by the test)",
              m["done"] and m["status_reached"] and m["elapsed"] <= 10 + 1, m)
        for k, (old, new) in {"F1": ("F1v1", "F1v3"), "F6": ("F6v2", "F6v3")}.items():
            ROWS.append({"id": k, "case": "fuse: stop ignores TERM" if k == "F1" else "fuse: stop's child setsid + env -i, ignoring TERM",
                         "v1" if k == "F1" else "v2": ("BROKEN: still running at 22 s, status never reached" if not res[old]["done"]
                                                       else f"BROKEN: {len(res[old]['left'])} left alive") if (not res[old]["done"] or res[old]["left"]) else "held",
                         "v3": f"done in {res[new]['elapsed']} s, status reached={res[new]['status_reached']}, nothing left={not res[new]['left']}"})
        rep["fuse"] = res
        # ---- R1 / U1 / leftovers
        bad = no_pid_signals(PKT)
        check("R1 PID reuse cannot hit a stranger: the v3 runner calls no os.kill / os.killpg / pidfd / pthread_kill; it signals only "
              "its own unreaped child (Popen.kill), the scope by unit name, the cgroup by cgroup.kill; the fuse kills by unit name",
              not bad and "kill -KILL --" not in (PKT / "box/operator/session.py").read_text(), bad)
        bu = by_unit_pid and alive(by_unit_pid) and units(by_unit + ".service")
        check(f"U1 bystanders survive everything: the unrelated unit {by_unit}.service (pid {by_unit_pid}) and a plain sleeper outside "
              "every unit (pid %d)" % by_plain.pid, bool(bu) and by_plain.poll() is None, (by_unit_pid, bu, by_plain.poll()))
        subprocess.run(["systemctl", "--user", "stop", by_unit + ".service"], capture_output=True, timeout=10)
        by_plain.kill()
        by_plain.wait()
        left = units(f"m0e-op-{STAMP.lower()}*") + units(f"m0e-fuse-{STAMP.lower()}*")
        check("Z no unit of this test's job is left (m0e-op-* / m0e-fuse-* with its stamp)", not left, left)
    rep["rows"] = ROWS
    n = sum(RESULTS)
    print(f"M0E_OPERATOR_PROCS_TESTS {n}/{len(RESULTS)} OK")
    if out_json:
        Path(out_json).write_text(json.dumps(rep, indent=1, default=str) + "\n")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
