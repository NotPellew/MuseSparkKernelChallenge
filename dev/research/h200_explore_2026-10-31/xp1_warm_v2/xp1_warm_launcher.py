#!/usr/bin/env python3
"""XP1 v2 WARM-ONLY launcher (stdlib only). Runs the UNCHANGED, pinned XP1 v1 build and warm-up step and nothing else:
no clean timing, no profile, no headline. It exists to bound the attempt and to contain every descendant process.

  python3 xp1_warm_launcher.py --seal <md5 of this dir's MD5SUMS> [--out DIR] [--deadline 900]     (repo root)

Containment (the XP1 v1 job's hole, review finding 1):
  * ONE whole-attempt monotonic deadline (default 900 s); every step cap is min(step cap, time left - reserve).
  * Each step runs in its own session AND the launcher is a Linux child SUBREAPER (prctl PR_SET_CHILD_SUBREAPER): any process
    that double-forks, calls setsid, or outlives its parent re-parents to the launcher, so "all descendants" is simply the
    ppid-closure of the launcher in /proc, found independent of process groups, sessions or timeout(1) wrappers.
  * contain(): SIGCONT+SIGTERM to all descendants, grace, then SIGKILL (looped), reaping, until none remain; survivors = INVALID.
  * Runs on timeout, SIGTERM/SIGINT, any exception AND after every step / on NORMAL exit (a leftover descendant is a failure).
  * Children get PR_SET_PDEATHSIG=SIGKILL, so a SIGKILL of the launcher itself still takes its direct children down.
Exit 0 = `XP1 WARM_V2 OK`; exit 3 = `XP1 WARM_V2 INVALID <reason>`. Warm output files keep v1 names; warm_timing.json is throwaway
(8 reps, flush on, NOT a measurement) and is never read here.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
X1 = HERE.parent / "xp1_alu_headroom"
RESERVE_S = 45.0
GRACE_TERM_S = 4.0
GRACE_KILL_S = 4.0


def md5(p) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ process containment
def set_subreaper():
    libc = ctypes.CDLL(None, use_errno=True)
    PR_SET_CHILD_SUBREAPER = 36
    if libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_CHILD_SUBREAPER) failed")


def _pdeathsig():
    libc = ctypes.CDLL(None)
    libc.prctl(1, signal.SIGKILL, 0, 0, 0)         # PR_SET_PDEATHSIG


def ppid_map() -> dict[int, int]:
    m = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            s = open(f"/proc/{d}/stat").read()
            m[int(d)] = int(s.rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
    return m


def descendants(root: int | None = None) -> list[int]:
    root = os.getpid() if root is None else root
    m = ppid_map()
    kids: dict[int, list[int]] = {}
    for p, pp in m.items():
        kids.setdefault(pp, []).append(p)
    out, todo = [], list(kids.get(root, []))
    while todo:
        p = todo.pop()
        out.append(p)
        todo.extend(kids.get(p, []))
    return out


def reap():
    try:
        while True:
            pid, _ = os.waitpid(-1, os.WNOHANG)
            if pid == 0:
                return
    except ChildProcessError:
        return


def _alive_nonzombie(pids):
    live = []
    for p in pids:
        try:
            st = open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()[0]
        except (OSError, IndexError):
            continue
        if st != "Z":
            live.append(p)
    return live


def contain(events: list, why: str) -> list[int]:
    """Kill every descendant of this process; return pids that survived everything (empty = clean)."""
    killed = []
    for rnd in range(6):
        reap()
        ds = _alive_nonzombie(descendants())
        if not ds:
            break
        sig = signal.SIGTERM if rnd == 0 else signal.SIGKILL
        grace = GRACE_TERM_S if rnd == 0 else GRACE_KILL_S
        for p in ds:
            try:
                os.kill(p, signal.SIGCONT)
                os.kill(p, sig)
            except OSError:
                pass
        killed += ds
        t0 = time.monotonic()
        while time.monotonic() - t0 < grace:
            reap()
            if not _alive_nonzombie(descendants()):
                break
            time.sleep(0.05)
    reap()
    left = _alive_nonzombie(descendants())
    if killed:
        events.append({"why": why, "killed": sorted(set(killed)), "survivors": left, "t": time.strftime("%FT%TZ", time.gmtime())})
    return left


class Attempt:
    def __init__(self, out: Path, deadline_s: float):
        self.out = out
        self.t0 = time.monotonic()
        self.deadline = self.t0 + deadline_s
        self.deadline_s = deadline_s
        self.events: list = []
        self.steps: list = []
        self.stop_sig = None
        self.fail = None

    def left(self) -> float:
        return self.deadline - time.monotonic() - RESERVE_S

    def on_signal(self, signum, frame):
        self.stop_sig = self.stop_sig or signum

    def step(self, name: str, cmd: list[str], cap_s: float, logname: str | None = None, env_extra=None) -> int | None:
        """Run one step in its own session; return rc, or None on timeout/signal/leftover (self.fail set)."""
        cap = min(cap_s, self.left())
        rec = {"name": name, "cmd": cmd, "cap_s": round(cap, 1), "start": time.strftime("%FT%TZ", time.gmtime())}
        self.steps.append(rec)
        if cap <= 1.0:
            self.fail = f"{name}: no time left in the whole-attempt budget"
            rec["rc"] = None
            return None
        env = dict(os.environ, PYTHONUNBUFFERED="1", **(env_extra or {}))
        with open(self.out / f"{logname or name}.log", "wb") as lg:
            p = subprocess.Popen(cmd, stdout=lg, stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=_pdeathsig,
                                 env=env, cwd=str(REPO))
            t_start = time.monotonic()
            rc = None
            while True:
                rc = p.poll()
                if rc is not None:
                    break
                if self.stop_sig:
                    self.fail = f"{name}: launcher received signal {self.stop_sig}"
                    break
                if time.monotonic() - t_start > cap:
                    self.fail = f"{name}: step cap {cap:.0f}s (or whole-attempt deadline) exceeded"
                    break
                time.sleep(0.2)
        left = contain(self.events, f"after {name}" + (" (fail)" if self.fail else " (sweep)"))
        rec["rc"] = rc
        rec["seconds"] = round(time.monotonic() - t_start, 1)
        if left:
            self.fail = (self.fail or "") + f" ; {name}: UNKILLABLE survivors {left}"
        elif not self.fail and self.events and self.events[-1]["why"] == f"after {name} (sweep)":
            self.fail = f"{name}: left descendant process(es) {self.events[-1]['killed']} running after it exited (killed)"
        return None if self.fail else rc


# ------------------------------------------------------------------------------------------------ the real attempt
def read_json(p):
    return json.loads(Path(p).read_text())


def strict_warm_receipts(out: Path) -> str | None:
    """None = ok, else a reason. Strict: every v1 warm gate must be present and true."""
    try:
        log = (out / "warm.log").read_text()
        if "XP1 WARM OK" not in log.splitlines()[-1]:
            return "warm.log last line is not 'XP1 WARM OK'"
        sg = read_json(out / "sass_gate_warm.json")
        if sg.get("pass") is not True or sg.get("errors"):
            return "sass_gate_warm.json not a clean pass"
        if len(sg.get("rows", [])) != 90:
            return f"sass_gate_warm.json has {len(sg.get('rows', []))} rows, expected 90"
        nm = read_json(out / "numerics_warm.json")
        rows = nm.get("rows", [])
        sized = [r for r in rows if "size" in r]
        pats = [r for r in rows if "pattern" in r]
        if nm.get("errors") or len(sized) != 540 or not all(r.get("ok") is True for r in sized):
            return f"numerics_warm.json: errors={nm.get('errors')[:2] if nm.get('errors') else None} sized={len(sized)}/540"
        if len(pats) != 5 or not all(r.get("ok") is True and r.get("arms") == 90 for r in pats):
            return f"numerics_warm.json ragged/adversarial patterns incomplete: {pats}"
        ai = read_json(out / "arm_info.json")
        if len(ai.get("arms", [])) != 90 or ai.get("sms") != 132:
            return f"arm_info.json: {len(ai.get('arms', []))} arms, sms={ai.get('sms')}"
        if ai.get("emulation", {}).get("torch_vs_numpy") != "ok" or ai["emulation"].get("steps_checked") != 32:
            return f"emulation receipt incomplete: {ai.get('emulation')}"
        bp = read_json(out / "build_pins.json")
        if bp["build"]["so_md5"] != md5(out / "xp1.so"):
            return "xp1.so changed after the build"
    except Exception as e:  # noqa: BLE001 - any missing/malformed receipt is a failure
        return f"receipt check raised {type(e).__name__}: {e}"
    return None


def closure(seal_expected: str) -> str | None:
    """Manifest seal + every pinned entry (v1 closure included). None = ok."""
    mf = HERE / "MD5SUMS"
    if md5(mf) != seal_expected:
        return f"MD5SUMS md5 {md5(mf)} != root-supplied seal {seal_expected}"
    for line in mf.read_text().splitlines():
        if not line.strip():
            continue
        want, rel = line.split(None, 1)
        rel = rel.strip()
        if md5(HERE / rel) != want:
            return f"{rel}: md5 differs from the pinned {want}"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seal", required=True, help="md5 of xp1_warm_v2/MD5SUMS as reviewed by root")
    ap.add_argument("--out", default=None)
    ap.add_argument("--deadline", type=float, default=900.0)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--nvidia-smi", default="nvidia-smi")
    a = ap.parse_args()
    out = Path(a.out) if a.out else REPO / "h200" / "results" / ("xp1_warm_v2_" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        print(f"XP1 WARM_V2 INVALID results dir {out} is not empty")
        sys.exit(3)
    att = Attempt(out, a.deadline)
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, att.on_signal)
    verdict = None
    try:
        set_subreaper()
        why = closure(a.seal)
        if why:
            verdict = f"INVALID closure before start: {why}"
        else:
            (out / "MD5SUMS.pinned").write_text((HERE / "MD5SUMS").read_text())
            att.step("hw_receipt_q", [a.nvidia_smi, "-q"], 40)
            att.step("hw_receipt_csv", [a.nvidia_smi, "--query-gpu=name,uuid,driver_version,pstate,clocks.sm,clocks.mem,clocks.max.sm,"
                                        "clocks.max.mem,power.limit,persistence_mode,clocks_event_reasons.active", "--format=csv"], 20)
            rc = att.step("build", [a.python, str(X1 / "xp1_build.py"), str(out)], 300)
            if att.fail or rc != 0:
                verdict = f"INVALID build: rc={rc} {att.fail or ''}"
            else:
                rc = att.step("warm", [a.python, str(X1 / "xp1_run.py"), "--mode", "warm", "--so", str(out / "xp1.so"), "--out", str(out)], 480)
                if att.fail or rc != 0:
                    verdict = f"INVALID warm: rc={rc} {att.fail or ''} (see {out}/warm.log)"
                else:
                    why = strict_warm_receipts(out) or closure(a.seal)
                    if why:
                        verdict = f"INVALID {why}"
    except BaseException as e:  # noqa: BLE001
        verdict = f"INVALID launcher exception {type(e).__name__}: {e}"
    finally:
        left = contain(att.events, "final")
        if left and verdict is None:
            verdict = f"INVALID survivors after final containment: {left}"
        if att.stop_sig and verdict is None:
            verdict = f"INVALID signal {att.stop_sig}"
        if att.fail and verdict is None:
            verdict = f"INVALID {att.fail}"
        (out / "launcher_receipt.json").write_text(json.dumps(
            {"verdict": verdict or "OK", "deadline_s": a.deadline, "elapsed_s": round(time.monotonic() - att.t0, 1), "steps": att.steps,
             "containment_events": att.events, "seal": a.seal, "launcher_md5": md5(__file__), "descendants_at_exit": descendants()},
            indent=1))
    print(f"XP1 WARM_V2 {verdict or 'OK'} ({round(time.monotonic() - att.t0)}s, receipts in {out})", flush=True)
    sys.exit(0 if verdict is None else 3)


if __name__ == "__main__":
    main()
