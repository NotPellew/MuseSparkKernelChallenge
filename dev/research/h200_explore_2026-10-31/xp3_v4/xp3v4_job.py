#!/usr/bin/env python3
"""XP3 v4 job supervisor (stdlib only): ONE sealed attempt, run by root on the H200 VM from the repo root. Same stages and the same pinned
xp3_v2 helper / runner / analysis pieces as v2; changed: final signal settlement and the exact reduction-template gate; v3 deadline behavior retained.

  python3 -B -I dev/research/h200_explore_2026-10-31/xp3_v4/xp3v4_job.py --seal <md5 of xp3_v4/MD5SUMS> [--out DIR] [--deadline 1200]

 stages: closure -> receipts -> build (helper, pinned reader) -> SASS gate -> warm-up process -> B1 -> B2 (each under an nvidia-smi
 100 ms log + window markers) -> separate nsys pass (same log) -> nsys stats -> profile check -> analysis -> closure again.
 exit 0 = `XP3V4 VERDICT ...` or informative `XP3V4 STOP ...`; exit 3 = `XP3V4 INVALID ...`. Never retries, never re-rolls.

Deadline contract (F1 of xp3_v2_review_sol.md; CPU-reproduced against the sealed v2 job with an injected monotonic clock):
  * ONE whole-attempt monotonic deadline (default 1200 s). Every step INCLUDING the analysis gets cap = min(its own cap, deadline - now - FINAL_RESERVE_S);
    the stage caps are upper bounds drawn from that single budget, not an additive promise.
  * a step child that has already exited is NOT accepted (not even rc 0) if, when the supervisor looks, its own cap or the absolute deadline has passed
    or a SIGTERM/SIGINT/SIGHUP is pending; the check runs before AND after reading the exit status.
  * the verdict is only released if the absolute deadline still holds AFTER final containment, the closure re-check and the receipt build; otherwise the
    result is INVALID ("deadline overrun") and every raw file stays on disk. Cleanup waits are clipped to the remaining budget (killing is never skipped).

Containment (tested on CPU in test_xp3v4_containment.py, same contract as v2):
  * every step runs in its own session; the supervisor is a Linux child SUBREAPER, so a process that double-forks, calls setsid, ignores
    SIGTERM or outlives its parent re-parents to the supervisor and is found as part of its ppid closure in /proc (process groups and
    timeout(1) are not relied on).
  * after EVERY step (normal exit included), on timeout, on SIGTERM/SIGINT/SIGHUP and on any exception: SIGCONT+SIGTERM, grace, then SIGKILL
    in a loop until no descendant is left; a leftover descendant after a NORMAL exit fails the attempt (it is killed and reported);
    survivors that cannot be killed fail the attempt.
  * children get PR_SET_PDEATHSIG=SIGKILL, so a SIGKILL of the supervisor itself takes its direct children down.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE))
V2 = HERE.parent / "xp3_v2"
sys.path.insert(0, str(V2))
import xp3v2_spec as S  # noqa: E402

FINAL_RESERVE_S = 30.0          # kept free through the analysis step for final containment + closure + receipts
GRACE_TERM_S = 4.0
GRACE_KILL_S = 4.0
SMI_PRE_ROLL_S = 0.8
SMI_POST_ROLL_S = 0.8
NVCC_FLAGS = ["-O3", "-std=c++17", "-gencode", "arch=compute_90a,code=sm_90a", "--shared", "-Xcompiler", "-fPIC"]


def md5(p) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def now_z() -> str:
    return time.strftime("%FT%TZ", time.gmtime())


# ------------------------------------------------------------------------------------------------ process containment
def set_subreaper():
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:                    # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_CHILD_SUBREAPER) failed")


def _pdeathsig():
    ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0)    # PR_SET_PDEATHSIG


def ppid_map() -> dict:
    m = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                with open(f"/proc/{d}/stat") as f:
                    m[int(d)] = int(f.read().rsplit(")", 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                pass
    return m


def descendants(root=None) -> list:
    root = os.getpid() if root is None else root
    kids: dict = {}
    for p, pp in ppid_map().items():
        kids.setdefault(pp, []).append(p)
    out, todo = [], list(kids.get(root, []))
    while todo:
        p = todo.pop()
        out.append(p)
        todo.extend(kids.get(p, []))
    return out


def reap():
    try:
        while os.waitpid(-1, os.WNOHANG)[0] != 0:
            pass
    except ChildProcessError:
        pass


def alive(pids) -> list:
    live = []
    for p in pids:
        try:
            with open(f"/proc/{p}/stat") as f:
                if f.read().rsplit(")", 1)[1].split()[0] != "Z":
                    live.append(p)
        except (OSError, IndexError):
            pass
    return live


def contain(events: list, why: str, deadline: float | None = None) -> list:
    """kill every descendant of this process (TERM, then KILL, looped); returns the pids that survived everything. With `deadline` (absolute
    monotonic) the grace waits are clipped to what is left (never below 0.5 s) -- killing itself is never skipped."""
    killed = []
    for rnd in range(6):
        reap()
        ds = alive(descendants())
        if not ds:
            break
        sig = signal.SIGTERM if rnd == 0 else signal.SIGKILL
        grace = GRACE_TERM_S if rnd == 0 else GRACE_KILL_S
        if deadline is not None:
            grace = max(0.5, min(grace, deadline - time.monotonic()))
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
            if not alive(descendants()):
                break
            time.sleep(0.05)
    reap()
    left = alive(descendants())
    if killed:
        events.append({"why": why, "killed": sorted(set(killed)), "survivors": left, "t": now_z()})
    return left


class Attempt:
    def __init__(self, out: Path, deadline_s: float):
        self.out, self.deadline_s = out, deadline_s
        self.t0 = time.monotonic()
        self.deadline = self.t0 + deadline_s
        self.events: list = []
        self.steps: list = []
        self.stop_sig = None
        self.fail = None

    def left(self) -> float:
        return self.deadline - time.monotonic() - FINAL_RESERVE_S

    def late_or_signalled(self, t_start: float, cap: float):
        """absolute clock + pending signals, read NOW (F1): returns a failure text or None"""
        now = time.monotonic()
        if self.stop_sig:
            return f"supervisor received signal {self.stop_sig}"
        if now - t_start > cap:
            return f"step cap {cap:.0f}s exceeded ({now - t_start:.1f}s used)"
        if now > self.deadline - FINAL_RESERVE_S + 0.0:
            return f"whole-attempt deadline {self.deadline_s:.0f}s (less the {FINAL_RESERVE_S:.0f}s cleanup reserve) exceeded at {now - self.t0:.1f}s"
        return None

    def on_signal(self, signum, frame):
        self.stop_sig = self.stop_sig or signum

    def _start_logger(self, smi_cmd, path):
        lg = open(path, "wb")
        p = subprocess.Popen(smi_cmd, stdout=lg, stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=_pdeathsig, cwd=str(REPO))
        lg.close()
        return p

    def step(self, name, cmd, cap_s, *, logname=None, smi=None):
        """run one step in its own session; returns rc, or None on timeout / signal / leftover descendants / logger death (self.fail set).
        smi = (smi_cmd, csv_path): an nvidia-smi logger runs from before the step until after it (liveness is checked)."""
        cap = min(cap_s, self.left())
        rec = {"name": name, "cmd": cmd, "cap_s": round(cap, 1), "start": now_z()}
        self.steps.append(rec)
        t_start = time.monotonic()
        rc, logger = None, None
        if cap <= 1.0:
            self.fail = f"{name}: no time left in the whole-attempt budget"
            rec["rc"] = None
            return None
        try:
            if smi:
                logger = self._start_logger(*smi)
                time.sleep(SMI_PRE_ROLL_S)
                if logger.poll() is not None:
                    self.fail = f"{name}: nvidia-smi logger died at start (rc {logger.returncode})"
            if not self.fail:
                env = dict(os.environ, PYTHONUNBUFFERED="1")
                with open(self.out / f"{logname or name}.log", "wb") as lg:
                    p = subprocess.Popen(cmd, stdout=lg, stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=_pdeathsig,
                                         env=env, cwd=str(REPO))
                    while True:
                        late = self.late_or_signalled(t_start, cap)        # clock and signals first, THEN the exit status
                        if late:
                            self.fail = f"{name}: {late}"
                            rc = p.poll()
                            break
                        if logger is not None and logger.poll() is not None:
                            self.fail = f"{name}: nvidia-smi logger died during the step (rc {logger.returncode})"
                            break
                        rc = p.poll()
                        if rc is not None:
                            late = self.late_or_signalled(t_start, cap)    # an already-exited child is accepted only if it was in time
                            if late:
                                self.fail = f"{name}: child exited rc={rc} but {late}"
                            break
                        time.sleep(0.1)
        except OSError as e:
            self.fail = f"{name}: cannot start: {e}"
        if logger is not None:
            if not self.fail:
                time.sleep(SMI_POST_ROLL_S)
            if logger.poll() is not None and not self.fail:
                self.fail = f"{name}: nvidia-smi logger died before the end of the step (rc {logger.returncode})"
            if logger.poll() is None:
                logger.terminate()
                try:
                    logger.wait(3)
                except subprocess.TimeoutExpired:
                    logger.kill()
                    logger.wait()
        left = contain(self.events, f"after {name}" + (" (fail)" if self.fail else " (sweep)"), self.deadline)
        rec["rc"], rec["seconds"] = rc, round(time.monotonic() - t_start, 1)
        if left:
            self.fail = (self.fail or "") + f" ; {name}: UNKILLABLE survivors {left}"
        elif not self.fail and self.events and self.events[-1]["why"] == f"after {name} (sweep)":
            self.fail = f"{name}: left descendant process(es) {self.events[-1]['killed']} running after it exited (killed)"
        return None if self.fail else rc


# ------------------------------------------------------------------------------------------------ closure
def closure(seal_expected: str) -> dict:
    """manifest seal + every pinned entry (own files and the external pins). ok=False with the first reason."""
    mf = HERE / "MD5SUMS"
    res = {"t": now_z(), "ok": True, "reason": None, "entries": 0, "manifest_md5": None}
    try:
        res["manifest_md5"] = md5(mf)
        if res["manifest_md5"] != seal_expected:
            raise RuntimeError(f"MD5SUMS md5 {res['manifest_md5']} != root-supplied seal {seal_expected}")
        for line in mf.read_text().splitlines():
            if line.strip():
                want, rel = line.split(None, 1)
                rel = rel.strip()
                if md5(HERE / rel) != want:
                    raise RuntimeError(f"{rel}: md5 differs from the pinned {want}")
                res["entries"] += 1
    except Exception as e:  # noqa: BLE001
        res["ok"], res["reason"] = False, f"{type(e).__name__}: {e}"
    return res


# ------------------------------------------------------------------------------------------------ SASS gate on the built reader
def sass_gate(sass_text: str) -> dict:
    import xp3v2_sass
    return xp3v2_sass.gate(sass_text)


def read_json(p):
    return json.loads(Path(p).read_text())


# ------------------------------------------------------------------------------------------------ the attempt
def run(a, att: Attempt, out: Path) -> str:
    """returns the final verdict line (without exit handling)"""
    py = a.python
    cl_before = closure(a.seal)
    if not cl_before["ok"]:
        return f"XP3V4 INVALID closure before start: {cl_before['reason']}"
    (out / "MD5SUMS.pinned").write_text((HERE / "MD5SUMS").read_text())

    def fail(msg):
        return f"XP3V4 INVALID {msg}"

    # --- receipts
    steps = [("hw_receipt_q", [a.nvidia_smi, "-q"], 40),
             ("hw_receipt_csv", [a.nvidia_smi, "--query-gpu=name,uuid,driver_version,pstate,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem,"
                                 "power.limit,persistence_mode,clocks_event_reasons.active", "--format=csv"], 20),
             ("nvcc_version", [a.nvcc, "--version"], 20), ("cuobjdump_version", [a.cuobjdump, "--version"], 20),
             ("nsys_version", [a.nsys, "--version"], 20)]
    for name, cmd, cap in steps:
        rc = att.step(name, cmd, cap)
        if att.fail or rc != 0:
            return fail(f"{name}: rc={rc} {att.fail or ''}")
    (out / "hw_receipt.csv").write_text((out / "hw_receipt_csv.log").read_text())
    if "H200" not in (out / "hw_receipt.csv").read_text():
        return fail("hardware receipt is not an H200")
    nvcc_v = (out / "nvcc_version.log").read_text()
    if "V13.0.88" not in nvcc_v:
        return fail("expected CUDA compiler V13.0.88")
    # --- builds
    so3, so1 = out / "xp3v2_vmm.so", out / "xp1.so"
    rc = att.step("build_vmm", [a.nvcc, *NVCC_FLAGS, "-ldl", "-o", str(so3), str(V2 / "xp3v2_vmm.cu")], 240)
    if att.fail or rc != 0:
        return fail(f"build_vmm: rc={rc} {att.fail or ''}")
    rc = att.step("build_reader", [a.nvcc, *NVCC_FLAGS, "-Xptxas", "-v", "-o", str(so1), str(HERE / "../xp1_alu_headroom/xp1_kernels.cu")], 240)
    if att.fail or rc != 0:
        return fail(f"build_reader: rc={rc} {att.fail or ''}")
    rc = att.step("sass_dump", [a.cuobjdump, "-sass", str(so1)], 90)
    if att.fail or rc != 0:
        return fail(f"sass_dump: rc={rc} {att.fail or ''}")
    gate = sass_gate((out / "sass_dump.log").read_text())
    build = {"nvcc_version": nvcc_v, "cuobjdump_version": (out / "cuobjdump_version.log").read_text(),
             "nsys_version": (out / "nsys_version.log").read_text(), "vmm_so_md5": md5(so3), "xp1_so_md5": md5(so1),
             "vmm_src_md5": md5(V2 / "xp3v2_vmm.cu"), "xp1_src_md5": md5(HERE / "../xp1_alu_headroom/xp1_kernels.cu"),
             "nvcc_flags": NVCC_FLAGS, "sass_gate": gate}
    (out / "build_receipt.json").write_text(json.dumps(build, indent=1, sort_keys=True))
    if not gate["pass"]:
        return fail(f"SASS gate of the pinned reader: {gate['errors'][:3]}")
    from xp3v2_analyze import validate_receipt   # pinned v2 schema validator, unchanged
    hw = (out / "hw_receipt.csv").read_text()
    runner = [py, "-B", "-I", str(V2 / "xp3v2_run.py"), "--so1", str(so1), "--so3", str(so3), "--so1-md5", build["xp1_so_md5"],
              "--so3-md5", build["vmm_so_md5"], "--out", str(out)]
    smi = [a.nvidia_smi, f"--query-gpu={S.SMI_QUERY}", "--format=csv,noheader", "-lms", str(S.SMI_PERIOD_MS)]
    # --- warm-up process (throwaway)
    rc = att.step("warm", runner + ["--mode", "warm"], 240)
    if att.fail:
        return fail(f"warm: {att.fail}")
    if rc == 10:
        why = read_json(out / "stop_warm.json").get("why", "") if (out / "stop_warm.json").exists() else ""
        return f"XP3V4 STOP {why} -- informative: no experiment was possible (see stop_warm.json); NOT an invalid run, nothing is claimed"
    if rc != 0:
        return fail(f"warm: rc={rc} (see warm.log / fail_warm.json)")
    bad = validate_receipt(read_json(out / "warm_receipt.json"), "warm", 0, S.WARM_PROCESS_REPS, hw)
    if bad:
        return fail(f"warm receipt: {bad[:3]}")
    # --- measured blocks, each under its own smi log
    for b in (1, 2):
        rc = att.step(f"measure_B{b}", runner + ["--mode", "measure", "--block", str(b)], 240, smi=(smi, out / f"smi_B{b}.csv"))
        if att.fail or rc != 0:
            return fail(f"measure_B{b}: rc={rc} {att.fail or ''} (see measure_B{b}.log / fail_B{b}.json)")
        bad = validate_receipt(read_json(out / f"raw_B{b}.json"), "measure", b, S.REPS, hw)
        if bad:
            return fail(f"raw_B{b}: {bad[:3]}")
    # --- the separate profiled pass (same clock log), then trace export and the strict profile check
    rc = att.step("nsys_profile", [a.nsys, "profile", "-t", "cuda", "--cuda-graph-trace=node", "--capture-range=cudaProfilerApi",
                                   "--capture-range-end=stop", "--force-overwrite", "true", "-o", str(out / "nsys_xp3v2"), *runner,
                                   "--mode", "nsys"], 300, smi=(smi, out / "smi_nsys.csv"))
    if att.fail or rc != 0:
        return fail(f"nsys_profile: rc={rc} {att.fail or ''} (see nsys_profile.log)")
    rc = att.step("nsys_stats", [a.nsys, "stats", "--report", "cuda_gpu_trace", "--format", "csv", "--force-export", "true", "-o",
                                 str(out / "nsys"), str(out / "nsys_xp3v2.nsys-rep")], 150)
    if att.fail or rc != 0:
        return fail(f"nsys_stats: rc={rc} {att.fail or ''}")
    rc = att.step("nsys_report", [py, "-B", "-I", str(HERE / "xp3v4_nsys_report.py"), str(out)], 90)
    if att.fail or rc != 0:
        return fail(f"nsys_report: rc={rc} {att.fail or ''} (profile evidence incomplete: the whole result is INVALID)")
    # --- closure after the last device step, then the analysis
    cl_after = closure(a.seal)
    (out / "closure_receipts.json").write_text(json.dumps({"before": cl_before, "after": cl_after}, indent=1))
    rc = att.step("analyze", [py, "-B", "-I", str(HERE / "xp3v4_analyze.py"), str(out), "--seal-dir", str(HERE)], 120)
    line = ""
    log = out / "analyze.log"
    if log.exists():
        tail = [l for l in log.read_text().splitlines() if l.startswith("XP3V4 ")]
        line = tail[-1] if tail else ""
    if att.fail or rc not in (0, 3) or not line:
        return fail(f"analyze: rc={rc} {att.fail or ''} {line}")
    return line


def settle(line, att):
    """Reject terminal success after a latched signal or deadline, including final writes."""
    t = time.monotonic()
    if att.stop_sig and line and (line.startswith("XP3V4 VERDICT") or line.startswith("XP3V4 STOP")):
        return f"XP3V4 INVALID supervisor signal {att.stop_sig} before terminal publication (raw data retained)", t > att.deadline
    if t > att.deadline and line and (line.startswith("XP3V4 VERDICT") or line.startswith("XP3V4 STOP")):
        return (f"XP3V4 INVALID deadline overrun: finished at {t - att.t0:.1f}s > {att.deadline_s:.0f}s whole-attempt deadline "
                f"(raw data retained; the late verdict was: {line[:200]})"), True
    return line, t > att.deadline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seal", required=True, help="md5 of xp3_v4/MD5SUMS as reviewed by root")
    ap.add_argument("--out", default=None)
    ap.add_argument("--deadline", type=float, default=1200.0)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--nvidia-smi", default="nvidia-smi")
    ap.add_argument("--nvcc", default="nvcc")
    ap.add_argument("--cuobjdump", default="cuobjdump")
    ap.add_argument("--nsys", default="nsys")
    a = ap.parse_args()
    out = Path(a.out) if a.out else REPO / "h200" / "results" / ("xp3v4_" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        print(f"XP3V4 INVALID results dir {out} is not empty")
        sys.exit(3)
    att = Attempt(out, a.deadline)
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, att.on_signal)
    line = None
    try:
        set_subreaper()
        line = run(a, att, out)
    except BaseException as e:  # noqa: BLE001
        line = f"XP3V4 INVALID supervisor exception {type(e).__name__}: {e}"
    finally:
        left = contain(att.events, "final", att.deadline)
        if left:
            line = f"XP3V4 INVALID survivors after final containment: {left}"
        elif att.stop_sig:
            line = f"XP3V4 INVALID signal {att.stop_sig} " + (line or "")
        elif att.fail and (line is None or not line.startswith("XP3V4 INVALID")):
            line = f"XP3V4 INVALID {att.fail}"
        cl_after = closure(a.seal)
        if not cl_after["ok"] and line and not line.startswith("XP3V4 INVALID"):
            line = f"XP3V4 INVALID closure after run: {cl_after['reason']}"
        released = line
        for _ in range(2):                                   # settle against the ABSOLUTE deadline AFTER cleanup, closure and the receipt writes
            line, overrun = settle(released, att)
            (out / "verdict_line.txt").write_text((line or "XP3V4 INVALID no verdict") + "\n")
            (out / "final_receipt.json").write_text(json.dumps(
                {"verdict_line": line, "deadline_s": a.deadline, "elapsed_s": round(time.monotonic() - att.t0, 1), "deadline_overrun": overrun,
                 "verdict_before_deadline_check": released if overrun else None, "signal_received": att.stop_sig, "steps": att.steps, "containment_events": att.events,
                 "seal": a.seal, "closure_after": cl_after, "job_md5": md5(__file__), "descendants_at_exit": descendants(), "finished": now_z()},
                indent=1))
            if not overrun and not att.stop_sig and time.monotonic() <= att.deadline:
                break
    print(line, flush=True)
    print(f"XP3V4 DONE {now_z()} receipts in {out} ({round(time.monotonic() - att.t0)}s)", flush=True)
    sys.exit(0 if line and (line.startswith("XP3V4 VERDICT") or line.startswith("XP3V4 STOP")) else 3)


if __name__ == "__main__":
    main()
