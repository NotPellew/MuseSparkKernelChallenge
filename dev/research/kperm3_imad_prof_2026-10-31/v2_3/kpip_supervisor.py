# v2.2 root delta, 2026-10-31: based on sealed v2 b4ea7dc10aebf22e3f334155854f7a4c.
# Frozen reduced-only 1800s counter collection; isolated children; analysis.json is non-terminal.
# All terminal artifacts are published by the supervisor after end stamps and source checks.
# NOT RUN-READY: driver correction, CPU proofs, new complete seal and independent review pending.
#!/usr/bin/env python3
"""KPIP v2 supervisor (KernelLab 2026-10-31): replaces the v1 run_prof.sh control flow (release_review_sol.md F1/F2/F3/F6).
Started by run_prof_v23.sh (reduced-only v2.3). Frozen release configuration (handoff of the review; any other value is refused, rc 3):
  ARMS = B_rnx4w_kperm3 B_L5wF B_L6F A_rnx4w   (KPIP_REDUCED=1: the same without A)   LAUNCHES=3  KPIP_FLUSH_MB=512
  DEADLINE_S=1800 whole attempt (monotonic, from supervisor start)   ARM_TIMEOUT=480
Internal compatibility env KPIP_V2_SEAL = the v2.2 manifest digest set from KPIP_V22_SEAL by the sealed launcher. Optional: OUT (must not exist),
NCU, PY, KPIP_REDUCED=1.
Guarantees:
  * A (context) that fails after starting is recorded FAILED_CONTEXT and excluded; never a mandatory arm.
  * every child command runs in its own session with a timeout clamped to the phase deadline; on timeout / abort /
    after exit the WHOLE descendant tree (incl. setsid / double-fork escapees: this process is a child subreaper and
    walks /proc) gets TERM, 5 s grace, KILL, reap.  Only A may be skipped (A needs >= 330 s left, v1 rule); a mandatory
    arm that cannot start, fails, times out or exports badly stops the job: INVALID.
  * every status is gated (seals, tool version, metric queries, collection, 3 exports, P4 recorded, analyzer, stamps);
    job_status.json (atomic) records each step; the analyzer requires it.
  * TERM / INT / HUP / deadline: tree killed, ABORTED written, finalized once, INVALID.
  * Terminal line:  KPIP VERDICT RAW_COLLECTED  (rc 0)   |   KPIP VERDICT INVALID <reason>  (rc 3)
"""
import ctypes
import datetime
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(PKG, "..", "..", ".."))
V1_SEAL = "21a9ce51b80c0d70943d5ba1be244fe1"
ARMS_FULL = ["B_rnx4w_kperm3", "B_L5wF", "B_L6F", "A_rnx4w"]
MANDATORY = ["B_rnx4w_kperm3", "B_L5wF", "B_L6F"]
FROZEN_ENV = {"ARMS": "B_rnx4w_kperm3 B_L5wF B_L6F A_rnx4w", "LAUNCHES": "3", "DEADLINE_S": "1800", "ARM_TIMEOUT": "480",
              "KPIP_FLUSH_MB": "512", "KPIP_REDUCED": "1"}
DEADLINE_S, ARM_TIMEOUT, A_MIN_LEFT = 1800.0, 480.0, 330.0
KILL_GRACE = 5.0
FINAL_RESERVE = 30.0        # finalize (hash recheck, job_status, stamp) after analysis
ANALYZE_CAP, P4_CAP, SMI_CAP, QUERY_CAP, VERSION_CAP = 120.0, 20.0, 15.0, 120.0, 30.0
EXPORT_CAPS = {"raw": 240.0, "sass": 240.0, "details": 120.0}
MIN_ARM_S = 60.0            # an arm needs at least this much collection budget to start
SHAPES, LAUNCHES = "3,5,11", 3
STALLS = ("barrier branch_resolving dispatch_stall drain gmma imc_miss lg_throttle long_scoreboard math_pipe_throttle membar "
          "mio_throttle misc no_instruction not_selected selected short_scoreboard sleeping tex_throttle wait").split()
WANT = ("gpu__time_duration.sum sm__cycles_elapsed.avg.per_second sm__cycles_elapsed.avg sm__cycles_active.avg "
        "dram__cycles_elapsed.avg.per_second smsp__inst_executed.sum smsp__inst_executed_pipe_alu.sum "
        "smsp__inst_executed_pipe_fma.sum smsp__inst_executed_pipe_fmaheavy.sum smsp__inst_executed_pipe_fmalite.sum "
        "smsp__inst_executed_pipe_uniform.sum smsp__inst_executed_pipe_lsu.sum sm__inst_executed_pipe_tensor_op_gmma.sum "
        "sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active "
        "sm__inst_executed_pipe_fmaheavy.avg.pct_of_peak_sustained_active sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active "
        "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active sm__pipe_fmaheavy_cycles_active.avg.pct_of_peak_sustained_active "
        "sm__pipe_fmalite_cycles_active.avg.pct_of_peak_sustained_active sm__pipe_shared_cycles_active.avg.pct_of_peak_sustained_active "
        "smsp__issue_active.avg.pct_of_peak_sustained_active smsp__warps_active.avg.per_cycle_active "
        "dram__throughput.avg.pct_of_peak_sustained_elapsed dram__bytes_read.sum").split() + \
       [f"smsp__average_warps_issue_stalled_{s}_per_issue_active.ratio" for s in STALLS]
REQUIRED = ["gpu__time_duration.sum", "sm__cycles_elapsed.avg.per_second", "sm__cycles_elapsed.avg", "smsp__inst_executed.sum",
            "smsp__inst_executed_pipe_alu.sum", "smsp__inst_executed_pipe_fma.sum",
            "smsp__issue_active.avg.pct_of_peak_sustained_active",
            "smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio",
            "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
            "dram__throughput.avg.pct_of_peak_sustained_elapsed"]
LAUNCH_MET = "launch__grid_size,launch__block_size,launch__registers_per_thread,launch__shared_mem_per_block_dynamic"
SECTIONS = ["LaunchStats", "Occupancy", "SpeedOfLight", "ComputeWorkloadAnalysis", "InstructionStats",
            "MemoryWorkloadAnalysis", "WarpStateStats", "SchedulerStats", "SourceCounters"]


class Stop(Exception):
    """Terminal INVALID: message is the reason."""


T0 = time.monotonic()
ABORT = [None]
FINALIZING = [False]


def now():
    return time.monotonic() - T0


def left():
    return DEADLINE_S - now()


def on_signal(sig, _frm):
    if not FINALIZING[0] and ABORT[0] is None:
        ABORT[0] = f"signal {signal.Signals(sig).name}"


def md5(p):
    with open(p, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ process containment
def set_subreaper():
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        return libc.prctl(36, 1, 0, 0, 0) == 0          # PR_SET_CHILD_SUBREAPER
    except Exception:  # noqa: BLE001
        return False


def proc_table():
    t = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                s = f.read()
            rest = s[s.rindex(")") + 2:].split()
            t[int(d)] = (int(rest[1]), rest[0])               # ppid, state
        except (OSError, ValueError, IndexError):
            pass
    return t


def descendants(keep=()):
    """Live (non-zombie) and zombie descendants of this process, excluding `keep` pids and their subtrees."""
    t = proc_table()
    kids = {}
    for pid, (pp, _s) in t.items():
        kids.setdefault(pp, []).append(pid)
    out, todo = {}, [os.getpid()]
    while todo:
        p = todo.pop()
        for c in kids.get(p, []):
            if c in keep:
                continue
            out[c] = t[c][1]
            todo.append(c)
    return out


def reap_orphans(skip=()):
    for pid, st in descendants().items():
        if pid in skip:
            continue
        try:
            os.waitpid(pid, os.WNOHANG)                      # only succeeds for our direct (re-parented) children
        except ChildProcessError:
            pass


def kill_tree(keep=(), skip_reap=()):
    """TERM every descendant (not in keep), grace, KILL survivors, reap. Returns the pids that needed KILL."""
    d = {p: s for p, s in descendants(keep).items() if s != "Z"}
    for p in d:
        try:
            os.kill(p, signal.SIGTERM)
        except ProcessLookupError:
            pass
    t = time.monotonic() + KILL_GRACE
    while time.monotonic() < t:
        reap_orphans(skip=set(skip_reap) | set(keep))
        if not any(s != "Z" for s in descendants(keep).values()):
            return []
        time.sleep(0.1)
    killed = []
    for _round in range(20):
        live = [p for p, s in descendants(keep).items() if s != "Z"]
        if not live:
            break
        for p in live:
            try:
                os.kill(p, signal.SIGKILL)
                killed.append(p)
            except ProcessLookupError:
                pass
        time.sleep(0.1)
        reap_orphans(skip=set(skip_reap) | set(keep))
    return sorted(set(killed))


class Runner:
    def __init__(self, out, log):
        self.out, self.log = out, log
        self.keep = set()        # long-lived helpers (clock logger) excluded from per-command cleanup

    def run(self, name, argv, cap, phase_end, stdout_path, append=False, env=None):
        """Run argv bounded by min(cap, phase_end - now - grace). Returns dict(rc, timed_out, aborted, killed, secs)."""
        budget = min(cap, phase_end - now() - KILL_GRACE - 1.0)
        rec = {"cmd": name, "cap": cap, "budget": round(budget, 1), "rc": None, "timed_out": False, "aborted": False,
               "killed": [], "secs": 0.0}
        if ABORT[0]:
            rec["aborted"] = True
            return rec
        if budget <= 1.0:
            rec["timed_out"] = True
            rec["note"] = "no budget left"
            self.log(f"  {name}: NOT STARTED (no budget left)")
            return rec
        t = time.monotonic()
        with open(stdout_path, "ab" if append else "wb") as fo:
            p = subprocess.Popen(argv, stdout=fo, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 start_new_session=True, env=env, cwd=ROOT)
            end = t + budget
            while True:
                rc = p.poll()
                if rc is not None:
                    break
                if ABORT[0]:
                    rec["aborted"] = True
                    break
                if time.monotonic() >= end:
                    rec["timed_out"] = True
                    break
                time.sleep(0.1)
            rec["killed"] = kill_tree(keep=self.keep, skip_reap={p.pid})
            try:
                rec["rc"] = p.wait(timeout=KILL_GRACE)
            except subprocess.TimeoutExpired:
                p.kill()
                rec["rc"] = p.wait()
            reap_orphans(skip=self.keep)
        rec["secs"] = round(time.monotonic() - t, 1)
        self.log(f"  {name}: rc={rec['rc']} timed_out={rec['timed_out']} aborted={rec['aborted']} "
                 f"secs={rec['secs']} budget={rec['budget']} killed_stragglers={len(rec['killed'])}")
        return rec


# --------------------------------------------------------------------------------------------------------- seals
def verify_md5sums(path, base):
    bad, n = [], 0
    for ln in open(path):
        ln = ln.rstrip("\n")
        if not ln.strip():
            continue
        h, f = ln.split(None, 1)
        f = f.lstrip("*")
        n += 1
        fp = os.path.normpath(os.path.join(base, f))
        if not os.path.exists(fp) or md5(fp) != h:
            bad.append(f)
    return n, bad


def check_seals(v2seal):
    v1 = os.path.join(PKG, "MD5SUMS")
    v2 = os.path.join(HERE, "MD5SUMS")
    r = {"v1_manifest_md5": md5(v1), "v2_manifest_md5": md5(v2)}
    if r["v1_manifest_md5"] != V1_SEAL:
        raise Stop(f"v1 manifest md5 {r['v1_manifest_md5']} != reviewed {V1_SEAL}")
    n1, b1 = verify_md5sums(v1, PKG)
    if b1:
        raise Stop(f"v1 package entries changed: {b1}")
    if r["v2_manifest_md5"] != v2seal:
        raise Stop(f"v2 manifest md5 {r['v2_manifest_md5']} != KPIP_V2_SEAL {v2seal}")
    n2, b2 = verify_md5sums(v2, HERE)
    if b2:
        raise Stop(f"v2 package entries changed: {b2}")
    r["v1_entries"], r["v2_entries"] = n1, n2
    return r


def find_ncu():
    c = os.environ.get("NCU") or ""
    if c:
        return c if os.path.isfile(c) and os.access(c, os.X_OK) else None
    c = os.environ.get("OKC_NCU") or ""
    if c and os.path.isfile(c) and os.access(c, os.X_OK):
        return c
    w = shutil.which("ncu")
    if w:
        return w
    import glob
    for g in sorted(glob.glob("/opt/nvidia/nsight-compute/*/ncu")) + ["/usr/local/cuda/bin/ncu"] + \
            sorted(glob.glob("/usr/local/cuda-*/bin/ncu")):
        if os.path.isfile(g) and os.access(g, os.X_OK):
            return g
    return None


# --------------------------------------------------------------------------------------------------------- main
def main():
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM):
        signal.signal(s, on_signal)
    signal.alarm(int(DEADLINE_S))                 # backstop: sets ABORT -> every poll loop stops, tree killed
    os.chdir(ROOT)
    bad_env = {k: os.environ[k] for k, v in FROZEN_ENV.items() if k in os.environ and os.environ[k] != v}
    reduced = os.environ.get("KPIP_REDUCED", "1")
    out = os.environ.get("OUT") or f"h200/results/kpip_v23_{datetime.datetime.now(datetime.timezone.utc):%Y%m%d_%H%M%S}"
    out = os.path.join(ROOT, out) if not os.path.isabs(out) else out
    if os.path.exists(out):
        print(f"KPIP REFUSE: {out} exists (fresh result dir required)")
        print(f"KPIP VERDICT INVALID out_exists")
        return 3
    os.makedirs(out)
    stamp = open(os.path.join(out, "stamp.txt"), "a")

    def log(msg):
        print(msg, flush=True)
        stamp.write(msg + "\n")
        stamp.flush()

    run_id = str(uuid.uuid4())
    js = {"kpip": "v2", "run_id": run_id, "state": "starting", "aborted": None, "reduced": reduced == "1",
          "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "steps": [], "arms": {}}

    def save():
        tmp = os.path.join(out, ".job_status.json.tmp")
        with open(tmp, "w") as f:
            json.dump(js, f, indent=1, default=str)
        os.replace(tmp, os.path.join(out, "job_status.json"))

    R = Runner(out, log)
    logger = [None]
    verdict = ["INVALID", "unfinished"]

    def stop_logger():
        p = logger[0]
        if p is None:
            return
        R.keep.discard(p.pid)
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            p.wait(timeout=KILL_GRACE)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
        logger[0] = None

    def step(rec, gate_rc0=True):
        js["steps"].append(rec)
        save()
        if rec.get("aborted"):
            raise Stop(f"aborted during {rec['cmd']} ({ABORT[0]})")
        if gate_rc0 and (rec["timed_out"] or rec["rc"] != 0):
            raise Stop(f"{rec['cmd']} rc={rec['rc']} timed_out={rec['timed_out']}")
        return rec

    collect_end = DEADLINE_S - FINAL_RESERVE - ANALYZE_CAP - P4_CAP - 2 * SMI_CAP
    try:
        log(f"KPIP v2 start {js['started_utc']} run_id={run_id} OUT={os.path.relpath(out, ROOT)} reduced={reduced} "
            f"deadline={DEADLINE_S:.0f}s collection_ends_at=+{collect_end:.0f}s")
        if bad_env:
            raise Stop(f"frozen configuration overridden: {bad_env}")
        if reduced not in ("0", "1"):
            raise Stop(f"KPIP_REDUCED={reduced} (0 or 1)")
        arms = ARMS_FULL if reduced == "0" else MANDATORY
        js["arm_list"] = arms
        js["subreaper"] = set_subreaper()
        if not js["subreaper"]:
            raise Stop("PR_SET_CHILD_SUBREAPER unavailable: descendant containment cannot be guaranteed")
        seal = os.environ.get("KPIP_V2_SEAL", "")
        if len(seal) != 32:
            raise Stop("KPIP_V2_SEAL (md5 of v2/MD5SUMS from the review) is required")
        js["seals_pre"] = check_seals(seal)
        log(f"seals OK: v1 {V1_SEAL} ({js['seals_pre']['v1_entries']} entries), v2 {seal} ({js['seals_pre']['v2_entries']} entries)")
        # tools (F6)
        ncu = find_ncu()
        if not ncu:
            raise Stop("ncu missing")
        py = os.environ.get("PY") or sys.executable
        pyr = shutil.which(py) or py
        smi = shutil.which("nvidia-smi")
        if not smi:
            raise Stop("nvidia-smi missing")
        js["tools"] = {"ncu": os.path.realpath(ncu), "ncu_sha256": sha256(os.path.realpath(ncu)),
                       "python": os.path.realpath(pyr), "python_sha256": sha256(os.path.realpath(pyr)),
                       "nvidia_smi": os.path.realpath(smi), "nvidia_smi_sha256": sha256(os.path.realpath(smi)),
                       "supervisor_python": sys.version.split()[0]}
        step(R.run("ncu --version", [ncu, "--version"], VERSION_CAP, collect_end, os.path.join(out, "ncu_version.txt")))
        js["tools"]["ncu_version"] = open(os.path.join(out, "ncu_version.txt")).read().strip().splitlines()[-1:]
        step(R.run("python version", [py, "-I", "-c", "import sys,torch,triton;print(sys.version.split()[0],torch.__version__,"
                                                "torch.version.cuda,triton.__version__)"], VERSION_CAP, collect_end,
                   os.path.join(out, "py_version.txt")))
        step(R.run("nvidia-smi stamp", [smi, "--query-gpu=name,driver_version,clocks.sm,clocks.max.sm,clocks.applications.graphics,"
                                             "clocks.mem,clocks_event_reasons.active,power.limit", "--format=csv"],
                   SMI_CAP, collect_end, os.path.join(out, "smi_start.txt")))
        log("tools: " + json.dumps(js["tools"], default=str))
        cg = os.path.join(ROOT, "h200/state/clock_gate")
        js["clock_gate_state"] = open(cg).read().strip()[:500] if os.path.exists(cg) else None
        # metric availability with exact suffixes (F3)
        bases = sorted({m.split(".")[0] for m in WANT})
        step(R.run("ncu metric suffix query", [ncu, "--query-metrics-mode", "suffix", "--metrics", ",".join(bases),
                                                "--chip", "gh100"], QUERY_CAP, collect_end,
                   os.path.join(out, "metrics_query.txt")))
        names = {}
        for ln in open(os.path.join(out, "metrics_query.txt")):
            p = ln.split()
            if len(p) >= 3 and "__" in p[0]:
                names[p[0]] = p[2]
        if not names:
            raise Stop("metric suffix query returned no metric rows")
        avail = [m for m in WANT if m in names]
        miss = [m for m in WANT if m not in names]
        with open(os.path.join(out, "metrics_avail.txt"), "w") as f:
            for m in WANT:
                f.write(f"AVAILABLE {m} {names[m]}\n" if m in names else f"UNAVAILABLE {m}\n")
        req_miss = [m for m in REQUIRED if m in miss]
        if req_miss:
            raise Stop(f"REQUIRED metric unsupported by this ncu: {req_miss}")
        met = LAUNCH_MET + "," + ",".join(avail)
        with open(os.path.join(out, "metrics_collected.txt"), "w") as f:
            f.write(met + "\n")
        log(f"metrics: {len(avail)} available, {len(miss)} unavailable (optional): {miss}")
        js["state"] = "collecting"
        save()
        # ---------------------------------------------------------------------------------------------- arms
        for arm in arms:
            a = {"state": "NOT_RUN"}
            js["arms"][arm] = a
            rem = DEADLINE_S - now()
            if arm == "A_rnx4w" and rem < A_MIN_LEFT:
                a["state"] = "SKIPPED_DEADLINE"
                a["left_s"] = round(rem, 1)
                log(f"SKIPPED_DEADLINE {arm} (left {rem:.0f}s < {A_MIN_LEFT:.0f}s)")
                save()
                continue
            if collect_end - now() < MIN_ARM_S:
                a["state"] = "NOT_RUN_BUDGET"
                save()
                raise Stop(f"{arm}: collection budget exhausted ({collect_end - now():.0f}s left)")
            f = os.path.join(PKG, "arms", arm + ".py")
            log(f"== {arm} +{now():.0f}s left {left():.0f}s md5 {md5(f)}")
            a["state"] = "RUNNING"
            save()
            clk = os.path.join(out, f"clk_{arm}.csv")
            with open(clk, "wb") as fo:
                logger[0] = subprocess.Popen([smi, "--query-gpu=timestamp,clocks.sm,clocks.mem,clocks_event_reasons.active,"
                                                   "utilization.gpu,power.draw", "--format=csv,noheader", "-lms", "100"],
                                             stdout=fo, stderr=subprocess.STDOUT, start_new_session=True, cwd=ROOT)
            R.keep.add(logger[0].pid)
            rep = os.path.join(out, arm)
            argv = [ncu, "--profile-from-start", "off", "--target-processes", "all", "--clock-control", "none",
                    "--cache-control", "all", "--kernel-name-base", "demangled", "--kernel-name", "regex:moe_fused|klprof_mark",
                    "--launch-count", "400", "--import-source", "yes", "--warp-sampling-interval", "0"]
            for s in SECTIONS:
                argv += ["--section", s]
            argv += ["--metrics", met, "-f", "-o", rep, py, "-I", "-u", "-B", os.path.join(HERE, "prof_drv_v2.py"),
                     "--arm", f, "--label", arm, "--run-id", run_id, "--manifest", os.path.join(out, arm + ".manifest.json"),
                     "--shapes", SHAPES, "--launches", str(LAUNCHES)]
            env = dict(os.environ, KPIP_FLUSH_MB="512", PYTHONDONTWRITEBYTECODE="1")
            logp = os.path.join(out, arm + ".log")
            rec = R.run(f"{arm} collect", argv, ARM_TIMEOUT, collect_end, logp, env=env)
            stop_logger()
            a["collect"] = rec
            js["steps"].append(rec)
            txt = open(logp, errors="replace").read()
            a["error_lines"] = txt.count("==ERROR==")
            a["done_line"] = f"KPIP_PROF_DONE {arm} run={run_id}" in txt
            a["report"] = os.path.exists(rep + ".ncu-rep")
            for ln in txt.splitlines():
                if ln.startswith(("KPIP_", "==ERROR==", "==WARNING==")) or "ERR_NVGPUCTRPERM" in ln:
                    log("  " + ln[:220])
            if rec["aborted"]:
                a["state"] = "ABORTED"
                save()
                raise Stop(f"aborted during {arm} ({ABORT[0]})")
            ok = rec["rc"] == 0 and not rec["timed_out"] and a["error_lines"] == 0 and a["done_line"] and a["report"]
            if ok:
                a["exports"] = {}
                for kind, xargv, path in (
                        ("raw", ["--page", "raw", "--csv", "--print-units", "base", "--metrics", met], rep + ".raw.csv"),
                        ("sass", ["--page", "source", "--print-source", "sass", "--csv"], rep + ".sass.csv"),
                        ("details", ["--page", "details"], rep + ".details.txt")):
                    xr = R.run(f"{arm} export {kind}", [ncu, "-i", rep + ".ncu-rep"] + xargv, EXPORT_CAPS[kind], collect_end,
                               path)
                    xr["bytes"] = os.path.getsize(path) if os.path.exists(path) else 0
                    a["exports"][kind] = xr
                    js["steps"].append(xr)
                    if xr["aborted"]:
                        a["state"] = "ABORTED"
                        save()
                        raise Stop(f"aborted during {arm} export {kind} ({ABORT[0]})")
                    if xr["rc"] != 0 or xr["timed_out"] or xr["bytes"] == 0:
                        ok = False
                        a["why"] = f"export {kind} rc={xr['rc']} timed_out={xr['timed_out']} bytes={xr['bytes']}"
                        break
            else:
                a["why"] = (f"collect rc={rec['rc']} timed_out={rec['timed_out']} error_lines={a['error_lines']} "
                            f"done={a['done_line']} report={a['report']}")
            if not ok and arm not in MANDATORY:
                a["state"] = "FAILED_CONTEXT"      # only A may drop out; its results are excluded, the job continues
                save()
                with open(os.path.join(out, "context_arm_failed.txt"), "a") as fa:
                    fa.write(f"{arm} {a['why']}\n")
                log(f"  {arm} FAILED_CONTEXT ({a['why']}): excluded, mandatory arms unaffected")
                continue
            if not ok:
                a["state"] = "FAILED"
                save()
                with open(os.path.join(out, "ABORTED"), "w") as fa:
                    fa.write(f"{arm} {a['why']}\n")
                raise Stop(f"{arm} FAILED: {a['why']} (fail-stop; no retry)")
            a["files"] = {}
            for fn in (arm + ".ncu-rep", arm + ".raw.csv", arm + ".sass.csv", arm + ".details.txt", arm + ".manifest.json",
                       arm + ".log", f"clk_{arm}.csv"):
                fp = os.path.join(out, fn)
                if os.path.exists(fp):
                    a["files"][fn] = sha256(fp)
            a["state"] = "COLLECTED"
            log(f"  {arm} COLLECTED +{now():.0f}s")
            save()
        # ------------------------------------------------------------------------------------------ analysis
        js["seals_post_collect"] = check_seals(seal)
        js["state"] = "analyzing"
        save()
        end_an = DEADLINE_S - FINAL_RESERVE
        p4 = R.run("p4_validity", [py, "-I", "-B", os.path.join(PKG, "p4_validity.py"), out], P4_CAP, end_an,
                   os.path.join(out, "p4_clocks.txt"))
        js["p4"] = {"rc": p4["rc"], "timed_out": p4["timed_out"],
                    "meaning": {0: "VALID", 1: "INVALID", 2: "INSUFFICIENT"}.get(p4["rc"], "ERROR")}
        js["steps"].append(p4)
        save()
        if p4["aborted"]:
            raise Stop(f"aborted during p4 ({ABORT[0]})")
        if p4["timed_out"] or p4["rc"] not in (0, 1, 2):
            raise Stop(f"p4_validity failed rc={p4['rc']} timed_out={p4['timed_out']}")
        an = R.run("analyze", [py, "-I", "-B", os.path.join(HERE, "prof_analyze_v2.py"), out, "--json", os.path.join(out, "analysis.json")], ANALYZE_CAP, end_an,
                   os.path.join(out, "verdict.txt"))
        js["steps"].append(an)
        save()
        if an["aborted"]:
            raise Stop(f"aborted during analysis ({ABORT[0]})")
        lines = open(os.path.join(out, "verdict.txt"), errors="replace").read().strip().splitlines()
        last = lines[-1] if lines else ""
        js["analyzer"] = {"rc": an["rc"], "timed_out": an["timed_out"], "last_line": last[:600]}
        if an["timed_out"] or not ((an["rc"] == 0 and last == "KPIP ANALYZE RAW_COLLECTED") or
                                   (an["rc"] == 3 and last.startswith("KPIP ANALYZE INVALID"))):
            raise Stop(f"analyzer rc={an['rc']} timed_out={an['timed_out']} last='{last[:120]}'")
        step(R.run("nvidia-smi end stamp", [smi, "--query-gpu=clocks.sm,clocks.mem,clocks_event_reasons.active", "--format=csv"],
                   SMI_CAP, end_an, os.path.join(out, "smi_end.txt")))
        if an["rc"] != 0:
            raise Stop("analyzer: " + last[len("KPIP ANALYZE INVALID "):][:300])
        verdict[:] = ["RAW_COLLECTED", ""]
    except Stop as ex:
        verdict[:] = ["INVALID", str(ex)]
    except Exception as ex:  # noqa: BLE001
        verdict[:] = ["INVALID", f"supervisor exception {ex!r}"[:300]]
    # ---------------------------------------------------------------------------------------------- finalize once
    FINALIZING[0] = True
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, signal.SIG_IGN)
    signal.alarm(0)
    stop_logger()
    js["final_kill"] = kill_tree()
    reap_orphans()
    if ABORT[0]:
        js["aborted"] = ABORT[0]
        if verdict[0] != "INVALID":
            verdict[:] = ["INVALID", f"aborted ({ABORT[0]})"]
        ap = os.path.join(out, "ABORTED")
        with open(ap, "a") as fa:
            fa.write(f"ABORTED {ABORT[0]}\n")
    try:
        seal = os.environ.get("KPIP_V2_SEAL", "")
        if len(seal) == 32 and js.get("seals_pre"):
            js["seals_post"] = check_seals(seal)
    except Stop as ex:
        js["seals_post"] = str(ex)
        verdict[:] = ["INVALID", f"post-run seal check: {ex}"]
    except Exception as ex:  # noqa: BLE001
        verdict[:] = ["INVALID", f"post-run seal check exception {ex!r}"]
    # v2.2: the analyzer's analysis.json is intermediate; only finalization publishes verdict.json.
    # Preserve its descriptive counters while binding every terminal artifact to the supervisor outcome.
    analysis_path = os.path.join(out, "analysis.json")
    final_report = {}
    if os.path.exists(analysis_path):
        try:
            with open(analysis_path) as source:
                final_report = json.load(source)
            if not isinstance(final_report, dict):
                raise ValueError("analysis JSON must be an object")
        except Exception as ex:
            final_report = {}
            verdict[:] = ["INVALID", f"analysis artifact unreadable: {ex!r}"]
    final_report["analysis_status"] = final_report.get("status")
    final_report["status"] = verdict[0]
    final_report["terminal"] = True
    final_report["terminal_reason"] = verdict[1]
    if verdict[0] == "INVALID":
        final_report["why"] = list(final_report.get("why") or []) + [verdict[1]]
    terminal_tmp = os.path.join(out, ".verdict.json.tmp")
    with open(terminal_tmp, "w") as target:
        json.dump(final_report, target, indent=1, default=str)
    os.replace(terminal_tmp, os.path.join(out, "verdict.json"))
    js["state"] = "done"
    js["verdict"] = verdict[0]
    js["verdict_reason"] = verdict[1]
    js["elapsed_s"] = round(now(), 1)
    save()
    line = f"KPIP VERDICT {verdict[0]}" + (f" {verdict[1]}" if verdict[1] else "")
    with open(os.path.join(out, "VERDICT"), "w") as fv:
        fv.write(line + "\n")
    log(f"KPIP END {datetime.datetime.now(datetime.timezone.utc).isoformat()} elapsed {now():.0f}s")
    if os.path.exists(os.path.join(out, "verdict.txt")):
        print(open(os.path.join(out, "verdict.txt"), errors="replace").read(), flush=True)
    log(line)
    stamp.close()
    return 0 if verdict[0] == "RAW_COLLECTED" else 3


if __name__ == "__main__":
    sys.exit(main())
