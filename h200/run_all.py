#!/usr/bin/env python3
"""Checkpointed priority runner for the H200 rental.

Reads experiments/*.py manifests (EXPERIMENTS = [dict(...)], see experiments/README.md), runs each experiment in its
OWN subprocess (a CUDA fault cannot poison the rest) with a per-experiment timeout, inside a global time budget.
Results are appended one JSON line per experiment to results/<stamp>/results.jsonl (status, wall time, stdout tail,
parsed metrics); full logs in results/<stamp>/logs/ (one file per attempt). Re-running with the same --stamp skips
finished experiments (resume after interruption).

Order (the planner --dry-run / --plan runs this same scheduler on a simulated clock):
  1. P0 env probes, all of them.
  2. P1 calibration, up to half of the time left (every later number is read against it; what does not fit goes
     to the sweep, ahead of everything below).
  3. P2 tournaments / sweeps, then P3 ncu / nsys: priority < 60 items, each phase capped at its share of the time
     LEFT when it starts (P2 0.36 : P3 0.22 : P4 0.08 among the phases that still have work). Items that do not fit
     are deferred; a tournament that runs out of phase time is continued later (finished candidates never re-run).
  4. sweep: the deferred P1/P2/P3 items, in phase/priority order, while time is left.
  5. extras: P2/P3 items with priority >= 60 ("if time allows", e.g. nearby shapes).
  6. P4 wildcards.
With --order FILE (one experiment name / fnmatch pattern per line, '#' comments; go.sh --day D uses h200/order_D.txt):
  P0 runs in full, then every selected experiment the file lists runs in the FILE's order, no phase shares (an item
  that does not fit the time left is skipped and the next one is tried), then the unlisted rest goes through steps
  2-6 as usual. A line `@cut <minutes> <label>` only annotates the planner output (where a shorter block would end).

usage:
  python h200/run_all.py --budget 50m [--stamp S] [--deadline EPOCH] [--only a,b] [--skip x] [--phase P1,P2]
                         [--track bf16] [--caps +ncu,-sglang] [--retry-failed] [--dry-run] [--plan] [--validate]
stop safely: touch results/<stamp>/STOP (after the current experiment) or STOP_NOW (kills it), or Ctrl-C / SIGTERM.
STOP files older than this run's start (OKC_START, set by go.sh) are stale leftovers of an earlier stop: renamed and
ignored, so `go.sh N --resume` after a stop really resumes.
Locks (h200/results/): .runner.lock = one runner at a time; .gpu.lock = held by each GPU experiment (and by
`bash h200/gpu.sh CMD` for ad-hoc work, which then waits for the current experiment and blocks the next one).
"""
from __future__ import annotations

import argparse
import fcntl
import fnmatch
import glob
import importlib.util
import json
import math
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

H200 = Path(__file__).resolve().parent
REPO = H200.parent
RESULTS = H200 / "results"
PHASES = ["P0", "P1", "P2", "P3", "P4"]
PHASE_SHARE = {"P0": 0.06, "P1": 0.28, "P2": 0.36, "P3": 0.22, "P4": 0.08}
EXTRA_PRIORITY = 60  # P2/P3 items at or above this run only after everything else of P0-P3 (before P4)
P1_CAP = 0.5  # calibration may take up to half of the time left when it starts; the rest of P1 goes to the sweep
TERMINAL = {"ok", "failed", "timeout"}
DEFAULT_CAPS = {"gpu": True, "h200": False, "sglang": False, "torch": True, "ncu": False, "nsys": False,
                "docker": False, "clock_lock": False, "nvcc": False, "root": False}
KNOWN_KEYS = {"name", "track", "phase", "priority", "est_s", "timeout_s", "cmd", "fn", "needs", "decides", "parse",
              "plans", "enabled", "env", "cwd", "kind", "problem", "candidates", "incumbent", "args", "est_s_each",
              "est_s_inc", "duel", "duel_threshold", "duel_args", "duel_est_s", "reuse_calib"}
# tournament args that do not change what/how the incumbent is timed (so a P1 calibration of the same file is reusable)
REUSE_NEUTRAL = re.compile(r"^(--no-baseline|--keep-going|--check=?\S*|--compare=?\S*)$")


# ------------------------------------------------------------------------------------------------ manifests
def parse_dur(s: str) -> float:
    m = re.fullmatch(r"\s*([\d.]+)\s*([hms]?)\s*", str(s))
    if not m:
        raise SystemExit(f"bad duration {s!r} (use 50m / 3000s / 1.5h)")
    v, u = float(m.group(1)), m.group(2) or "s"
    return v * {"h": 3600, "m": 60, "s": 1}[u]


def load_manifests(paths: list[str], errors: list | None = None) -> list[dict]:
    """errors: if a list is given, problems are appended to it (strict --validate) instead of only printed."""
    exps, seen = [], set()
    sys.path.insert(0, str(H200 / "experiments"))

    def problem(msg):
        print(f"[run_all] {msg}")
        if errors is not None:
            errors.append(msg)

    for p in paths:
        p = Path(p)
        if p.name.startswith(("_", "common")) or p.suffix != ".py":
            continue
        spec = importlib.util.spec_from_file_location(f"okc_manifest_{p.stem}", p)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except Exception as e:  # noqa: BLE001
            problem(f"manifest {p.name} failed to load: {type(e).__name__}: {e}")
            continue
        for e in getattr(mod, "EXPERIMENTS", []):
            e = dict(e)
            if "name" not in e:
                problem(f"{p.name}: an experiment without a name: {str(e)[:80]}")
                continue
            e.setdefault("track", p.stem)
            if not e["name"].startswith(e["track"] + "."):
                e["name"] = f"{e['track']}.{e['name']}"
            if e["name"] in seen:
                problem(f"duplicate experiment name {e['name']} in {p.name}: skipped")
                continue
            seen.add(e["name"])
            e.setdefault("phase", "P2")
            e.setdefault("priority", 50)
            e.setdefault("est_s", 120)
            e.setdefault("needs", ("gpu",))
            e.setdefault("decides", "")
            e.setdefault("enabled", True)
            e["_manifest"] = str(p)
            if e.get("kind") == "tournament":
                e.setdefault("est_s_each", 120)
                e.setdefault("est_s_inc", e["est_s_each"])
                e["est_s"] = tournament_est(e)
            e.setdefault("timeout_s", max(3 * e["est_s"], e["est_s"] + 180))
            exps.append(e)
    exps.sort(key=lambda e: (PHASES.index(e["phase"]) if e["phase"] in PHASES else 9, e["priority"], e["name"]))
    return exps


def validate(exps: list[dict], errors: list) -> list[str]:
    """Strict checks for preflight: keys, phases, needs, files referenced by commands / tournaments / --compare."""
    warnings = []
    for e in exps:
        n = e["name"]
        bad = set(k for k in e if not k.startswith("_")) - KNOWN_KEYS
        if bad:
            errors.append(f"{n}: unknown keys {sorted(bad)} (typo?)")
        if e["phase"] not in PHASES:
            errors.append(f"{n}: phase {e['phase']!r} not in {PHASES}")
        for c in e.get("needs", ()):
            if c not in DEFAULT_CAPS:
                errors.append(f"{n}: needs {c!r} is not a capability ({', '.join(DEFAULT_CAPS)})")
        if not isinstance(e.get("est_s"), (int, float)) or e["est_s"] <= 0:
            errors.append(f"{n}: est_s must be > 0")
        if e.get("kind") == "tournament":
            if e.get("incumbent") and not (REPO / e["incumbent"]).exists():
                errors.append(f"{n}: incumbent {e['incumbent']} does not exist")
            if not e.get("problem"):
                errors.append(f"{n}: tournament without problem=")
            if len(tournament_files(e)) - (1 if e.get("incumbent") else 0) <= 0:
                warnings.append(f"{n}: no candidate files yet ({', '.join(e.get('candidates', []))})")
            argv = shlex.split(e.get("args", ""))
        elif "cmd" in e:
            argv = shlex.split(e["cmd"]) if isinstance(e["cmd"], str) else [str(c) for c in e["cmd"]]
            for a in argv:
                if a.endswith(".py") and "{" not in a and not a.startswith("-"):
                    if not (REPO / a).exists() and not Path(a).exists():
                        errors.append(f"{n}: file {a} does not exist")
                elif a.startswith("{h200}/") or a.startswith("{repo}/"):
                    q = Path(a.replace("{h200}", str(H200)).replace("{repo}", str(REPO)))
                    if q.suffix in (".py", ".sh") and not q.exists():
                        errors.append(f"{n}: file {a} does not exist")
        elif "fn" not in e:
            errors.append(f"{n}: neither cmd nor fn")
            argv = []
        else:
            argv = []
        for i, a in enumerate(argv):
            if a == "--compare" and i + 1 < len(argv) and argv[i + 1] != "auto":
                pats = [x for x in argv[i + 1].split(";") if x]
                if not any(glob.glob(str(REPO / x)) for x in pats):
                    errors.append(f"{n}: --compare {argv[i + 1]} matches no okc profile")
    return warnings


def tournament_files(e: dict) -> list[Path]:
    files = []
    if e.get("incumbent"):
        files.append((REPO / e["incumbent"]).resolve())
    for pat in e.get("candidates", []):
        for f in sorted(glob.glob(str(REPO / pat))):
            f = Path(f).resolve()
            if f.suffix == ".py" and f not in files and not f.name.startswith("_"):
                files.append(f)
    return files


def tournament_est(e: dict) -> float:
    files = tournament_files(e)
    n_c = max(1, len(files) - (1 if e.get("incumbent") else 0))
    return (n_c * e.get("est_s_each", 120) + (e.get("est_s_inc", e.get("est_s_each", 120)) if e.get("incumbent") else 0)
            + (e.get("duel_est_s", 0) if e.get("duel") and e.get("incumbent") else 0))


def file_sha(p) -> str | None:
    import hashlib
    try:
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    except OSError:
        return None


def is_extra(e: dict) -> bool:
    return e["phase"] in ("P2", "P3") and e["priority"] >= EXTRA_PRIORITY


# ------------------------------------------------------------------------------------------------ capabilities
def load_caps(resdir: Path, override: str | None) -> dict:
    caps = dict(DEFAULT_CAPS)
    envf = resdir / "env.json"
    if envf.exists():
        try:
            caps.update(json.loads(envf.read_text()).get("caps", {}))
        except Exception:  # noqa: BLE001
            pass
    else:  # no setup.sh run: cheap local detection
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                                 text=True, timeout=20).stdout
            caps["gpu"] = bool(out.strip())
            caps["h200"] = "H200" in out
        except Exception:  # noqa: BLE001
            caps["gpu"] = False
        caps["sglang"] = importlib.util.find_spec("sglang") is not None
    ncu = resdir / "ncu_status.json"
    if ncu.exists():
        try:
            caps["ncu"] = json.loads(ncu.read_text()).get("status") == "ok"
        except Exception:  # noqa: BLE001
            pass
    for tok in (override or "").split(","):
        tok = tok.strip()
        if tok[:1] in "+-" and len(tok) > 1:
            caps[tok[1:]] = tok[0] == "+"
    return caps


def unmet(e: dict, caps: dict) -> list[str]:
    return [n for n in e.get("needs", ()) if not caps.get(n, False)]


# ------------------------------------------------------------------------------------------------ results
class Results:
    def __init__(self, resdir: Path):
        self.dir = resdir
        self.path = resdir / "results.jsonl"
        self.rows = []
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    self.rows.append(json.loads(line))
                except Exception:  # noqa: BLE001
                    pass

    def last(self, name):
        for r in reversed(self.rows):
            if r.get("name") == name:
                return r
        return None

    def attempts(self, name) -> int:
        return sum(1 for r in self.rows if r.get("name") == name and r.get("log"))

    def add(self, row: dict, persist: bool = True):
        self.rows.append(row)
        if not persist:
            return
        with open(self.path, "a") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
            fh.flush()
            os.fsync(fh.fileno())


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def parse_metrics(text: str, e: dict) -> dict:
    m = {}
    for line in text.splitlines():
        if line.startswith("REPLICA_SUMMARY "):
            try:
                s = json.loads(line[len("REPLICA_SUMMARY "):])
            except Exception:  # noqa: BLE001
                continue
            for k in ("speedup", "speedup_ci", "speedup_ci_raw", "status", "baseline_mode", "tests", "tests_passed",
                      "prepare_s", "total_s", "json", "failed_shapes", "problem", "candidate", "vs"):
                if k in s:
                    m[k] = s[k]
            raw = s.get("speedup_ci_raw")
            if isinstance(raw, list) and len(raw) == 2 and raw[0] is not None:
                m["ci_raw_lo"] = round(float(raw[0]), 4)  # paired-duel rules read this (unfloored CI low)
            cmp = s.get("compare") or {}
            for k in ("judge_speedup", "ours_time_median_dpct", "ours_time_mean_abs_dpct", "sglang_time_median_dpct"):
                if cmp.get(k) is not None:
                    m[k] = cmp[k]
            nb = s.get("nearby") or {}
            if nb.get("geomean_speedup"):
                m["nearby_geomean"] = nb["geomean_speedup"]
                m["nearby_min"] = nb["min_speedup"]
        elif line.startswith("METRIC "):
            for kv in line[len("METRIC "):].split():
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    try:
                        m[k] = float(v)
                    except ValueError:
                        m[k] = v
        elif line.startswith("METRICS_JSON "):
            try:
                m.update(json.loads(line[len("METRICS_JSON "):]))
            except Exception:  # noqa: BLE001
                pass
    p = e.get("parse")
    if p:
        pats = p.items() if isinstance(p, dict) else [(None, p)]
        for key, rx in pats:
            for mm in re.finditer(rx, text, re.M):
                gd = mm.groupdict()
                if gd:
                    for k, v in gd.items():
                        try:
                            m[k] = float(v)
                        except (TypeError, ValueError):
                            m[k] = v
                elif key:
                    g = mm.group(1) if mm.groups() else mm.group(0)
                    try:
                        m[key] = float(g)
                    except ValueError:
                        m[key] = g
    return m


def short(m: dict) -> str:
    keys = ["speedup", "ci_raw_lo", "judge_speedup", "ours_time_median_dpct", "sglang_time_median_dpct",
            "nearby_geomean", "best", "best_vs_incumbent", "tests_passed"]
    parts = []
    for k in keys:
        if k in m and m[k] is not None:
            v = m[k]
            parts.append(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}")
    extra = [k for k in m if k not in keys and not isinstance(m[k], (dict, list)) and k not in (
        "json", "candidate", "problem", "status", "baseline_mode", "total_s", "prepare_s", "tests", "speedup_ci",
        "speedup_ci_raw", "failed_shapes", "vs")][:4]
    for k in extra:
        v = m[k]
        parts.append(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={str(v)[:30]}")
    return " ".join(parts)


# ------------------------------------------------------------------------------------------------ runner
class Runner:
    """One scheduler for both the real run and the planner (sim=True: a simulated clock advances by each estimate,
    nothing is launched or written)."""

    def __init__(self, args, sim: bool = False, sim_caps: dict | None = None, budget_s: float | None = None):
        self.args = args
        self.sim = sim
        self.stamp = args.stamp or time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        self.resdir = RESULTS / self.stamp
        if not sim:
            (self.resdir / "logs").mkdir(parents=True, exist_ok=True)
            (self.resdir / "exp").mkdir(parents=True, exist_ok=True)
        self.results = Results(self.resdir)
        self.t0 = time.time()
        self._sim_now = self.t0
        if budget_s is not None:
            self.deadline = self.t0 + budget_s
        elif args.deadline:
            self.deadline = float(args.deadline)
        else:
            self.deadline = self.t0 + parse_dur(args.budget)
        self.budget = self.deadline - self.t0
        self.py = args.py or sys.executable
        self.child = None
        self.phase_deadline = self.deadline
        self.gpu_bad = False
        self.stopping = False
        self.sim_caps = sim_caps
        self.plan = []  # sim: (start offset s, exp name, est s, decision)
        self.decision: dict[str, str] = {}
        self.exps: list[dict] = []
        self._runner_lock = None
        if not sim:
            signal.signal(signal.SIGINT, self._sig)
            signal.signal(signal.SIGTERM, self._sig)

    # ---- clock / control
    def now(self) -> float:
        return self._sim_now if self.sim else time.time()

    def left(self) -> float:
        return self.deadline - self.now()

    def _sig(self, signum, frame):
        self.stopping = True
        print(f"\n[run_all] signal {signum}: stopping (killing the current experiment)", flush=True)
        self._kill_child()

    def _kill_child(self):
        c = self.child
        if c and c.poll() is None:
            try:
                os.killpg(c.pid, signal.SIGTERM)  # judge_replica writes a partial summary on SIGTERM
                for _ in range(20):
                    if c.poll() is not None:
                        break
                    time.sleep(0.5)
                if c.poll() is None:
                    os.killpg(c.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def stop_requested(self) -> bool:
        if self.sim:
            return False
        return self.stopping or (self.resdir / "STOP").exists() or (self.resdir / "STOP_NOW").exists()

    def clear_stale_stops(self):
        """STOP / STOP_NOW from before this run started (OKC_START from go.sh, else now) belong to an earlier stop."""
        ref = float(os.environ.get("OKC_START") or self.t0)
        for f in ("STOP", "STOP_NOW"):
            p = self.resdir / f
            if p.exists() and p.stat().st_mtime < ref - 1:
                dst = self.resdir / f"{f}.stale.{int(time.time())}"
                p.rename(dst)
                self.log(f"stale {f} from an earlier stop ignored (renamed to {dst.name})")

    # ---- locks / orphans (real mode)
    def acquire_runner_lock(self) -> bool:
        RESULTS.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(RESULTS / ".runner.lock"), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            info = (RESULTS / ".runner.info").read_text() if (RESULTS / ".runner.info").exists() else "?"
            print(f"[run_all] another runner is active ({info.strip()}): not starting a second batch on the same GPU."
                  f"\n  watch it: tail -f h200/results/<stamp>/progress.log   stop it: bash h200/stop.sh [--now]")
            return False
        self._runner_lock = fd  # held until exit (not inherited: children get close_fds)
        (RESULTS / ".runner.info").write_text(json.dumps({"stamp": self.stamp, "pid": os.getpid(),
                                                          "host": socket.gethostname(),
                                                          "started_utc": time.strftime("%H:%M:%S", time.gmtime())}))
        return True

    def kill_orphan(self):
        """A runner killed with -9 leaves its experiment's process group running (start_new_session): kill it before
        starting anything, or two jobs would share the GPU. Only same host (container), only if it is still ours."""
        f = RESULTS / ".child.json"
        if not f.exists():
            return
        try:
            info = json.loads(f.read_text())
        except Exception:  # noqa: BLE001
            f.unlink(missing_ok=True)
            return
        pg = int(info.get("pgid", 0))
        if pg > 1 and pg != os.getpgid(0) and info.get("host") == socket.gethostname():
            try:
                cmdline = Path(f"/proc/{pg}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            except OSError:
                cmdline = ""
            frag = str(info.get("cmd0", ""))
            if cmdline and frag and frag in cmdline:
                self.log(f"killing orphaned experiment {info.get('name')} (pgid {pg}) left by an earlier runner")
                with __import__("contextlib").suppress(ProcessLookupError):
                    os.killpg(pg, signal.SIGTERM)
                    for _ in range(10):
                        time.sleep(0.5)
                        os.killpg(pg, 0)
                    os.killpg(pg, signal.SIGKILL)
        f.unlink(missing_ok=True)

    def gpu_lock(self, name: str):
        """Exclusive flock on results/.gpu.lock; the fd is passed to the child (so its process group holds the lock
        even if the runner dies). Waits for ad-hoc `gpu.sh` jobs; gives up waiting after 5 min (runs anyway)."""
        fd = os.open(str(RESULTS / ".gpu.lock"), os.O_RDWR | os.O_CREAT, 0o644)
        t0 = time.time()
        said = False
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if said:
                    self.log(f"   GPU lock acquired after {time.time() - t0:.0f}s")
                return fd
            except OSError:
                pass
            if not said:
                self.log(f"   {name}: waiting for the GPU lock (an ad-hoc gpu.sh job or an orphan holds it)")
                said = True
            if self.stop_requested() or self.left() < 30 or time.time() - t0 > 300:
                self.log("   GPU lock not acquired: running without it")
                os.close(fd)
                return None
            time.sleep(1.0)

    # ---- output
    def subst(self, s: str, out: Path) -> str:
        return (s.replace("{py}", self.py).replace("{repo}", str(REPO)).replace("{h200}", str(H200))
                .replace("{out}", str(out)).replace("{stamp}", self.stamp).replace("{results}", str(self.resdir)))

    def log(self, msg: str):
        if self.sim:
            return
        line = f"[{time.strftime('%H:%M:%S', time.gmtime())}Z] {msg}"
        print(line, flush=True)
        with open(self.resdir / "progress.log", "a") as fh:
            fh.write(line + "\n")

    def status_file(self, current: str | None):
        if self.sim:
            return
        st = {"stamp": self.stamp, "now": time.time(), "elapsed_s": round(time.time() - self.t0),
              "left_s": round(self.left()), "current": current, "done": len([r for r in self.results.rows
                                                                            if r.get("status") in TERMINAL])}
        (self.resdir / "STATUS.json").write_text(json.dumps(st))
        lines = ["| exp | phase | status | wall s | metrics |", "|---|---|---|---|---|"]
        latest = {}
        for r in self.results.rows:
            latest[r["name"]] = r
        for n, r in latest.items():
            lines.append(f"| {n} | {r.get('phase')} | {r.get('status')} | {r.get('wall_s', '')} | "
                         f"{short(r.get('metrics', {}))} |")
        (self.resdir / "progress.md").write_text("\n".join(lines) + "\n")

    def done(self, name: str) -> dict | None:
        """The earlier finished row of `name` (ok / failed / timeout; sim also counts what it already planned)."""
        prev = self.results.last(name)
        if not prev:
            return None
        if prev.get("status") == "planned":
            return prev
        if prev.get("status") in TERMINAL and not (self.args.retry_failed and prev["status"] != "ok"):
            return prev
        return None

    # ---- one subprocess
    def run_cmd(self, name: str, cmd, out: Path, timeout: float, env_extra: dict | None, cwd: Path,
                gpu: bool) -> tuple:
        attempt = self.results.attempts(name) + 1
        logp = self.resdir / "logs" / (f"{safe_name(name)}.log" if attempt == 1 else f"{safe_name(name)}.a{attempt}.log")
        out.mkdir(parents=True, exist_ok=True)
        if isinstance(cmd, str):
            argv = ["bash", "-c", self.subst(cmd, out)]
        else:
            argv = [self.subst(str(c), out) for c in cmd]
        env = dict(os.environ)
        env.update({"PYTHONUNBUFFERED": "1", "OKC_STAMP": self.stamp, "OKC_RESULTS": str(self.resdir),
                    "OKC_EXP_OUT": str(out), "PY": self.py})
        for k, v in (env_extra or {}).items():
            env[k] = self.subst(str(v), out)
        lock = self.gpu_lock(name) if gpu else None
        t0 = time.time()
        status = "ok"
        try:
            with open(logp, "w") as fh:
                fh.write(f"$ {' '.join(shlex.quote(a) for a in argv)}\n")
                fh.flush()
                try:
                    self.child = subprocess.Popen(argv, stdout=fh, stderr=subprocess.STDOUT, cwd=str(cwd), env=env,
                                                  start_new_session=True, pass_fds=(lock,) if lock is not None else ())
                except Exception as e:  # noqa: BLE001
                    fh.write(f"launch failed: {e}\n")
                    return "failed", 127, 0.0, logp
                (RESULTS / ".child.json").write_text(json.dumps({
                    "pgid": self.child.pid, "host": socket.gethostname(), "stamp": self.stamp, "name": name,
                    "cmd0": " ".join(argv[:2])[:200], "started": time.time()}))
                while True:
                    rc = self.child.poll()
                    if rc is not None:
                        break
                    el = time.time() - t0
                    if el > timeout:
                        status = "timeout"
                        self._kill_child()
                        break
                    if self.stopping or (self.resdir / "STOP_NOW").exists():
                        status = "interrupted"
                        self._kill_child()
                        break
                    time.sleep(0.5)
                rc = self.child.wait()
                self.child = None
                with __import__("contextlib").suppress(OSError):
                    (RESULTS / ".child.json").unlink()
        finally:
            if lock is not None:
                os.close(lock)
        wall = time.time() - t0
        if status in ("timeout", "interrupted"):
            self.clear_build_locks()
        if status == "ok" and rc != 0 and (self.stopping or (self.resdir / "STOP_NOW").exists()):
            status = "interrupted"  # killed by our own signal handler / STOP_NOW (not terminal: reruns on resume)
        if status == "ok":
            status = "ok" if rc == 0 else ("skipped" if rc == 3 else "failed")
        return status, rc, wall, logp

    def clear_build_locks(self):
        """A torch cpp-extension build killed mid-way (timeout / STOP_NOW) leaves `<build dir>/lock`; the next build of
        the same extension then waits for it forever. Experiments run one at a time, so after a kill every such lock
        is stale: remove them (torch-extension cache + the candidates' own /tmp/okc_* build dirs)."""
        if not os.environ.get("TORCH_EXTENSIONS_DIR"):
            return  # only inside go.sh's container (it sets the variable; /tmp there is private to the batch)
        roots = [Path(os.environ["TORCH_EXTENSIONS_DIR"]), Path.home() / ".cache" / "torch_extensions"]
        # the candidates' load_inline build dirs: tempfile.gettempdir()/<name> (moe_w4a16_*, okc_lsk_*, h200lab_*,
        # ...); go.sh points TMPDIR at the persistent host cache, so a lock left there would outlive the container
        tmp = tempfile.gettempdir()
        roots += [Path(p) for p in glob.glob(os.path.join(tmp, "*")) if Path(p).is_dir()
                  and not Path(p).name.startswith(("okc_replica_", "torchinductor"))]
        if tmp != "/tmp":
            roots += [Path(p) for p in glob.glob("/tmp/okc_*") if Path(p).is_dir()]
        n = 0
        for r in roots:
            for depth in ("lock", "*/lock", "*/*/lock"):
                for f in r.glob(depth):
                    with __import__("contextlib").suppress(OSError):
                        if f.is_file():
                            f.unlink()
                            n += 1
        if n:
            self.log(f"   removed {n} stale extension-build lock(s) left by the killed experiment")

    def gpu_health(self) -> bool:
        try:
            r = subprocess.run([self.py, "-c", "import torch; x=torch.ones(1024,device='cuda'); "
                                "assert float(x.sum())==1024; print('gpu ok')"],
                               capture_output=True, text=True, timeout=120)
            return "gpu ok" in r.stdout
        except Exception:  # noqa: BLE001
            return False

    def record(self, e: dict, status: str, rc, wall: float, logp: Path | None, metrics: dict, note: str = "",
               name: str | None = None, out: Path | None = None, est: float | None = None):
        tail = ""
        if logp and logp.exists():
            tail = "\n".join(logp.read_text(errors="replace").splitlines()[-25:])[-3000:]
        row = {"name": name or e["name"], "track": e.get("track"), "phase": e.get("phase"), "priority": e.get("priority"),
               "status": status, "rc": rc, "wall_s": round(wall, 1), "est_s": est if est is not None else e.get("est_s"),
               "decides": e.get("decides", ""), "metrics": metrics, "note": note,
               "log": str(logp) if logp else None, "out": str(out) if out else None,
               "time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "tail": tail}
        self.results.add(row, persist=not self.sim)
        self.status_file(None)
        return row

    def run_one(self, e: dict, name: str | None = None, cmd=None, est: float | None = None, tag: str = "") -> dict:
        name = name or e["name"]
        est = est or e["est_s"]
        if self.sim:
            self.plan.append((self.now() - self.t0, name, est, tag or "run"))
            self._sim_now += est
            self.decision.setdefault(name, tag or "run")
            return self.record(e, "planned", None, est, None, {}, name=name, est=est)
        attempt = self.results.attempts(name) + 1
        out = self.resdir / "exp" / (safe_name(name) if attempt == 1 else f"{safe_name(name)}.a{attempt}")
        own = e.get("timeout_s", 3 * est) if name == e["name"] else max(3 * est, est + 180)  # tournament files: per file
        timeout = min(own, max(30.0, self.left() + 30))
        self.log(f">> {e['phase']} {name}  (est {est:.0f}s, timeout {timeout:.0f}s, left {self.left() / 60:.1f}m)"
                 + (f"  [{tag}]" if tag else ""))
        self.status_file(name)
        if cmd is None and "fn" in e:
            cmd = [self.py, str(H200 / "run_all.py"), "--exec-fn", e["_manifest"], e["name"], "--fn-out", "{out}",
                   "--stamp", self.stamp]
        elif cmd is None:
            cmd = e["cmd"]
        status, rc, wall, logp = self.run_cmd(name, cmd, out, timeout, e.get("env"), Path(e.get("cwd", REPO)),
                                              gpu="gpu" in e.get("needs", ()))
        text = logp.read_text(errors="replace") if logp.exists() else ""
        metrics = parse_metrics(text, e)
        if "json" not in metrics and (out / "replica.json").exists():  # killed before its summary: keep the partial
            try:
                js = json.loads((out / "replica.json").read_text())
                metrics.update({"json": str(out / "replica.json"), "status": js.get("status", "partial"),
                                "n_shapes": js.get("n_shapes") or len(js.get("shapes_detail") or []), "partial": True})
            except Exception:  # noqa: BLE001
                pass
        note = ""
        if status == "skipped":
            note = "rc 3: tool missing / blocked"
        if status in ("failed", "timeout") and "gpu" in e.get("needs", ()):
            if re.search(r"illegal memory access|unspecified launch failure|Xid|device-side assert|"
                         r"CUDA error: an illegal|uncorrectable ECC", text):
                if not self.gpu_health():
                    self.gpu_bad = True
                    note = "GPU unhealthy after this experiment: remaining GPU experiments skipped"
        row = self.record(e, status, rc, wall, logp, metrics, note, name=name, out=out, est=est)
        self.log(f"   {status:<8} {name}  {wall:.1f}s  {short(metrics)}" + (f"  [{note}]" if note else ""))
        return row

    # ---- tournaments
    def reusable_calib(self, e: dict, inc: Path) -> dict | None:
        """A P1 calibration of the same file (same sha256), all scored shapes, default timer, that finished ok in
        this session: its replica.json stands in for the incumbent run (saves a full incumbent timing per track)."""
        if not e.get("reuse_calib", True):
            return None
        if any(not REUSE_NEUTRAL.match(a) for a in shlex.split(e.get("args", "")) if a.startswith("-")):
            return None  # the tournament times differently (subset, reps, flush, fields ...): run the incumbent
        sha = file_sha(inc)
        for c in self.exps:
            if c.get("track") != e.get("track") or c.get("phase") != "P1" or c.get("kind") or not c.get("cmd"):
                continue
            argv = [str(a) for a in c["cmd"]] if not isinstance(c["cmd"], str) else shlex.split(c["cmd"])
            if len(argv) < 3 or "judge_replica.py" not in argv[1]:
                continue
            if any(a in ("--shapes", "--shapes-re", "--shape", "--nearby-only", "--nearby", "--reps", "--max-reps",
                         "--fast-fields", "--flush-mb", "--gate-us", "--order", "--flush-kind") for a in argv):
                continue
            if file_sha(REPO / argv[2]) != sha:
                continue
            prev = self.results.last(c["name"])
            if self.sim:
                if prev and prev.get("status") in ("planned", "ok"):
                    return {"calib": c["name"], "metrics": {}}
                continue
            if not prev or prev.get("status") != "ok":
                continue
            m = prev.get("metrics") or {}
            jp = m.get("json")
            try:
                js = json.loads(Path(jp).read_text()) if jp else None
            except Exception:  # noqa: BLE001
                js = None
            if js and js.get("candidate_sha256") == sha and js.get("scored_complete") \
                    and (js.get("timer") or {}).get("order", "gate_flush") == "gate_flush":
                return {"calib": c["name"], "metrics": dict(m)}
        return None

    def run_tournament(self, e: dict, tag: str = "") -> tuple[dict | None, bool]:
        """Returns (row, incomplete). Files that do not fit the phase allowance wait for the sweep / a resumed run
        (finished candidates are never re-run)."""
        files = tournament_files(e)
        inc = files[0] if e.get("incumbent") and files else None
        if len(files) - (1 if inc else 0) <= 0:
            self.decision[e["name"]] = "no candidates"
            row = self.record(e, "skipped", None, 0.0, None, {}, note="no candidate files (drop them in "
                              + ", ".join(e.get("candidates", [])) + ")")
            self.log(f"   skipped  {e['name']} (no candidate files)")
            return row, False
        sub_rows, incomplete = [], False
        args = e.get("args", "")
        for f in files:
            if self.stop_requested() or self.gpu_bad:
                incomplete = True
                break
            sub = f"{e['name']}/{f.stem}"
            prev = self.done(sub)
            if prev:
                sub_rows.append(prev)
                continue
            is_inc = f == inc
            if is_inc:
                reuse = self.reusable_calib(e, f)
                if reuse:
                    note = f"reused P1 calibration {reuse['calib']} (same file sha256, all shapes)"
                    sub_rows.append(self.record(e, "planned" if self.sim else "ok", 0, 0.0, None, reuse["metrics"],
                                                note=note, name=sub, est=0))
                    self.log(f"   reuse    {sub}: {note}")
                    continue
            each = e.get("est_s_inc", e["est_s_each"]) if is_inc else e["est_s_each"]
            limit = min(self.left(), self.phase_deadline - self.now())
            if each > limit:
                self.log(f"   budget: {sub} and the rest wait (est {each:.0f}s > {limit:.0f}s left in this phase)")
                incomplete = True
                break
            extra = ["--no-tests"] if is_inc and "--no-tests" not in args else []  # P1 / the judge tested it already
            cmd = [self.py, str(H200 / "judge_replica.py"), str(f), "--problem", e["problem"], "--out", "{out}",
                   "--label", f.stem] + shlex.split(args) + extra
            sub_rows.append(self.run_one(e, name=sub, cmd=cmd, est=each, tag=tag))
        ranking = self.rank(e, files, sub_rows)
        thr = 1 + e.get("duel_threshold", 0.01)
        if e.get("duel") and inc is not None and not incomplete and not self.stop_requested() and (
                self.sim or (ranking.get("best") and (ranking.get("best_vs_incumbent") or 0) > thr)):
            best = next((f for f in files if f.stem == ranking.get("best")), None) if not self.sim else None
            sub = f"{e['name']}/duel_{best.stem if best else 'winner'}"
            est = e.get("duel_est_s", e["est_s_each"])
            prev = self.done(sub)
            if prev:
                m = prev.get("metrics") or {}
                ranking.update(duel_paired_vs_incumbent=m.get("speedup"), duel_ci=m.get("speedup_ci"),
                               duel_ci_raw=m.get("speedup_ci_raw"))
            elif est <= self.left():
                cmd = None
                if best is not None:
                    cmd = [self.py, str(H200 / "judge_replica.py"), str(best), "--problem", e["problem"], "--vs",
                           str(inc), "--no-tests", "--out", "{out}", "--label", f"duel_{best.stem}"] + shlex.split(
                        e.get("duel_args", "--check all"))
                r = self.run_one(e, name=sub, cmd=cmd, est=est, tag=(tag + " duel").strip())
                m = r.get("metrics") or {}
                ranking.update(duel_paired_vs_incumbent=m.get("speedup"), duel_ci=m.get("speedup_ci"),
                               duel_ci_raw=m.get("speedup_ci_raw"), duel_status=r.get("status"),
                               duel_candidate=best.stem if best else None)
        n_run = sum(1 for r in sub_rows if r.get("status") in TERMINAL | {"planned"})
        if n_run == 0 and incomplete:
            self.decision[e["name"]] = "deferred (phase share) -> not reached"
        else:
            self.decision[e["name"]] = (f"{tag + ' ' if tag else ''}run {n_run}/{len(files)} files"
                                        + (" (rest deferred)" if incomplete else ""))
        if self.sim:
            return None, incomplete
        out = self.resdir / "exp" / safe_name(e["name"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "ranking.json").write_text(json.dumps(ranking, indent=1, default=str))
        md = [f"# {e['name']}", "",
              "speedup vs SGLang: baseline column says where the SGLang time came from (paired = same process, "
              "cached = this session's P1 run, standin = the judge's okc profile). vs incumbent: load-weighted "
              "incumbent time / candidate time, same session (unpaired). Only a paired duel confirms a win.", "",
              "| rank | candidate | status | speedup vs SGLang | baseline | vs incumbent | tests | note |",
              "|---|---|---|---|---|---|---|---|"]
        for i, r in enumerate(ranking["table"]):
            md.append(f"| {i + 1} | {r['candidate']} | {r['status']} | {r.get('speedup') or ''} | "
                      f"{r.get('baseline_mode') or ''} | {r.get('vs_incumbent') or ''} | {r.get('tests') or ''} | "
                      f"{r.get('note') or ''} |")
        if ranking.get("duel_paired_vs_incumbent"):
            ci = ranking.get("duel_ci") or [None, None]
            md += ["", f"Paired duel {ranking.get('duel_candidate')} vs incumbent: x{ranking['duel_paired_vs_incumbent']:.4f}"
                   + (f" CI [{ci[0]:.4f}, {ci[1]:.4f}]" if ci and ci[0] else "")]
        (out / "ranking.md").write_text("\n".join(md) + "\n")
        st = "ok" if any(r.get("status") == "ok" for r in sub_rows) else ("failed" if sub_rows else "skipped")
        if incomplete:
            st = "partial"  # not terminal: the sweep / a resumed run continues it
        metrics = {k: v for k, v in ranking.items() if k != "table"}
        row = self.record(e, st, 0, sum(r.get("wall_s", 0) or 0 for r in sub_rows), None, metrics,
                          note=f"{n_run}/{len(files)} files done", out=out)
        self.log(f"   {st:<8} {e['name']}  {short(metrics)}  -> {out / 'ranking.md'}")
        return row, incomplete

    def rank(self, e: dict, files: list[Path], rows: list[dict]) -> dict:
        per = {}
        for r in rows:
            m = r.get("metrics") or {}
            stem = r["name"].split("/", 1)[1]
            if stem.startswith("duel_"):
                continue
            shapes = {}
            jp = m.get("json")
            if jp and Path(jp).exists():
                try:
                    shapes = json.loads(Path(jp).read_text()).get("shapes_detail", [])
                except Exception:  # noqa: BLE001
                    shapes = []
            st = r.get("status") if m.get("status") in (None, "ok") else m.get("status")
            per[stem] = {"candidate": stem, "status": st,
                         "speedup": round(m["speedup"], 4) if isinstance(m.get("speedup"), float) else None,
                         "baseline_mode": m.get("baseline_mode"), "note": r.get("note") or "",
                         "tests": f"{m.get('tests_passed')}/{m.get('tests')}" if m.get("tests") else None,
                         "_shapes": {s["label"]: s for s in shapes if s.get("ours_net_ns") and s.get("status") == "pass"}}
        inc = files[0].stem if e.get("incumbent") and files else None
        if inc in per and per[inc]["_shapes"]:
            base = per[inc]["_shapes"]
            for stem, p in per.items():
                loads = {}
                ok = True
                for lab, s in base.items():
                    c = p["_shapes"].get(lab)
                    if not c:
                        ok = False
                        break
                    w = s["case"].get("weight", 1)
                    ld = loads.setdefault(s["case"].get("load", "?"), [0.0, 0.0])
                    ld[0] += w * s["ours_net_ns"]
                    ld[1] += w * c["ours_net_ns"]
                if ok and loads:
                    p["vs_incumbent"] = round(math.exp(sum(math.log(a / b) for a, b in loads.values()) / len(loads)), 4)

        def key(p):  # one ranking key: vs_incumbent where it exists, then speedup vs SGLang
            v = p.get("vs_incumbent")
            return (0 if v is not None else 1, -(v or 0.0), -(p.get("speedup") or 0.0))

        table = sorted(per.values(), key=key)
        for p in table:
            p.pop("_shapes", None)
        good = [p for p in table if p["status"] == "ok" and p["candidate"] != inc]
        out = {"table": table, "n": len(table), "incumbent": inc}
        if good:
            b = good[0]
            out["best"] = b["candidate"]
            out["best_vs_incumbent"] = b.get("vs_incumbent")  # None when the incumbent has no usable shapes
            out["best_speedup"] = b.get("speedup")
        if inc in per:
            out["incumbent_speedup"] = per[inc].get("speedup")
            out["incumbent_status"] = per[inc].get("status")
        return out

    # ---- selection
    def selected(self, exps: list[dict]) -> list[dict]:
        a = self.args
        out = []
        for e in exps:
            if not e.get("enabled", True):
                continue
            if a.plan_name and e.get("plans") and a.plan_name not in e["plans"]:
                continue
            if a.phase and e["phase"] not in a.phase.split(","):
                continue
            if a.track and e.get("track") not in a.track.split(","):
                continue
            if a.only and not any(fnmatch.fnmatch(e["name"], p) or e["name"] == p or e.get("track") == p
                                  for p in a.only.split(",")):
                continue
            if a.skip and any(fnmatch.fnmatch(e["name"], p) or e["name"] == p or e.get("track") == p
                              for p in a.skip.split(",")):
                continue
            out.append(e)
        return out

    # ---- scheduling (shared by the real run and the planner)
    def caps(self) -> dict:
        if self.sim:
            return dict(self.sim_caps or {})
        return load_caps(self.resdir, self.args.caps)

    def need(self, e: dict) -> float:
        """Seconds needed to make progress on e (tournaments: the next pending file, not the whole tournament)."""
        if e.get("kind") != "tournament":
            return e["est_s"]
        files = tournament_files(e)
        for f in files:
            if not self.done(f"{e['name']}/{f.stem}"):
                if e.get("incumbent") and f == files[0]:
                    return 0.0 if self.reusable_calib(e, f) else e.get("est_s_inc", e["est_s_each"])
                return e["est_s_each"]
        return 0.0  # every file done: only re-ranking (and maybe the duel, which checks its own budget)

    def has_work(self, items: list[dict]) -> bool:
        caps = self.caps()
        ncu_known = self.sim or (self.resdir / "ncu_status.json").exists()
        for e in items:
            if e.get("kind") != "tournament" and self.done(e["name"]):
                continue
            if e.get("kind") == "tournament" and len(tournament_files(e)) - (1 if e.get("incumbent") else 0) <= 0:
                continue
            miss = [n for n in unmet(e, caps) if not (n == "ncu" and not ncu_known)]  # ncu may still turn up
            if not miss:
                return True
        return False

    def allowance(self, ph: str, core: dict) -> float:
        rem = [p for p in PHASES[PHASES.index(ph):] if p == ph or self.has_work(core[p])]
        tot = sum(PHASE_SHARE[p] for p in rem)
        return self.left() * PHASE_SHARE[ph] / tot if tot else self.left()

    def consider(self, e: dict, t_phase: float | None = None, allow: float | None = None, tag: str = "") -> str:
        """Run e if possible. Returns 'ran' | 'done' | 'skipped' | 'deferred'."""
        if e.get("kind") != "tournament":
            prev = self.done(e["name"])
            if prev:
                if prev.get("status") != "planned":
                    self.decision[e["name"]] = f"done earlier ({prev['status']})"
                    self.log(f"   done     {e['name']} (from an earlier run: {prev['status']})")
                return "done"
        miss = unmet(e, self.caps())
        if self.gpu_bad and "gpu" in e.get("needs", ()):
            miss = miss + ["healthy gpu"]
        if miss:
            self.decision[e["name"]] = "needs " + ",".join(miss)
            self.record(e, "skipped", None, 0.0, None, {}, note="needs " + ",".join(miss))
            self.log(f"   skipped  {e['name']} (needs {','.join(miss)})")
            return "skipped"
        need = self.need(e)
        if need > self.left():
            self.decision[e["name"]] = "no budget"
            self.record(e, "skipped", None, 0.0, None, {}, note="no budget")
            self.log(f"   skipped  {e['name']} (needs {need:.0f}s > left {self.left():.0f}s)")
            return "skipped"
        if allow is not None and (self.now() - t_phase) + need > allow:
            self.decision[e["name"]] = "deferred (phase share) -> not reached"
            self.log(f"   deferred {e['name']} (phase share: {need:.0f}s > {allow - (self.now() - t_phase):.0f}s left)")
            return "deferred"
        if e.get("kind") == "tournament":
            _, incomplete = self.run_tournament(e, tag=tag)
            return "deferred" if incomplete else "ran"
        self.run_one(e, tag=tag)
        self.decision[e["name"]] = tag or "run"
        return "ran"

    def ordered(self, exps: list[dict]) -> tuple[list, list]:
        """--order FILE -> (sequence of experiments and '@cut' markers, names covered). Selection still applies:
        a listed name that is not selected (other day, disabled branch, filtered) is silently absent."""
        seq, names = [], set()
        for raw in Path(self.args.order).read_text().splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            if line.startswith("@cut"):
                seq.append(("cut", line[4:].strip()))
                continue
            for e in exps:
                if e["phase"] == "P0" or e["name"] in names:
                    continue
                if fnmatch.fnmatch(e["name"], line) or e["name"] == line:
                    seq.append(("exp", e))
                    names.add(e["name"])
        return seq, names

    def run(self, exps: list[dict]):
        self.exps = exps
        caps = self.caps()
        self.log(f"run_all stamp={self.stamp} budget={self.budget / 60:.1f}m  caps: "
                 + ", ".join(f"{k}={'y' if v else 'n'}" for k, v in caps.items()))
        listed = set()
        if getattr(self.args, "order", None):
            seq, listed = self.ordered(exps)
            p0 = [e for e in exps if e["phase"] == "P0"]
            if p0 and not self.stop_requested():
                self.log(f"== phase P0: {len(p0)} experiments, runs in full, left {self.left() / 60:.1f}m")
                for e in p0:
                    if self.stop_requested():
                        break
                    self.consider(e)
                listed |= {e["name"] for e in p0}
            self.phase_deadline = self.deadline
            self.log(f"== ordered ({Path(self.args.order).name}): {sum(1 for k, _ in seq if k == 'exp')} experiments "
                     f"in file order, left {self.left() / 60:.1f}m")
            for kind, item in seq:
                if self.stop_requested():
                    break
                if kind == "cut":
                    self.plan.append((self.now() - self.t0, f"---- @cut {item}", 0, "cut"))
                    self.log(f"   ---- @cut {item}  (elapsed {(self.now() - self.t0) / 60:.1f}m)")
                    continue
                self.consider(item, tag="order")
                if item.get("phase") == "P1":
                    self.collect()
            self.collect()
            exps = [e for e in exps if e["name"] not in listed]
            if exps and not self.stop_requested():
                self.log(f"== unlisted rest: {len(exps)} experiments (normal phase order), left {self.left() / 60:.1f}m")
        core = {ph: [e for e in exps if e["phase"] == ph and not is_extra(e)] for ph in PHASES}
        extras = [e for e in exps if is_extra(e)]
        deferred = []
        for ph in ("P0", "P1", "P2", "P3"):
            items = core[ph]
            if not items or self.stop_requested():
                continue
            capped = ph != "P0"
            # P1 may use up to P1_CAP of the time left (overflow goes to the sweep, ahead of extras / P4);
            # P2 / P3 get their share of the time left among the phases that still have work
            allow = (P1_CAP * self.left() if ph == "P1" else self.allowance(ph, core)) if capped else None
            t_phase = self.now()
            self.phase_deadline = min(self.deadline, t_phase + allow) if capped else self.deadline
            self.log(f"== phase {ph}: {len(items)} experiments"
                     + (f", allowance {allow / 60:.1f}m" if capped else ", runs in full") + f", left {self.left() / 60:.1f}m")
            for e in items:
                if self.stop_requested():
                    break
                if self.consider(e, t_phase if capped else None, allow) == "deferred":
                    deferred.append(e)
            self.collect()
        self.phase_deadline = self.deadline
        if deferred and not self.stop_requested():
            self.log(f"== sweep: {len(deferred)} deferred experiments, left {self.left() / 60:.1f}m")
            for e in deferred:
                if self.stop_requested():
                    break
                self.consider(e, tag="sweep")
        if extras and not self.stop_requested():
            self.log(f"== extras (priority >= {EXTRA_PRIORITY}): {len(extras)}, left {self.left() / 60:.1f}m")
            for e in extras:
                if self.stop_requested():
                    break
                self.consider(e, tag="extra")
        if core["P4"] and not self.stop_requested():
            self.log(f"== phase P4: {len(core['P4'])} experiments, left {self.left() / 60:.1f}m")
            for e in core["P4"]:
                if self.stop_requested():
                    break
                self.consider(e)
        self.status_file(None)
        self.log(f"run_all finished: {len(self.results.rows)} result lines, {(time.time() - self.t0) / 60:.1f} min, "
                 f"results in {self.resdir}")
        self.collect()

    def collect(self):
        sh = H200 / "collect.sh"
        if self.sim or self.args.no_collect or not sh.exists():
            return
        subprocess.run(["bash", str(sh), "--stamp", self.stamp, "--quiet"], timeout=600)

    # ---- planner output
    def print_plan(self, exps: list[dict], title: str):
        self.run(exps)
        caps = self.caps()
        print(f"\n{title}  (caps: {', '.join(k for k, v in caps.items() if v)})")
        print(f"{'start':>6} {'est':>6}  {'phase':<5} {'prio':>4}  {'how':<12} experiment")
        by_name = {e["name"]: e for e in exps}
        per = {}
        for t, name, est, how in self.plan:
            if how == "cut":
                print(f"{t / 60:5.1f}m {'':>6}  {name}")
                continue
            base = by_name.get(name.split("/", 1)[0], {})
            print(f"{t / 60:5.1f}m {est:5.0f}s  {base.get('phase', ''):<5} {base.get('priority', ''):>4}  {how:<12} {name}")
            per[base.get("phase", "?")] = per.get(base.get("phase", "?"), 0) + est
        not_run = [(e, self.decision.get(e["name"], "not reached")) for e in exps
                   if not self.decision.get(e["name"], "").startswith(("run", "sweep", "extra", "order"))]
        if not_run:
            print("not run:")
            for e, why in not_run:
                print(f"  {e['phase']:<3} {e['priority']:>3} {e['est_s']:5.0f}s  {e['name']}: {why}"
                      + (f"  -- {e['decides'][:60]}" if e.get("decides") else ""))
        used = sum(est for _, _, est, how in self.plan if how != "cut")
        print("estimated: " + "  ".join(f"{p} {v / 60:.1f}m" for p, v in sorted(per.items()))
              + f"  total {used / 60:.1f} of {self.budget / 60:.0f} min;  all selected experiments: "
              + f"{sum(e['est_s'] for e in exps) / 60:.1f} min")


def exec_fn(manifest: str, name: str, out: str, stamp: str):
    """Child side of a fn-type experiment: import the manifest, call fn(ctx), print METRICS_JSON."""
    sys.path.insert(0, str(H200 / "experiments"))
    spec = importlib.util.spec_from_file_location("okc_manifest_exec", manifest)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    track = Path(manifest).stem
    for e in mod.EXPERIMENTS:
        full = e["name"] if e["name"].startswith(e.get("track", track) + ".") else f"{e.get('track', track)}.{e['name']}"
        if full == name or e["name"] == name:
            fn = e["fn"]
            if isinstance(fn, str):
                modname, _, fname = fn.partition(":")
                fn = getattr(importlib.import_module(modname), fname)
            ctx = {"out": out, "repo": str(REPO), "h200": str(H200), "stamp": stamp, "py": sys.executable,
                   "results": str(H200 / "results" / stamp)}
            Path(out).mkdir(parents=True, exist_ok=True)
            r = fn(ctx)
            if isinstance(r, dict):
                print("METRICS_JSON " + json.dumps(r, default=str), flush=True)
            return 0
    print(f"no experiment {name} in {manifest}")
    return 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--budget", default="50m")
    ap.add_argument("--deadline", type=float, default=None, help="absolute epoch seconds (overrides --budget)")
    ap.add_argument("--stamp", default=None)
    ap.add_argument("--manifests", default=str(H200 / "experiments" / "*.py"))
    ap.add_argument("--only", default=None)
    ap.add_argument("--skip", default=None)
    ap.add_argument("--phase", default=None)
    ap.add_argument("--track", default=None)
    ap.add_argument("--plan-name", default=None,
                    help="'60' / '120' / 'saturday' / 'sunday': include experiments whose `plans` list it (entries "
                         "without `plans` are always included); the LAST --plan-name given wins")
    ap.add_argument("--order", default=None,
                    help="file listing experiment names / patterns in run order (see above); repo-relative or absolute")
    ap.add_argument("--caps", default=None, help="override capabilities, e.g. +ncu,-sglang")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="plan for --budget with this box's capabilities")
    ap.add_argument("--plan", action="store_true", help="plans for 60- and 120-minute rentals (all capabilities)")
    ap.add_argument("--validate", action="store_true", help="strict manifest check (preflight): exit 1 on errors")
    ap.add_argument("--py", default=None)
    ap.add_argument("--no-collect", action="store_true")
    ap.add_argument("--exec-fn", nargs=2, metavar=("MANIFEST", "NAME"))
    ap.add_argument("--fn-out", default=None)
    args = ap.parse_args()
    if args.order:
        op = Path(args.order)
        if not op.is_absolute() and not op.exists():
            op = REPO / args.order
        if not op.exists():
            raise SystemExit(f"--order {args.order}: no such file")
        args.order = str(op)
    if args.exec_fn:
        sys.exit(exec_fn(args.exec_fn[0], args.exec_fn[1], args.fn_out or "/tmp", args.stamp or "adhoc"))
    if args.validate:
        errors: list = []
        exps = load_manifests(sorted(glob.glob(args.manifests)), errors)
        warnings = validate(exps, errors)
        for of in sorted(H200.glob("order_*.txt")):  # a typo in an order file silently demotes an item to the end
            miss = []
            for raw in of.read_text().splitlines():
                line = raw.split("#", 1)[0].strip()
                if line and not line.startswith("@") and not any(
                        fnmatch.fnmatch(e["name"], line) or e["name"] == line for e in exps):
                    miss.append(line)
            if miss:
                warnings.append(f"{of.name}: {len(miss)} line(s) match no experiment (branch not taken, file not "
                                 f"built yet, or a typo): {', '.join(miss)}")
        for w in warnings:
            print(f"warning: {w}")
        for e in errors:
            print(f"ERROR: {e}")
        print(f"validate: {len(exps)} experiments, {len(errors)} errors, {len(warnings)} warnings")
        sys.exit(1 if errors else 0)
    exps = load_manifests(sorted(glob.glob(args.manifests)))
    if args.dry_run or args.plan:
        args.stamp = args.stamp or "dryrun"
        if args.plan:
            for minutes, reserve in ((60, 8), (120, 12)):  # same reserve as go.sh
                args.plan_name = str(minutes)
                caps = {**DEFAULT_CAPS, **{k: True for k in ("gpu", "h200", "sglang", "torch", "ncu", "nsys", "nvcc",
                                                             "docker", "root")}}
                r = Runner(args, sim=True, sim_caps=caps, budget_s=(minutes - reserve) * 60)
                r.print_plan(r.selected(exps), f"plan for a {minutes}-minute rental ({minutes - reserve} min budget)")
        else:
            caps = load_caps(RESULTS / args.stamp, args.caps)
            r = Runner(args, sim=True, sim_caps=caps)
            r.print_plan(r.selected(exps), f"plan for {r.budget / 60:.0f} min")
        return
    r = Runner(args)
    if not r.acquire_runner_lock():
        sys.exit(2)
    r.clear_stale_stops()
    r.kill_orphan()
    r.run(r.selected(exps))


if __name__ == "__main__":
    main()
