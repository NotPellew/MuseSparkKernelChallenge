#!/usr/bin/env python3
"""XP2 v2 local helpers. v2 change vs v1: flush_l2 no longer uses torch.sum(x, out=y) (not a valid overload in torch 2.14.1: it crashed
the v1 warm job 0768 at the first time_graph call); the replay-overhead graph is NAMED for what it is (one scalar-add kernel, not an empty graph);
smi_timestamp() reads nvidia-smi's own clock for clean-window markers. A SCOPED COPY (pinned) of what XP2 needs from the other builder's mutable common/ files, so XP2 depends on no
interface that can change under it:
  Timer / overhead / percentile_ci / build_so / dump / fresh_dir  <- common/xp_common.py   md5 46dbd63a55e91db538564d9d91326c33 (read 2026-10-31)
  sass parse                                                        <- common/sass_hist.py  md5 d8e9e0df9aa8f441d55416713e426db5 (read 2026-10-31)
Same semantics as the reviewed originals: judge-style cold L2 (256 MB flush kernel right before ONE graph replay), event timing, net of
the empty-graph replay overhead measured the same way. No okc, no network, no subprocess other than nvcc / cuobjdump / nvidia-smi.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

FLUSH_BYTES = 256 * 1024 * 1024


def md5_file(p) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sh(cmd, timeout=600):
    return subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, timeout=timeout)


def tool_pins() -> dict:
    pins = {}
    for k, cmd in {"nvcc": "nvcc --version", "cuobjdump": "cuobjdump --version", "nsys": "nsys --version",
                   "nvidia_smi": "nvidia-smi --query-gpu=driver_version,name,pstate,clocks.sm,clocks.mem,clocks.max.sm,"
                                 "clocks.max.mem,power.limit,persistence_mode --format=csv,noheader"}.items():
        try:
            r = sh(cmd, timeout=30)
            pins[k] = (r.stdout.strip() or r.stderr.strip())[-400:]
        except Exception as e:  # noqa: BLE001 - a missing tool is itself the receipt
            pins[k] = f"UNAVAILABLE: {e}"
    pins["python"] = sys.version.split()[0]
    try:
        import torch
        pins["torch"] = torch.__version__
        pins["torch_cuda"] = str(torch.version.cuda)
    except Exception as e:  # noqa: BLE001
        pins["torch"] = f"UNAVAILABLE: {e}"
    return pins


def build_so(src: Path, out_so: Path, log: Path, minb: int, arch: str = "sm_90a", nvcc: str = "nvcc") -> dict:
    """nvcc -> shared object for ONE arch only (sm_90a for H200: a missing image fails the first launch, no silent fallback).
    -DXP2_MINB is part of the receipt: 2 = the timed build (128-register cap), 1 = natural-usage build (static report only)."""
    out_so.parent.mkdir(parents=True, exist_ok=True)
    cmd = [nvcc, "-O3", "-std=c++17", "-gencode", f"arch=compute_{arch[3:]},code={arch}", f"-DXP2_MINB={minb}", "--shared",
           "-Xcompiler", "-fPIC", "-Xptxas", "-v", "-o", str(out_so), str(src)]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    log.write_text(f"$ {' '.join(cmd)}\nrc={r.returncode}\n--- stdout\n{r.stdout}\n--- stderr\n{r.stderr}\n")
    if r.returncode:
        raise RuntimeError(f"nvcc failed rc={r.returncode}; see {log}")
    return {"cmd": cmd, "seconds": round(time.time() - t0, 1), "so_md5": md5_file(out_so), "src_md5": md5_file(src), "minb": minb,
            "arch": arch}


def sass_text(so: Path) -> str:
    r = subprocess.run(["cuobjdump", "-sass", str(so)], capture_output=True, text=True, timeout=300)
    if r.returncode or "Function :" not in r.stdout:
        raise RuntimeError(f"cuobjdump -sass failed (rc={r.returncode}): {r.stderr[-500:]}")
    return r.stdout


_FUN = re.compile(r"^\s*Function\s*:\s*(\S+)")
_INS = re.compile(r"^\s*/\*[0-9a-f]{4}\*/\s+(@!?U?P[0-9T]\s+)?([A-Z][A-Z0-9_]*(?:\.[A-Za-z0-9_]+)*)\b")


def sass_hist(text: str) -> dict:
    """per function: opcode base (first dotted token) -> static count, '_total'."""
    out, cur = {}, None
    for line in text.splitlines():
        m = _FUN.match(line)
        if m:
            cur = out.setdefault(m.group(1), {})
            continue
        if cur is None:
            continue
        m = _INS.match(line)
        if m:
            k = m.group(2).split(".")[0]
            cur[k] = cur.get(k, 0) + 1
            cur["_total"] = cur.get("_total", 0) + 1
    return out


def smi_timestamp() -> str:
    """nvidia-smi's own timestamp string (same clock and format as the 100 ms P4 log rows), or '' when unavailable."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=timestamp", "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
        return r.stdout.strip().splitlines()[0].strip() if r.returncode == 0 and r.stdout.strip() else ""
    except Exception:  # noqa: BLE001
        return ""


def sass_listing(text: str) -> dict:
    """per function: the instruction lines with encodings/addresses stripped (operands kept), for machine-code level twin comparison."""
    out, cur = {}, None
    for line in text.splitlines():
        m = _FUN.match(line)
        if m:
            cur = out.setdefault(m.group(1), [])
            continue
        if cur is not None and re.match(r"^\s*/\*[0-9a-f]{4}\*/", line):
            cur.append(re.sub(r"\s+", " ", re.sub(r"/\*.*?\*/", "", line)).strip())
    return out


class Timer:
    """Cold-L2 single-replay timing. Construct AFTER torch.cuda init. time_graph returns gross microseconds."""

    def __init__(self):
        import torch
        self.torch = torch
        self.flush = torch.ones(FLUSH_BYTES // 4, dtype=torch.float32, device="cuda")
        self.sink = torch.zeros(1, dtype=torch.float32, device="cuda")
        self.ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        self._tmp = torch.zeros(1, device="cuda")
        self.overhead_us = None

    def flush_l2(self):
        self.sink = self.torch.sum(self.flush)          # v1 used sum(x, out=y): TypeError on torch 2.14.1

    def time_graph(self, g) -> float:
        self.flush_l2()
        a, b = self.ev
        a.record()
        g.replay()
        b.record()
        self.torch.cuda.synchronize()
        return a.elapsed_time(b) * 1e3

    def measure_overhead(self, reps=60) -> float:
        """replay time of a graph holding ONE scalar-add kernel (NOT an empty graph): graph launch cost + a ~2 us kernel. Reported, and the
        headline verdict does not depend on it (it uses gross samples; net samples are a robustness check)."""
        torch = self.torch
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._tmp.add_(1)
        for _ in range(5):
            self.time_graph(g)
        self.overhead_us = statistics.median(self.time_graph(g) for _ in range(reps))
        return self.overhead_us


def percentile_ci(vals, lo=2.5, hi=97.5, boots=2000, seed=12345):
    """bootstrap CI of the median (fixed seed)."""
    rng = random.Random(seed)
    n = len(vals)
    meds = sorted(statistics.median(rng.choice(vals) for _ in range(n)) for _ in range(boots))
    return meds[int(boots * lo / 100)], meds[min(boots - 1, int(boots * hi / 100))]


def dump(path: Path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True))
    os.replace(tmp, path)
