#!/usr/bin/env python3
"""Shared helpers for the h200_explore_2026-10-31 microbenchmarks (XP1..XP5). Small on purpose: build, SASS, timing, receipts.

Timing = judge style: cold L2 (a 256 MB flush kernel immediately before the replay), ONE CUDA-graph replay per sample,
event-timed, net of the empty-graph replay overhead measured the same way (as problems/decode_layer/rebase/lab/bw_probe.py).
Nothing here is a candidate path; no okc call, no network, no subprocess other than nvcc / cuobjdump / nvidia-smi.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

FLUSH_BYTES = 256 * 1024 * 1024
NOMINAL_HBM_BPS = 4.8e12            # TASK.md floor basis (HBM3e nominal); strict `<` floor = INVALID


def md5_file(p) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sh(cmd, timeout=600, check=False):
    r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, timeout=timeout)
    if check and r.returncode:
        raise RuntimeError(f"command failed rc={r.returncode}: {cmd}\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}")
    return r


def tool_pins() -> dict:
    pins = {}
    for k, cmd in {"nvcc": "nvcc --version", "cuobjdump": "cuobjdump --version", "nsys": "nsys --version",
                   "nvidia_smi_driver": "nvidia-smi --query-gpu=driver_version,name,pstate,clocks.sm,clocks.mem,"
                                        "clocks.max.sm,clocks.max.mem,power.limit,persistence_mode --format=csv,noheader"}.items():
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


def build_so(src: Path, out_so: Path, log: Path) -> dict:
    """nvcc -> shared object for sm_90a only (a missing sm_90a image makes the first launch fail: no silent fallback)."""
    out_so.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["nvcc", "-O3", "-std=c++17", "-gencode", "arch=compute_90a,code=sm_90a", "--shared", "-Xcompiler", "-fPIC",
           "-Xptxas", "-v", "-o", str(out_so), str(src)]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    log.write_text(f"$ {' '.join(cmd)}\nrc={r.returncode}\n--- stdout\n{r.stdout}\n--- stderr\n{r.stderr}\n")
    if r.returncode:
        raise RuntimeError(f"nvcc failed rc={r.returncode}; see {log}")
    return {"cmd": cmd, "seconds": round(time.time() - t0, 1), "so_md5": md5_file(out_so), "src_md5": md5_file(src)}


def sass_text(so: Path) -> str:
    r = subprocess.run(["cuobjdump", "-sass", str(so)], capture_output=True, text=True, timeout=300)
    if r.returncode or "Function :" not in r.stdout:
        raise RuntimeError(f"cuobjdump -sass failed (rc={r.returncode}): {r.stderr[-500:]}")
    return r.stdout


def load_so(so: Path):
    return ctypes.CDLL(str(so))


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
        # read the whole buffer (> L2) so the next replay starts cold; the reduction output is 4 bytes
        self.torch.sum(self.flush, out=self.sink)

    def time_graph(self, g) -> float:
        self.flush_l2()
        a, b = self.ev
        a.record()
        g.replay()
        b.record()
        self.torch.cuda.synchronize()
        return a.elapsed_time(b) * 1e3

    def measure_overhead(self, reps=60) -> float:
        torch = self.torch
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._tmp.add_(1)
        for _ in range(5):
            self.time_graph(g)
        self.overhead_us = statistics.median(self.time_graph(g) for _ in range(reps))
        return self.overhead_us


def percentile_ci(vals, lo=2.5, hi=97.5, boots=1000, seed=12345):
    """Bootstrap CI of the median (fixed seed, numpy)."""
    import numpy as np
    a = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(boots, a.size))
    meds = np.median(a[idx], axis=1)
    return float(np.percentile(meds, lo)), float(np.percentile(meds, hi))


def dump(path: Path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True))
    os.replace(tmp, path)


def fresh_dir(p: Path):
    """Refuse a non-empty results dir (RUN_TEMPLATE item 3); never deletes anything."""
    p.mkdir(parents=True, exist_ok=True)
    if any(p.iterdir()):
        raise SystemExit(f"REFUSE: results dir {p} is not empty")
