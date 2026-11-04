#!/usr/bin/env python3
"""B1 regression check (R-S blocker, fix round 2026-11-03): the parent process loads the bounded build child's
library by path and never runs load_inline, ninja or torch's build lock itself.

Fixture: a copy of the generated module whose CUDA_SRC is a stub exporting the same three functions (the WGS kernel
is sm_90a-only); the mechanism under test (_load_kernel -> _child_build -> _import_built) is the module's own code.
  1. new code: the child builds; before the parent import, this process takes torch's build lock for that library
     (torch 2.14 in the judge image: an fcntl flock on <build dir>/lock via filelock, held as a live builder would)
     and the module's load_inline is replaced by a function that raises. The load must succeed with the parent
     import under 30 s, register the module under _ext's key (with DQ7) and set PDL off while the lock stays held.
     A control process running the old parent path (_ext -> load_inline) on the same cache must block on it.
  2. new code: _child_build with a 2 s deadline on a fresh define tuple raises _StartupDeadline, and no live process
     of the child's process group remains.
  3. pre-fix code (reviewed_r1): the same load must call load_inline in the parent (the test turns red on it).
  4. the build child's CUDA primary contexts (driver API) after its import: Sol R-S risk 1 (device-zero context).
Usage (PC): OKC_MEM=4G dev/gpurun bash serving/m0_20261103/tests/b1_import_check.sh [m0|m0b]
"""
from __future__ import annotations

import fcntl
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
VARIANT = sys.argv[sys.argv.index("--variant") + 1] if "--variant" in sys.argv else "m0b"
SUB = "out" if VARIANT == "m0" else "out_m0b"
REL = f"serving/m0_20261103/{{}}{SUB}/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py"
NEW, OLD = os.path.join(ROOT, REL.format("")), os.path.join(ROOT, REL.format("reviewed_r1/"))
STUB = r'''#include <torch/extension.h>
#include <vector>
static int g_pdl = -1;  // -1 until okc_set_pdl runs in this process
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) { out.zero_(); }
void okc_set_pdl(int64_t on) { g_pdl = on ? 1 : 0; }
std::vector<int64_t> okc_attrs() { return {g_pdl}; }'''
CTX_PROBE = ("import ctypes\nlib = ctypes.CDLL('libcuda.so.1')\nlib.cuInit(0)\nn = ctypes.c_int()\n"
             "lib.cuDeviceGetCount(ctypes.byref(n))\nstates = []\nfor i in range(n.value):\n"
             "    dev, flags, active = ctypes.c_int(), ctypes.c_uint(), ctypes.c_int()\n"
             "    lib.cuDeviceGet(ctypes.byref(dev), i)\n"
             "    lib.cuDevicePrimaryCtxGetState(dev, ctypes.byref(flags), ctypes.byref(active))\n"
             "    states.append(active.value)\n"
             "print('MSFM_CTX ' + json.dumps(states), flush=True)\n")
RESULTS: list = []


def check(name, cond, detail=""):
    RESULTS.append({"check": name, "ok": bool(cond), "detail": str(detail)})
    print(f"{'OK ' if cond else 'BAD'} {name} {detail}", flush=True)
    return bool(cond)


def fixture(src: str, tag: str, tmp: str):
    text = open(src, encoding="utf-8").read()
    head = "\nCUDA_SRC = r'''\n"
    i = text.index(head) + len(head)
    j = text.index("\n'''\n", i)
    path = os.path.join(tmp, f"msfm_fixture_{tag}.py")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text[:i] + STUB + text[j:])
    spec = importlib.util.spec_from_file_location(f"msfm_fixture_{tag}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def live_group_members(pgid: int) -> list:
    """PIDs of non-zombie processes in a process group (kill(pgid, 0) also counts zombies)."""
    out = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            stat = open(f"/proc/{pid}/stat").read()
        except OSError:
            continue
        fields = stat[stat.rindex(")") + 2:].split()
        if int(fields[2]) == pgid and fields[0] != "Z":
            out.append(int(pid))
    return out


def poison(mod, calls: dict):
    def load_inline(*args, **kwargs):
        calls["load_inline"] = calls.get("load_inline", 0) + 1
        raise AssertionError("the parent process called load_inline")
    mod.load_inline = load_inline


def case_new(tmp: str, defines: tuple) -> bool:
    import torch

    ok = True
    fx = fixture(NEW, "new", tmp)
    calls, info = {}, {}
    poison(fx, calls)
    real_child, real_import = fx._child_build, fx._import_built

    def child_then_lock(defs, timeout_s):
        t = time.monotonic()
        name, path = real_child(defs, timeout_s)
        info["child_s"] = time.monotonic() - t
        info["lock"] = os.path.join(os.path.dirname(path), "lock")
        info["lock_fd"] = os.open(info["lock"], os.O_RDWR | os.O_CREAT, 0o644)
        fcntl.flock(info["lock_fd"], fcntl.LOCK_EX | fcntl.LOCK_NB)  # held, as by a live builder
        info["children"] = info.get("children", 0) + 1
        return name, path

    def timed_import(name, path):
        t = time.monotonic()
        mod = real_import(name, path)
        info["import_s"] = time.monotonic() - t
        return mod

    fx._child_build, fx._import_built = child_then_lock, timed_import
    mod = fx._load_kernel(defines, time.monotonic() + 900)
    key = fx._ext_key(defines)
    ok &= check("parent never called load_inline", calls.get("load_inline", 0) == 0, calls)
    ok &= check("parent import with the build lock held elsewhere < 30 s", info["import_s"] < 30,
                f"import {info['import_s']:.2f}s after a {info['child_s']:.1f}s child build")
    probe = os.open(info["lock"], os.O_RDWR)
    try:
        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        held = False
    except BlockingIOError:
        held = True
    os.close(probe)
    ok &= check("build lock still held elsewhere during the parent load", held, info["lock"])
    ok &= check("registered under _ext's key incl. DQ7", fx._EXTS.get(key) is mod and "-DOKC_DQ7=1" in key, key[-2:])
    ok &= check("PDL initialised off by the parent", list(mod.okc_attrs()) == [0], list(mod.okc_attrs()))
    again = fx._load_kernel(defines, time.monotonic() + 900)
    via_ext = fx._ext(defines)
    ok &= check("second load and _ext() reuse it, no new child, no load_inline",
                again is mod and via_ext is mod and info["children"] == 1 and calls.get("load_inline", 0) == 0)
    out = torch.ones((4, 8), device="cuda")
    mod.okc_run([], [], out, out, out, out, 0, 32, 1)
    ok &= check("imported library runs", float(out.abs().sum()) == 0.0)
    # control: the old parent path (load_inline) in a fresh process on the same cache blocks on that lock
    code = ("import importlib.util, sys\nspec = importlib.util.spec_from_file_location('ctl', sys.argv[1])\n"
            "m = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(m)\nm._ext(tuple(sys.argv[2:]))\n"
            "print('LOADED', flush=True)\n")
    try:
        r = subprocess.run([sys.executable, "-c", code, fx.__file__, *defines], capture_output=True, text=True, timeout=25)
        blocked, detail = False, f"returned rc {r.returncode}: {r.stdout.strip()[-80:]}"
    except subprocess.TimeoutExpired:
        blocked, detail = True, "still waiting on the lock after 25 s (killed)"
    ok &= check("control: load_inline in a fresh process blocks on that lock", blocked, detail)
    fcntl.flock(info["lock_fd"], fcntl.LOCK_UN)
    os.close(info["lock_fd"])
    # the build child's primary contexts: run the child's own code plus a driver-API probe (cache hit now)
    r = subprocess.run([sys.executable, "-c", fx._CHILD_SRC + CTX_PROBE, fx.__file__, *defines], capture_output=True,
                       text=True, timeout=600)
    ctx = [ln for ln in r.stdout.splitlines() if ln.startswith("MSFM_CTX ")]
    states = json.loads(ctx[0][len("MSFM_CTX "):]) if ctx else None
    RESULTS.append({"check": "build child primary contexts (report)", "ok": True, "detail": str(states)})
    print(f"REPORT build child CUDA primary context active per device: {states} (rc {r.returncode})", flush=True)
    # deadline: a fresh define tuple forces a cold compile; 2 s must kill it
    procs = []
    real_popen = subprocess.Popen

    class Recording(real_popen):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            procs.append(self)

    subprocess.Popen = Recording
    try:
        t = time.monotonic()
        try:
            real_child(defines + ("-DOKC_B1_TIMEOUT_PROBE=1",), 2.0)
            exc = None
        except Exception as e:  # noqa: BLE001
            exc = e
        dt = time.monotonic() - t
    finally:
        subprocess.Popen = real_popen
    left = live_group_members(procs[-1].pid) if procs else ["no child"]
    for _ in range(50):
        if not left:
            break
        time.sleep(0.1)
        left = live_group_members(procs[-1].pid)
    ok &= check("2 s build deadline -> _StartupDeadline", isinstance(exc, fx._StartupDeadline), f"{exc!r} after {dt:.1f}s")
    ok &= check("killed child's process group has no live member", not left, left)
    return ok


def case_old(tmp: str, defines: tuple) -> bool:
    if not os.path.exists(OLD):
        return check("pre-fix module present", False, OLD)
    fo = fixture(OLD, "old", tmp)
    calls = {}
    poison(fo, calls)
    try:
        fo._build_module(defines)
        exc = None
    except AssertionError as e:
        exc = e
    return check("pre-fix code (reviewed_r1) calls load_inline in the parent: the check turns red on it",
                 calls.get("load_inline", 0) >= 1 and exc is not None, f"load_inline calls {calls.get('load_inline', 0)}")


def main() -> int:
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    tmp = tempfile.mkdtemp(prefix="b1_fixture_")
    os.environ["TORCH_EXTENSIONS_DIR"] = tempfile.mkdtemp(prefix="b1_ext_")
    sys.path.insert(0, tmp)
    mrnd = ("-DOKC_MRND=1",) if VARIANT == "m0b" else ()
    defines = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_PRMTSC=1", "-DOKC_SC6W=1") + mrnd
    t0 = time.time()
    ok_new = case_new(tmp, defines)
    ok_old = case_old(tmp, defines)
    good = ok_new and ok_old
    if out:
        with open(out, "w") as fh:
            json.dump({"variant": VARIANT, "checks": RESULTS, "ok": good, "seconds": round(time.time() - t0, 1)}, fh, indent=1)
    print(f"B1_CHECK_{VARIANT.upper()} {'OK' if good else 'BAD'} ({time.time() - t0:.0f}s)", flush=True)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
