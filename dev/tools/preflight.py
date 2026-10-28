#!/usr/bin/env python3
"""Pre-flight a candidate before any box job.

Catches, on this PC, the failures that otherwise burn an H200 slot: nvcc 13.0
errors, a dropped or moved fence, a new spill, register growth that loses a
CTA per SM, and a kernel whose SASS grew by 15% or more.

    .venv/bin/python dev/tools/preflight.py <candidate.py> [--base <base.py>] [--jobs N]

Exit 0 is PASS, 2 is WARN, 1 is FAIL. Do not queue on WARN or FAIL.
JSON is written next to the candidate as <name>.preflight.json.

Device compiles use the judge nvcc 13.0.88 (dev/kb/infra.md, Local judge compiler)
and the header shim from problems/decode_layer/rebase/lab/nvcc13_check.py.
Build sets are the ones h200/spec/newcuda3/build_dump.py runs (attention, each
MoE define set, the bf16 projection, the prefill TU). Nothing is launched.
At most 3 nvcc processes (a MoE/decode TU is 2–3 GB). On this PC run it under
OKC_NOLOCK=1 dev/gpurun so the scope cap, not the desktop, takes the OOM.
"""
from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

# sm_90 occupancy, from the CUDA 13.4 cuda_occupancy.h formula (Hopper).
# Register file 65536, allocation granule 256 regs/warp, 4 sub-partitions,
# 2048 threads/SM, 32 blocks/SM, 228 KiB smem/SM, 128 B smem granule,
# 1024 B reserved smem per block. Dynamic smem is unknown here and taken as 0.
# Threads are the launch-bounds max (EIATTR_MAX_THREADS), not the runtime grid.
SM90_REGS = 65536
SM90_REG_GRAN = 256
SM90_SUBPART = 4
SM90_MAX_THREADS = 2048
SM90_MAX_BLOCKS = 32
SM90_MAX_REGS_PER_THREAD = 256
SM90_SMEM = 228 * 1024
SM90_SMEM_GRAN = 128
SM90_SMEM_RESERVED = 1024
SM90_SMEM_BLOCK = 48 * 1024
SM90_SMEM_OPTIN = 227 * 1024
WARP = 32

# Each nvcc of a MoE/decode TU is about 2–3 GB. On the 29 GB desktop, 8 at once
# OOM-kills other work. Default and hard cap is 3; --jobs can only go lower.
JOBS_CAP = 3
INSTR_GROWTH = 15  # percent
NVCC_TIMEOUT_S = 1200

COUNT_KEYS = (
    "MEMBAR",
    "FENCE.VIEW.ASYNC",
    "BAR",
    "SYNCS.ARRIVE",
    "HGMMA",
    "LDS",
    "LDG",
    "STG",
    "SETMAXREG",
)

ENTRY_RE = re.compile(r"Compiling entry function '([^']+)'")
FUNC_RE = re.compile(r"Function properties for (\S+)")
SPILL_RE = re.compile(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads")
USED_RE = re.compile(
    r"Used\s+(\d+)\s+registers(?:,\s+used\s+(\d+)\s+barriers)?(?:,\s+(\d+)\s+bytes\s+smem)?"
)
RES_FUNC_RE = re.compile(r"^Function\s+(\S+):")
RES_RE = re.compile(r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)")
SASS_RE = re.compile(r"/\*([0-9a-fA-F]+)\*/\s+(.*?);")
BRA_RE = re.compile(r"\bBRA(?:\.[A-Z0-9]+)?\s+(0x[0-9a-fA-F]+)", re.I)
TERM = ("BRA", "BRX", "JMP", "EXIT", "RET", "KILL", "BRK", "CONT", "BREAK", "CALL")
ONE_MB = 1_000_000


class Stub:
    """Stands in for a load_inline module. Builders only stash it and call setters."""

    def __call__(self, *a, **k):
        return Stub()

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Stub()


def ctas_per_sm(regs, smem, threads):
    """Active CTAs per SM on sm_90. None when regs or the launch-bounds width is unknown."""
    if regs is None or not threads or threads <= 0:
        return None
    if threads > 1024 or regs > SM90_MAX_REGS_PER_THREAD:
        return 0
    warps = (threads + WARP - 1) // WARP
    regs_per_warp = ((regs * WARP + SM90_REG_GRAN - 1) // SM90_REG_GRAN) * SM90_REG_GRAN
    regs_per_cta = regs_per_warp * warps
    regs_assumed = regs_per_warp * ((warps + SM90_SUBPART - 1) // SM90_SUBPART * SM90_SUBPART)
    if regs_per_warp <= 0 or regs_assumed > SM90_REGS or regs_per_cta > SM90_REGS:
        by_regs = 0
    else:
        warps_per_sub = (SM90_REGS // SM90_SUBPART) // regs_per_warp
        by_regs = (warps_per_sub * SM90_SUBPART) // warps
    by_threads = SM90_MAX_THREADS // threads
    static = (smem or 0) + SM90_SMEM_RESERVED
    smem_alloc = ((static + SM90_SMEM_GRAN - 1) // SM90_SMEM_GRAN) * SM90_SMEM_GRAN
    limit = (SM90_SMEM_OPTIN if static > SM90_SMEM_BLOCK else SM90_SMEM_BLOCK) + SM90_SMEM_RESERVED
    if smem_alloc > limit:
        by_smem = 0
    elif smem_alloc <= 0:
        by_smem = SM90_MAX_BLOCKS
    else:
        by_smem = SM90_SMEM // smem_alloc
    return max(0, min(by_regs, by_threads, SM90_MAX_BLOCKS, by_smem))


def canon(sym):
    s = re.sub(r"_GLOBAL__N__[0-9a-f]+_\d+_", "_GLOBAL__N__X_", sym)
    return re.sub(r"_INTERNAL_\d+_", "_INTERNAL_X_", s)


def opcode(text):
    s = text.strip()
    if s.startswith("@"):
        parts = s.split(None, 1)
        if len(parts) < 2:
            return ""
        s = parts[1]
    return s.split(None, 1)[0] if s else ""


def is_term(op):
    return any(op == t or op.startswith(t + ".") for t in TERM)


def bucket(op):
    if "SETMAXREG" in op:
        return "SETMAXREG"
    if op.startswith("MEMBAR"):
        return "MEMBAR"
    if "FENCE.VIEW.ASYNC" in op:
        return "FENCE.VIEW.ASYNC"
    if op.startswith("SYNCS.ARRIVE") or op.startswith("ARRIVE"):
        return "SYNCS.ARRIVE"
    if op.startswith("BAR"):
        return "BAR"
    if op.startswith("HGMMA"):
        return "HGMMA"
    if op.startswith("LDS"):
        return "LDS"
    if op.startswith("LDG") and not op.startswith("LDGSTS"):
        return "LDG"
    if op.startswith("STG"):
        return "STG"
    return None


def is_shared_load(op):
    return op.startswith("LDS") or op.startswith("LDSM")


def is_arrive(op):
    return op.startswith("SYNCS.ARRIVE") or op.startswith("ARRIVE")


def parse_sass(text):
    """Function name -> list of {addr, op, text} in program order."""
    chunks = re.split(r"^\s*Function :\s+", text, flags=re.M)
    out = {}
    for ch in chunks[1:]:
        name, _, body = ch.partition("\n")
        instrs = []
        for m in SASS_RE.finditer(body):
            raw = m.group(2).strip()
            op = opcode(raw)
            if not op:
                continue
            instrs.append({"addr": int(m.group(1), 16), "op": op, "text": raw})
        if instrs:
            out[name.strip()] = instrs
    return out


def lds_after_arrive(instrs):
    """LDS/LDSM that sit after a SYNCS.ARRIVE in the same basic block.

    A block ends at a control-flow op and at every branch target, which is the
    arrive_check / sass_check rule: a load in the next block, or after a BRA,
    did not pass the release inside this block.
    """
    targets = set()
    for ins in instrs:
        m = BRA_RE.search(ins["text"])
        if m:
            targets.add(int(m.group(1), 16))
    leaders = {0}
    for i, ins in enumerate(instrs):
        if ins["addr"] in targets:
            leaders.add(i)
        if is_term(ins["op"]) and i + 1 < len(instrs):
            leaders.add(i + 1)
    order = sorted(leaders)
    spans = []
    for n, start in enumerate(order):
        end = order[n + 1] if n + 1 < len(order) else len(instrs)
        spans.append((start, end))
    moved = 0
    for start, end in spans:
        seen = False
        for ins in instrs[start:end]:
            if is_arrive(ins["op"]):
                seen = True
            elif seen and is_shared_load(ins["op"]):
                moved += 1
    return moved


_REG_RE = re.compile(r"(?<![A-Z])R(\d+)\b")


def _load_dests(text):
    """Destination registers of an LDS/LDSM (first operand, widened by the vector size)."""
    s = text.strip()
    if s.startswith("@"):
        s = s.split(None, 1)[1] if len(s.split(None, 1)) > 1 else ""
    op, _, rest = s.partition(" ")
    m = _REG_RE.match(rest.strip())
    if not m:
        return set()
    r0 = int(m.group(1))
    if op.startswith("LDSM"):
        n = 4 if op.endswith(".4") else 2 if op.endswith(".2") else 1
    else:
        n = 4 if ".128" in op else 2 if ".64" in op else 1
    return set(range(r0, r0 + n))


def inflight_at_arrive(instrs):
    """Shared loads still IN FLIGHT when a SYNCS.ARRIVE issues (no read of their destination registers and no MEMBAR
    between the load and the arrive, same basic block). This is the WAR hazard that the 0393 fence-stress test
    measured on the H200: the arrive releases the stage before the load has read shared memory, and the TMA refill
    overwrites it. A read of any destination register makes the scoreboard wait, so the load completed; MEMBAR (the
    full fence.proxy.async) also waits. Lower bound: loads in flight across a block boundary are not counted."""
    targets = set()
    for ins in instrs:
        m = BRA_RE.search(ins["text"])
        if m:
            targets.add(int(m.group(1), 16))
    hits = 0
    pending = []
    for i, ins in enumerate(instrs):
        if ins["addr"] in targets:
            pending = []
        op = ins["op"]
        if op.startswith("MEMBAR"):
            pending = []
        elif is_arrive(op):
            hits += len(pending)
        else:
            body = ins["text"].split(None, 1)
            regs = {int(x) for x in _REG_RE.findall(ins["text"])}
            if pending and regs:
                pending = [d for d in pending if not (d & regs)]
            if is_shared_load(op):
                d = _load_dests(ins["text"])
                if d:
                    pending.append(d)
        if is_term(op):
            pending = []
    return hits


def parse_ptxas(log):
    props = {}
    cur = None
    for line in log.splitlines():
        m = ENTRY_RE.search(line)
        if m:
            cur = m.group(1)
            props.setdefault(cur, {})["entry"] = True
            continue
        m = FUNC_RE.search(line)
        if m:
            cur = m.group(1)
            props.setdefault(cur, {})
            continue
        if cur is None:
            continue
        m = SPILL_RE.search(line)
        if m:
            props[cur]["stack"] = int(m.group(1))
            props[cur]["spill_st"] = int(m.group(2))
            props[cur]["spill_ld"] = int(m.group(3))
            continue
        m = USED_RE.search(line)
        if m:
            props[cur]["regs"] = int(m.group(1))
            if m.group(3) is not None:
                props[cur]["smem"] = int(m.group(3))
    return props


def parse_res_usage(text):
    out = {}
    cur = None
    for line in text.splitlines():
        m = RES_FUNC_RE.match(line.strip())
        if m:
            cur = m.group(1)
            continue
        if cur:
            m = RES_RE.search(line)
            if m:
                shared = int(m.group(3))
                out[cur] = {
                    "regs": int(m.group(1)),
                    "stack": int(m.group(2)),
                    # cuobjdump SHARED includes the 1 KiB driver reserve; ptxas does not.
                    "smem": max(0, shared - SM90_SMEM_RESERVED),
                }
    return out


def parse_max_threads(elf_text):
    """symbol -> launch-bounds thread count (product of EIATTR_MAX_THREADS)."""
    threads = {}
    cur = None
    want = False
    for line in elf_text.splitlines():
        s = line.strip()
        m = re.match(r"\.nv\.info\.(.+)", s)
        if m:
            cur = m.group(1)
            want = False
            continue
        if "EIATTR_MAX_THREADS" in s:
            want = True
            continue
        if want and s.startswith("Value:"):
            nums = [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", s)]
            if cur and len(nums) >= 3:
                threads[cur] = nums[0] * nums[1] * nums[2]
            want = False
    return threads


def kernel_record(symbol, instrs, prop, threads):
    counts = collections.Counter()
    n_nop = 0
    for ins in instrs:
        if ins["op"] == "NOP" or ins["op"].startswith("NOP."):
            n_nop += 1
            continue
        b = bucket(ins["op"])
        if b:
            counts[b] += 1
    regs = prop.get("regs")
    smem = prop.get("smem", 0)
    body = "\n".join(ins["text"] for ins in instrs)
    rec = {
        "symbol": symbol,
        "canon": canon(symbol),
        "regs": regs,
        "spill_st": prop.get("spill_st", 0),
        "spill_ld": prop.get("spill_ld", 0),
        "stack": prop.get("stack", 0),
        "smem": smem,
        "instr": len(instrs) - n_nop,
        "nop": n_nop,
        "counts": {k: int(counts.get(k, 0)) for k in COUNT_KEYS},
        "threads": threads,
        "ctas_per_sm": ctas_per_sm(regs, smem, threads),
        "lds_after_arrive": lds_after_arrive(instrs),
        "inflight_at_arrive": inflight_at_arrive(instrs),
        "sass_hash": hashlib.sha256(body.encode()).hexdigest()[:16],
    }
    return rec


def demangle(name, cache):
    if name in cache:
        return cache[name]
    try:
        out = subprocess.run(["c++filt", name], capture_output=True, text=True, check=False).stdout.strip()
    except FileNotFoundError:
        out = ""
    cache[name] = out or name
    return cache[name]


def short_name(mangled, cache):
    d = demangle(mangled, cache)
    d = re.sub(r"\s+", " ", d)
    if len(d) > 64:
        d = d[:61] + "..."
    return d


def find_nvcc():
    local = os.path.expanduser("~/.local/cuda13.0/nvcc13")
    if os.path.isfile(local) and os.access(local, os.X_OK):
        return local
    sibling = pathlib.Path(__file__).resolve().parent / "nvcc13"
    if sibling.is_file() and os.access(sibling, os.X_OK):
        return str(sibling)
    return None


def find_cuobjdump():
    for p in ("/usr/local/cuda-13.4/bin/cuobjdump", "/usr/local/cuda/bin/cuobjdump"):
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return shutil.which("cuobjdump")


def make_shim(work: pathlib.Path) -> pathlib.Path:
    """The nvcc13_check.py shim: 13.4 headers the 13.0 wheels lack, and no glibc rsqrt."""
    shim = work / "shim"
    (shim / "bits").mkdir(parents=True, exist_ok=True)
    root = pathlib.Path(os.path.expanduser("~/.local/cuda13.0"))
    have = {p.name for p in root.rglob("*") if p.suffix in (".h", ".hpp", ".cuh")} if root.is_dir() else set()
    inc = pathlib.Path("/usr/local/cuda-13.4/include")
    if not inc.is_dir():
        inc = pathlib.Path("/usr/local/cuda/include")
    if inc.is_dir():
        for h in inc.iterdir():
            if h.is_file() and h.suffix in (".h", ".hpp") and h.name not in have:
                dest = shim / h.name
                if not dest.exists():
                    dest.symlink_to(h)
    mc = pathlib.Path("/usr/include/x86_64-linux-gnu/bits/mathcalls.h")
    if mc.is_file():
        (shim / "bits" / "mathcalls.h").write_text(
            "".join(ln for ln in mc.read_text(errors="replace").splitlines(True) if "__MATHCALL_VEC (rsqrt,," not in ln)
        )
    return shim


def filter_flags(flags):
    """Drop the gencode / lineinfo / verbose flags. The tool forces sm_90a and -Xptxas=-v."""
    out = []
    i = 0
    flags = list(flags or [])
    while i < len(flags):
        f = str(flags[i])
        if (
            f.startswith("-gencode")
            or f.startswith("-arch")
            or f.startswith("--gpu-architecture")
            or f.startswith("--gpu-code")
            or f in ("-lineinfo", "--ptxas-options=-v", "-Xptxas=-v")
        ):
            i += 1
            continue
        if f == "-Xptxas" and i + 1 < len(flags) and str(flags[i + 1]) == "-v":
            i += 2
            continue
        out.append(f)
        i += 1
    return out


def cuda_text(cuda_sources, no_implicit_headers):
    if cuda_sources is None:
        parts = []
    elif isinstance(cuda_sources, str):
        parts = [cuda_sources]
    else:
        parts = ["" if s is None else str(s) for s in cuda_sources]
    body = "\n".join(parts)
    if not body.strip():
        return ""
    if not no_implicit_headers:
        # What torch's load_inline prepends to the device TU (cpp_extension.py).
        body = "#include <torch/types.h>\n#include <cuda.h>\n#include <cuda_runtime.h>\n" + body
    return body


def static_checks(path: pathlib.Path):
    """Parse, size, and TASK.md entry points. Returns (ok, rows, payload)."""
    rows = []
    payload = {"path": str(path), "bytes": path.stat().st_size}
    ok = True
    if payload["bytes"] > ONE_MB:
        ok = False
        rows.append(f"FAIL  size  {payload['bytes']} bytes, limit is {ONE_MB}")
    else:
        rows.append(f"PASS  size  {payload['bytes']} bytes")
    try:
        src = path.read_text(encoding="utf-8", errors="surrogateescape")
        tree = ast.parse(src)
    except SyntaxError as e:
        ok = False
        rows.append(f"FAIL  parse  {e.__class__.__name__}: {e}")
        payload["parse"] = "fail"
        payload["defined"] = []
        return ok, rows, payload
    payload["parse"] = "ok"
    defined = sorted({n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))})
    payload["defined_n"] = len(defined)
    task = None
    for parent in path.parents:
        cand = parent / "TASK.md"
        if cand.is_file():
            task = cand
            break
        if parent.name == "problems":
            break
    if task is None:
        ok = False
        rows.append("FAIL  entry  no TASK.md above the candidate")
        payload["task"] = None
        payload["entrypoints"] = {}
        return ok, rows, payload
    text = task.read_text(encoding="utf-8", errors="replace")
    need = []
    if re.search(r"\bprepare\s*\(", text):
        need.append("prepare")
    if re.search(r"\bkernel_fn\s*\(", text):
        need.append("kernel_fn")
    payload["task"] = str(task)
    payload["entrypoints"] = {}
    have = set(defined)
    for name in need:
        present = name in have
        payload["entrypoints"][name] = present
        if not present:
            ok = False
            rows.append(f"FAIL  entry  {name} is required by {task.name} and is not defined")
    if need and all(payload["entrypoints"].values()):
        rows.append("PASS  entry  " + ", ".join(need))
    elif not need:
        rows.append(f"PASS  entry  {task.name} names no prepare/kernel_fn")
    return ok, rows, payload


def collect_builds(path: pathlib.Path, work: pathlib.Path):
    """Import the candidate, run the build_dump entry points, record every device TU."""
    import torch
    import torch.utils.cpp_extension as ce

    torch.cuda.get_device_capability = lambda *a, **k: (9, 0)
    recorded = []
    errors = []

    def hook(name, cpp_sources=None, cuda_sources=None, functions=None, extra_cflags=None,
             extra_cuda_cflags=None, **kwargs):
        tag = hook.tag or f"ext{len(recorded)}"
        hook.n += 1
        use = tag if hook.n == 1 else f"{tag}#{hook.n}"
        no_impl = bool(kwargs.get("no_implicit_headers"))
        src = cuda_text(cuda_sources, no_impl)
        flags = filter_flags(extra_cuda_cflags)
        rec = {
            "tag": use,
            "name": str(name),
            "flags": flags,
            "no_implicit_headers": no_impl,
            "has_cuda": bool(src.strip()),
        }
        if rec["has_cuda"]:
            raw = src.encode()
            key = hashlib.sha256(raw + b"\0" + "\n".join(flags).encode()).hexdigest()
            dest = work / "src" / f"{len(recorded):02d}_{re.sub(r'[^A-Za-z0-9_.-]+', '_', use)[:60]}.cu"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
            rec["key"] = key
            rec["src"] = str(dest)
            rec["nbytes"] = len(raw)
        recorded.append(rec)
        return Stub()

    hook.tag = None
    hook.n = 0
    ce.load_inline = hook

    mod_name = "preflight_" + hashlib.sha256(str(path).encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        tail = traceback.format_exc().strip().splitlines()
        errors.append("import: " + (tail[-1] if tail else "failed"))
        return recorded, errors
    if hasattr(mod, "load_inline"):
        mod.load_inline = hook

    def note(tag, fn):
        hook.tag = tag
        hook.n = 0
        before = len(recorded)
        try:
            fn()
        except Exception:
            tail = traceback.format_exc().strip().splitlines()
            msg = tail[-1] if tail else "failed"
            if len(recorded) == before:
                errors.append(f"{tag}: {msg}")
            else:
                for rec in recorded[before:]:
                    rec["invoke_error"] = msg
        finally:
            hook.tag = None

    # Same entry points as h200/spec/newcuda3/build_dump.py, plus bf16 proj (nvcc13_check).
    # Decode candidates read `_MOD` inside `_module` before any assignment
    # (`global _MOD` / `if _MOD is None`), so the dense TU never builds unless
    # we seed it. `_build()` is the load_inline that TU is.
    if hasattr(mod, "_module") and not hasattr(mod, "_MOD"):
        mod._MOD = None
    if hasattr(mod, "_att7"):
        note("att7", mod._att7)
    elif hasattr(mod, "_module"):
        note("attn_main", mod._module)
    if hasattr(mod, "_module"):
        note("dense_main", mod._module)
    elif hasattr(mod, "_build"):
        note("prefill_main", lambda: mod._build(True))
    if hasattr(mod, "_MA_SFX") and hasattr(mod, "_MA_SFX_IF_PRMT"):
        mod._MA_SFX = mod._MA_SFX_IF_PRMT
    if hasattr(mod, "_moe_build"):
        for nm, attr in (
            ("moe_tiny", "MOE_TINY_DEFINES"),
            ("moe_tiny2", "MOE_TINY2_DEFINES"),
            ("moe_mid", "MOE_MID_DEFINES"),
        ):
            defs = getattr(mod, attr, None)
            if defs:
                note(nm, lambda defs=defs: mod._moe_build(defs))
        if hasattr(mod, "_main_defines"):
            note("moe_main", lambda: mod._moe_build(mod._main_defines(getattr(mod, "_MA_SFX", ()))))
        elif hasattr(mod, "MOE_DEFINES"):
            note("moe_main", lambda: mod._moe_build(mod.MOE_DEFINES))
    elif hasattr(mod, "_ext"):
        for nm, attr in (("moe_tiny", "TINY_DEFINES"), ("moe_tiny2", "TINY2_DEFINES"), ("moe_mid", "MID_DEFINES")):
            defs = getattr(mod, attr, None)
            if defs:
                note(nm, lambda defs=defs: mod._ext(defs))
        sfx = tuple(getattr(mod, "_MA_SFX_IF_PRMT", ("-DOKC_PRMTSC=1",)))
        if hasattr(mod, "_main_defines"):
            note("moe_main_wgs", lambda: mod._ext(tuple(mod._main_defines(sfx)) + sfx))
            note("moe_main_fallback", lambda: mod._ext(mod._main_defines(())))
        else:
            note("moe_main", lambda: mod._ext(getattr(mod, "MAIN_DEFINES", None)))
    if hasattr(mod, "bfp__get_ext"):
        note("bfp", mod.bfp__get_ext)

    sys.modules.pop(mod_name, None)
    del mod
    return recorded, errors


def compile_one(job):
    t0 = time.perf_counter()
    cmd = [
        job["nvcc"], "-cubin", "-arch=sm_90a",
        "-std=c++20", "--expt-relaxed-constexpr",
        "-DTORCH_EXTENSION_NAME=" + re.sub(r"[^A-Za-z0-9_]", "_", job["name"])[:80],
        "-DTORCH_API_INCLUDE_EXTENSION_H",
        "-D__CUDA_NO_HALF_OPERATORS__",
        "-D__CUDA_NO_HALF_CONVERSIONS__",
        "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-D__CUDA_NO_HALF2_OPERATORS__",
        *job["flags"],
        *job["incs"],
        f"-I{job['shim']}",
        "-Xptxas=-v",
        job["src"],
        "-o", job["cubin"],
    ]
    # A candidate -std= overrides the default above (later flag wins). Drop our default
    # when they passed one, so nvcc does not see two -std= flags.
    if any(f.startswith("-std=") or f.startswith("--std=") for f in job["flags"]):
        cmd = [c for c in cmd if c != "-std=c++20"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=NVCC_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return {"key": job["key"], "ok": False, "seconds": time.perf_counter() - t0,
                "errors": [f"nvcc timed out after {NVCC_TIMEOUT_S}s"], "kernels": []}
    log = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0:
        errs = [ln[:300] for ln in log.splitlines() if "error" in ln.lower()]
        if not errs:
            errs = [ln[:300] for ln in log.splitlines()[-15:]]
        return {"key": job["key"], "ok": False, "seconds": time.perf_counter() - t0,
                "errors": errs[:30], "kernels": []}
    cu = job["cuobjdump"]
    sass = subprocess.run([cu, "-sass", job["cubin"]], capture_output=True, text=True)
    elf = subprocess.run([cu, "-elf", job["cubin"]], capture_output=True, text=True)
    res = subprocess.run([cu, "-res-usage", job["cubin"]], capture_output=True, text=True)
    if sass.returncode != 0:
        return {"key": job["key"], "ok": False, "seconds": time.perf_counter() - t0,
                "errors": ["cuobjdump -sass failed: " + (sass.stderr or "")[:300]], "kernels": []}
    if os.environ.get("PREFLIGHT_DUMP_SASS"):  # keep the SASS for triage (war / lda findings)
        os.makedirs(os.environ["PREFLIGHT_DUMP_SASS"], exist_ok=True)
        with open(os.path.join(os.environ["PREFLIGHT_DUMP_SASS"], re.sub(r"[^A-Za-z0-9_.-]", "_", str(job["key"])) + ".sass"), "w") as fh:
            fh.write(sass.stdout or "")
    props = parse_ptxas(log)
    fallback = parse_res_usage(res.stdout or "")
    threads = parse_max_threads(elf.stdout or "")
    entries = {name for name, p in props.items() if p.get("entry")}
    canons = {canon(e) for e in entries}
    matched, all_k = [], []
    for symbol, instrs in parse_sass(sass.stdout or "").items():
        prop = dict(props.get(symbol) or {})
        fb = fallback.get(symbol) or {}
        for k in ("regs", "stack", "smem"):
            if prop.get(k) is None and k in fb:
                prop[k] = fb[k]
        prop.setdefault("spill_st", 0)
        prop.setdefault("spill_ld", 0)
        prop.setdefault("stack", prop.get("stack", 0) or 0)
        prop.setdefault("smem", 0)
        rec = kernel_record(symbol, instrs, prop, threads.get(symbol))
        all_k.append(rec)
        if not entries or symbol in entries or canon(symbol) in canons:
            matched.append(rec)
    kernels = matched or all_k
    kernels.sort(key=lambda k: k["symbol"])
    return {"key": job["key"], "ok": True, "seconds": time.perf_counter() - t0,
            "errors": [], "kernels": kernels, "cubin_bytes": os.path.getsize(job["cubin"])}


def index_kernels(kernels):
    out = {}
    for k in kernels:
        key = k["canon"]
        if key in out:
            key = f"{key}#{k['symbol'][-12:]}"
        out[key] = k
    return out


def flag_pair(tag, key, base, cand):
    """WARN rows for one kernel compared with its base. base may be None."""
    flags = []
    name = key
    where = f"{tag}  {name}"

    def add(kind, detail):
        flags.append({"level": "WARN", "kind": kind, "build": tag, "kernel": key, "detail": detail})

    if base is None:
        if (cand["spill_st"] or 0) or (cand["spill_ld"] or 0):
            add("new-spill", f"{where}  spill stores/loads {cand['spill_st']}/{cand['spill_ld']} (no base kernel)")
        if cand["lds_after_arrive"]:
            add("lds-after-arrive", f"{where}  {cand['lds_after_arrive']} LDS/LDSM after SYNCS.ARRIVE in the same block")
        return flags
    if (cand["spill_st"] or 0) > (base["spill_st"] or 0) or (cand["spill_ld"] or 0) > (base["spill_ld"] or 0):
        add("new-spill",
            f"{where}  spill stores {base['spill_st']}->{cand['spill_st']}  loads {base['spill_ld']}->{cand['spill_ld']}")
    br, cr = base.get("regs"), cand.get("regs")
    bc, cc = base.get("ctas_per_sm"), cand.get("ctas_per_sm")
    if br is not None and cr is not None and cr > br and bc is not None and cc is not None and cc < bc:
        add("occupancy", f"{where}  regs {br}->{cr} drops CTAs/SM {bc}->{cc} (threads {cand.get('threads')})")
    bi, ci = base["instr"], cand["instr"]
    if bi > 0 and ci * 100 >= bi * (100 + INSTR_GROWTH):
        pct = 100.0 * (ci - bi) / bi
        add("instr", f"{where}  instructions {bi}->{ci} ({pct:+.1f}%)")
    elif bi == 0 and ci > 0:
        add("instr", f"{where}  instructions 0->{ci}")
    for fence in ("MEMBAR", "FENCE.VIEW.ASYNC"):
        bv, cv = base["counts"].get(fence, 0), cand["counts"].get(fence, 0)
        if bv != cv:
            add("fence", f"{where}  {fence} {bv}->{cv}")
    bs, cs = base["counts"].get("SETMAXREG", 0), cand["counts"].get("SETMAXREG", 0)
    if bs > 0 and cs == 0:
        add("setmaxnreg", f"{where}  SETMAXREG {bs}->0")
    if cand["lds_after_arrive"] > base["lds_after_arrive"]:
        add("lds-after-arrive",
            f"{where}  LDS/LDSM after SYNCS.ARRIVE {base['lds_after_arrive']}->{cand['lds_after_arrive']}")
    return flags


def diff_note(tag, key, base, cand):
    """One line when a kernel differs but no flag fired. Empty when identical."""
    if base["sass_hash"] == cand["sass_hash"]:
        return None
    bits = []
    if base.get("regs") != cand.get("regs"):
        bits.append(f"regs {base.get('regs')}->{cand.get('regs')}")
    if base["instr"] != cand["instr"]:
        bits.append(f"instr {base['instr']}->{cand['instr']}")
    if base["smem"] != cand["smem"]:
        bits.append(f"smem {base['smem']}->{cand['smem']}")
    if (base["spill_st"], base["spill_ld"]) != (cand["spill_st"], cand["spill_ld"]):
        bits.append(f"spill {base['spill_st']}/{base['spill_ld']}->{cand['spill_st']}/{cand['spill_ld']}")
    for k in COUNT_KEYS:
        if base["counts"].get(k, 0) != cand["counts"].get(k, 0):
            bits.append(f"{k} {base['counts'].get(k, 0)}->{cand['counts'].get(k, 0)}")
    if base["lds_after_arrive"] != cand["lds_after_arrive"]:
        bits.append(f"lds-after-arrive {base['lds_after_arrive']}->{cand['lds_after_arrive']}")
    if not bits:
        bits.append("sass bytes differ, counts match")
    return f"note  {tag}  {key}  " + "  ".join(bits)


def kernel_line(tag, k, cache):
    c = k["counts"]
    regs = "-" if k["regs"] is None else str(k["regs"])
    cta = "-" if k["ctas_per_sm"] is None else str(k["ctas_per_sm"])
    return (
        f"{tag:18} {short_name(k['symbol'], cache):64} "
        f"regs {regs:>4} spill {k['spill_st']:>4}/{k['spill_ld']:<4} stack {k['stack']:>5} "
        f"smem {k['smem']:>7} instr {k['instr']:>6} "
        f"MBAR {c['MEMBAR']:>3} FENCE {c['FENCE.VIEW.ASYNC']:>3} BAR {c['BAR']:>3} "
        f"ARR {c['SYNCS.ARRIVE']:>3} HG {c['HGMMA']:>3} LDS {c['LDS']:>4} "
        f"LDG {c['LDG']:>4} STG {c['STG']:>3} SMAX {c['SETMAXREG']:>2} "
        f"cta {cta:>2} lda {k['lds_after_arrive']:>3} war {k.get('inflight_at_arrive', 0):>3}"
    )


def attach(builds, compiled):
    for b in builds:
        if not b.get("has_cuda"):
            b["status"] = "host-only"
            b["kernels"] = []
            continue
        got = compiled.get(b["key"])
        if not got:
            b["status"] = "fail"
            b["errors"] = ["no compile result"]
            b["kernels"] = []
            continue
        b["status"] = "ok" if got["ok"] else "fail"
        b["seconds"] = got["seconds"]
        b["errors"] = got["errors"]
        b["kernels"] = got["kernels"]
        b["cubin_bytes"] = got.get("cubin_bytes")
        b["reused"] = got.get("reused", False)


def compare(cand_builds, base_builds):
    flags = []
    notes = []
    identical = True
    base_by = {b["tag"]: b for b in base_builds}
    cand_by = {b["tag"]: b for b in cand_builds}
    for tag in sorted(set(base_by) | set(cand_by)):
        b = base_by.get(tag)
        c = cand_by.get(tag)
        if c is None:
            identical = False
            notes.append(f"note  build {tag} only in base")
            continue
        if b is None:
            identical = False
            notes.append(f"note  build {tag} only in candidate")
            if c.get("status") == "ok":
                for key, ker in index_kernels(c["kernels"]).items():
                    flags.extend(flag_pair(tag, key, None, ker))
            continue
        if c.get("status") != "ok" or b.get("status") != "ok":
            identical = False
            continue
        if c.get("key") == b.get("key"):
            continue
        bk = index_kernels(b["kernels"])
        ck = index_kernels(c["kernels"])
        for key in sorted(set(bk) | set(ck)):
            if key not in ck:
                identical = False
                notes.append(f"note  {tag}  {key}  only in base")
                if bk[key]["counts"].get("SETMAXREG", 0) > 0:
                    flags.append({"level": "WARN", "kind": "setmaxnreg", "build": tag, "kernel": key,
                                  "detail": f"{tag}  {key}  SETMAXREG disappeared with the kernel"})
                continue
            if key not in bk:
                identical = False
                flags.extend(flag_pair(tag, key, None, ck[key]))
                continue
            if bk[key]["sass_hash"] != ck[key]["sass_hash"]:
                identical = False
            flags.extend(flag_pair(tag, key, bk[key], ck[key]))
            note = diff_note(tag, key, bk[key], ck[key])
            if note and not any(f["build"] == tag and f["kernel"] == key for f in flags):
                notes.append(note)
    # A flag on a kernel suppresses the softer note (flag_pair already described it).
    flagged = {(f["build"], f["kernel"]) for f in flags}
    notes = [n for n in notes if True]
    # diff_note is only appended when no flag was added for that kernel; keep notes as built.
    _ = flagged
    return flags, notes, identical and not flags


def render(cand, base, static_rows, builds, base_builds, flags, notes, identical, seconds, cache):
    lines = []
    fail = any(b.get("status") == "fail" for b in builds) or any(r.startswith("FAIL") for r in static_rows)
    if fail:
        verdict = "FAIL"
    elif flags:
        verdict = "WARN"
    else:
        verdict = "PASS"
    rel = cand.name
    vs = f" vs {base.name}" if base else ""
    lines.append(f"{verdict:4}  {rel}{vs}  {seconds:.1f}s")
    lines.append("")
    lines.append("static")
    for row in static_rows:
        lines.append("  " + row)
    lines.append("")
    lines.append("builds")
    for b in builds:
        if not b.get("has_cuda"):
            lines.append(f"  skip  {b['tag']:18} host-only (no cuda source)")
            continue
        if b.get("status") != "ok":
            lines.append(f"  FAIL  {b['tag']:18} compile")
            for err in b.get("errors") or []:
                lines.append("        " + err[:220])
            continue
        reused = "  reused" if b.get("reused") else ""
        lines.append(
            f"  PASS  {b['tag']:18} {len(b['kernels']):3d} kernels  {b.get('seconds', 0):6.1f}s  "
            f"{b.get('nbytes', 0) // 1024:5d} KiB source{reused}"
        )
    if base and identical and not fail:
        n = sum(len(b.get("kernels") or []) for b in builds if b.get("has_cuda"))
        lines.append("")
        lines.append(f"device code  IDENTICAL  ({n} kernels)")
    elif builds and any(b.get("kernels") for b in builds):
        lines.append("")
        lines.append("kernels  (NOP excluded from instr; lda = LDS/LDSM after SYNCS.ARRIVE in the same block)")
        show = builds
        if base and not identical:
            # Print every candidate kernel whose SASS is not the base's, plus every flagged kernel.
            base_by = {b["tag"]: index_kernels(b.get("kernels") or []) for b in base_builds}
            flagged = {(f["build"], f["kernel"]) for f in flags}
            printed = 0
            same = 0
            for b in builds:
                if b.get("status") != "ok":
                    continue
                bk = base_by.get(b["tag"], {})
                for key, ker in index_kernels(b["kernels"]).items():
                    other = bk.get(key)
                    if other and other["sass_hash"] == ker["sass_hash"] and (b["tag"], key) not in flagged:
                        same += 1
                        continue
                    lines.append("  " + kernel_line(b["tag"], ker, cache))
                    printed += 1
            lines.append(f"  ({same} kernels identical to base, {printed} shown)")
        else:
            for b in builds:
                if b.get("status") != "ok":
                    continue
                for ker in b["kernels"]:
                    lines.append("  " + kernel_line(b["tag"], ker, cache))
        _ = show
    if notes:
        lines.append("")
        lines.append("diffs")
        for n in notes:
            lines.append("  " + n)
    if flags:
        lines.append("")
        lines.append("flags")
        for f in flags:
            lines.append(f"  WARN  {f['kind']:18} {f['detail']}")
    lines.append("")
    lines.append(f"VERDICT {verdict}")
    return verdict, "\n".join(lines) + "\n"


def public_kernel(k, cache):
    out = dict(k)
    out["name"] = short_name(k["symbol"], cache)
    return out


def main(argv):
    ap = argparse.ArgumentParser(description="Compile a candidate with the judge nvcc and diff SASS before queueing.")
    ap.add_argument("candidate", type=pathlib.Path)
    ap.add_argument("--base", type=pathlib.Path, default=None)
    ap.add_argument("--jobs", type=int, default=JOBS_CAP,
                    help=f"parallel nvcc processes (default {JOBS_CAP}, hard cap {JOBS_CAP})")
    args = ap.parse_args(argv)
    t_all = time.perf_counter()
    cand = args.candidate.resolve()
    base = args.base.resolve() if args.base else None
    if not cand.is_file():
        print(f"FAIL  no such file {cand}", flush=True)
        return 1
    if base and not base.is_file():
        print(f"FAIL  no such base {base}", flush=True)
        return 1
    jobs_n = max(1, min(JOBS_CAP, args.jobs))
    nvcc = find_nvcc()
    cuobjdump = find_cuobjdump()
    if not nvcc or not cuobjdump:
        print(f"FAIL  nvcc13={nvcc} cuobjdump={cuobjdump}", flush=True)
        return 1

    static_ok, static_rows, static_payload = static_checks(cand)
    if base:
        b_ok, b_rows, _b_payload = static_checks(base)
        static_ok = static_ok and b_ok
        static_rows.append(f"base  {base.name}")
        static_rows.extend("base " + r for r in b_rows)
    if static_payload.get("parse") == "fail":
        text = "FAIL  " + cand.name + "\n\nstatic\n" + "\n".join("  " + r for r in static_rows) + "\n\nVERDICT FAIL\n"
        print(text, flush=True)
        _write_json(cand, {"candidate": str(cand), "verdict": "FAIL", "static": static_payload, "static_rows": static_rows})
        return 1

    try:
        import torch  # noqa: F401
        import torch.utils.cpp_extension as ce
    except ImportError:
        print("FAIL  torch is not importable. Run with the repo .venv python.", flush=True)
        return 1
    incs = [f"-I{p}" for p in ce.include_paths("cuda")]
    py_inc = sysconfig.get_path("include")
    if py_inc:
        incs.append(f"-I{py_inc}")

    cache = {}
    with tempfile.TemporaryDirectory(prefix="preflight_") as tmp:
        work = pathlib.Path(tmp)
        shim = make_shim(work)
        print(f"extract  {cand.name}", flush=True)
        builds, extract_errors = collect_builds(cand, work / "cand")
        base_builds, base_errors = [], []
        if base:
            print(f"extract  {base.name}", flush=True)
            base_builds, base_errors = collect_builds(base, work / "base")
        # A builder that throws before any TU is a FAIL, except dense_main on a
        # file whose live attention path is _att7. Those candidates' `_module`
        # calls `_build`, which references CUDA_SRC, and kernel_fn launches
        # `_att7` (`_mod or _att7()`). build_dump records that tag as failed
        # and still dumps the rest; it must not hide the real diff verdict.
        def absorb(errors, builds, prefix):
            nonlocal static_ok
            live_attn = any(
                b.get("has_cuda") and b["tag"].split("#", 1)[0] in {"att7", "attn_main", "prefill_main"}
                for b in builds
            )
            for e in errors:
                tag = e.split(":", 1)[0]
                if tag == "dense_main" and live_attn:
                    static_rows.append(f"skip  {prefix}extract  {e}  (attention TU is att7)")
                else:
                    static_ok = False
                    static_rows.append(f"FAIL  {prefix}extract  {e}")

        absorb(extract_errors, builds, "")
        absorb(base_errors, base_builds, "base ")

        pending = []
        seen = {}
        for side, group in (("cand", builds), ("base", base_builds)):
            for b in group:
                if not b.get("has_cuda"):
                    continue
                key = b["key"]
                if key in seen:
                    b_owner = seen[key]
                    continue
                seen[key] = b
                cubin = work / "cubin" / f"{len(pending):02d}.cubin"
                cubin.parent.mkdir(parents=True, exist_ok=True)
                pending.append({
                    "key": key,
                    "tag": b["tag"],
                    "name": b["name"],
                    "src": b["src"],
                    "flags": b["flags"],
                    "cubin": str(cubin),
                    "incs": incs,
                    "shim": str(shim),
                    "nvcc": nvcc,
                    "cuobjdump": cuobjdump,
                })
        print(f"compile  {len(pending)} unique device TUs, jobs={jobs_n}", flush=True)
        compiled = {}
        if pending:
            with ThreadPoolExecutor(max_workers=jobs_n) as pool:
                futs = {pool.submit(compile_one, job): job for job in pending}
                for fut in as_completed(futs):
                    job = futs[fut]
                    try:
                        result = fut.result()
                    except Exception:
                        tail = traceback.format_exc().strip().splitlines()
                        result = {"key": job["key"], "ok": False, "seconds": 0,
                                  "errors": [tail[-1] if tail else "compile worker failed"], "kernels": []}
                    compiled[result["key"]] = result
                    state = "ok" if result["ok"] else "FAIL"
                    print(f"  {state:4}  {job['tag']:18} {result['seconds']:6.1f}s  {len(result['kernels'])} kernels",
                          flush=True)
        # Mark duplicates as reused copies of the first result.
        for group in (builds, base_builds):
            for b in group:
                if not b.get("has_cuda"):
                    continue
                got = compiled.get(b["key"])
                if got and seen.get(b["key"]) is not b:
                    got = dict(got)
                    got["reused"] = True
                    got["seconds"] = 0.0
                    compiled_for = got
                    # attach() reads compiled[key]; stash reuse on the build after attach via a side map
                    b["_reuse_result"] = compiled_for
        attach(builds, compiled)
        attach(base_builds, compiled)
        for group in (builds, base_builds):
            for b in group:
                extra = b.pop("_reuse_result", None)
                if extra:
                    b["status"] = "ok" if extra["ok"] else "fail"
                    b["kernels"] = extra["kernels"]
                    b["errors"] = extra["errors"]
                    b["seconds"] = 0.0
                    b["reused"] = True
                    b["cubin_bytes"] = extra.get("cubin_bytes")

    # Spill / fence / occupancy / instr flags are diffs against --base.
    # A solo run still FAILs a bad compile and prints every kernel's counts.
    flags, notes, identical = ([], [], False)
    if base:
        flags, notes, identical = compare(builds, base_builds)
    seconds = time.perf_counter() - t_all
    verdict, text = render(cand, base, static_rows, builds, base_builds, flags, notes, identical, seconds, cache)
    if not static_ok and verdict == "PASS":
        verdict = "FAIL"
        text = text.replace("VERDICT PASS", "VERDICT FAIL").replace(f"PASS  {cand.name}", f"FAIL  {cand.name}", 1)
    elif not static_ok and verdict == "WARN":
        verdict = "FAIL"
        text = text.replace("VERDICT WARN", "VERDICT FAIL")
        text = re.sub(r"^WARN  ", "FAIL  ", text, count=1)
    print(text, flush=True)
    payload = {
        "candidate": str(cand),
        "base": str(base) if base else None,
        "verdict": verdict,
        "seconds": round(seconds, 3),
        "nvcc": nvcc,
        "jobs": jobs_n,
        "identical_device_code": bool(base) and verdict != "FAIL" and identical and not flags,
        "static": static_payload,
        "static_rows": static_rows,
        "flags": flags,
        "notes": notes,
        "builds": [
            {
                "tag": b["tag"],
                "name": b["name"],
                "status": b.get("status"),
                "seconds": b.get("seconds"),
                "nbytes": b.get("nbytes"),
                "reused": b.get("reused", False),
                "flags": b.get("flags"),
                "errors": b.get("errors") or [],
                "kernels": [public_kernel(k, cache) for k in b.get("kernels") or []],
            }
            for b in builds
        ],
    }
    out = _write_json(cand, payload)
    print(f"json  {out}", flush=True)
    return {"PASS": 0, "WARN": 2, "FAIL": 1}[verdict]


def _write_json(cand: pathlib.Path, payload):
    dest = cand.with_suffix(".preflight.json")
    dest.write_text(json.dumps(payload, indent=1) + "\n")
    return dest


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
