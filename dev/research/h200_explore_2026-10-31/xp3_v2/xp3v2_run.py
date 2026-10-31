#!/usr/bin/env python3
"""XP3 v2 GPU driver (see XP3V2_PREREG.md). H200 only; one process = one block.

  --mode warm     throwaway warm-up process: all gates (capability, allocations, byte checks, 54 graph numerics, post checks) + an 8-rep
                  timing pass whose samples are NEVER evidence.            -> warm_receipt.json
  --mode measure  clean CUDA-graph timing, --block 1|2, 100 reps/series, no profiler.   -> raw_B<k>.json, window_B<k>.json
  --mode nsys     separate profiled pass (run under `nsys profile`), O1 and C arms of ALL 18 cells.   -> nsys_receipt.json,
                  nsys_schedule.json, window_nsys.json
Exit 0 = COMPLETE, 10 = informative STOP (explicit CUDA_ERROR_NOT_SUPPORTED or compression not granted: no experiment was possible),
3 = INVALID (anything else, including every unclassified error). No retries, no reroll.

Findings fixed relative to XP3 v1 (xp3_review_sol.md): F1 strict CUresult classification; F2 no real-kernel calibration subtraction:
GROSS event intervals only; F3 graph + output tensors retained until after the final sync; F4 `torch.sum(..., dim=(0,), keepdim=True,
out=<shape (1,)>)`; F7 allocation ownership registered immediately, try/finally teardown, individual cleanup codes recorded.
Nothing here claims physical compression; "granted" is the allocation property read back from the driver.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
import xp3v2_spec as S  # noqa: E402

NOT_SUPPORTED = 801                       # CUDA_ERROR_NOT_SUPPORTED (checked against the compiled header via xp3v2_layout)
READER_NAME = re.compile(r"alu_streamILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E")


class Invalid(Exception):
    """infrastructure / API / data failure: the block does not count"""


class Unsupported(Exception):
    """informative STOP: the driver explicitly said NOT_SUPPORTED, or an attribute is 0, or compression was not granted"""

    def __init__(self, boundary: str, detail: str):
        super().__init__(f"{boundary}: {detail}")
        self.boundary, self.detail = boundary, detail


def md5_file(p) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def dump_json(path: Path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, allow_nan=False))
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------ strict classification (F1)
def classify_capability(q: dict, name) -> dict:
    """q = Vmm.query() output. Raises Unsupported only for an explicit unsupported signal; every other failure is Invalid."""
    if q["call_rc"]:
        raise Invalid(f"xp3v2_query setup failed rc={q['call_rc']} (no libcuda / no current context)")
    for key, label in (("vmm", "VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED"), ("comp", "GENERIC_COMPRESSION_SUPPORTED")):
        rc, val = q[f"{key}_rc"], q[f"{key}_value"]
        if rc == NOT_SUPPORTED:
            raise Unsupported(f"attribute_{key}", f"{label} query returned {name(rc)}")
        if rc:
            raise Invalid(f"{label} query failed: {name(rc)} ({rc})")
        if val == 0:
            raise Unsupported(f"attribute_{key}", f"{label} = 0")
        if val != 1:
            raise Invalid(f"{label} = {val} (neither 0 nor 1)")
    for key in ("gran_min_ord", "gran_rec_ord", "gran_min_comp", "gran_rec_comp"):
        rc, val = q[f"{key}_rc"], q[key]
        if rc == NOT_SUPPORTED and key.endswith("comp"):
            raise Unsupported("granularity_compressed", f"{key} returned {name(rc)}")
        if rc:
            raise Invalid(f"granularity query {key} failed: {name(rc)} ({rc})")
        if not (isinstance(val, int) and val > 0):
            raise Invalid(f"granularity query {key} returned {val}")
    return {k: q[k] for k in q}


def classify_alloc(b: dict, compress: bool, name) -> None:
    """Raise Unsupported / Invalid for one Vmm.alloc() result; return None when the allocation is exactly what was requested."""
    if b["rollback_failures"]:
        raise Invalid(f"allocation rollback itself failed ({b['rollback_failures']} calls) at stage {b['stage']}")
    rc = b["rc"]
    if rc:
        if compress and rc == NOT_SUPPORTED and b["stage"] in (1, 2, 3, 4, 5):
            raise Unsupported(f"alloc_stage_{b['stage']}", f"compressible allocation returned {name(rc)}")
        raise Invalid(f"{'compressible' if compress else 'ordinary'} allocation failed at stage {b['stage']}: {name(rc)} ({rc})")
    want = 1 if compress else 0
    if b["granted"] == want:
        return
    if compress and b["granted"] == 0:
        raise Unsupported("not_granted", "compressible allocation succeeded but the driver granted compressionType 0")
    raise Invalid(f"allocation granted compressionType {b['granted']} for a request of {want}")


# ------------------------------------------------------------------------------------------------ driver helper wrapper
class Vmm:
    def __init__(self, so):
        self.lib = ctypes.CDLL(str(so))
        L = self.lib
        c_ll, c_ull, c_int, P = ctypes.c_longlong, ctypes.c_ulonglong, ctypes.c_int, ctypes.POINTER
        L.xp3v2_layout.argtypes = [P(c_ll)]
        L.xp3v2_layout.restype = c_int
        L.xp3v2_query.argtypes = [c_int, P(c_ll)]
        L.xp3v2_query.restype = c_int
        L.xp3v2_alloc.argtypes = [c_ll, c_int, c_int, P(c_ull), P(c_ull), P(c_int), P(c_ll), P(c_ll), P(c_int), P(c_int)]
        L.xp3v2_alloc.restype = c_int
        L.xp3v2_free.argtypes = [c_ull, c_ull, c_ll, P(c_int)]
        L.xp3v2_free.restype = c_int
        L.xp3v2_copy.argtypes = [c_ull, c_ull, c_ll, P(c_int)]
        L.xp3v2_copy.restype = c_int
        L.xp3v2_errname.argtypes = [c_int, ctypes.c_char_p, c_int]
        L.xp3v2_errname.restype = c_int

    def name(self, code) -> str:
        b = ctypes.create_string_buffer(64)
        self.lib.xp3v2_errname(int(code), b, 64)
        return b.value.decode(errors="replace")

    def layout(self) -> dict:
        out = (ctypes.c_longlong * 5)()
        self.lib.xp3v2_layout(out)
        return {"sizeof_prop": out[0], "alloc_flags_offset": out[1], "comp_generic": out[2], "cuda_error_not_supported": out[3],
                "cuda_version_header": out[4]}

    def query(self, dev=0) -> dict:
        out = (ctypes.c_longlong * 12)()
        rc = self.lib.xp3v2_query(dev, out)
        o = list(out)
        return {"call_rc": rc, "vmm_rc": o[0], "vmm_value": o[1], "comp_rc": o[2], "comp_value": o[3],
                "gran_min_ord_rc": o[4], "gran_min_ord": o[5], "gran_rec_ord_rc": o[6], "gran_rec_ord": o[7],
                "gran_min_comp_rc": o[8], "gran_min_comp": o[9], "gran_rec_comp_rc": o[10], "gran_rec_comp": o[11]}

    def alloc(self, size, compress, dev=0) -> dict:
        ptr, h, gr = ctypes.c_ulonglong(0), ctypes.c_ulonglong(0), ctypes.c_int(-1)
        rd, gu, st, rb = ctypes.c_longlong(0), ctypes.c_longlong(0), ctypes.c_int(0), ctypes.c_int(0)
        rc = self.lib.xp3v2_alloc(size, int(bool(compress)), dev, ctypes.byref(ptr), ctypes.byref(h), ctypes.byref(gr),
                                  ctypes.byref(rd), ctypes.byref(gu), ctypes.byref(st), ctypes.byref(rb))
        return {"rc": rc, "stage": st.value, "ptr": ptr.value, "handle": h.value, "granted": gr.value, "rounded": rd.value,
                "gran": gu.value, "requested": int(bool(compress)), "rollback_failures": rb.value}

    def free(self, b) -> dict:
        rcs = (ctypes.c_int * 3)()
        self.lib.xp3v2_free(b["ptr"], b["handle"], b["rounded"], rcs)
        return {"unmap": rcs[0], "addrfree": rcs[1], "release": rcs[2]}

    def copy(self, dst, src, n) -> dict:
        rcs = (ctypes.c_int * 2)()
        self.lib.xp3v2_copy(dst, src, n, rcs)
        return {"copy": rcs[0], "sync": rcs[1]}


# ------------------------------------------------------------------------------------------------ reader (pinned XP1 .so)
class Rig:
    """minimal ctypes view of the PINNED XP1 reader library: only the U4 / U8 N=0 MIX=0 TAG=0 arms are launched"""

    def __init__(self, so_path, sms: int):
        self.lib = ctypes.CDLL(str(so_path))
        L = self.lib
        L.xp1_num_arms.restype = ctypes.c_int
        L.xp1_arm_info.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        L.xp1_arm_info.restype = ctypes.c_int
        L.xp1_launch.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_longlong, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        L.xp1_launch.restype = ctypes.c_int
        self.sms = sms
        self.arms = []
        for i in range(L.xp1_num_arms()):
            buf = (ctypes.c_int * 8)()
            rc = L.xp1_arm_info(i, buf)
            if rc:
                raise Invalid(f"xp1_arm_info({i}) rc={rc}")
            U, N, MIX, TAG, regs, occ, smem, local = list(buf)
            self.arms.append({"idx": i, "U": U, "N": N, "MIX": MIX, "TAG": TAG, "regs": regs, "occ": occ, "smem": smem,
                              "local": local, "grid": sms * occ})
        self.arm = {}
        for u in S.READERS:
            hit = [a for a in self.arms if (a["U"], a["N"], a["MIX"], a["TAG"]) == (u, 0, 0, 0)]
            if len(hit) != 1:
                raise Invalid(f"expected exactly one U{u} N0 MIX0 TAG0 arm, found {len(hit)}")
            a = hit[0]
            if a["local"] != 0 or a["occ"] < 1 or a["grid"] * S.READER_BLOCK > sms * 2048 * 2:
                raise Invalid(f"reader arm U{u} static check failed: {a}")
            self.arm[u] = a

    def launch(self, u, ptr, n16, part_ptr, stream):
        a = self.arm[u]
        rc = self.lib.xp1_launch(a["idx"], ctypes.c_void_p(ptr), ctypes.c_longlong(n16), ctypes.c_void_p(part_ptr), a["grid"],
                                 ctypes.c_void_p(stream))
        if rc:
            raise Invalid(f"xp1_launch U{u} rc={rc}")


# ------------------------------------------------------------------------------------------------ torch backend (replaceable in CPU tests)
class Gpu:
    def __init__(self, torch):
        self.torch = torch

    def sync(self):
        self.torch.cuda.synchronize()

    def stream(self) -> int:
        return self.torch.cuda.current_stream().cuda_stream

    def capture(self, fn):
        g = self.torch.cuda.CUDAGraph()
        with self.torch.cuda.graph(g):
            fn()
        return g

    def events(self):
        return [self.torch.cuda.Event(enable_timing=True) for _ in range(2)]

    def elapsed_us(self, a, b) -> float:
        return a.elapsed_time(b) * 1e3

    def profiler(self, on: bool):
        (self.torch.cuda.profiler.start if on else self.torch.cuda.profiler.stop)()


def flush_sum(torch, buf, sink):
    """F4: the no-`dim` overload of torch.sum has no `out`; use the dim-explicit overload and an `out` of the keepdim shape (1,)"""
    torch.sum(buf, dim=(0,), keepdim=True, out=sink)


class Timer:
    """GROSS cold-L2 timing (F2): flush kernel enqueued on the stream, start event, ONE graph replay, end event, sync.
    No calibration kernel and no subtraction of any kind. The flush is outside the event interval."""

    def __init__(self, torch, gpu: Gpu, device):
        self.torch, self.gpu = torch, gpu
        self.flush_buf = torch.ones(S.FLUSH_BYTES // 4, dtype=torch.float32, device=device)
        self.sink = torch.zeros(1, dtype=torch.float32, device=device)
        self.a, self.b = gpu.events()

    def flush(self):
        flush_sum(self.torch, self.flush_buf, self.sink)

    def time_graph(self, g) -> float:
        self.flush()
        self.a.record()
        g.replay()
        self.b.record()
        self.gpu.sync()
        t = self.gpu.elapsed_us(self.a, self.b)
        if not (math.isfinite(t) and 0.0 < t < 1e6):
            raise Invalid(f"implausible gross sample {t!r} us")
        return float(t)


# ------------------------------------------------------------------------------------------------ data
def xor_fold(torch, t) -> int:
    """XOR of all int32 words of a 1-D tensor (any device), O(log n) passes"""
    r = t.reshape(-1).view(torch.int32)
    while r.numel() > 1:
        n = r.numel()
        h = n // 2
        head = torch.bitwise_xor(r[:h], r[h:2 * h])
        r = torch.cat([head, r[2 * h:]]) if n % 2 else head
    return int(r.item()) & 0xFFFFFFFF if r.numel() else 0


def byte_entropy_bits(arr) -> float:
    import numpy as np
    c = np.bincount(arr, minlength=256).astype(np.float64)
    p = c[c > 0] / c.sum()
    return float(-(p * np.log2(p)).sum())


def describe(torch, t, judge=False) -> dict:
    a = t.detach().cpu().numpy()
    d = {"md5": hashlib.md5(a.tobytes()).hexdigest(), "bytes": int(a.size)}
    if judge:       # little-endian BF16: even bytes = mantissa low, odd bytes = sign + exponent high (a DATA descriptor, not a compression result)
        d["entropy_bits_even_bytes"] = byte_entropy_bits(a[0::2])
        d["entropy_bits_odd_bytes"] = byte_entropy_bits(a[1::2])
    return d


def judge_pooler_bytes(torch, device):
    """the judge's own generator (reference.py generate_weights), pooler layer = 4096 x 8192 BF16 = 67,108,864 bytes"""
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("xp3v2_judge_reference", ROOT / "reference.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    w = mod.generate_weights(mod.WEIGHTS_SEED, device=device)["pooler"]
    assert tuple(w.shape) == (4096, 8192) and w.dtype == torch.bfloat16
    return w.contiguous().view(torch.uint8).flatten().clone(), int(mod.WEIGHTS_SEED)


def make_datasets(torch, device) -> tuple[dict, dict]:
    g = torch.Generator(device=device)
    g.manual_seed(S.DATA_SEED)
    jb, seed = judge_pooler_bytes(torch, device)
    data = {"zeros": torch.zeros(S.NMAX, dtype=torch.uint8, device=device),
            "random": torch.randint(0, 256, (S.NMAX,), dtype=torch.uint8, device=device, generator=g),
            "judge_bf16": jb}
    for t in data.values():
        if t.numel() != S.NMAX:
            raise Invalid("dataset size != 64 MiB")
    desc = {"zeros": describe(torch, data["zeros"]), "random": describe(torch, data["random"]),
            "judge_bf16": {**describe(torch, jb, judge=True), "weights_seed": seed}}
    return data, desc


# ------------------------------------------------------------------------------------------------ allocations with immediate ownership (F7)
class Env:
    def __init__(self, torch, vmm, device):
        self.torch, self.vmm, self.device = torch, vmm, device
        self.bufs: dict = {}                    # (dataset, kind) -> alloc dict, registered the moment cuMemCreate..GetProps succeeded
        self.data: dict = {}
        self.alloc_rows: list = []
        self.tmp = None

    def alloc_all(self, kinds):
        torch, vmm = self.torch, self.vmm
        self.tmp = torch.empty(S.NMAX, dtype=torch.uint8, device=self.device)
        for ds in S.DATASETS:
            for kind in kinds:
                b = vmm.alloc(S.NMAX, kind == "C")
                if b["rc"] == 0:
                    self.bufs[(ds, kind)] = b          # owned from here on, BEFORE any validation or copy
                row = {"dataset": ds, "kind": kind, **{k: b[k] for k in ("rc", "stage", "granted", "rounded", "gran", "requested",
                                                                         "rollback_failures")}}
                self.alloc_rows.append(row)
                classify_alloc(b, kind == "C", vmm.name)
                row["err"] = "OK"
                self._copy(b["ptr"], self.data[ds].data_ptr(), f"fill {ds}/{kind}")

    def _copy(self, dst, src, what):
        r = self.vmm.copy(dst, src, S.NMAX)
        if r["copy"] or r["sync"]:
            raise Invalid(f"driver copy failed ({what}): copy={self.vmm.name(r['copy'])}({r['copy']}) sync={self.vmm.name(r['sync'])}({r['sync']})")

    def byte_checks(self, phase) -> list:
        rows = []
        for (ds, kind), b in self.bufs.items():
            self.tmp.zero_()
            self._copy(self.tmp.data_ptr(), b["ptr"], f"readback {ds}/{kind}")
            same = bool(self.torch.equal(self.tmp, self.data[ds]))
            rows.append({"phase": phase, "dataset": ds, "kind": kind, "bytes_identical": same, "granted": b["granted"],
                         "rounded": b["rounded"]})
        return rows

    def close(self) -> dict:
        """free every owned allocation in reverse order; every driver code is kept"""
        rows, ok = [], True
        for (ds, kind), b in reversed(list(self.bufs.items())):
            try:
                r = self.vmm.free(b)
            except Exception as e:  # noqa: BLE001
                r = {"unmap": -1, "addrfree": -1, "release": -1, "exception": f"{type(e).__name__}: {e}"}
            good = r["unmap"] == 0 and r["addrfree"] == 0 and r["release"] == 0
            ok = ok and good
            rows.append({"dataset": ds, "kind": kind, **r, "ok": good})
        self.bufs = {}
        return {"buffers": rows, "all_ok": ok}


class Graph:
    """a captured reader graph together with the output buffer its kernel writes (F3: both are owned until teardown)"""

    def __init__(self, g, part, grid):
        self.g, self.part, self.grid = g, part, grid


class Raw:
    def __init__(self, ptr):
        self.ptr = int(ptr)

    def data_ptr(self):
        return self.ptr


def build_graph(torch, gpu: Gpu, rig, env: Env, ds, u, kind, nb, device) -> Graph:
    part = torch.zeros(rig.sms * 16, dtype=torch.int32, device=device)
    ptr = env.bufs[(ds, kind)]["ptr"]
    rig.launch(u, ptr, nb // 16, part.data_ptr(), gpu.stream())          # eager first launch, then capture
    gpu.sync()
    g = gpu.capture(lambda: rig.launch(u, ptr, nb // 16, part.data_ptr(), gpu.stream()))
    return Graph(g, part, rig.arm[u]["grid"])


POISON = 0x5A5A5A5A


def numerics(torch, gpu: Gpu, env: Env, graphs: dict, kinds, phase) -> tuple[list, list]:
    """every (dataset, size, reader, allocation) through its CAPTURED graph vs the XOR fold of the source bytes; the output buffer is
    poisoned first, so a kernel that did not run (or ran with the wrong grid) cannot pass. zeros is a weak value check (expected 0):
    for it every grid partial must be exactly 0 and the poison must be gone."""
    rows, errs = [], []
    for ds in S.DATASETS:
        for sname, nb in S.SIZES:
            want = xor_fold(torch, env.data[ds][:nb])
            for u in S.READERS:
                for kind in kinds:
                    gr = graphs[(ds, sname, u, kind)]
                    gr.part.fill_(POISON)
                    gr.g.replay()
                    gpu.sync()
                    got = xor_fold(torch, gr.part[:gr.grid])
                    tail = bool((gr.part[gr.grid:] == POISON).all())
                    zero_ok = bool((gr.part[:gr.grid] == 0).all()) if ds == "zeros" else None
                    ok = (got == want) and tail and (zero_ok is not False)
                    rows.append({"phase": phase, "dataset": ds, "size": sname, "U": u, "kind": kind, "ok": ok, "got": got, "want": want,
                                 "tail_untouched": tail, "zero_partials_ok": zero_ok, "grid": gr.grid})
                    if not ok:
                        errs.append(f"{phase} {ds}/{sname}/U{u}/{kind}: got {got:#x} want {want:#x} tail {tail} zero {zero_ok}")
    return rows, errs


# ------------------------------------------------------------------------------------------------ timing / schedule
def timing(timer: Timer, graphs: dict, block: int, reps: int, warm_rounds: int) -> dict:
    cells = {}
    names = S.series_names()
    for ds in S.DATASETS:
        for sname, nb in S.SIZES:
            samples = {n: [] for n in names}
            for r in range(-warm_rounds, reps):
                for n in S.order_for(r, block, names):
                    u, kind = int(n[1:].split("_")[0]), n.split("_")[1]
                    t = timer.time_graph(graphs[(ds, sname, u, kind)].g)
                    if r >= 0:
                        samples[n].append(t)
            cells[f"{ds}/{sname}"] = {"bytes": nb, "cold_gross_us": samples}
    return cells


def profile_pass(gpu: Gpu, timer: Timer, graphs: dict, reps: int) -> list:
    """the profiled region: for every cell (18) and both arms (O1, C), `reps` flush+replay+sync rounds with alternating arm order.
    Unprofiled warm-up replays come first. Returns the exact expected op schedule (one event per profiled replay)."""
    for k in graphs:
        for _ in range(S.WARM_ROUNDS):
            timer.time_graph(graphs[k].g)
    events = []
    gpu.profiler(True)
    try:
        for ident in S.expected_schedule(reps):
            gr = graphs[(ident["dataset"], ident["size"], ident["U"], ident["kind"])]
            t = timer.time_graph(gr.g)
            events.append({**ident, "grid": gr.grid, "profiled_gross_us": t})
        gpu.sync()
    finally:
        gpu.profiler(False)
    return events


# ------------------------------------------------------------------------------------------------ binary identity
def binary_identity(path, expected_md5) -> dict:
    p = Path(path)
    rp = os.path.realpath(p)
    got = md5_file(p)
    return {"path": str(p), "realpath": rp, "md5": got, "expected_md5": expected_md5, "md5_ok": got == expected_md5,
            "size": p.stat().st_size, "mapped_in_process": is_mapped(rp)}


def is_mapped(realpath: str) -> bool:
    try:
        for line in open("/proc/self/maps"):
            if line.rstrip().endswith(realpath):
                return True
    except OSError:
        pass
    return False


# ------------------------------------------------------------------------------------------------ one block
def teardown(gpu, graphs: dict, env: Env | None, rec: dict) -> dict:
    """destroy graphs (and so release their output buffers) BEFORE unmapping VMM storage; never raises"""
    out = {"graphs_reset": 0, "errors": []}
    try:
        gpu.sync()
    except Exception as e:  # noqa: BLE001
        out["errors"].append(f"sync before teardown: {type(e).__name__}: {e}")
    for k in list(graphs):
        try:
            graphs[k].g.reset()
            out["graphs_reset"] += 1
        except Exception as e:  # noqa: BLE001
            out["errors"].append(f"graph reset {k}: {type(e).__name__}: {e}")
    graphs.clear()
    try:
        gpu.sync()
    except Exception as e:  # noqa: BLE001
        out["errors"].append(f"sync after graph reset: {type(e).__name__}: {e}")
    out["vmm"] = env.close() if env is not None else {"buffers": [], "all_ok": True}
    out["all_ok"] = (not out["errors"]) and out["vmm"]["all_ok"]
    return out


def do_block(*, torch, gpu: Gpu, vmm: Vmm, rig, device, mode: str, block: int, reps: int, warm_rounds: int, nsys_reps: int,
             data_fn, now=time.time) -> tuple[str, dict]:
    """returns (status, record); status in COMPLETE / STOP / INVALID. Always tears down."""
    rec: dict = {"schema": S.SCHEMA, "mode": mode, "block": block, "reps": reps, "warm_rounds": warm_rounds}
    kinds = S.KINDS if mode != "nsys" else S.NSYS_KINDS
    env = Env(torch, vmm, device)
    graphs: dict = {}
    status, why = "INVALID", ""
    window = {"start_epoch": now()}
    try:
        rec["capability"] = classify_capability(vmm.query(), vmm.name)
        data, rec["data"] = data_fn()
        env.data = data
        env.alloc_all(kinds)                                                # registers ownership per allocation
        rec["alloc"] = env.alloc_rows
        rec["byte_checks_pre"] = env.byte_checks("pre")
        bad = [r for r in rec["byte_checks_pre"] if not r["bytes_identical"]]
        if bad:
            raise Invalid(f"byte mismatch after copy-in: {bad[:3]}")
        for ds in S.DATASETS:
            for sname, nb in S.SIZES:
                for u in S.READERS:
                    for kind in kinds:
                        graphs[(ds, sname, u, kind)] = build_graph(torch, gpu, rig, env, ds, u, kind, nb, device)
        rec["numerics_pre"], errs = numerics(torch, gpu, env, graphs, kinds, "pre")
        if errs:
            raise Invalid("NUMERICS: " + "; ".join(errs[:5]))
        timer = Timer(torch, gpu, device)
        if mode == "nsys":
            rec["schedule"] = profile_pass(gpu, timer, graphs, nsys_reps)
        else:
            rec["cells"] = timing(timer, graphs, block, reps, warm_rounds)
        rec["numerics_post"], errs = numerics(torch, gpu, env, graphs, kinds, "post")
        if errs:
            raise Invalid("NUMERICS(post): " + "; ".join(errs[:5]))
        rec["byte_checks_post"] = env.byte_checks("post")
        bad = [r for r in rec["byte_checks_post"] if not r["bytes_identical"]]
        if bad:
            raise Invalid(f"byte mismatch after timing: {bad[:3]}")
        status = "COMPLETE"
    except Unsupported as e:
        status, why = "STOP", f"{e.boundary}: {e.detail}"
        rec["stop"] = {"boundary": e.boundary, "detail": e.detail}
    except Invalid as e:
        status, why = "INVALID", str(e)
    except Exception as e:  # noqa: BLE001 - unclassified is INVALID by definition (F1)
        status, why = "INVALID", f"unclassified {type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"
    finally:
        window["end_epoch"] = now()
        rec["cleanup"] = teardown(gpu, graphs, env, rec)
    if not rec["cleanup"]["all_ok"] and status != "INVALID":
        status, why = "INVALID", f"cleanup failure: {json.dumps(rec['cleanup'])[:600]}"
    rec["window"] = window
    rec["why"] = why
    return status, rec


# ------------------------------------------------------------------------------------------------ CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["warm", "measure", "nsys"])
    ap.add_argument("--so1", required=True, help="reader library built from the pinned xp1_kernels.cu")
    ap.add_argument("--so3", required=True, help="xp3v2_vmm.so")
    ap.add_argument("--so1-md5", required=True)
    ap.add_argument("--so3-md5", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--block", type=int, default=1, choices=[1, 2])
    a = ap.parse_args()
    out = Path(a.out)
    tag = {"warm": "warm", "measure": f"B{a.block}", "nsys": "nsys"}[a.mode]
    target = out / {"warm": "warm_receipt.json", "measure": f"raw_B{a.block}.json", "nsys": "nsys_receipt.json"}[a.mode]
    if target.exists():
        print(f"XP3V2 INVALID {target} exists: refusing to overwrite", flush=True)
        sys.exit(3)
    import torch
    rec: dict = {}
    status, why, code = "INVALID", "", 3
    try:
        if not torch.cuda.is_available():
            raise Invalid("no CUDA device")
        torch.cuda.init()
        torch.zeros(1, device="cuda")                       # torch primary context current before any driver call
        props = torch.cuda.get_device_properties(0)
        dev = {"name": props.name, "uuid": str(getattr(props, "uuid", None)), "cc": [props.major, props.minor],
               "sms": props.multi_processor_count, "torch": torch.__version__, "torch_cuda": str(torch.version.cuda)}
        if "H200" not in props.name or (props.major, props.minor) != (9, 0) or props.multi_processor_count != S.SMS_EXPECTED:
            raise Invalid(f"expected an H200 (sm_90, {S.SMS_EXPECTED} SMs), got {dev}")
        ids_before = {"so1": binary_identity(a.so1, a.so1_md5), "so3": binary_identity(a.so3, a.so3_md5)}
        for k, v in ids_before.items():
            if not v["md5_ok"]:
                raise Invalid(f"{k} md5 {v['md5']} != build receipt {v['expected_md5']}")
        vmm = Vmm(a.so3)
        rig = Rig(a.so1, props.multi_processor_count)
        ids_loaded = {"so1": binary_identity(a.so1, a.so1_md5), "so3": binary_identity(a.so3, a.so3_md5)}
        for k, v in ids_loaded.items():
            if not v["mapped_in_process"]:
                raise Invalid(f"{k} {v['realpath']} is not mapped in this process after loading")
        layout = vmm.layout()
        if layout["sizeof_prop"] != 32 or layout["alloc_flags_offset"] != 24 or layout["comp_generic"] != 1 \
                or layout["cuda_error_not_supported"] != NOT_SUPPORTED:
            raise Invalid(f"driver-helper header layout receipt unexpected: {layout}")
        gpu = Gpu(torch)
        reps = {"warm": S.WARM_PROCESS_REPS, "measure": S.REPS, "nsys": S.NSYS_REPS}[a.mode]
        status, rec = do_block(torch=torch, gpu=gpu, vmm=vmm, rig=rig, device="cuda", mode=a.mode, block=a.block, reps=reps,
                               warm_rounds=1 if a.mode == "warm" else S.WARM_ROUNDS, nsys_reps=S.NSYS_REPS,
                               data_fn=lambda: make_datasets(torch, "cuda"))
        why = rec.get("why", "")
        ids_after = {"so1": binary_identity(a.so1, a.so1_md5), "so3": binary_identity(a.so3, a.so3_md5)}
        for k, v in ids_after.items():
            if not (v["md5_ok"] and v["mapped_in_process"]):
                status, why = "INVALID", f"{k} identity changed or unmapped at exit: {v}"
        rec.update({"device": dev, "layout": layout, "binaries": {"before": ids_before, "loaded": ids_loaded, "after": ids_after},
                    "reader_arms": {str(u): rig.arm[u] for u in S.READERS},
                    "runner_md5": md5_file(__file__), "spec_md5": md5_file(HERE / "xp3v2_spec.py"),
                    "reference_py_md5": md5_file(ROOT / "reference.py"), "checks_py_md5": md5_file(ROOT / "checks.py")})
    except Invalid as e:
        status, why = "INVALID", str(e)
    except Exception as e:  # noqa: BLE001
        status, why = "INVALID", f"unclassified {type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"
    rec["status"], rec["why"], rec["tag"] = status, why, tag
    if "window" in rec:
        w = rec["window"]
        w = {**w, "tag": tag, "start_local": time.strftime("%Y/%m/%d %H:%M:%S", time.localtime(w["start_epoch"])),
             "end_local": time.strftime("%Y/%m/%d %H:%M:%S", time.localtime(w["end_epoch"]))}
        dump_json(out / f"window_{tag}.json", w)
    if status == "COMPLETE":
        if a.mode == "nsys":
            sched = rec.pop("schedule")
            dump_json(out / "nsys_schedule.json", {"events": sched, "reader_block": S.READER_BLOCK, "reader_arms": rec["reader_arms"],
                                                    "reps": S.NSYS_REPS, "kinds": S.NSYS_KINDS})
        dump_json(target, rec)
        print(f"XP3V2 {a.mode.upper()} COMPLETE {tag}", flush=True)
        code = 0
    elif status == "STOP":
        dump_json(out / f"stop_{tag}.json", rec)
        print(f"XP3V2 STOP {why}", flush=True)
        code = 10
    else:
        rec.pop("schedule", None)
        dump_json(out / f"fail_{tag}.json", rec)
        print(f"XP3V2 INVALID {why[:500]}", flush=True)
        code = 3
    sys.exit(code)


if __name__ == "__main__":
    main()
