#!/usr/bin/env python3
"""XP1 v2 shared pieces (fixed inventories, corrected timer, SASS body identity, nvidia-smi clock-window check, profile schedule).
Imports the PINNED, unedited v1 modules (xp1_run as x1, xp1_ref, common/xp_common, sass_hist); nothing in v1/common is modified.
Everything here is plain functions + small constants; torch/CUDA are imported lazily so the CPU tests and the analyzer never touch a GPU."""
from __future__ import annotations

import math
import re
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
import sys  # noqa: E402

sys.path.insert(0, str(HERE.parent / "xp1_alu_headroom"))
sys.path.insert(0, str(HERE.parent / "common"))
import xp1_run as x1  # noqa: E402  (pinned v1; Rig, numerics_all, emulation_check, sass_gate, SIZES, NS ...)
import xp_common as xc  # noqa: E402

# ----------------------------------------------------------------------------------------------------- fixed inventories
SIZES = [("unpool_slice_bf16", 8388608), ("o_bf16", 16777216), ("qkv_12bit", 28311552), ("qkv_bf16", 37748736),
         ("pooler_12bit", 50331648), ("pooler_bf16", 67108864)]
assert SIZES == x1.SIZES, "v1 size inventory changed"
NS = [4, 8, 9, 12, 16, 20, 28]
assert NS == x1.NS
REPS = 100                 # samples per arm per size per block
PROFILE_REPS = 12
BASE_BEFORE = 100          # null-node baseline samples before / after the arm loop, and 10 after each size
BASE_MID = 10
SM_TARGET, MEM_TARGET = 1830, 3201
AA_TOL = 0.015
PROFILE_AA_TOL = 0.05
HIDE_TH = 1.03
GROSS_EXPOSED_FLOOR = 1.01     # a net-EXPOSED cell also needs the UNSUBTRACTED ratio's CI lower bound above this
BASE_DRIFT_REL, BASE_DRIFT_ABS_US = 0.10, 1.0
H1_SIZES = ["qkv_12bit", "qkv_bf16", "pooler_12bit", "pooler_bf16"]
H1_U, H1_MIX, H1_N = (4, 8), (0, 1), 9
FLOOR_BPS = xc.NOMINAL_HBM_BPS


def all_arms() -> list[tuple]:
    """(U, N, MIX, TAG) for the fixed 90 arms."""
    out = []
    for u in (2, 4, 8):
        out += [(u, 0, 0, 0), (u, 0, 0, 1)]
        out += [(u, n, m, 0) for m in (0, 1, 2, 3) for n in NS]
    return out


ARM_NAMES = [x1.aname(*a) for a in all_arms()]
assert len(ARM_NAMES) == 90 and len(set(ARM_NAMES)) == 90
PROFILE_ARMS = [a for u in H1_U for a in ((u, 0, 0, 0), (u, 0, 0, 1), (u, H1_N, 0, 0), (u, H1_N, 1, 0))]


def profile_schedule() -> list[dict]:
    """The one fixed profiled schedule: 4 H1 sizes x 8 arms x PROFILE_REPS (order flips every rep). 384 replays."""
    base = [(s, a) for s, _ in SIZES if s in H1_SIZES for a in PROFILE_ARMS]
    ev = []
    for r in range(PROFILE_REPS):
        for s, a in (base if r % 2 == 0 else base[::-1]):
            ev.append({"size": s, "arm": x1.aname(*a), "idsig": list(a), "rep": r})
    return ev


# ----------------------------------------------------------------------------------------------------- finite helpers
def finite_pos(xs) -> bool:
    return all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in xs)


# ----------------------------------------------------------------------------------------------------- corrected timer
class Timer2:
    """Cold-L2 graph timer. v1's Timer.flush_l2 called torch.sum(x, out=sink) with no dim, a TypeError on the box (warm.log, 14:14 UTC);
    this one reduces a (65536,1024) fp32 buffer (256 MiB, > L2) over dim 0 into 1024 outputs, exactly like the old bw_probe flush.
    All samples are GROSS microseconds (event interval of one flush + one replay); nothing is subtracted here."""

    def __init__(self):
        import torch
        self.torch = torch
        self.flush = torch.ones((64 * 1024, 1024), dtype=torch.float32, device="cuda")
        self.sink = torch.zeros(1024, dtype=torch.float32, device="cuda")
        self.ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

    def flush_l2(self):
        self.torch.sum(self.flush, dim=0, out=self.sink)

    def time_graph(self, g) -> float:
        self.flush_l2()
        a, b = self.ev
        a.record()
        g.replay()
        b.record()
        self.torch.cuda.synchronize()
        return a.elapsed_time(b) * 1e3


def null_node_graph(rig, src, part):
    """A real CUDA graph containing ONE kernel node of the same reader kernel (U4 N0) with n16 = 0 and grid 1: launch + minimal CTA only.
    This is the fixed replay cost an arm also pays (v1 subtracted a scalar-add kernel, review finding 4)."""
    torch = rig.torch
    arm = dict(next(a for a in rig.arms if (a["U"], a["N"], a["MIX"], a["TAG"]) == (4, 0, 0, 0)))
    arm["grid"] = 1
    rig.launch(arm, src, 0, part)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        rig.launch(arm, src, 0, part)
    return g


def empty_graph(torch):
    """A graph with no nodes at all (informational second baseline; may be unsupported, recorded either way)."""
    try:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            pass
        return g, None
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"


# ----------------------------------------------------------------------------------------------------- SASS identity
_HEX = re.compile(r"/\*\s*(0x[0-9a-f]{16})\s*\*/")
_FN = re.compile(r"^\s*Function\s*:\s*(\S+)")
_INS = re.compile(r"^\s*/\*[0-9a-f]{4}\*/\s+(.*?)\s*;")


def sass_bodies(text: str) -> dict[str, list]:
    """function -> ordered list of (instruction text without address, 64-bit encoding words). Offsets and function names are dropped,
    so two symbols with the same code compare equal and ANY difference in opcode, predicate, operand, immediate or encoding does not."""
    out, cur = {}, None
    for line in text.splitlines():
        m = _FN.match(line)
        if m:
            cur = out.setdefault(m.group(1), [])
            continue
        if cur is None:
            continue
        mi = _INS.match(line)
        if mi:
            enc = _HEX.findall(line)
            cur.append([re.sub(r"\s+", " ", mi.group(1)), enc])
        else:
            enc = _HEX.findall(line)
            if enc and cur:
                cur[-1][1] += enc
    return out


def twin_body_errors(text: str) -> list[str]:
    b = sass_bodies(text)
    errs = []
    for u in (2, 4, 8):
        n0 = [k for k in b if f"alu_streamILi{u}ELi0ELi0ELi0E" in k]
        n1 = [k for k in b if f"alu_streamILi{u}ELi0ELi0ELi1E" in k]
        if len(n0) != 1 or len(n1) != 1:
            errs.append(f"U{u}: control/twin symbol not found exactly once")
        elif b[n0[0]] != b[n1[0]]:
            errs.append(f"U{u}: twin instruction bodies differ from the control")
        elif not b[n0[0]]:
            errs.append(f"U{u}: empty body")
    return errs


# ----------------------------------------------------------------------------------------------------- nvidia-smi clock windows
SLOW_MASK = 0x4 | 0x8 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400


def parse_smi(path: Path) -> list[tuple]:
    """(epoch, sm_mhz, mem_mhz, reasons, util_pct) per line of `nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,
    clocks_event_reasons.active,power.draw,utilization.gpu --format=csv,noheader -lms 100`. The timestamp is host-local; this must run
    on the same host/timezone that wrote it (the launcher does)."""
    rows = []
    for line in Path(path).read_text(errors="replace").splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 6:
            continue
        try:
            t = datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            rows.append((t, float(p[1].split()[0]), float(p[2].split()[0]), int(p[3], 16), float(p[5].split()[0])))
        except (ValueError, IndexError):
            continue
    return rows


def clock_window_errors(rows, w0, w1, sm=SM_TARGET, mem=MEM_TARGET, min_busy=10, what="") -> list[str]:
    """Logger coverage + liveness over [w0, w1] and every BUSY (util>0) sample at exactly sm/mem with no slowdown bit."""
    errs = []
    inw = [r for r in rows if w0 <= r[0] <= w1]
    if not rows:
        return [f"{what}: no parsable smi samples"]
    if rows[0][0] > w0 + 0.3 or rows[-1][0] < w1 - 0.3:
        errs.append(f"{what}: logger covers [{rows[0][0]:.1f},{rows[-1][0]:.1f}] but the window is [{w0:.1f},{w1:.1f}]")
    if len(inw) < 0.5 * (w1 - w0) * 10:
        errs.append(f"{what}: only {len(inw)} samples in a {w1 - w0:.1f}s window (logger not alive for it)")
    ts = [r[0] for r in inw]
    if any(b - a > 1.0 for a, b in zip(ts, ts[1:])):
        errs.append(f"{what}: logger gap > 1 s inside the window")
    busy = [r for r in inw if r[4] > 0]
    if len(busy) < min_busy:
        errs.append(f"{what}: {len(busy)} busy samples (< {min_busy})")
    bad = [r for r in busy if r[1] != sm or r[2] != mem]
    if bad:
        errs.append(f"{what}: {len(bad)}/{len(busy)} busy samples not at {sm}/{mem} MHz (first: {bad[0][1]:.0f}/{bad[0][2]:.0f})")
    slow = [r for r in busy if r[3] & SLOW_MASK]
    if slow:
        errs.append(f"{what}: {len(slow)} busy samples with slowdown bits (first {slow[0][3]:#x})")
    return errs
