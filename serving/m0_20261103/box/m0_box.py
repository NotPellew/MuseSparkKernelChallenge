#!/usr/bin/env python3
"""M0d H200 qualification stages (serving Rank A; round 13, T3's decision after the round-12 reviews, 2026-11-03).

Round 13: the candidate is M0d = M0c + a fixed-order (bit-repeatable) stream-K merge (-DOKC_DET=1, out_m0d/); M0c (M0b
plus stock Marlin's FIRST rounding at stock's own 2^-119 accumulator scale, -DOKC_MRND=2) stays frozen as the fallback and
is now a control arm, like M0 and M0b (reported only). The candidate's soak and startup chain are BIT-EXACT gated (any
difference between synced repeats, or between a queued replay and its synced reference, FAILs); stock's own
determinism is measured and reported, never gated. Older round notes below say "M0c" for the then-candidate. Runs inside the judge image
(lmsysorg/sglang:dev-muse-spark-open), started by run_m0_qual.sh, one stage per process, in decision order; the
launcher runs a stage only if every earlier requested stage ended OK (README):
  build     1: cold JIT as 8 concurrent "ranks" racing for torch's build lock on the default builds, the other builds
            in parallel, the build child's CUDA contexts, every build loaded and run once, stock Marlin's first calls
  numerics  2: per (weights, EP offset) block, a stock A/A arm FIRST (one prepared Marlin copy run twice + a second
            prepared copy); then M0c vs that stock and vs its oracle at all 8 EP offsets, T = 1..1024 and a
            16,384-token prefill, every route / activation case gated (no exemption); per case, row and expert
            bounds of the form max(floor, c x stock A/A); raw per-row / per-expert distributions saved; the box's own
            independent reference must equal the module oracle per case; M0 / M0b controls (report only)
  soak      3: CUDA-graph capture + 2,000 queued replays vs synced per decode / verify T, both Arm A configurations;
            every synced control checked; a mixed run (two layers with different weights, graph / eager, bucket and
            small-T chunk-tail transitions, side-stream traffic); prefill tails and multi-chunk prefill repeated
  timing    4: CUDA-graph replay timing: stock, M0 / M0b controls, M0c in all four Arm A combinations, M0c A/A
  nsys      4b: one separate nsys pass on the same arms (run under `nsys profile` by the launcher)
  controls  5: refusal / off / failure paths and the real SGLang hook's accept / refuse branches
  startup   6: 60 layers prepared in one process: per-layer time, memory ledger, 60-layer chain graphs
  summary   reads every requested stage's verdict, exit code and P4 clock log (no torch); SUMMARY.json, REPORT.md;
            exit 0 only if every requested stage is OK
  nsyscheck (round 9) the launcher's content check of stage 4b's report after `nsys stats` (no torch)
Round 9 (README "Round 9"): stock and M0c are MANDATORY timing / nsys arms: the stock capture is validated (finite, within
fixed floors of M0c and its oracle), every arm passes the module's pooled small-T rule before any timed or profiled replay,
timing REPORTs only with finite positive durations and an M0c/stock ratio at every serving T, nsys only with both kernels
in their ranges; the summary re-checks all of it from the files.
Exit codes: PASS / REPORT 0, FAIL 1, INVALID 3, CRASH 4. Every comparison is fail-closed (NaN never passes).
M0_BOX_LOCAL=1 (local_preflight.sh) runs every stage on a non-SM90 card with the WGS kernel stubbed: plumbing only,
never evidence. Tooling, never a submission.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import logging
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
M0DIR = REPO / "serving/m0_20261103"
MODULE_REL = "python/sglang/srt/layers/moe/muse_spark_fast_moe.py"
ART = {"m0": M0DIR / "out/overlay" / MODULE_REL, "m0b": M0DIR / "out_m0b/overlay" / MODULE_REL,
       "m0c": M0DIR / "out_m0c/overlay" / MODULE_REL, "m0d": M0DIR / "out_m0d/overlay" / MODULE_REL}
ART_MD5 = {"m0": "76df71b3c0562e147f51eee0a17da80d", "m0b": "bd7e7e948ad5f02ce33ad3707b19d6b6",
           "m0c": "52478b9e2cb8161ff7a35a3ddf0698f2",   # round 8: host-side self-test change only (CUDA_SRC as round 7)
           "m0d": "36e9d2b9711455b78be3d1de0f9525e4"}   # round 13: M0c + -DOKC_DET=1 (make_port_m0d.py)
CAND = "m0d"                 # round 13: the gated candidate (T3); every other variant is a control
CONTROLS = ("m0", "m0b", "m0c")   # report only (round 13: M0c, the fallback, measures the cost of determinism)
VARIANTS = CONTROLS + (CAND,)
MRND = {"m0": 0, "m0b": 1, "m0c": 2, "m0d": 2}   # -DOKC_MRND per variant (0: the define is absent)
DET = {"m0d": 1}             # round 13: -DOKC_DET per variant (absent: the define is absent, i.e. 0)
# Round 8 (T3 decision 2, the module's own rule mirrored in the box's pre-timing gate): below SMALL_T_ROWS a captured
# batch is a few rows (T = 1: ONE row), so its batch rel L2 is no aggregate: those batches are gated per row (the
# module's _ROW_TOL); larger batches keep the batch bound. MEASURED cause of the round-7 timing INVALID: the M0b control
# at T = 1 (board@96, serving_input seed 4243) sat 1.24e-3 from its oracle against the 1.2e-3 batch bound; one row is
# above 1.2e-3 with probability 0.062 on the H200 per-row data, and at that input M0c's output IS M0b's (no completed
# GEMM output below 2^-7, MEASURED), so the candidate would have failed the same gate.
SMALL_T_ROWS = 8
_PARTIAL: dict = {}          # round 8: what a stage recorded before an exception (kept in its INVALID / CRASH record)
LOCAL = os.environ.get("M0_BOX_LOCAL") == "1"   # requested; round 10: honoured only on verified non-box hardware (mode_gate)
BOX_GPU_NAMES = ("H100", "H200", "GH200")       # round 10: SM90 parts; local plumbing mode is refused on any of them
FORCE_FAIL = os.environ.get("M0_BOX_FORCE_FAIL", "")  # local_preflight.sh --inject-fail only; refused off LOCAL
FORCE_SET = {s for s in FORCE_FAIL.split(",") if s}     # round 9: a comma list (stage names, or nsyscheck)
N_GLOBAL = 256
OFFSETS = (0, 32, 64, 96, 128, 160, 192, 224)
SERVING_T = (8, 32, 128, 256)                      # verify T = 8c at c = 1 / 4 / 16 / 32
DECODE_T = (1, 4, 8, 16, 32, 128, 256)             # soaked decode / verify shapes
NUM_T = (1, 4, 8, 16, 17, 31, 32, 33, 127, 128, 129, 255, 256, 257, 383, 384, 385, 768, 1024)
KIND_T = (1, 8, 32, 128, 256, 385, 1024)
SKEW_T = (8, 32, 128, 256, 1024)
PREFILL_T = 16384
TIMING_T = (1, 4, 8, 16, 32, 64, 128, 256, 385, 1024)
CONFIGS = {"default": (True, False), "swapped": (False, True), "on": (True, True), "off": (False, False)}
# Pre-registered M0b-vs-stock gates (round 3, README; fixed before any box run). Per case: batch, worst row and (isolation
# cases) worst expert rel L2 each <= max(floor, STOCK_AA_MULT x the same statistic of the case's stock A/A arm); bit-identical
# share >= the stock A/A share - BIT_MARGIN. Floor basis: 2 x sqrt(2) x stock Marlin's MEASURED worst distance from the M0b
# oracle (tests/out/image_check_m0b.json): row 2.55e-3 -> 7.21e-3 -> 7.5e-3 and expert 1.37e-3 -> 3.88e-3 -> 4e-3, rounded
# up; batch 5.95564e-4 -> 1.6845e-3, but the batch floor stays at T3's accepted 1.5e-3, i.e. STRICTER than that basis.
STOCK_FLOOR = {"batch": 1.5e-3, "row": 7.5e-3, "expert": 4e-3}
STOCK_AA_MULT = 4.0
BIT_MARGIN = 0.10
VS_MARLIN_MEDIAN_MAX = 1e-3         # pre-registered: median over all stock-compared cases, per Arm A configuration
STOCK_KINDS = ("board", "early", "late")   # weights kinds with a stock comparator; plain / lut are oracle-only layouts
# Pre-registered size of the full candidate numerics inventory (round 4; round 7: the candidate is M0c, same plan):
# 8 board offsets x the default run (36 cases) + the 16,384-token prefill, the swapped run at offsets 0 / 224 (2 x 36),
# early (24), late default + swapped (2 x 24), plain (10) and lut (10). numerics_verdict fails unless exactly
# expected_inventory() was measured, once each.
EXPECTED_FULL_CAND_CASES = 453
# T3 decision, recorded before any box run (T3 message stamped 2026-11-03 ~05:05 UTC; written here 03:58 UTC by date -u):
# the tiny-activation case x2^-20_T32 (the only batch scale where stock diverges; 2^-16 and 2^-12 are not in the batch) is
# gated against the double-rounding oracle with the normal oracle bounds, and stock's divergence there is REPORTED as a
# stock defect, not gated. MEASURED (tests/out/tiny_activation_probe.json, sm_120): stock Marlin itself sits 1.00 from the
# exact model at 2^-20 (its 2^-119 decode offset drives the accumulator subnormal); 2^-8, 1 and 2^6 stay stock-gated.
TINY_STOCK_GATE = False
STOCK_DEFECT = ("stock defect, reported not gated (T3 decision before the run): Marlin's 2^-119 NVFP4 decode offset drives "
                "its accumulator subnormal at this input scale; probe receipt tests/out/tiny_activation_probe.json")
# Round 7 (T3 decisions after the round-6 reviews, pre-registered before any rerun; README "Round 7"):
#  1. Round 6's relaxed bit floor is DROPPED: the stock bit-identical gate is round 5's, exactly (stock A/A - BIT_MARGIN).
#     The models' own agreement with stock is recorded per case as REPORT-only data; it feeds no verdict.
#  2. The candidate is M0c, which reproduces stock's first rounding; its oracle (the M0c module's _reference) is an exact
#     model of what M0c computes. The box's INDEPENDENT reference (ref_* below: its own E2M1 table, E4M3 decode, BF16
#     rounding and stock-scale rounding; no module helper) must equal that module oracle bit for bit on every candidate
#     case, so a decoder or boundary error shared by the module's oracle and the kernel cannot pass as the reference.
STOCK_SUBNORMAL_ACC = 2.0 ** -7     # |acc| below this is subnormal at stock's 2^-119 scale (2^-126 = the BF16 normal minimum)
STOCK_SUB_QUANTUM = 2.0 ** -14      # stock's BF16 subnormal quantum 2^-133 in true units (x 2^119)
# Clock rules (round 6 (a), reviewed; round 7 (b)-(d), T3 decision 5). MEASURED on the rerun: numerics' P4 log was
# INVALID from 4 of 265 busy samples (0.4 s at 1935-1965 MHz, sw_power_cap at ~420 W); every other sample 1980 MHz.
#  (a) Correctness stages do not depend on clocks: their P4 logs are recorded and reported, not gated.
#  (b) Timing reads the SM clock and the clock-event reasons through NVML before and after every round. A read is on
#      clock only if its SM clock equals the EXPECTED SM clock read independently at stage start (the NVML applications
#      clock, else the NVML maximum SM clock; recorded with its source; neither readable -> INVALID) and it carries no
#      slowdown bit; the observed majority is reported, never the anchor, so a persistent cap is never on clock.
#  (c) A round is clean only when no off-clock read lies within CLOCK_WINDOW_S of it (2.5 x the 100 ms period at which
#      the box's P4 log resolved the dip: MEASURED 1935 -> 1965 -> 1965 -> 1965 -> 1980 MHz in consecutive samples).
#      Medians and paired ratios come from clean rounds (all rounds reported as a sensitivity check).
#  (d) Every serving T (SERVING_T) must be timed exactly once with >= max(CLEAN_MIN_ROUNDS, ceil(CLEAN_MIN_SHARE x
#      rounds)) clean rounds; a missing or duplicate bucket, any NVML init / read failure, or a short bucket makes the
#      stage INVALID (exit 3, the chain stops); the summary re-checks the same inventory and counts.
P4_GATES_CORRECTNESS_STAGES = False   # True restores round 5 (every clock log VALID or no QUALIFICATION PASS)
TIMING_CLOCK_RULE = "rounds"          # "p4" restores round 5 (the timing stage's P4 log must be VALID)
CLOCK_SLOW_BITS = {0x4: "sw_power_cap", 0x8: "hw_slowdown", 0x20: "sw_thermal", 0x40: "hw_thermal", 0x80: "hw_power_brake",
                   0x200: "board_limit", 0x400: "reliability"}   # the P4 slowdown set (p4_validity.py)
CLOCK_WINDOW_S = 0.25
CLEAN_MIN_SHARE = 0.5
CLEAN_MIN_ROUNDS = 20
CLOCK_SENSITIVITY_FLAG = 0.02        # |clean-round / all-round median paired ratio - 1| above this is flagged (MoE band)
SOAK_VS_SYNCED_MAX = 1e-3           # pre-registered: every queued output and every synced repeat vs the first synced
SOAK_ORACLE_MARGIN = 1.5            # pre-registered: queued vs oracle <= 1.5 x the self-test bound
WITNESS_MAX = 4                     # raw tensors persisted per failing run
NATIVES = ("gate_up_proj", "gate_up_proj_weight_scale", "gate_up_proj_weight_scale_2", "down_proj",
           "down_proj_weight_scale", "down_proj_weight_scale_2")
EXIT = {"PASS": 0, "REPORT": 0, "FAIL": 1, "INVALID": 3}   # anything else (CRASH): 4
# Round 9 (box script only; T3 after the round-8 reviews R-S r8 / R-K r8, both B-R8-1, Kimi B-R8-2; README "Round 9"):
#  1. MANDATORY arms: stock and the candidate (round 10 / 11: MANDATORY_ARMS, every candidate configuration and its A/A
#     arm; their durations and pairwise ratios are mandatory timing evidence). Before any timed or profiled replay, the
#     captured stock output must be a 2-D tensor shaped like the candidate's, every element finite, and within STOCK_CAPTURE (round 5's stock floors at a
#     perfect stock A/A, fixed now: the timing / nsys stages have no A/A arm) of BOTH the candidate's captured output and
#     the candidate's oracle: batch rel L2 from SMALL_T_ROWS rows on, every row at every T, the bit-identical share from
#     SMALL_T_ROWS rows on; below SMALL_T_ROWS the aggregates are pooled (2.). A stock failure is INVALID (exit 3), never
#     UNAVAILABLE. MEASURED basis (H200 r7 numerics, 420 non-tiny M0c stock-compared cases): stock vs M0c batch max 1.03e-3
#     (board@96 7.3e-4), row max 2.87e-3, bit-identical min 0.930 (board@96 0.961); stock vs the M0c oracle batch max
#     6.6e-4, row max 2.97e-3, bit-identical min 0.967. Timing REPORTs only with, at every serving T: finite positive
#     stock and candidate durations in EVERY round (never median-filtered), finite positive clean and all-round medians,
#     a finite positive candidate/stock paired ratio, and the mandatory gate evidence; the summary re-checks the same
#     from the JSON. Nsys REPORTs only with a non-empty report whose per-range kernel summary (nvtx_kern_sum) shows the
#     candidate's WGS kernel inside every candidate range and stock Marlin inside every stock range (and neither inside
#     the other's).
#  2. The module's small-T rule (_self_test: rows below _SMALL_T_ROWS within _ROW_TOL, ALL T = 1..7 rows pooled within
#     _POOLED_SMALL_TOL; from 8 rows batch AND row bounds) mirrored exactly before timing and nsys: every arm is captured
#     on the T = 1..7 serving inputs (28 rows, the timed T1 / T4 inputs included) and pooled. A pool failure makes the
#     candidate INVALID and a control UNAVAILABLE. MODULE_GATES is the box's mirror; each loaded module must match it.
#  4. Report only (Kimi's r8 risk note): every prepare records the module self-test's small-T row maxima and pooled value
#     next to the bounds (parsed from its summary; later layers run the module's short sweep, which has no small T).
STOCK_CAPTURE = {"batch": STOCK_FLOOR["batch"], "row": STOCK_FLOOR["row"], "bit": 1.0 - BIT_MARGIN}
MODULE_GATES = {"_SELFTEST_TOL": 1.2e-3, "_ROW_TOL": 5.2e-3, "_EXPERT_TOL": 2.8e-3, "_SMALL_T_ROWS": SMALL_T_ROWS,
                "_POOLED_SMALL_TOL": 1.0e-3}
SMALL_T_GATE_SIZES = tuple(range(1, SMALL_T_ROWS))   # 1..7: 28 rows, as the module's full sweep
NSYS_KERNELS = {CAND: "okc::moe_fused", "stock": "marlin_moe::Marlin"}   # MEASURED names: `void okc::moe_fused<(bool)0>
# (okc::Params)` (H200 nsys, h200/results/c7_ncu_clock) and `void sglang::device::marlin_moe::Marlin<...>` (local nsys)
NSYS_STATS = ("cuda_gpu_kern_sum", "nvtx_gpu_proj_sum", "nvtx_kern_sum")   # the launcher's `nsys stats` reports
# Round 10 (Sol B-R9-2): the nsys profile's planned T and replays, fixed here, independently of what a run records (box:
# the serving T at the stage's default replays; local: the launcher's reduced A_NSYS arguments, checked by a fixture)
NSYS_PLAN = {"box": {"T": SERVING_T, "reps": 30}, "local": {"T": (8,), "reps": 3}}
STUB_CU = r'''#include <torch/extension.h>
#include <vector>
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) { out.zero_(); }
void okc_set_pdl(int64_t on) {}
std::vector<int64_t> okc_attrs() { return {0}; }'''
CTX_PROBE = ("import ctypes\nlib = ctypes.CDLL('libcuda.so.1')\nlib.cuInit(0)\nn = ctypes.c_int()\n"
             "lib.cuDeviceGetCount(ctypes.byref(n))\nstates = []\nfor i in range(n.value):\n"
             "    dev, flags, active = ctypes.c_int(), ctypes.c_uint(), ctypes.c_int()\n"
             "    lib.cuDeviceGet(ctypes.byref(dev), i)\n"
             "    lib.cuDevicePrimaryCtxGetState(dev, ctypes.byref(flags), ctypes.byref(active))\n"
             "    states.append(active.value)\n"
             "print('MSFM_CTX ' + json.dumps(states), flush=True)\n")
log = logging.getLogger("m0_box")


# ---------------------------------------------------------------------------------------------- common
def md5(path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, default=str))
    tmp.replace(path)


def finite_le(x, limit) -> bool:
    """Fail-closed x <= limit: NaN and +-inf never pass."""
    return isinstance(x, (int, float)) and math.isfinite(x) and x <= limit


def finite_ge(x, limit) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x) and x >= limit


def worst(values) -> float:
    """max that propagates NaN (Python's max can drop it)."""
    out = -math.inf
    for v in values:
        if v != v:
            return math.nan
        out = max(out, v)
    return out


def box_hardware(name, cap) -> bool:
    """Round 10 (Sol B-R9-1): an SM90 device, or an H100 / H200 / GH200 by name, is box hardware."""
    try:
        c = tuple(int(x) for x in cap) if cap is not None else ()
    except (TypeError, ValueError):
        c = ()
    return c == (9, 0) or any(k in str(name or "") for k in BOX_GPU_NAMES)


def gpu_identity() -> list:
    """(name, capability) of every visible CUDA device; [] without one."""
    import torch

    if not torch.cuda.is_available():
        return []
    return [(torch.cuda.get_device_name(i), tuple(torch.cuda.get_device_capability(i))) for i in range(torch.cuda.device_count())]


_LOCAL_HW: list = []   # the cached local_hardware() verdict


def local_hardware() -> tuple:
    """Round 10 (Sol B-R9-1): (ok, why). Local plumbing mode needs at least one visible GPU and no box hardware among
    the visible GPUs: the mode follows the detected hardware, never the flag alone."""
    if not _LOCAL_HW:
        ids = gpu_identity()
        box = [f"{n} sm_{''.join(str(x) for x in c)}" for n, c in ids if box_hardware(n, c)]
        ok = bool(ids) and not box
        _LOCAL_HW.append((ok, f"non-box hardware {ids}" if ok else ("no visible GPU" if not ids else f"box hardware {box}")))
    return _LOCAL_HW[0]


def mode_gate(stage: str) -> None:
    """Round 10 (Sol B-R9-1): before a GPU stage does anything (no stage directory exists yet), exit 2 when local
    plumbing mode (M0_BOX_LOCAL=1) is requested on anything but verified non-box hardware, or the failure-injection
    hook is set outside local mode. Box mode itself is checked by env_check() (an SM90 H200, the pinned modules)."""
    why = None
    if LOCAL:
        ok, hw = local_hardware()
        if not ok:
            why = f"local plumbing mode (M0_BOX_LOCAL=1) on {hw}; the box runs without it"
    elif FORCE_SET:
        why = "M0_BOX_FORCE_FAIL is a local-preflight hook only"
    if why:
        print(f"M0QUAL {stage} REFUSED: {why}", file=sys.stderr, flush=True)
        raise SystemExit(2)


def require_local(what: str) -> None:
    """Round 10 (Sol B-R9-1): the WGS stub and the opened self-test bounds exist only in verified local plumbing mode;
    in box mode, or with the local flag on box hardware, reaching them raises (fail-closed)."""
    if not LOCAL:
        raise RuntimeError(f"[path] gate: {what} refused in box mode")
    ok, hw = local_hardware()
    if not ok:
        raise RuntimeError(f"[path] gate: {what} refused: local mode on {hw}")


def env_check() -> dict:
    import torch

    cap = torch.cuda.get_device_capability()
    info = {"device": torch.cuda.get_device_name(), "capability": list(cap), "torch": torch.__version__, "local": LOCAL,
            "module_md5": {v: md5(p) for v, p in ART.items()}, "utc": now()}
    if LOCAL and box_hardware(info["device"], cap):   # round 10 (Sol B-R9-1): independent of FORCE_FAIL
        raise SystemExit(f"M0_BOX_LOCAL=1 refused on box hardware {info['device']} sm_{''.join(str(x) for x in cap)}: the box "
                         f"runs without it")
    for v, p in ART.items():
        if info["module_md5"][v] != ART_MD5[v]:
            raise SystemExit(f"PIN MISMATCH {v}: {p} md5 {info['module_md5'][v]} != {ART_MD5[v]}")
    if not LOCAL and tuple(cap) != (9, 0):
        raise SystemExit(f"box stages need an SM90 H200, got {info['device']} sm_{cap}")
    if FORCE_FAIL and (not LOCAL or tuple(cap) == (9, 0)):
        raise SystemExit("M0_BOX_FORCE_FAIL is a local-preflight hook only")
    if any(name.endswith("muse_spark_fast_moe") for name in sys.modules):
        raise SystemExit("an sglang muse_spark_fast_moe module is already imported")
    spec = importlib.util.find_spec("sglang.srt.layers.moe.muse_spark_fast_moe")
    info["tree_module"] = spec.origin
    if md5(spec.origin) != ART_MD5[CAND]:
        raise SystemExit(f"PYTHONPATH tree does not carry the candidate ({CAND}) overlay: {spec.origin}")
    import sglang.srt.environ as senv
    info["sglang_environ"] = senv.__file__
    if not hasattr(senv.envs, "SGLANG_MUSE_SPARK_FAST_MOE_EAGER_DONE_A_SMALL_T"):
        raise SystemExit(f"{senv.__file__} lacks the overlay's Arm A switches")
    return info


def publish_config(**flags) -> dict:
    """The fast path refuses without a readable server config (one forward lane per device): publish one; the default
    flags are the judge's here (no two-batch / single-batch overlap, no PD multiplexing). `flags` are applied as
    resolved-config overrides, so ServerArgs validation of unrelated combinations stays out of the test."""
    from sglang.srt.runtime_context import SpawnRanks, get_context, get_disagg, get_exec, publish, reset_context
    from sglang.srt.server_args import ServerArgs

    reset_context()
    publish(ServerArgs(model_path="dummy"), role="test", ranks=SpawnRanks(world_rank=0, dp_rank=None))
    if flags:
        get_context().override("m0_box", **flags)
    ov = get_exec().overlap
    return {"enable_two_batch_overlap": ov.enable_two_batch_overlap,
            "enable_single_batch_overlap": ov.enable_single_batch_overlap, "enable_pdmux": get_disagg().enable_pdmux}


class LogCapture(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def stub_source(variant: str) -> Path:
    """LOCAL: a copy of the variant's module whose CUDA_SRC is a stub (same exports), so the real build path runs."""
    require_local("the WGS stub source")   # round 10
    text = ART[variant].read_text()
    head = "\nCUDA_SRC = r'''\n"
    i = text.index(head) + len(head)
    j = text.index("\n'''\n", i)
    d = Path(tempfile.gettempdir()) / f"m0qual_stub_{os.getpid()}"
    d.mkdir(exist_ok=True)
    p = d / f"msfm_stub_{variant}.py"
    p.write_text(text[:i] + STUB_CU + text[j:])
    return p


def module_gates_check(mod, variant: str) -> None:
    """Round 9: the module's self-test bounds must equal MODULE_GATES, the box's mirror of its small-T rule (fail-closed)."""
    got = {k: getattr(mod, k, None) for k in MODULE_GATES}
    if got != MODULE_GATES:
        raise RuntimeError(f"[path] gate: module {variant} self-test bounds {got} differ from the box's mirror {MODULE_GATES}")


def load_variant(variant: str, *, stub: bool = True):
    """Each variant's module under its own name (M0, M0b, M0c and M0d live in one process; their builds have distinct
    names, and each module has its own scratch set: _SHARED is per module)."""
    spec = importlib.util.spec_from_file_location(f"msfm_box_{variant}", ART[variant])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    module_gates_check(mod, variant)   # round 9: the box mirrors these bounds; checked before any local stub opens them
    cap = LogCapture()
    mod.logger.addHandler(cap)
    mod.logger.setLevel(logging.INFO)
    mod._box_log = cap
    if LOCAL and stub:
        stub_install(mod)
    return mod


def stub_install(mod) -> None:
    """Local plumbing run only: no SM90 check, no WGS build; okc_run copies x on rows with a local route, zero elsewhere
    (graph-capturable, finite, exact zeros without local routes); self-test bounds opened."""
    import torch

    require_local("the WGS stub")   # round 10: unreachable on the box

    class StubExt:
        def okc_run(self, w, scratch, x, ids, tw, out, lo, nloc, grid):
            loc = ((ids >= lo) & (ids < lo + nloc)).any(-1, keepdim=True)
            out.copy_(torch.where(loc, x, torch.zeros((), dtype=x.dtype, device=x.device)))

    stub = StubExt()
    mod._check_layer = lambda layer, gs: mod._check_shapes(layer, gs) or mod._check_ep(layer) or mod._check_norm(layer)
    mod._load_kernel = lambda defines, deadline: stub
    mod._ext = lambda defines=None: stub
    mod._SELFTEST_TOL = mod._ROW_TOL = mod._EXPERT_TOL = mod._POOLED_SMALL_TOL = 10.0
    mod._ORACLE_DTYPE = torch.float32  # the local card has slow FP64
    mod._FULL_SIZES = (1, 2, 8, 400)
    mod._LAYER_SIZES = (8,)
    mod._ISOLATION_SIZES = (32,)


def tol(mod, name: str) -> float:
    """The module's self-test bounds; LOCAL (stub kernel): no bound is meaningful (round 10: only in verified local
    plumbing mode; anywhere else opening them raises)."""
    if LOCAL:
        require_local("opened self-test bounds")
        return math.inf
    return getattr(mod, name)


def set_arm_a(mod, config: str) -> None:
    """Pin the per-process Arm A cache (main range, small-T range) directly; the env plumbing is covered by
    tests/image_check_m0.py."""
    mod._ARM_A.clear()
    mod._ARM_A.append(CONFIGS[config])


def expected_defines(mod, variant: str, *, config: str, prmt: bool, sc6: bool) -> tuple:
    def one(on):
        return (tuple(mod.MAIN_DEFINES) + (("-DOKC_PRMTSC=1",) if prmt else ()) + (("-DOKC_SC6W=1",) if sc6 else ())
                + (() if on else ("-DOKC_WGSDAI=0",)) + ((f"-DOKC_MRND={MRND[variant]}",) if MRND[variant] else ())
                + ((f"-DOKC_DET={DET[variant]}",) if DET.get(variant) else ()))
    return tuple(one(on) for on in CONFIGS[config])


# ---------------------------------------------------------------------------------------------- layers and inputs
def board_module():
    sys.path.insert(0, str(REPO / "problems/moe_w4a16"))
    import reference
    return reference


_BASE = {}


def base_weights(weights_seed=None):
    """The MoE board's synthetic NVFP4 weights for 32 local experts (no real-weight shard exists on any machine:
    serving/REAL_WEIGHTS_2026-10-27.md range-read them and kept reductions only). Another seed = another layer."""
    import torch

    ref = board_module()
    seed = ref.WEIGHTS_SEED if weights_seed is None else weights_seed
    if seed not in _BASE:
        full = ref.generate_weights(seed, device="cuda")
        _BASE[seed] = {k: (v[:32].clone() if v.dim() and v.shape[0] == 256 else v.clone()) for k, v in full.items()}
        del full
        torch.cuda.empty_cache()
    return _BASE[seed]


def remap_bytes(sf, lo: int, hi: int):
    import torch

    b = sf.contiguous().view(torch.uint8).to(torch.int32)
    bmin, bmax = int(b.min()), int(b.max())
    nb = lo + (b - bmin) * (hi - lo) // max(1, bmax - bmin)
    return nb.to(torch.uint8).view(torch.float8_e4m3fn).contiguous()


def set_byte(sf, value: int):
    out = sf.clone()
    out.view(dtype=__import__("torch").uint8).view(-1)[12345] = value
    return out


def layer_weights(kind: str, seed: int = 7, weights_seed=None) -> dict:
    """board: the board's scales; early / late: scale bytes on the measured L2 / L59 ranges (0x5a-0x7e / 0x44-0x7e) and
    gate/up global-scale ratios ~1 / 0.45..7.08; plain: one byte 0x3f (SC6-ineligible -> plain PRMT build); lut: one
    byte 0x05 (subnormal e4m3 -> non-PRMT, in-kernel LUT build). Real weights are all PRMT + SC6 (REAL_WEIGHTS scan)."""
    import torch

    w = dict(base_weights(weights_seed))
    g = torch.Generator(device="cpu").manual_seed(seed)
    lo_r, hi_r = (0.9, 1.1) if kind == "early" else (0.45, 7.08)
    spread = torch.exp(torch.empty(32).uniform_(math.log(0.5), math.log(2.0), generator=g)).cuda()
    ratio = torch.exp(torch.empty(32).uniform_(math.log(lo_r), math.log(hi_r), generator=g)).cuda()
    gate = w["w13_gs"].float() * spread
    w["w13_gs2"] = torch.stack((gate, gate * ratio), 1).contiguous()
    w["w2_gs"] = w["w2_gs"].float().contiguous()
    if kind == "early":
        w["w13_sf"], w["w2_sf"] = remap_bytes(w["w13_sf"], 0x5A, 0x7E), remap_bytes(w["w2_sf"], 0x4F, 0x7E)
    elif kind == "late":
        w["w13_sf"], w["w2_sf"] = remap_bytes(w["w13_sf"], 0x48, 0x7E), remap_bytes(w["w2_sf"], 0x44, 0x7E)
    elif kind == "plain":
        w["w2_sf"] = set_byte(w["w2_sf"], 0x3F)
    elif kind == "lut":
        w["w2_sf"] = set_byte(w["w2_sf"], 0x05)
    return w


def make_layer(w: dict, offset: int, norm, *, clone: bool = False):
    """The attributes MuseSpark1xFp4Experts exposes to the hook, in the checkpoint layout (as tests/image_check_m0.py)."""
    import torch

    class _Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            P = lambda t: torch.nn.Parameter((t.clone() if clone else t).contiguous(), requires_grad=False)  # noqa: E731
            self.gate_up_proj = P(w["w13"])
            self.gate_up_proj_weight_scale = P(w["w13_sf"])
            self.gate_up_proj_weight_scale_2 = P(w["w13_gs2"])
            self.down_proj = P(w["w2"])
            self.down_proj_weight_scale = P(w["w2_sf"])
            self.down_proj_weight_scale_2 = P(w["w2_gs"])
            self.moe_runner_config = types.SimpleNamespace(is_gated=True)
            self.quant_config = types.SimpleNamespace(group_size=16)
            self.expert_tp = False
            self.num_local_experts, self.hidden_size, self.intermediate_size_per_partition, self.top_k = 32, 4096, 4096, 8
            self.num_experts = 32
            self.params_dtype = torch.bfloat16
            self.local_expert_offset = offset
            self.global_num_experts = N_GLOBAL
            emap = torch.full((N_GLOBAL,), -1, dtype=torch.int32)
            emap[offset:offset + 32] = torch.arange(32, dtype=torch.int32)
            self.register_buffer("_expert_map", emap.cuda(), persistent=False)
            self.post_expert_norm = norm

    return _Layer()


def make_norm(w_raw, eps: float = 1e-8):
    import torch
    from sglang.srt.layers.muse_spark_layers import MuseSpark1xRMSNormWithInputScale

    n = MuseSpark1xRMSNormWithInputScale(4096, eps=eps, has_weight=True, is_post_norm=True, zero_centered_gamma=True,
                                         post_norm_gain_center_type="one", residual_id=2 * 59 + 2).cuda()
    with torch.no_grad():
        n.weight.copy_(w_raw.to(n.weight.dtype))
    n.precompute_effective_weight()
    return n


def marlin_stock(w, eff_bf16, offset):
    """Stock SGLang Marlin + the Triton finalize on the same experts (the path FastMoe replaces); each call prepares
    its own Marlin copy."""
    import torch
    from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
        fused_post_expert_norm_weighted_sum)
    from sglang.srt.layers.muse_spark_fp4_moe import MuseSpark1xFp4Experts
    from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin

    class _Norm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.eps = 1e-8

        def _get_effective_weight(self):
            return eff_bf16

    m = make_layer(w, offset, _Norm(), clone=True)
    for alias, native in (("w13_weight", "gate_up_proj"), ("w2_weight", "down_proj"), ("w13_weight_scale", "gate_up_proj_weight_scale"),
                          ("w2_weight_scale", "down_proj_weight_scale"), ("w2_weight_scale_2", "down_proj_weight_scale_2")):
        setattr(m, alias, getattr(m, native))
    m.w13_weight_scale_2 = torch.nn.Parameter(w["w13_gs2"][:, 0].contiguous(), requires_grad=False)  # modelopt's collapse
    prepare_moe_nvfp4_layer_for_marlin(m)

    def run(x, ids, tw):
        outs, local_ids = MuseSpark1xFp4Experts._marlin_expert_outputs(m, x, tw, ids)
        return fused_post_expert_norm_weighted_sum(outs, tw, norm_weight=eff_bf16, eps=1e-8, weight_first=True,
                                                   slot_expert_ids=local_ids)
    return run


def serving_input(t: int, offset: int, seed: int, dist: str = "normal"):
    """The MoE board's EP8 routing (global ids, busiest 32-expert range at 0..31) rotated so the busy range is
    [offset, offset + 32): T tokens, top-8, BF16 x."""
    import torch

    d = board_module().generate_input(t, "ep8", seed=seed, dist=dist, device="cuda")
    ids = ((d["topk_ids"].to(torch.int64) + offset) % N_GLOBAL).to(torch.int32).contiguous()
    return d["hidden_states"].contiguous(), ids, d["topk_weights"].float().contiguous()


def no_local_input(t: int, offset: int, seed: int):
    x, ids, tw = serving_input(t, offset, seed)
    local = (ids >= offset) & (ids < offset + 32)
    return x, ((ids + 32) % N_GLOBAL).where(local, ids).to(ids.dtype).contiguous(), tw


def _non_local(t: int, offset: int, k: int, seed: int):
    """[t, k] distinct experts per row outside [offset, offset + 32)."""
    import torch

    gen = torch.Generator(device="cuda").manual_seed(seed)
    others = torch.cat((torch.arange(0, offset, device="cuda"), torch.arange(offset + 32, N_GLOBAL, device="cuda")))
    pick = torch.rand((t, others.numel()), generator=gen, device="cuda").argsort(dim=1)[:, :k]
    return others[pick]


def hot_input(t: int, offset: int, seed: int):
    """Every token routes local expert offset + 3 (one expert with T tokens: split jobs above 64) plus 7 non-local."""
    import torch

    x, _, tw = serving_input(t, offset, seed)
    ids = torch.cat((torch.full((t, 1), offset + 3, device="cuda"), _non_local(t, offset, 7, seed)), 1)
    return x, ids.to(torch.int32).contiguous(), tw


def one_local_input(t: int, offset: int, seed: int):
    """Exactly one local route per token (a random local expert, a random slot), seven non-local."""
    import torch

    x, _, tw = serving_input(t, offset, seed)
    gen = torch.Generator(device="cuda").manual_seed(seed + 5)
    ids = _non_local(t, offset, 8, seed)
    slot = torch.randint(0, 8, (t,), generator=gen, device="cuda")
    ids[torch.arange(t, device="cuda"), slot] = offset + torch.randint(0, 32, (t,), generator=gen, device="cuda")
    return x, ids.to(torch.int32).contiguous(), tw


def uniform_input(t: int, offset: int, seed: int):
    """Top-8 uniformly over all 256 experts: about one local route per token, some tokens none."""
    import torch

    x, _, tw = serving_input(t, offset, seed)
    gen = torch.Generator(device="cuda").manual_seed(seed + 9)
    ids = torch.rand((t, N_GLOBAL), generator=gen, device="cuda").argsort(dim=1)[:, :8]
    return x, ids.to(torch.int32).contiguous(), tw


def rel(a, b) -> float:
    """rel L2 of a vs b; NaN anywhere propagates (fail-closed callers)."""
    d = float(b.double().norm())
    e = float((a.double() - b.double()).norm())
    return e / d if d > 0 else e


def bits_identical(a, b) -> bool:
    """Round 13: the two tensors are equal bit for bit (same shape and dtype, every element's bit pattern; -0 != +0, a NaN
    never equals anything): the candidate's determinism gates."""
    import torch

    if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)) or a.shape != b.shape or a.dtype != b.dtype:
        return False
    if bool(torch.isnan(a.float()).any()) or bool(torch.isnan(b.float()).any()):
        return False
    ia = a.contiguous().view(torch.uint8)
    ib = b.contiguous().view(torch.uint8)
    return bool(torch.equal(ia, ib))


def bits_differing(a, b) -> int:
    """Round 13: how many elements differ bit for bit (shape / dtype mismatch: every element; NaN counts as differing)."""
    import torch

    if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)) or a.shape != b.shape or a.dtype != b.dtype:
        return int(max(getattr(a, "numel", lambda: 1)(), getattr(b, "numel", lambda: 1)()))
    w = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    diff = a.contiguous().view(w) != b.contiguous().view(w)
    nan = torch.isnan(a.float()) | torch.isnan(b.float())
    return int((diff | nan).sum())


def bit_equal(a, b) -> float:
    """Share of bit-identical BF16 elements; NaN (fails every gate) unless both are nonempty BF16 of one shape."""
    import torch
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16 or a.shape != b.shape or a.numel() == 0:
        return math.nan
    return float((a.view(torch.int16) == b.view(torch.int16)).float().mean())


def max_abs(a, b) -> float:
    return float((a.double() - b.double()).abs().max()) if a.numel() else 0.0


def row_rel(a, b):
    """Per-row rel L2 (rows whose reference is zero must be exactly zero: inf otherwise); NaN propagates."""
    import torch

    d = (a.double() - b.double()).norm(dim=1)
    n = b.double().norm(dim=1)
    return torch.where(n > 0, d / n.clamp_min(1e-300), torch.where(d > 0, torch.full_like(d, math.inf), d))


def expert_rel(a, b, blocks: int = 32) -> list:
    r = a.shape[0] // blocks
    return [rel(a[e * r:(e + 1) * r], b[e * r:(e + 1) * r]) for e in range(blocks)]


def oracle(mod, layer, fast, x, ids, tw):
    gs13, gs2 = fast.weights[2], fast.weights[5]
    eff = 1.0 + fast.weights[7].float()
    return mod._reference(layer, x, ids, tw, gs13, gs2, eff, fast.local_start)


# ---------------------------------------------------------------------------------------------- independent reference
# Round 7 (T3 decision 3, R-S B-R6-1): the box's own arithmetic reference. It shares no helper with any candidate
# module: its own E2M1 table and nibble order, its own E4M3 decode, its own BF16 round-to-nearest-even, its own
# stock-scale first rounding, and stock's global scales / norm gain read from the checkpoint-layout tensors and the
# norm module. It mirrors the oracle's operation order (FP64 GEMMs on torch, SiLU, the weight-first post-expert norm,
# a per-expert index_add in torch.unique order), so on a correct module it equals the module oracle bit for bit.
REF_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def ref_e4m3(sf):
    """E4M3FN bytes -> FP64 by the format's definition (bias 7; e == 0 subnormal m x 2^-9; 0x7F / 0xFF NaN)."""
    import torch

    b = sf.contiguous().view(torch.uint8).to(torch.int64)
    sign, e, m = (b >> 7) & 1, (b >> 3) & 15, b & 7
    mag = torch.where(e == 0, m.double() * 2.0 ** -9, (1.0 + m.double() / 8.0) * torch.pow(2.0, (e - 7).double()))
    mag = torch.where((e == 15) & (m == 7), torch.full_like(mag, math.nan), mag)
    return torch.where(sign == 1, -mag, mag)


def ref_dequant(codes, sf, dt):
    """codes uint8 [R, K/2] (two E2M1 codes per byte, low nibble = the even element), sf E4M3 [R, K/16] -> [R, K] in dt,
    block scales applied, no global scale. Every product is exact in FP32 and FP64."""
    import torch

    c = codes.to(torch.int64)
    table = torch.tensor(REF_E2M1, dtype=torch.float64, device=codes.device)

    def val(n):
        return torch.where(n >= 8, -table[n & 7], table[n & 7])
    v = torch.stack((val(c & 15), val(c >> 4)), -1).reshape(codes.shape[0], -1)
    return (v * ref_e4m3(sf).repeat_interleave(16, dim=1)).to(dt)


def ref_bf16(t):
    """t -> FP32 (IEEE nearest) -> BF16 by integer round-to-nearest-even on the FP32 bits -> back to t's dtype."""
    import torch

    u = t.to(torch.float32).contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    r = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    r = torch.where(r >= 2 ** 31, r - 2 ** 32, r).to(torch.int32)
    return r.view(torch.float32).to(t.dtype)


def ref_stock_first(acc):
    """Stock Marlin's FIRST rounding of a completed GEMM accumulator (true units): write() rounds acc x 2^-119 to BF16, so
    below |acc| = 2^-7 it is round-half-even on the 2^-14 grid (BF16 subnormals there; the sign of zero kept), elsewhere
    the ordinary BF16 rounding. Own floor-based rounding (not torch.round)."""
    import torch

    q = acc / STOCK_SUB_QUANTUM
    f = torch.floor(q)
    d = q - f
    r = torch.where(d > 0.5, f + 1, torch.where(d < 0.5, f, f + torch.remainder(f, 2.0)))
    r = torch.copysign(r, q)
    return torch.where(acc.abs() < STOCK_SUBNORMAL_ACC, r * STOCK_SUB_QUANTUM, ref_bf16(acc))


def ref_global_scales(layer):
    """Stock's BF16 global scales: the gate column of the [E, 2] gate/up scale_2 (stock's collapse), and the down one."""
    s13 = layer.gate_up_proj_weight_scale_2
    s13 = s13[:, 0] if s13.dim() == 2 else s13
    return ref_bf16(s13.double()), ref_bf16(layer.down_proj_weight_scale_2.double())


def ref_reference(layer, eff_bf16, x, ids, tw, lo, dt, *, stock_first: bool, counts=None):
    """The box's independent reference output (BF16) for one EP rank's 32 local experts. stock_first: the stock-scale
    first rounding (M0c's semantics), else the full-scale one (M0b's). counts: per GEMM [outputs below 2^-7, outputs]."""
    import torch

    gs13, gs2 = ref_global_scales(layer)
    out = torch.zeros((x.shape[0], 4096), dtype=dt, device=x.device)
    xd, effd = x.to(dt), eff_bf16.to(dt)

    def gemm(a, codes, sf, gs, tag):
        acc = a @ ref_dequant(codes, sf, dt).T
        if counts is not None:
            counts[tag][0] += int((acc.abs() < STOCK_SUBNORMAL_ACC).sum())
            counts[tag][1] += acc.numel()
        first = ref_stock_first(acc) if stock_first else ref_bf16(acc)
        return ref_bf16(first * gs.to(dt))

    for e in torch.unique(ids).tolist():
        if not lo <= e < lo + 32:
            continue
        le = e - lo
        tok, slot = (ids == e).nonzero(as_tuple=True)
        h = gemm(xd[tok], layer.gate_up_proj[le], layer.gate_up_proj_weight_scale[le], gs13[le], "gemm1")
        gate, up = h[:, :4096], h[:, 4096:]
        a = ref_bf16(gate / (1.0 + torch.exp(-gate)) * up)
        y = gemm(a, layer.down_proj[le], layer.down_proj_weight_scale[le], gs2[le], "gemm2")
        z = y * effd
        z = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + 1e-8)
        out.index_add_(0, tok, z * tw[tok, slot].to(dt).unsqueeze(1))
    return ref_bf16(out).to(torch.bfloat16)


def ref_models(layer, eff_bf16, x, ids, tw, lo, dt) -> dict:
    """Both independent models on one input: exact (full-scale first rounding) and stock-scale, plus the per-GEMM share
    of completed outputs below 2^-7 (the outputs stock rounds on its subnormal grid)."""
    counts = {"gemm1": [0, 0], "gemm2": [0, 0]}
    exact = ref_reference(layer, eff_bf16, x, ids, tw, lo, dt, stock_first=False, counts=counts)
    stock = ref_reference(layer, eff_bf16, x, ids, tw, lo, dt, stock_first=True)
    return {"exact": exact, "stock_scale": stock, "sub_share": {k: (n / d if d else 0.0) for k, (n, d) in counts.items()}}


def prepare(mod, variant, layer, *, config, kind):
    """prepare_layer = the load-time path incl. the self-test; then the [path] gate on the builds it chose."""
    import torch

    set_arm_a(mod, config)
    n0 = len(mod._box_log.lines)
    t0 = time.perf_counter()
    fast = mod.prepare_layer(layer, group_size=16)
    torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    lines = mod._box_log.lines[n0:]
    rec = {"variant": variant, "config": config, "kind": kind, "seconds": round(sec, 3), "log": lines[-3:]}
    if fast is None:
        rec["path"] = "STOCK (prepare_layer returned None)"
        rec["path_ok"] = False
        return None, rec
    s13, s2 = layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale
    prmt = bool(mod.PRMT_SCALES and mod._scales_prmt_exact(s13, s2))
    sc6 = bool(prmt and mod.SC6_WGS and mod._sc6_ok(s13, s2))
    want = expected_defines(mod, variant, config=config, prmt=prmt, sc6=sc6)
    rec.update(prmt=prmt, sc6=sc6, defines=[list(d) for d in fast.defines], path_ok=tuple(fast.defines) == want,
               selftest=next((ln.split("self-test ", 1)[1] for ln in reversed(lines) if "self-test " in ln), None))
    rec["small_t"] = small_t_margin(rec["selftest"])   # round 9, report only
    return fast, rec


def small_t_margin(selftest) -> dict:
    """Round 9 (report only, Kimi's r8 risk note): the module self-test's small-T evidence parsed from its summary
    (`T1:r1.0e-03 ... T7:r... T<8x28:6.1e-04`: the worst row of each T < 8 batch and the pooled aggregate, printed to two
    significant digits) next to the MODULE_GATES bounds; headroom = bound / value. Only the first prepare per (device,
    defines) runs the module's full sweep; later ones run the short sweep without small T (recorded as not run)."""
    rows, pooled = {}, None
    for tok in (selftest or "").split():
        m = re.fullmatch(r"T(\d+):r([0-9.eE+-]+)", tok)
        if m:
            rows[int(m.group(1))] = float(m.group(2))
            continue
        m = re.fullmatch(r"T<(\d+)x(\d+):([0-9.eE+-]+)", tok)
        if m:
            pooled = (int(m.group(2)), float(m.group(3)))
    if not rows and pooled is None:
        return {"ran": False, "note": "no small-T batch in this self-test (the module's short sweep)" if selftest else "no self-test"}
    row_tol, pooled_tol = MODULE_GATES["_ROW_TOL"], MODULE_GATES["_POOLED_SMALL_TOL"]
    worst_t = max(rows, key=lambda k: rows[k] if rows[k] == rows[k] else math.inf) if rows else None
    head = (lambda tolv, v: round(tolv / v, 2) if isinstance(v, float) and v > 0 and math.isfinite(v) else None)
    rec = {"ran": True, "rows": {str(k): v for k, v in sorted(rows.items())}, "row_max": rows.get(worst_t), "row_max_T": worst_t,
           "row_tol": row_tol, "row_headroom": head(row_tol, rows.get(worst_t)), "pooled": pooled[1] if pooled else None,
           "pooled_rows": pooled[0] if pooled else None, "pooled_tol": pooled_tol,
           "pooled_headroom": head(pooled_tol, pooled[1]) if pooled else None}
    return rec


def capture(fn, sx, sids, stw, stream=None):
    import torch

    stream = stream or torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn(sx, sids, stw)
        fn(sx, sids, stw)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        y = fn(sx, sids, stw)
    g.replay()
    torch.cuda.synchronize()
    return g, y


def pct(v, q):
    s = sorted(v)
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def quantiles(values) -> dict:
    v = [float(x) for x in values]
    if not v:
        return {}
    if any(x != x for x in v):
        return {"nan": True}
    return {"p50": pct(v, 0.5), "p90": pct(v, 0.9), "p99": pct(v, 0.99), "max": max(v), "n": len(v)}


def mem_gib() -> dict:
    import torch

    free, total = torch.cuda.mem_get_info()
    return {"allocated": round(torch.cuda.memory_allocated() / 2**30, 3), "reserved": round(torch.cuda.memory_reserved() / 2**30, 3),
            "max_allocated": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            "max_reserved": round(torch.cuda.max_memory_reserved() / 2**30, 3), "device_used": round((total - free) / 2**30, 3)}


def save_witness(out: Path, name: str, **tensors) -> str:
    """Persist the raw tensors of one failing occurrence (CPU copies) next to the stage JSON."""
    import torch

    path = out / f"witness_{name}.pt"
    torch.save({k: (v.detach().cpu() if hasattr(v, "detach") else v) for k, v in tensors.items()}, path)
    return path.name


# ---------------------------------------------------------------------------------------------- stage 1: build
RANK_SRC = r'''
import importlib.util, json, subprocess as _sp, sys, time
t0 = time.monotonic()
spec = importlib.util.spec_from_file_location("msfm_rank_" + sys.argv[2], sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
class _P(_sp.Popen):  # round 6: a failed build child's COMPLETE output goes to this rank's output (kept by the box)
    def communicate(self, *a, **k):
        out, err = super().communicate(*a, **k)
        if self.returncode:
            sys.stdout.write("RANK_CHILD_OUTPUT_BEGIN\n" + (out or b"").decode(errors="replace") + "\nRANK_CHILD_OUTPUT_END\n")
        return out, err
class _S:
    Popen = _P
    def __getattr__(self, n):
        return getattr(_sp, n)
m.subprocess = _S()
rec = {"rank": int(sys.argv[2]), "builds": []}
for d in json.loads(sys.argv[3]):
    t = time.monotonic()
    name, path = m._child_build(tuple(d), m._BUILD_TIMEOUT_S)
    t1 = time.monotonic()
    m._import_built(name, path)
    rec["builds"].append({"child_s": round(t1 - t, 2), "import_s": round(time.monotonic() - t1, 3), "name": name})
rec["wall_s"] = round(time.monotonic() - t0, 2)
print("RANK " + json.dumps(rec), flush=True)
'''


def builder(variant: str):
    """The module whose child builds stage 1 times: the artifact on the box; LOCAL, a stub-CUDA copy of it, so the
    real child build / flock / import path runs."""
    if not LOCAL:
        return load_variant(variant, stub=False)
    spec = importlib.util.spec_from_file_location(f"msfm_stubbuild_{variant}", stub_source(variant))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ChildOutputs:
    """Round 6 (Kimi R5-N3): installed as a module's `subprocess` for stage 1, it records the COMPLETE output of the
    module's own build children (keyed by their defines), so a failed build keeps its original compiler log without a
    second, budget-eating build. Every attribute but Popen is the real subprocess module's."""

    def __init__(self):
        import threading

        self.lock, self.by_defines, self.children = threading.Lock(), {}, 0
        rec = self

        class Popen(subprocess.Popen):
            def __init__(inner, *a, **k):
                super().__init__(*a, **k)
                with rec.lock:
                    rec.children += 1

            def communicate(inner, *a, **k):
                key = tuple(str(s) for s in inner.args[4:])  # [python, -c, _CHILD_SRC, module file, *defines]
                try:
                    out, err = super().communicate(*a, **k)
                except subprocess.TimeoutExpired as exc:
                    with rec.lock:
                        rec.by_defines[key] = b"(timed out; output so far)\n" + (exc.output or b"")
                    raise
                with rec.lock:
                    rec.by_defines[key] = out or b""
                return out, err
        self.Popen = Popen

    def __getattr__(self, name):
        return getattr(subprocess, name)


def full_build_log(mod, defines, out: Path, tag: str, exc) -> str:
    """A failed build's COMPLETE compiler output, as its own build child printed it (recorded by ChildOutputs); no
    rebuild. Without a record (the build never started, or no recorder) the error message alone is kept."""
    rec = getattr(mod, "subprocess", None)
    raw = rec.by_defines.get(tuple(str(d) for d in defines)) if isinstance(rec, ChildOutputs) else None
    text = (f"error: {type(exc).__name__}: {exc}\n--- the build child's complete output (stdout + stderr) ---\n"
            + (raw.decode(errors="replace") if raw is not None else "(no recorded child output)\n"))
    path = out / f"build_fail_{tag}.log"
    path.write_text(text)
    return path.name


def timed_child_build(mod, defines, out: Path, tag: str) -> dict:
    t = time.monotonic()
    try:
        name, _ = mod._child_build(tuple(defines), mod._BUILD_TIMEOUT_S)
        return {"defines": list(defines), "ok": True, "child_s": round(time.monotonic() - t, 2), "name": name}
    except Exception as exc:  # noqa: BLE001
        return {"defines": list(defines), "ok": False, "child_s": round(time.monotonic() - t, 2), "error": f"{type(exc).__name__}: {exc}",
                "full_log": full_build_log(mod, defines, out, tag, exc)}


EXTRA_BUILDS = 4 + 2 * len(CONTROLS)   # round 13: the candidate's plain / LUT pairs + each control's default pair (10)


def stage_build(args, out: Path) -> dict:
    import torch

    res = {"stage": "build", "env": env_check(), "server_flags": publish_config(), "prepares": [], "forwards": [],
           "torch_extensions_dir": os.environ.get("TORCH_EXTENSIONS_DIR")}
    builders = {v: builder(v) for v in VARIANTS}
    for b in builders.values():
        b.subprocess = ChildOutputs()  # round 6: failed builds keep their original child's complete output
    w = layer_weights("board")
    prmt = bool(builders[CAND]._scales_prmt_exact(w["w13_sf"], w["w2_sf"]))
    sc6 = bool(prmt and builders[CAND]._sc6_ok(w["w13_sf"], w["w2_sf"]))
    first = expected_defines(builders[CAND], CAND, config="default", prmt=prmt, sc6=sc6)
    # a. 8 "ranks" start together on the default first-layer builds (main Arm A on, small-T off): one compiles, the
    #    others' build children wait on torch's build lock; every rank must end with both libraries imported
    path = str(builders[CAND].__file__)
    t0 = time.monotonic()
    procs = [subprocess.Popen([sys.executable, "-c", RANK_SRC, path, str(r), json.dumps([list(d) for d in first])],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for r in range(args.ranks)]
    res["ranks"] = []
    for r_i, p in enumerate(procs):
        text, _ = p.communicate(timeout=args.rank_timeout)
        line = next((ln for ln in text.splitlines() if ln.startswith("RANK ")), None)
        if line:
            res["ranks"].append(json.loads(line[5:]))
        else:  # keep the rank's complete output (incl. the full compiler log), not only its tail
            (out / f"rank_{r_i}_fail.log").write_text(text)
            res["ranks"].append({"rc": p.returncode, "tail": text[-600:], "full_log": f"rank_{r_i}_fail.log"})
    res["ranks_wall_s"] = round(time.monotonic() - t0, 2)
    print(f"BUILD ranks: {sum(1 for r in res['ranks'] if 'wall_s' in r)}/{args.ranks} imported both default builds in "
          f"{res['ranks_wall_s']}s; per-rank wall {[r.get('wall_s') for r in res['ranks']]}", flush=True)
    # b. the build child's CUDA primary contexts after its import (R-S risk 1: a context on device 0)
    r = subprocess.run([sys.executable, "-c", builders[CAND]._CHILD_SRC + CTX_PROBE, path, *first[0]], capture_output=True,
                       text=True, timeout=600)
    ctx = [ln for ln in r.stdout.splitlines() if ln.startswith("MSFM_CTX ")]
    res["child_primary_ctx"] = json.loads(ctx[0][9:]) if ctx else f"probe rc {r.returncode}: {r.stdout[-300:]}"
    print(f"BUILD child primary context active per device: {res['child_primary_ctx']}", flush=True)
    # c. every other build used later, in parallel (distinct libraries, no shared lock): the candidate's plain / LUT
    #    pairs and the controls' default pairs (round 13: + M0c's)
    rest = []
    for variant, layouts in ((CAND, ((True, False), (False, False))),) + tuple((v, ((prmt, sc6),)) for v in CONTROLS):
        for p_, s_ in layouts:
            for d in expected_defines(builders[variant], variant, config="default", prmt=p_, sc6=s_):
                if (variant, d) not in rest:
                    rest.append((variant, d))
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=min(len(rest), args.build_workers)) as ex:
        futures = [ex.submit(timed_child_build, builders[v], d, out, f"{v}_{i}") for i, (v, d) in enumerate(rest)]
        res["extra_builds"] = [dict(f.result(), variant=v) for (v, _), f in zip(rest, futures)]
    res["extra_wall_s"] = round(time.monotonic() - t0, 2)
    print(f"BUILD {len(rest)} more builds in parallel: {res['extra_wall_s']}s, "
          f"{[(b['variant'], b['child_s'], b['ok']) for b in res['extra_builds']]}", flush=True)
    # d. every build loads through prepare_layer and runs (path gate, finite forwards); round 7: the candidate's three
    #    prepares gate, the controls' are reported
    norm = make_norm(w["post_norm_w"])
    for variant, kind in ((CAND, "board"), (CAND, "plain"), (CAND, "lut")) + tuple((v, "board") for v in CONTROLS):
        mod = load_variant(variant)
        layer = make_layer(w if kind == "board" else layer_weights(kind), 96, norm)
        fast, rec = prepare(mod, variant, layer, config="default", kind=kind)
        res["prepares"].append(rec)
        print(f"BUILD prepare {variant} {kind}: {rec.get('path', 'fast')} {rec['seconds']}s path_ok={rec['path_ok']} "
              f"self-test {rec.get('selftest')}", flush=True)
        if fast is not None:
            for t in (1,) + SERVING_T + (385,):
                y = mod._run(fast, *serving_input(t, 96, 11 + t))
                torch.cuda.synchronize()
                res["forwards"].append({"variant": variant, "kind": kind, "T": t, "finite": bool(torch.isfinite(y.float()).all())})
        del fast, layer
        torch.cuda.empty_cache()
    eff = norm._get_effective_weight().detach().to(torch.bfloat16)
    t0 = time.perf_counter()
    stock = marlin_stock(w, eff, 96)
    torch.cuda.synchronize()
    res["stock_prepare_s"] = round(time.perf_counter() - t0, 2)
    res["stock_calls"] = []  # first call per T (JIT / autotune on a cold cache) vs an immediate second call
    for t in (1, 4) + SERVING_T + (385, 1024):
        x, ids, tw = serving_input(t, 96, 5 + t)
        times = []
        for _ in range(2):
            t1 = time.perf_counter()
            stock(x, ids, tw)
            torch.cuda.synchronize()
            times.append(round(time.perf_counter() - t1, 3))
        res["stock_calls"].append({"T": t, "first_s": times[0], "second_s": times[1]})
    res["stock_first_calls_s"] = round(time.perf_counter() - t0, 2)
    print(f"BUILD stock: prepare {res['stock_prepare_s']}s; first / second call per T "
          f"{[(c['T'], c['first_s'], c['second_s']) for c in res['stock_calls']]}", flush=True)
    cand_prep = [r for r in res["prepares"] if r["variant"] == CAND]
    cand_fwd = [f for f in res["forwards"] if f["variant"] == CAND]
    ok = (len(res["ranks"]) == args.ranks and all(len(r.get("builds", ())) == 2 for r in res["ranks"])
          and len(res["extra_builds"]) == EXTRA_BUILDS and all(b["ok"] for b in res["extra_builds"]) and len(cand_prep) == 3
          and all(r["path_ok"] for r in cand_prep) and len(cand_fwd) == 3 * 6 and all(f["finite"] for f in res["forwards"]))
    res["controls_prepared"] = {f"{r['variant']}/{r['kind']}": r["path_ok"] for r in res["prepares"] if r["variant"] != CAND}
    res["verdict"] = "PASS" if ok else "FAIL"
    return res


# ---------------------------------------------------------------------------------------------- stage 2: numerics
def scaled_input(lo: int, log2_scale):
    x, ids, tw = serving_input(32, lo, 77)
    return (x * 0 if log2_scale is None else x * 2.0 ** log2_scale), ids, tw


def case_specs(sizes, *, full: bool) -> list:
    """(name, class, maker(mod, lo)) for one numerics run: the single source of both the generated cases and the expected
    inventory. Classes: std (gated), iso (also per expert), zeros (also exact zeros), tiny (oracle-gated; stock reported)."""
    specs = [(f"T{t}", "std", lambda mod, lo, t=t: serving_input(t, lo, 100 + t)) for t in sizes]
    specs += [(f"iso{t}", "iso", lambda mod, lo, t=t: mod._isolation(t, N_GLOBAL, lo, 7000 + t, "cuda")) for t in (32, 128)]
    specs += [("nolocal8", "zeros", lambda mod, lo: no_local_input(8, lo, 3))]
    if full:
        specs += [(f"T{t}skew", "std", lambda mod, lo, t=t: serving_input(t, lo, 200 + t, "skewed")) for t in SKEW_T]
        specs += [("nolocal256", "zeros", lambda mod, lo: no_local_input(256, lo, 4))]
        specs += [(f"hot{t}", "std", lambda mod, lo, t=t: hot_input(t, lo, 30 + t)) for t in (128, 385)]
        specs += [("onelocal128", "std", lambda mod, lo: one_local_input(128, lo, 41)),
                  ("uniform256", "std", lambda mod, lo: uniform_input(256, lo, 42))]
        specs += [(name, cls, (lambda mod, lo, e=e: scaled_input(lo, e)))
                  for name, cls, e in (("x0_T32", "zeros", None), ("x2^-8_T32", "std", -8), ("x2^6_T32", "std", 6),
                                       ("x2^-20_T32", "tiny", -20))]
    return specs


def route_cases(mod, lo: int, sizes, *, full: bool) -> list:
    """(name, x, ids, tw, class) for one run, from case_specs."""
    return [(name, *maker(mod, lo), cls) for name, cls, maker in case_specs(sizes, full=full)]


def run_case_names(kind: str, lo: int, variant: str, sizes, full: bool, quick: bool) -> list:
    """(name, class) of one run in the order measured, incl. the 16,384-token prefill on board@96."""
    names = [(n, c) for n, c, _ in case_specs(sizes, full=full)]
    if kind == "board" and lo == 96 and variant == CAND and not quick:
        names.append((f"T{PREFILL_T}", "std"))
    return names


def expected_inventory(quick: bool) -> list:
    """Every candidate case the README promises: (Arm A configuration, weights kind, EP offset, case, class, stock
    comparator)."""
    inv = []
    for kind, lo, runs in numerics_plan(quick):
        for variant, config, sizes, full in runs:
            if variant == CAND:
                inv += [{"config": config, "kind": kind, "lo": lo, "case": n, "class": c, "stock": kind in STOCK_KINDS}
                        for n, c in run_case_names(kind, lo, variant, sizes, full, quick)]
    return inv


def stock_aa(stock_a, stock_b, x, ids, tw, cls) -> tuple:
    """The case's stock A/A arm: one prepared Marlin copy run twice, and a second prepared copy, vs the first run."""
    import torch

    a1 = stock_a(x, ids, tw)
    a2 = stock_a(x, ids, tw)
    b = stock_b(x, ids, tw)
    pairs = ((a2, a1), (b, a1))
    st = {"batch": worst(rel(p, q) for p, q in pairs), "row": worst(float(row_rel(p, q).max()) for p, q in pairs),
          "bit": min(bit_equal(p, q) for p, q in pairs), "max_abs": worst(max_abs(p, q) for p, q in pairs),
          "finite": all(bool(torch.isfinite(t.float()).all()) for t in (a1, a2, b)),
          "rows": torch.maximum(row_rel(a2, a1), row_rel(b, a1)).float().cpu()}
    if cls == "iso":
        per = [expert_rel(p, q) for p, q in pairs]
        st["expert"] = worst(max(v) for v in per)
        st["experts"] = torch.maximum(torch.tensor(per[0]), torch.tensor(per[1]))
    return a1, st


def stock_bounds(aa: dict) -> dict:
    """Pre-registered: max(floor, STOCK_AA_MULT x the stock A/A statistic); bit share >= A/A - BIT_MARGIN."""
    b = {k: max(STOCK_FLOOR[k], STOCK_AA_MULT * aa[k]) for k in ("batch", "row", "expert") if k in aa and math.isfinite(aa[k])}
    b["bit"] = aa["bit"] - BIT_MARGIN
    return b


def measure(mod, variant, config, kind, lo, fast, layer, cases, stock, oracles, rows_store, refs=None, eff_bf16=None,
            peers=None) -> list:
    """Every case: vs the variant's oracle and (where a stock comparator exists) vs stock, with the case's stock A/A
    statistics and bounds; raw per-row / per-expert vectors go to rows_store. Round 7: for M0b / M0c / M0d also the
    box's independent reference (refs, shared by every variant and configuration of the block): its identity with the
    variant's module oracle (gated for the candidate) and, report only, the distances to both independent models; and
    (peers) the candidate vs the M0b / M0c controls on identical inputs (report only). Round 13: M0d's epilogue is M0c's
    and its merge is M0c's wherever no split unit has three or more shares, so M0d vs M0c is bit-identical there; M0c and
    M0d share one oracle (the same _reference code, MRND 2: tests/m0d_token_proof.py)."""
    import torch

    out_rows = []
    for name, x, ids, tw, ck in cases:
        y = mod._run(fast, x, ids, tw)
        key = (f"mrnd{MRND[variant]}", kind, lo, name)   # round 13: one oracle per rounding (M0c's == M0d's)
        if key not in oracles:
            oracles[key] = oracle(mod, layer, fast, x, ids, tw)
        o = oracles[key]
        r = None
        if MRND[variant] and refs is not None:
            rkey = (kind, lo, name)
            if rkey not in refs:
                refs[rkey] = ref_models(layer, eff_bf16, x, ids, tw, lo, mod._ORACLE_DTYPE)
            r = refs[rkey]
        rv = row_rel(y, o)
        if peers is not None and variant in ("m0b", "m0c"):
            peers[(variant, name, config)] = y
        c = {"variant": variant, "config": config, "kind": kind, "lo": lo, "case": name, "T": int(x.shape[0]), "class": ck,
             "nonfinite": int((~torch.isfinite(y.float())).sum()), "oracle_finite": bool(torch.isfinite(o.float()).all()),
             "vs_oracle": rel(y, o), "row_vs_oracle": float(rv.max()), "oracle_bit_equal": bit_equal(y, o),
             "max_abs_vs_oracle": max_abs(y, o), "rows_vs_oracle_q": quantiles(rv.tolist())}
        tag = f"{variant}|{config}|{kind}@{lo}|{name}"
        store = {"rows_vs_oracle": rv.float().cpu()}
        if r is not None:
            own = r["stock_scale" if MRND[variant] == 2 else "exact"]
            c.update(indep_semantics="stock-scale" if MRND[variant] == 2 else "exact", indep_bit_equal=bit_equal(own, o),
                     vs_exact=rel(y, r["exact"]), exact_bit_equal=bit_equal(y, r["exact"]),
                     vs_stock_scale=rel(y, r["stock_scale"]), stock_scale_bit_equal=bit_equal(y, r["stock_scale"]),
                     exact_vs_stock_scale=rel(r["stock_scale"], r["exact"]), stock_subnormal_share=r["sub_share"])
        for peer in (("m0b", "m0c") if peers is not None and variant == CAND else ()):
            if (peer, name, config) in peers:
                q = peers[(peer, name, config)]
                c.update({f"vs_{peer}": rel(y, q), f"{peer}_bit_equal": bit_equal(y, q), f"{peer}_bits_identical": bits_identical(y, q)})
        if ck == "zeros":
            c["zeros"] = bool(y.float().abs().max() == 0)
        if ck == "iso":
            per = expert_rel(y, o)
            c.update(expert_vs_oracle=worst(per), worst_expert=int(max(range(32), key=lambda e: per[e] if per[e] == per[e] else math.inf)))
            store["experts_vs_oracle"] = torch.tensor(per)
        if stock is None:
            c["stock"] = "none: oracle-only scale layout (stock Marlin is not prepared for it here)"
        else:
            m, aa = stock[name]
            rm = row_rel(y, m)
            c.update(stock="marlin", vs_marlin=rel(y, m), row_vs_marlin=float(rm.max()), marlin_bit_equal=bit_equal(y, m),
                     max_abs_vs_marlin=max_abs(y, m), oracle_vs_marlin=rel(m, o), rows_vs_marlin_q=quantiles(rm.tolist()),
                     stock_aa={k: v for k, v in aa.items() if k not in ("rows", "experts")}, stock_bounds=stock_bounds(aa))
            store.update(rows_vs_marlin=rm.float().cpu(), rows_stock_aa=aa["rows"])
            if "experts" in aa:
                store["experts_stock_aa"] = aa["experts"]
            c.update(oracle_marlin_bit_equal=bit_equal(o, m), row_oracle_vs_marlin=float(row_rel(m, o).max()))  # REPORT only
            store["rows_oracle_vs_marlin"] = row_rel(m, o).float().cpu()
            if r is not None:  # REPORT only (round 7 decision 1: these feed no verdict)
                c.update(exact_marlin_bit_equal=bit_equal(r["exact"], m), exact_vs_marlin=rel(m, r["exact"]),
                         stock_scale_marlin_bit_equal=bit_equal(r["stock_scale"], m), stock_scale_vs_marlin=rel(m, r["stock_scale"]))
            if ck == "tiny" and not TINY_STOCK_GATE:
                c["stock_gate"] = STOCK_DEFECT
            if ck == "iso":
                pm = expert_rel(y, m)
                c["expert_vs_marlin"] = worst(pm)
                store["experts_vs_marlin"] = torch.tensor(pm)
        rows_store[tag] = store
        out_rows.append(c)
    return out_rows


def numerics_plan(quick: bool) -> list:
    """(weights kind, offset, [(variant, Arm A configuration, sizes, full case list)]). The candidate runs the pre-registered
    plan; M0 (board@0 / @224) and M0b (board@96, late@96 incl. the round-5 failing case) are report-only controls."""
    plan = []
    for lo in (OFFSETS if not quick else (0, 96)):
        runs = [(CAND, "default", NUM_T if not quick else (8, 385), not quick)]
        if lo in (0, 224) or quick:
            runs += [(CAND, "swapped", NUM_T if not quick else (8, 385), not quick), ("m0", "default", SERVING_T + (1, 385), False)]
        if lo == 96:  # the M0b / M0c controls run first, so the candidate's cases can be compared with them (report only);
            # round 13: M0c on the candidate's own default case list (M0d vs M0c, bit for bit, per case)
            runs = [("m0b", "default", (SERVING_T + (1, 385)) if not quick else (8,), False),
                    ("m0c", "default", NUM_T if not quick else (8, 385), not quick)] + runs
        plan.append(("board", lo, runs))
    if not quick:
        plan += [("early", 96, [(CAND, "default", KIND_T, True)]),
                 ("late", 96, [("m0b", "default", KIND_T, True), (CAND, "default", KIND_T, True), (CAND, "swapped", KIND_T, True)]),
                 ("plain", 96, [(CAND, "default", KIND_T, False)]), ("lut", 96, [(CAND, "default", KIND_T, False)])]
    return plan


def stage_numerics(args, out: Path) -> dict:
    import torch

    res = {"stage": "numerics", "env": env_check(), "server_flags": publish_config(), "prepares": [], "cases": [],
           "expected_inventory": expected_inventory(args.quick), "inventory_scope": "quick (local plumbing)" if args.quick else "full",
           "stock_aa": [], "stock_defects": [], "rules": {"stock_floor": STOCK_FLOOR, "stock_aa_mult": STOCK_AA_MULT, "bit_margin": BIT_MARGIN,
                                     "median_max": VS_MARLIN_MEDIAN_MAX, "tiny_stock_gate": TINY_STOCK_GATE,
                                     "bit_rule": "round 5, exactly: bit-identical share vs stock >= stock A/A - margin",
                                     "candidate": CAND, "controls": list(CONTROLS),
                                     "independent_reference": "the box's ref_* models must equal the candidate's module oracle "
                                                              "bit for bit on every candidate case"}}
    mods = {v: load_variant(v) for v in VARIANTS}
    norm = make_norm(base_weights()["post_norm_w"])
    eff_bf16 = norm._get_effective_weight().detach().to(torch.bfloat16)
    rows_store = {}
    for kind, lo, runs in numerics_plan(args.quick):
        w = layer_weights(kind)
        # every case of the block, built once (deterministic inputs), so the stock A/A arm runs FIRST
        block, run_names = {}, []
        for variant, config, sizes, full in runs:
            for case in route_cases(mods[CAND], lo, sizes, full=full):
                block.setdefault(case[0], case)
            run_names.append([n for n, _ in run_case_names(kind, lo, variant, sizes, full, args.quick)])
        if kind == "board" and lo == 96 and not args.quick:
            block[f"T{PREFILL_T}"] = (f"T{PREFILL_T}", *serving_input(PREFILL_T, lo, 16), "std")
        stock = None
        if kind in STOCK_KINDS:
            stock_a, stock_b = marlin_stock(w, eff_bf16, lo), marlin_stock(w, eff_bf16, lo)
            t0 = time.perf_counter()
            stock = {name: stock_aa(stock_a, stock_b, x, ids, tw, ck) for name, (_, x, ids, tw, ck) in block.items()}
            for name, (_, aa) in stock.items():
                res["stock_aa"].append({"kind": kind, "lo": lo, "case": name, **{k: v for k, v in aa.items() if k not in ("rows", "experts")}})
            print(f"NUMERICS stock A/A {kind}@{lo}: {len(stock)} cases {time.perf_counter() - t0:.0f}s | batch max "
                  f"{worst(a['batch'] for _, a in stock.values()):.2e} row max {worst(a['row'] for _, a in stock.values()):.2e} "
                  f"bit-equal min {min(a['bit'] for _, a in stock.values()):.4f}", flush=True)
            del stock_a, stock_b
        oracles, refs, peers = {}, {}, {}
        for (variant, config, sizes, full), names in zip(runs, run_names):
            mod = mods[variant]
            layer = make_layer(w, lo, norm)
            fast, rec = prepare(mod, variant, layer, config=config, kind=f"{kind}@{lo}")
            res["prepares"].append(rec)
            if fast is None:
                print(f"NUMERICS {variant} {config} {kind}@{lo}: STOCK FALLBACK {rec['log']}", flush=True)
                continue
            t0 = time.perf_counter()
            rows = measure(mod, variant, config, kind, lo, fast, layer, [block[n] for n in names], stock, oracles, rows_store,
                           refs, eff_bf16, peers)
            res["cases"] += rows
            for c in rows:
                if c.get("stock_gate") == STOCK_DEFECT:
                    res["stock_defects"].append({k: c.get(k) for k in ("variant", "config", "kind", "lo", "case", "oracle_vs_marlin",
                                                                       "vs_marlin", "row_vs_marlin", "marlin_bit_equal", "vs_oracle",
                                                                       "oracle_marlin_bit_equal", "exact_marlin_bit_equal",
                                                                       "stock_scale_marlin_bit_equal")})
                    print(f"NUMERICS stock defect (reported, not gated) {variant} {config} {kind}@{lo} {c['case']}: stock vs "
                          f"{variant}'s oracle {c['oracle_vs_marlin']:.2e}, {variant} vs stock {c['vs_marlin']:.2e} (bit "
                          f"{c['marlin_bit_equal']:.3f}), {variant} vs its oracle {c['vs_oracle']:.2e}", flush=True)
            vm = [c["vs_marlin"] for c in rows if "vs_marlin" in c]
            print(f"NUMERICS {variant} {config} {kind}@{lo}: path_ok={rec['path_ok']} self-test {rec['selftest']} | "
                  f"{len(rows)} cases {time.perf_counter() - t0:.0f}s | vs oracle max {worst(c['vs_oracle'] for c in rows):.2e} "
                  f"row max {worst(c['row_vs_oracle'] for c in rows):.2e}"
                  + (f" | vs Marlin max {worst(vm):.2e} median {statistics.median(vm):.2e} bit-equal min "
                     f"{min(c['marlin_bit_equal'] for c in rows if 'marlin_bit_equal' in c):.3f}" if vm else " | oracle-only layout")
                  + (f" | independent reference = module oracle on {sum(1 for c in rows if c.get('indep_bit_equal') == 1.0)}/"
                     f"{len(rows)} | vs exact model max {worst(c['vs_exact'] for c in rows):.2e} | down-GEMM outputs < 2^-7 max "
                     f"{max(c['stock_subnormal_share']['gemm2'] for c in rows):.3f}" if all("indep_bit_equal" in c for c in rows) else "")
                  + (f" | exact / stock-scale model vs stock bit min "
                     f"{min(c['exact_marlin_bit_equal'] for c in rows if 'exact_marlin_bit_equal' in c):.3f} / "
                     f"{min(c['stock_scale_marlin_bit_equal'] for c in rows if 'stock_scale_marlin_bit_equal' in c):.3f}"
                     if any("exact_marlin_bit_equal" in c for c in rows) else ""),
                  flush=True)
            del fast, layer
            torch.cuda.empty_cache()
        del stock, oracles, refs, peers, block
        torch.cuda.empty_cache()
    torch.save(rows_store, out / "numerics_rows.pt")
    res["rows_file"] = "numerics_rows.pt"
    res["verdict"], res["why"] = numerics_verdict(res, mods[CAND])
    return res


def inventory_problems(res: dict) -> list:
    """B-R3-1: exactly the expected candidate cases, each once; the full plan's count is pre-registered; every case has the
    planned class, the planned stock comparator (board / early / late) or the oracle-only label (plain / lut), the tiny
    case carries its reported-stock-defect label, and (round 7) every case carries the independent-reference identity."""
    exp = res.get("expected_inventory") or []
    if not exp:
        return [f"no expected {CAND} case inventory recorded"]
    why = []
    if res.get("inventory_scope") == "full" and len(exp) != EXPECTED_FULL_CAND_CASES:
        why.append(f"expected inventory has {len(exp)} cases, pre-registered {EXPECTED_FULL_CAND_CASES}")
    key = lambda r: (r["config"], r["kind"], r["lo"], r["case"])  # noqa: E731
    want = collections.Counter(key(r) for r in exp)
    got = collections.Counter(key(c) for c in res.get("cases", []) if c.get("variant") == CAND)
    missing, extra = want - got, got - want
    if missing:
        why.append(f"{sum(missing.values())} of {len(exp)} expected {CAND} cases missing, e.g. {sorted(missing)[:3]}")
    if extra:
        why.append(f"{sum(extra.values())} {CAND} cases outside the plan or duplicated, e.g. {sorted(extra)[:3]}")
    plan = {key(r): r for r in exp}
    for c in res.get("cases", []):
        r = plan.get(key(c)) if c.get("variant") == CAND else None
        if r is None:
            continue
        tag = f"{CAND} {c['config']} {c['kind']}@{c['lo']} {c['case']}"
        if c.get("class") != r["class"]:
            why.append(f"{tag}: class {c.get('class')} != planned {r['class']}")
        if r["stock"] and c.get("stock") != "marlin":
            why.append(f"{tag}: no stock comparator ({c.get('stock')})")
        if not r["stock"] and not str(c.get("stock", "")).startswith("none"):
            why.append(f"{tag}: an oracle-only layout must not carry a stock comparator ({c.get('stock')})")
        if r["class"] == "tiny" and r["stock"] and not TINY_STOCK_GATE and c.get("stock_gate") != STOCK_DEFECT:
            why.append(f"{tag}: the tiny case lacks its reported-stock-defect label")
        if not isinstance(c.get("indep_bit_equal"), (int, float)):
            why.append(f"{tag}: no independent-reference identity recorded")
    return why


def share_ok(x, floor) -> bool:
    """A bit-identical share in [floor, 1] (fail-closed: NaN, non-numbers and values above 1 fail)."""
    return finite_ge(x, floor) and x <= 1.0


def numerics_verdict(res: dict, mod):
    """Pre-registered gates, fail-closed (a NaN metric fails). The candidate only; M0 and M0b are control arms (reported).
    Round 7: the round-5 stock bit floor exactly, plus the independent reference's identity with the module oracle."""
    why = inventory_problems(res)
    cand_prepares = [r for r in res["prepares"] if r["variant"] == CAND]
    if not cand_prepares:
        why.append(f"no {CAND} prepare ran")
    for r in cand_prepares:
        if not r["path_ok"]:
            why.append(f"path gate: {CAND} {r['config']} {r['kind']} -> {r.get('path', r.get('defines'))}")
    for c in res["cases"]:
        tag = f"{c['variant']} {c['config']} {c['kind']}@{c['lo']} {c['case']}"
        if c["nonfinite"] or not c["oracle_finite"]:
            why.append(f"{tag}: {c['nonfinite']} non-finite outputs, oracle finite {c['oracle_finite']}")
        if c["variant"] != CAND:
            continue
        if not share_ok(c.get("indep_bit_equal"), 1.0):
            why.append(f"{tag}: the box's independent reference differs from the module oracle (bit-identical "
                       f"{c.get('indep_bit_equal')}, must be exactly 1)")
        if c["class"] == "zeros" and not c.get("zeros"):
            why.append(f"{tag}: not exactly zero")
        if not (finite_le(c["vs_oracle"], tol(mod, "_SELFTEST_TOL")) and finite_le(c["row_vs_oracle"], tol(mod, "_ROW_TOL"))):
            why.append(f"{tag}: vs oracle {c['vs_oracle']:.2e}, worst row {c['row_vs_oracle']:.2e}")
        if c["class"] == "iso" and not finite_le(c["expert_vs_oracle"], tol(mod, "_EXPERT_TOL")):
            why.append(f"{tag}: local expert {c['worst_expert']} vs oracle {c['expert_vs_oracle']:.2e}")
        if c.get("stock") != "marlin" or LOCAL:
            continue
        if c["class"] == "tiny" and not TINY_STOCK_GATE:
            continue
        aa, bd = c["stock_aa"], c["stock_bounds"]
        if not aa["finite"]:
            why.append(f"{tag}: the stock A/A arm is not finite")
            continue
        checks = [("batch", c["vs_marlin"], bd.get("batch")), ("row", c["row_vs_marlin"], bd.get("row"))]
        if c["class"] == "iso":
            checks.append(("expert", c["expert_vs_marlin"], bd.get("expert")))
        for what, value, bound in checks:
            if bound is None or not finite_le(value, bound):
                why.append(f"{tag}: {what} vs stock {value:.2e} > bound {bound} (stock A/A {aa.get(what)})")
        if not share_ok(c["marlin_bit_equal"], bd["bit"]):  # round 5, exactly (round 7 decision 1)
            why.append(f"{tag}: bit-identical vs stock {c['marlin_bit_equal']:.3f} < stock A/A {aa['bit']:.4f} - {BIT_MARGIN}")
    for config in CONFIGS:
        g = [c for c in res["cases"] if c["variant"] == CAND and c["config"] == config and c.get("stock") == "marlin"
             and (TINY_STOCK_GATE or c["class"] != "tiny")]
        if g and not LOCAL:
            vals = [c["vs_marlin"] for c in g]
            med = statistics.median(vals) if all(v == v for v in vals) else math.nan
            if not finite_le(med, VS_MARLIN_MEDIAN_MAX):
                why.append(f"{CAND} {config}: median vs stock {med:.2e} > {VS_MARLIN_MEDIAN_MAX}")
    return ("PASS" if not why else "FAIL"), why[:80]


# ---------------------------------------------------------------------------------------------- stage 3: soak
def soak_inputs(t: int, lo: int, k: int) -> list:
    inputs = [no_local_input(t, lo, 1), hot_input(t, lo, 2)]
    return inputs + [serving_input(t, lo, 1000 + j, "skewed" if j % 2 else "normal") for j in range(k - 2)]


def soak_one(mod, fast, layer, t, args, rc, oracle_cache, config, out: Path):
    """2,000 queued replays vs synced controls; every synced repeat is checked (finite, vs oracle, spread) and every
    comparison is fail-closed; the raw tensors of the first failures are persisted. Round 13 (the candidate is M0d,
    bit-repeatable by construction): every synced repeat must equal the input's first synced output BIT FOR BIT and every
    queued replay must equal it bit for bit (any differing element FAILs), on top of the round-3 bounds."""
    import torch

    k = args.inputs
    inputs = soak_inputs(t, fast.local_start, k)
    sx, sids, stw = (v.clone() for v in inputs[2])
    stream = torch.cuda.Stream()
    graph, gout = capture(lambda a, b, c: mod._run(fast, a, b, c), sx, sids, stw, stream)
    timer = rc.Timer(flush_mb=args.flush_mb, gate_us=0)

    def load(j):
        sx.copy_(inputs[j][0], non_blocking=True)
        sids.copy_(inputs[j][1], non_blocking=True)
        stw.copy_(inputs[j][2], non_blocking=True)

    synced = []
    for j in range(k):
        reps = []
        for _ in range(args.synced):
            with torch.cuda.stream(stream):  # the copy is ordered after the replay on the replay stream
                load(j)
                timer.flush()
                graph.replay()
                reps.append(gout.clone())
            torch.cuda.synchronize()
        synced.append(reps)
    for j in range(k):  # the oracle does not depend on the Arm A configuration
        if (t, j) not in oracle_cache:
            oracle_cache[(t, j)] = oracle(mod, layer, fast, *inputs[j])
    oracles = [oracle_cache[(t, j)] for j in range(k)]
    torch.cuda.synchronize()
    limit_o = tol(mod, "_SELFTEST_TOL")
    r = {"config": config, "T": t, "N": args.replays, "K": k, "R": args.ring, "synced": args.synced, "fail": 0,
         "nonfinite": 0, "synced_fail": [], "max_vs_synced": 0.0, "max_vs_oracle": 0.0, "bit_equal_vs_synced_min": 1.0,
         "examples": [], "witnesses": [], "bit_exact_rule": True, "synced_bits_differ": 0, "synced_bits_max_elems": 0,
         "queued_bits_differ": 0, "queued_bits_max_elems": 0}
    # every synced control: finite, exact zeros without a local route, else within the oracle bound; repeats agree
    r["oracles_finite"] = all(bool(torch.isfinite(o.float()).all()) for o in oracles)
    spread, svo = [], []
    for j, reps in enumerate(synced):
        for n, s in enumerate(reps):
            fin = bool(torch.isfinite(s.float()).all())
            nd = bits_differing(s, reps[0]) if n else 0   # round 13: every synced repeat bit for bit = the first
            r["synced_bits_differ"] += int(nd > 0)
            r["synced_bits_max_elems"] = max(r["synced_bits_max_elems"], nd)
            if j == 0:
                good = fin and bool(s.float().abs().max() == 0) and nd == 0
            else:
                svo.append(rel(s, oracles[j]))
                spread.append(rel(s, reps[0]))
                good = fin and finite_le(svo[-1], limit_o) and finite_le(spread[-1], SOAK_VS_SYNCED_MAX) and nd == 0
            if not good:
                r["synced_fail"].append({"input": j, "repeat": n, "finite": fin})
                if len(r["witnesses"]) < WITNESS_MAX:
                    r["witnesses"].append(save_witness(out, f"soak_{config}_T{t}_synced_{j}_{n}", synced=s, first=reps[0],
                                                       oracle=oracles[j], x=inputs[j][0], ids=inputs[j][1], tw=inputs[j][2]))
    r["synced_vs_oracle_max"] = worst(svo)
    r["synced_spread_max"] = worst(spread)
    ring = torch.empty((args.ring, *gout.shape), dtype=gout.dtype, device="cuda")
    tol_o = SOAK_ORACLE_MARGIN * limit_o
    for begin in range(0, args.replays, args.ring):
        end = min(begin + args.ring, args.replays)
        with torch.cuda.stream(stream):
            for i in range(begin, end):
                load(i % k)
                timer.flush()
                graph.replay()
                ring[i - begin].copy_(gout, non_blocking=True)
        torch.cuda.synchronize()
        for i in range(begin, end):
            j, q = i % k, ring[i - begin]
            fin = bool(torch.isfinite(q.float()).all())
            nd = bits_differing(q, synced[j][0])   # round 13: every queued replay bit for bit = the first synced output
            r["queued_bits_differ"] += int(nd > 0)
            r["queued_bits_max_elems"] = max(r["queued_bits_max_elems"], nd)
            if j == 0:
                vs, vo, be = float(q.float().abs().max()), 0.0, 1.0
                good = fin and vs == 0 and nd == 0
            else:
                vs, vo, be = rel(q, synced[j][0]), rel(q, oracles[j]), bit_equal(q, synced[j][0])
                good = fin and finite_le(vs, SOAK_VS_SYNCED_MAX) and finite_le(vo, tol_o) and nd == 0
            r["nonfinite"] += int(not fin)
            r["max_vs_synced"] = worst((r["max_vs_synced"], vs))
            r["max_vs_oracle"] = worst((r["max_vs_oracle"], vo))
            r["bit_equal_vs_synced_min"] = min(r["bit_equal_vs_synced_min"], be)
            if not good:
                r["fail"] += 1
                if len(r["examples"]) < 8:
                    r["examples"].append({"replay": i, "input": j, "vs_synced": vs, "vs_oracle": vo, "finite": fin, "bits_differing": nd})
                if len(r["witnesses"]) < WITNESS_MAX:
                    r["witnesses"].append(save_witness(out, f"soak_{config}_T{t}_replay_{i}", queued=q, synced=synced[j][0],
                                                       oracle=oracles[j], x=inputs[j][0], ids=inputs[j][1], tw=inputs[j][2]))
    r["pass"] = bool(r["fail"] == 0 and not r["synced_fail"] and r["oracles_finite"] and r["nonfinite"] == 0)
    del graph, ring
    torch.cuda.empty_cache()
    return r


def soak_mixed(mod, fasts, args, rc, out: Path) -> dict:
    """Two layers with different weights sharing one scratch set: graphs at (L1, 8), (L2, 32), (L1, 128), (L2, 256),
    (L1, 1), (L2, 400 = a 384 main chunk + a 16-token small-T tail) and eager calls (L2, 16), (L1, 385) in a fixed
    random order; every third step a 64 MiB copy on a side stream overlaps the next launches. Every output vs its own
    synced reference (input 0 of each slot has no local route: exact zeros); synced repeats must agree too. Round 13:
    bit for bit (the synced repeat with the first, every output with its slot's synced reference)."""
    import torch

    stream, side = torch.cuda.Stream(), torch.cuda.Stream()
    timer = rc.Timer(flush_mb=args.flush_mb, gate_us=0)
    slots = []
    for li, t, mode in ((0, 8, "graph"), (1, 32, "graph"), (0, 128, "graph"), (1, 256, "graph"), (0, 1, "graph"),
                        (1, 400, "graph"), (1, 16, "eager"), (0, 385, "eager")):
        fast = fasts[li]
        pool = [no_local_input(t, fast.local_start, 5)] + [serving_input(t, fast.local_start, 3000 + 10 * t + j) for j in range(3)]
        slot = {"layer": li, "T": t, "mode": mode, "pool": pool, "fast": fast}
        if mode == "graph":
            slot["static"] = tuple(v.clone() for v in pool[1])
            slot["graph"], slot["out"] = capture(lambda a, b, c, f=fast: mod._run(f, a, b, c), *slot["static"], stream)
        slots.append(slot)

    def run(slot, j):
        if slot["mode"] == "graph":
            for dst, src in zip(slot["static"], slot["pool"][j]):
                dst.copy_(src, non_blocking=True)
            slot["graph"].replay()
            return slot["out"]
        return mod._run(slot["fast"], *slot["pool"][j])

    r = {"steps": args.replays, "slots": [{"layer": s["layer"], "T": s["T"], "mode": s["mode"]} for s in slots],
         "fail": 0, "max_vs_synced": 0.0, "nonfinite": 0, "synced_fail": [], "examples": [], "witnesses": []}
    refs = {}
    for si, slot in enumerate(slots):
        for j in range(len(slot["pool"])):
            reps = []
            for _ in range(2):
                with torch.cuda.stream(stream):
                    reps.append(run(slot, j).clone())
                torch.cuda.synchronize()
            fin = all(bool(torch.isfinite(s.float()).all()) for s in reps)
            agree = (bool(reps[0].float().abs().max() == 0) and bool(reps[1].float().abs().max() == 0)) if j == 0 else \
                finite_le(rel(reps[1], reps[0]), SOAK_VS_SYNCED_MAX)
            agree = agree and bits_identical(reps[1], reps[0])   # round 13
            if not (fin and agree):
                r["synced_fail"].append({"slot": si, "input": j, "finite": fin})
                if len(r["witnesses"]) < WITNESS_MAX:  # both synchronized observations, before either is released
                    x, ids, tw = slot["pool"][j]
                    r["witnesses"].append(save_witness(out, f"mixed_synced_slot{si}_input{j}", first=reps[0], second=reps[1],
                                                       x=x, ids=ids, tw=tw, slot=si, layer=slot["layer"], T=slot["T"],
                                                       mode=slot["mode"], input=j))
            refs[(si, j)] = reps[0]
    order = torch.randint(0, len(slots), (args.replays,), generator=torch.Generator().manual_seed(1234)).tolist()
    junk = torch.empty(64 * 2**20 // 4, dtype=torch.float32, device="cuda")
    junk2 = torch.empty_like(junk)
    pending = []
    for step, si in enumerate(order):
        slot = slots[si]
        j = step % len(slot["pool"])
        with torch.cuda.stream(stream):
            timer.flush()
            if step % 3 == 0:
                side.wait_stream(stream)
                with torch.cuda.stream(side):
                    junk2.copy_(junk, non_blocking=True)
            pending.append((step, si, j, run(slot, j).clone()))
        if len(pending) == args.ring or step == len(order) - 1:
            torch.cuda.synchronize()
            for st, s_i, jj, q in pending:
                fin = bool(torch.isfinite(q.float()).all())
                vs = rel(q, refs[(s_i, jj)]) if jj else float(q.float().abs().max())
                nd = bits_differing(q, refs[(s_i, jj)])   # round 13: bit for bit
                r["nonfinite"] += int(not fin)
                r["max_vs_synced"] = worst((r["max_vs_synced"], vs))
                r["bits_differ"] = r.get("bits_differ", 0) + int(nd > 0)
                if not (fin and finite_le(vs, SOAK_VS_SYNCED_MAX if jj else 0.0) and nd == 0):
                    r["fail"] += 1
                    if len(r["examples"]) < 8:
                        r["examples"].append({"step": st, "slot": s_i, "input": jj, "vs_synced": vs, "finite": fin})
                    if len(r["witnesses"]) < WITNESS_MAX:
                        x, ids, tw = slots[s_i]["pool"][jj]
                        r["witnesses"].append(save_witness(out, f"mixed_step_{st}", queued=q, synced=refs[(s_i, jj)], x=x, ids=ids,
                                                           tw=tw, slot=s_i, layer=slots[s_i]["layer"], T=slots[s_i]["T"],
                                                           mode=slots[s_i]["mode"], input=jj))
            pending.clear()
    torch.cuda.synchronize()
    r["pass"] = r["fail"] == 0 and not r["synced_fail"] and r["nonfinite"] == 0
    return r


def soak_prefill(mod, fast, args, out: Path) -> list:
    """Prefill tails and multi-chunk prefill, eager: queued repeats vs the first synced output (fail-closed)."""
    import torch

    rows = []
    for t, reps in ((383, 50), (384, 50), (385, 50), (400, 50), (768, 50), (1024, 50), (PREFILL_T, 8)):
        if args.quick and t > 1024:
            continue
        x, ids, tw = serving_input(t, fast.local_start, 500 + t)
        ref = mod._run(fast, x, ids, tw).clone()
        torch.cuda.synchronize()
        outs = [mod._run(fast, x, ids, tw).clone() for _ in range(reps if not args.quick else 4)]
        torch.cuda.synchronize()
        errs = [rel(q, ref) for q in outs]
        nds = [bits_differing(q, ref) for q in outs]   # round 13: every repeat bit for bit = the first
        fin = bool(torch.isfinite(ref.float()).all()) and all(bool(torch.isfinite(q.float()).all()) for q in outs)
        row = {"T": t, "reps": len(outs), "max_vs_synced": worst(errs), "finite": fin, "bits_differ": sum(1 for n in nds if n),
               "pass": fin and all(finite_le(e, SOAK_VS_SYNCED_MAX) for e in errs) and not any(nds), "witnesses": []}
        if not row["pass"]:
            bad = next((i for i, (e, n) in enumerate(zip(errs, nds)) if n or not finite_le(e, SOAK_VS_SYNCED_MAX)), 0)
            row["witnesses"].append(save_witness(out, f"prefill_T{t}_{bad}", queued=outs[bad], synced=ref, x=x, ids=ids, tw=tw))
        rows.append(row)
        print(f"SOAK prefill T{t}: {'PASS' if row['pass'] else 'FAIL'} {len(outs)} queued eager, max vs synced "
              f"{row['max_vs_synced']:.2e}, not bit-identical {row['bits_differ']}", flush=True)
    return rows


def soak_stock(fn, t: int, lo: int, args, rc) -> dict:
    """Round 13, REPORT ONLY (T3: stock's own determinism is measured and reported; stock gets no bit-exact gate): stock
    Marlin under the candidate soak's procedure (the same inputs, one CUDA graph, synced repeats, queued replays), each
    output compared bit for bit with its input's first synced output."""
    import torch

    k = args.inputs
    inputs = soak_inputs(t, lo, k)
    sx, sids, stw = (v.clone() for v in inputs[2])
    stream = torch.cuda.Stream()
    graph, gout = capture(fn, sx, sids, stw, stream)
    timer = rc.Timer(flush_mb=args.flush_mb, gate_us=0)

    def load(j):
        sx.copy_(inputs[j][0], non_blocking=True)
        sids.copy_(inputs[j][1], non_blocking=True)
        stw.copy_(inputs[j][2], non_blocking=True)

    synced = []
    for j in range(k):
        reps = []
        for _ in range(args.synced):
            with torch.cuda.stream(stream):
                load(j)
                timer.flush()
                graph.replay()
                reps.append(gout.clone())
            torch.cuda.synchronize()
        synced.append(reps)
    r = {"T": t, "N": args.replays, "K": k, "synced": args.synced, "synced_bits_differ": 0, "synced_spread_max": 0.0,
         "queued_bits_differ": 0, "queued_bits_max_elems": 0, "max_vs_synced": 0.0, "nonfinite": 0, "inputs_nondeterministic": 0}
    bad_inputs = set()
    for j, reps in enumerate(synced):
        for s in reps[1:]:
            if not bits_identical(s, reps[0]):
                r["synced_bits_differ"] += 1
                bad_inputs.add(j)
            if j:
                r["synced_spread_max"] = worst((r["synced_spread_max"], rel(s, reps[0])))
    ring = torch.empty((args.ring, *gout.shape), dtype=gout.dtype, device="cuda")
    for begin in range(0, args.replays, args.ring):
        end = min(begin + args.ring, args.replays)
        with torch.cuda.stream(stream):
            for i in range(begin, end):
                load(i % k)
                timer.flush()
                graph.replay()
                ring[i - begin].copy_(gout, non_blocking=True)
        torch.cuda.synchronize()
        for i in range(begin, end):
            j, q = i % k, ring[i - begin]
            r["nonfinite"] += int(not bool(torch.isfinite(q.float()).all()))
            nd = bits_differing(q, synced[j][0])
            if nd:
                r["queued_bits_differ"] += 1
                r["queued_bits_max_elems"] = max(r["queued_bits_max_elems"], nd)
                bad_inputs.add(j)
            if j:
                r["max_vs_synced"] = worst((r["max_vs_synced"], rel(q, synced[j][0])))
    r["inputs_nondeterministic"] = len(bad_inputs)
    r["bit_repeatable"] = r["synced_bits_differ"] == 0 and r["queued_bits_differ"] == 0
    del graph, ring
    torch.cuda.empty_cache()
    return r


def stock_determinism(w, norm, args, rc) -> dict:
    """Round 13, report only: stock Marlin's own bit-repeatability at every soaked T (soak_stock); an exception is recorded,
    never raised (it must not touch the candidate's verdict)."""
    import torch

    rec = {"note": "REPORT ONLY: stock Marlin under the candidate soak's procedure; never gated (T3, round 13)", "runs": []}
    try:
        eff_bf16 = norm._get_effective_weight().detach().to(torch.bfloat16)
        stock = marlin_stock(w, eff_bf16, 96)
        for t in args.sizes:
            r = soak_stock(stock, t, 96, args, rc)
            rec["runs"].append(r)
            print(f"SOAK stock (report only) T{t}: bit-repeatable {r['bit_repeatable']} | not bit-identical: synced "
                  f"{r['synced_bits_differ']}/{r['K'] * (r['synced'] - 1)}, queued {r['queued_bits_differ']}/{r['N']} (inputs "
                  f"{r['inputs_nondeterministic']}/{r['K']}) | synced spread {r['synced_spread_max']:.2e}, max vs synced "
                  f"{r['max_vs_synced']:.2e}", flush=True)
    except Exception as exc:  # noqa: BLE001 - report only
        rec["error"] = f"{type(exc).__name__}: {exc}"
        print(f"SOAK stock (report only): {rec['error']}", flush=True)
    return rec


def stage_soak(args, out: Path) -> dict:
    sys.path.insert(0, str(REPO / "h200"))
    import replica_core as rc
    import torch

    res = {"stage": "soak", "env": env_check(), "server_flags": publish_config(), "runs": [], "prepares": []}
    w = layer_weights("board")
    norm = make_norm(w["post_norm_w"])
    mod = load_variant(CAND)
    oracle_cache = {}
    fasts = {}
    for config in ("default", "swapped"):
        layer = make_layer(w, 96, norm)
        fast, rec = prepare(mod, CAND, layer, config=config, kind="board@96")
        res["prepares"].append(rec)
        if fast is None or not rec["path_ok"]:
            res["runs"].append({"config": config, "pass": False, "error": "path gate"})
            continue
        fasts[config] = fast
        for t in args.sizes:
            t0 = time.perf_counter()
            r = soak_one(mod, fast, layer, t, args, rc, oracle_cache, config, out)
            r["seconds"] = round(time.perf_counter() - t0, 1)
            res["runs"].append(r)
            print(f"SOAK {CAND} {config} T{t}: {'PASS' if r['pass'] else 'FAIL'} fail={r['fail']}/{r['N']} synced fail "
                  f"{len(r['synced_fail'])}/{r['K'] * r['synced']} | max vs synced {r['max_vs_synced']:.2e} vs oracle "
                  f"{r['max_vs_oracle']:.2e} | synced spread {r['synced_spread_max']:.2e} min bit-equal "
                  f"{r['bit_equal_vs_synced_min']:.3f} | not bit-identical: synced {r['synced_bits_differ']}, queued "
                  f"{r['queued_bits_differ']} (max {max(r['synced_bits_max_elems'], r['queued_bits_max_elems'])} elements) "
                  f"{r['seconds']}s", flush=True)
    if "default" in fasts:
        w2 = layer_weights("board", seed=11, weights_seed=board_module().WEIGHTS_SEED + 1)  # a genuinely different layer
        fast2, rec2 = prepare(mod, CAND, make_layer(w2, 160, make_norm(w2["post_norm_w"])), config="default", kind="board2@160")
        res["prepares"].append(rec2)
        if fast2 is not None and rec2["path_ok"]:
            t0 = time.perf_counter()
            res["mixed"] = soak_mixed(mod, [fasts["default"], fast2], args, rc, out)
            res["mixed"]["seconds"] = round(time.perf_counter() - t0, 1)
            print(f"SOAK mixed (2 layers, different weights; graph/eager, buckets, small-T tail, side stream): "
                  f"{'PASS' if res['mixed']['pass'] else 'FAIL'} fail={res['mixed']['fail']}/{res['mixed']['steps']} "
                  f"synced fail {len(res['mixed']['synced_fail'])} max vs synced {res['mixed']['max_vs_synced']:.2e}", flush=True)
        res["prefill"] = soak_prefill(mod, fasts["default"], args, out)
    res["stock_determinism"] = stock_determinism(w, norm, args, rc)   # round 13: report only, never in the verdict
    import torch as _t
    want = {(c, t) for c in ("default", "swapped") for t in DECODE_T}
    done = {(r["config"], r["T"]) for r in res["runs"] if r.get("N", 0) >= 2000}
    res["mandatory_soak_complete"] = bool(want <= done and args.flush_mb >= 512 and tuple(_t.cuda.get_device_capability()) == (9, 0))
    ok = (bool(res["runs"]) and all(r.get("pass") for r in res["runs"]) and bool(res.get("mixed", {}).get("pass"))
          and bool(res.get("prefill")) and all(p["pass"] for p in res["prefill"]))
    res["verdict"] = "PASS" if ok and (res["mandatory_soak_complete"] or LOCAL) else "FAIL"
    if ok and not res["mandatory_soak_complete"] and not LOCAL:
        res["why"] = ["mandatory soak incomplete: both configurations x T = 1, 4, 8, 16, 32, 128, 256, N >= 2000, "
                      "512 MiB flush, on sm_90"]
    return res


# ---------------------------------------------------------------------------------------------- stage 4: timing
ARMS = ("stock",) + CONTROLS + (CAND, f"{CAND}_on", f"{CAND}_swapped", f"{CAND}_off", f"{CAND}_aa")   # round 13: + M0c
CAND_ARMS = tuple(a for a in ARMS if a == CAND or a.startswith(CAND + "_"))   # round 10: every candidate configuration
MANDATORY_ARMS = ("stock",) + CAND_ARMS   # round 10: never UNAVAILABLE (a failure raises); only the controls may leave
ARM_CONFIG = {**{v: "default" for v in CONTROLS}, CAND: "default", f"{CAND}_on": "on", f"{CAND}_swapped": "swapped",
              f"{CAND}_off": "off", f"{CAND}_aa": "default"}
# Round 13: M0d / stock is the decision ratio; M0d / M0c (the control) is the measured cost of determinism (report only)
PAIRS = {f"{CAND}/stock": (CAND, "stock"), "m0/stock": ("m0", "stock"), "m0b/stock": ("m0b", "stock"),
         "m0c/stock": ("m0c", "stock"), f"{CAND}/m0c": (CAND, "m0c"), f"{CAND}_aa/{CAND}": (f"{CAND}_aa", CAND),
         f"{CAND}_on/{CAND}": (f"{CAND}_on", CAND), f"{CAND}_swapped/{CAND}": (f"{CAND}_swapped", CAND),
         f"{CAND}_off/{CAND}": (f"{CAND}_off", CAND)}
# Round 11 (Sol B-R10-1): the comparisons between mandatory arms (M0d / stock, every configuration / default, the A/A
# arm / default) are mandatory timing evidence at every serving T; the control pairs (M0, M0b, M0c) stay report only
MANDATORY_PAIRS = tuple(k for k, (a, b) in PAIRS.items() if a in MANDATORY_ARMS and b in MANDATORY_ARMS)


def build_arms(w, norm, lo, res):
    """stock + the M0 / M0b / M0c controls + the candidate in the four Arm A combinations (default = main on / small-T
    off) + an A/A arm with its own load and bank. Round 8 (T3 decision 3): a control whose prepare falls back is
    UNAVAILABLE (reported, not timed); a candidate arm that does makes the stage INVALID."""
    import torch

    mods = {v: load_variant(v) for v in VARIANTS}
    eff_bf16 = norm._get_effective_weight().detach().to(torch.bfloat16)
    arms = {"stock": ("stock", marlin_stock(w, eff_bf16, lo), None, None)}
    for name in ARMS[1:]:
        variant = name if name in CONTROLS else CAND
        mod = mods[variant]
        layer = make_layer(w, lo, norm, clone=(name == f"{CAND}_aa"))
        fast, rec = prepare(mod, variant, layer, config=ARM_CONFIG[name], kind=f"board@{lo}:{name}")
        res["prepares"].append(rec)
        if fast is None or not rec["path_ok"]:
            if variant in CONTROLS:
                res.setdefault("unavailable_arms", {})[name] = f"prepare: {rec.get('path', rec.get('defines'))}; {rec.get('log')}"
                print(f"ARM {name} UNAVAILABLE (control prepare fell back): {rec.get('log')}", flush=True)
                continue
            raise RuntimeError(f"[path] gate failed for arm {name}: {rec}")
        arms[name] = (variant, (lambda m, f: (lambda x, ids, tw: m._run(f, x, ids, tw)))(mod, fast), mod, (layer, fast))
    return arms


def out_problem(o, t: int, like=None):
    """Round 9: what is wrong with a captured output's structure (None if nothing): it must be a 2-D tensor of t non-empty
    rows, shaped and typed like `like` (the stock output) when given, with every element finite."""
    import torch

    if not isinstance(o, torch.Tensor) or o.dim() != 2 or o.shape[0] != t or o.shape[1] == 0:
        return f"not a ({t}, H) tensor: {type(o).__name__} {tuple(getattr(o, 'shape', ()))}"
    if like is not None and (o.shape != like.shape or o.dtype != like.dtype):
        return f"{tuple(o.shape)} {o.dtype} vs stock {tuple(like.shape)} {like.dtype}"
    nf = int((~torch.isfinite(o.float())).sum())
    return f"{nf} non-finite elements" if nf else None


def stock_values(so, cand, ref) -> dict:
    """Round 9: stock (the compared side) vs the candidate's captured output and vs the candidate's oracle."""
    return {"vs_cand": rel(so, cand), "vs_cand_row": float(row_rel(so, cand).max()), "vs_cand_bit": bit_equal(so, cand),
            "vs_oracle": rel(so, ref), "vs_oracle_row": float(row_rel(so, ref).max()), "vs_oracle_bit": bit_equal(so, ref)}


def stock_problems(sv: dict, rows: int, *, pooled: bool = False, local: bool = None) -> list:
    """Round 9 (B-R8-1): stock_values within STOCK_CAPTURE, fail-closed. A batch of rows >= SMALL_T_ROWS (or a pool):
    batch and bit share; per batch (never for a pool, whose rows were each checked): every row. Off the box (stub
    kernel) only the comparison with the oracle is gated: that one is real stock vs the real oracle locally too."""
    local = LOCAL if local is None else local
    why = []
    for ref in (("oracle",) if local else ("cand", "oracle")):
        if rows >= SMALL_T_ROWS or pooled:
            v = sv.get(f"vs_{ref}")
            if not finite_le(v, STOCK_CAPTURE["batch"]):
                why.append(f"vs the {CAND} {ref} {'pooled' if pooled else 'batch'} rel L2 {v!r} > {STOCK_CAPTURE['batch']}")
            b = sv.get(f"vs_{ref}_bit")
            if not share_ok(b, STOCK_CAPTURE["bit"]):
                why.append(f"vs the {CAND} {ref} bit-identical share {b!r} < {STOCK_CAPTURE['bit']}")
        if not pooled:
            r = sv.get(f"vs_{ref}_row")
            if not finite_le(r, STOCK_CAPTURE["row"]):
                why.append(f"vs the {CAND} {ref} worst row {r!r} > {STOCK_CAPTURE['row']}")
    return why


def unavailable(res, names: list, name: str, why: str) -> None:
    """Round 8: a failing CONTROL arm leaves the stage (reported, never timed or profiled from here on)."""
    res.setdefault("unavailable_arms", {})[name] = why
    names.remove(name)
    print(f"ARM {name} UNAVAILABLE (control): {why}", flush=True)


def gate_captured(arms, names, outs, sx, sids, stw, t, res=None, pool=None) -> dict:
    """Before any timed or profiled replay, fail-closed, on the captured outputs. Stock (mandatory, round 9): a (t, H)
    tensor, finite, then within STOCK_CAPTURE of the candidate's output and oracle. Every FastMoe arm vs its oracle as the
    module's _self_test (rounds 8 / 9): shaped like stock and finite; below SMALL_T_ROWS every row within _ROW_TOL (the
    aggregate is pooled across T = 1..7 by gate_pooled from `pool`), from SMALL_T_ROWS on the batch within _SELFTEST_TOL
    and every row within _ROW_TOL. A failing CONTROL is removed from `names` (UNAVAILABLE, recorded in res); a failing
    candidate arm or stock raises (INVALID)."""
    so = outs.get("stock")
    bad = out_problem(so, t)
    if bad:
        raise RuntimeError(f"[path] gate: stock T{t}: captured output {bad}")
    gate, refs = {}, {}
    for name in list(names[1:]):
        variant, fn, mod, (layer, fast) = arms[name]
        o = outs.get(name)
        what = out_problem(o, t, like=so)
        if what is None:
            ref = oracle(mod, layer, fast, sx, sids, stw)
            gate[name] = rel(o, so)   # vs stock: reported
            gate[name + ":oracle"] = rel(o, ref)
            gate[name + ":oracle_row"] = float(row_rel(o, ref).max())
            row_ok = finite_le(gate[name + ":oracle_row"], tol(mod, "_ROW_TOL"))
            if t < SMALL_T_ROWS:
                ok, what = row_ok, f"worst row {gate[name + ':oracle_row']:.2e}"
            else:
                ok = finite_le(gate[name + ":oracle"], tol(mod, "_SELFTEST_TOL")) and row_ok
                what = f"batch {gate[name + ':oracle']:.2e}, worst row {gate[name + ':oracle_row']:.2e}"
            if ok:
                refs[name] = ref
                if pool is not None and t < SMALL_T_ROWS:
                    p = pool.setdefault(name, {"T": [], "out": [], "ref": [], "row": []})
                    p["T"].append(t)
                    p["out"].append(o.detach().clone())
                    p["ref"].append(ref)
                    p["row"].append(gate[name + ":oracle_row"])
                continue
        else:
            what = f"captured output {what}"
        if variant in CONTROLS and res is not None:
            unavailable(res, names, name, f"captured-output gate at T{t}: {what} vs its oracle")
            continue
        raise RuntimeError(f"[path] gate: arm {name} T{t} vs its oracle: {what}")
    if CAND not in refs:
        raise RuntimeError(f"[path] gate: T{t}: the candidate arm {CAND} is not among the captured arms {names}")
    sv = stock_values(so, outs[CAND], refs[CAND])
    gate.update({f"stock:{k}": v for k, v in sv.items()})
    if pool is not None and t < SMALL_T_ROWS:
        p = pool.setdefault("stock", {"T": [], "out": [], "cand": [], "ref": []})
        p["T"].append(t)
        p["out"].append(so.detach().clone())
        p["cand"].append(outs[CAND].detach().clone())
        p["ref"].append(refs[CAND])
    why = stock_problems(sv, t)
    if why:
        raise RuntimeError(f"[path] gate: stock T{t}: {'; '.join(why)}")
    return gate


def gate_pooled(arms, names, pool: dict, res) -> dict:
    """Round 9 (Kimi B-R8-2): the module's _gate_pooled on the box. Each arm's captured T = 1..7 rows (28) pooled into one
    rel L2 vs its oracle within the module's _POOLED_SMALL_TOL; stock's pooled rows vs the candidate's pooled output and
    oracle within the STOCK_CAPTURE batch and bit floors. A failing control is UNAVAILABLE; the candidate or stock
    raises (INVALID). Returns the record (values next to their bounds: the small-T margin, report)."""
    import torch

    rec = {"T": list(SMALL_T_GATE_SIZES), "arms": {}, "bounds": {"row": MODULE_GATES["_ROW_TOL"],
                                                               "pooled": MODULE_GATES["_POOLED_SMALL_TOL"], "stock": STOCK_CAPTURE}}
    for name in list(names[1:]):
        variant, fn, mod, _ = arms[name]
        p = pool.get(name)
        if not p or p["T"] != list(SMALL_T_GATE_SIZES):
            what = f"captured small-T batches {p['T'] if p else []}, expected {list(SMALL_T_GATE_SIZES)}"
            v, norms = math.nan, None
        else:
            v = rel(torch.cat(p["out"]), torch.cat(p["ref"]))
            what = f"rel L2 {v:.2e} over {sum(p['T'])} rows"
            norms = row_norms(torch.cat(p["out"]), torch.cat(p["ref"]))
        # round 10 (Sol B-R9-3): the per-row norms let the summary re-derive every row and the pooled value
        rec["arms"][name] = {"T": list(p["T"]) if p else [], "rows": sum(p["T"]) if p else 0, "pooled": v,
                             "row_max": worst(p["row"]) if p else None,
                             "row_max_T": p["T"][max(range(len(p["row"])), key=p["row"].__getitem__)] if p else None,
                             "norms": norms}
        if finite_le(v, tol(mod, "_POOLED_SMALL_TOL")):
            continue
        if variant in CONTROLS:
            unavailable(res, names, name, f"pooled small-T gate (T<{SMALL_T_ROWS}): {what} vs its oracle")
            continue
        raise RuntimeError(f"[path] gate: arm {name} T<{SMALL_T_ROWS} pooled: {what} vs its oracle")
    s = pool.get("stock")
    if not s or s["T"] != list(SMALL_T_GATE_SIZES):
        raise RuntimeError(f"[path] gate: stock T<{SMALL_T_ROWS} pooled: captured small-T batches {s['T'] if s else []}")
    so, co, ro = torch.cat(s["out"]), torch.cat(s["cand"]), torch.cat(s["ref"])
    sv = {"vs_cand": rel(so, co), "vs_cand_bit": bit_equal(so, co), "vs_oracle": rel(so, ro), "vs_oracle_bit": bit_equal(so, ro)}
    # round 10 (Sol B-R9-3): stock's per-row evidence vs the candidate and vs its oracle, re-derivable by the summary
    rec["stock"] = {"T": list(s["T"]), "rows": int(so.shape[0]), **sv, "row_max_vs_cand": float(row_rel(so, co).max()),
                    "row_max_vs_oracle": float(row_rel(so, ro).max()), "norms_vs_cand": row_norms(so, co),
                    "norms_vs_oracle": row_norms(so, ro)}
    why = stock_problems(sv, int(so.shape[0]), pooled=True)
    if why:
        raise RuntimeError(f"[path] gate: stock T<{SMALL_T_ROWS} pooled: {'; '.join(why)}")
    return rec


def row_norms(a, b) -> dict:
    """Round 10: per row ||a - b|| and ||b|| in FP64: the summary re-derives every row's rel L2 and the pooled one."""
    d = (a.double() - b.double()).norm(dim=1)
    n = b.double().norm(dim=1)
    return {"err": [float(x) for x in d.cpu()], "ref": [float(x) for x in n.cpu()]}


def admit_small_t(arms, names, res) -> dict:
    """Round 9 (Kimi B-R8-2): before any timed or profiled replay, every arm captured (as timed) on the T = 1..7 serving
    inputs of the timed layer (serving_input(t, 96, 4242 + t): the timed T1 / T4 inputs included) and gated as the module
    does: rows per T (gate_captured), then the 28 rows pooled (gate_pooled). Controls may leave (UNAVAILABLE)."""
    import torch

    pool = {}
    for t in SMALL_T_GATE_SIZES:
        sx, sids, stw = serving_input(t, 96, 4242 + t)
        graphs, outs = {}, {}
        for name in names:
            graphs[name], outs[name] = capture(arms[name][1], sx, sids, stw)
        gate_captured(arms, names, outs, sx, sids, stw, t, res, pool)
        del graphs, outs   # gate_captured keeps clones of what it pools
        torch.cuda.empty_cache()
    rec = gate_pooled(arms, names, pool, res)
    res["arms"] = list(names)
    print(f"SMALL-T gate (T = 1..{SMALL_T_ROWS - 1}, pooled): "
          + " ".join(f"{n} pooled {fmt(a['pooled'])} (tol {MODULE_GATES['_POOLED_SMALL_TOL']}) row max {fmt(a['row_max'])}"
                     for n, a in rec["arms"].items())
          + f" | stock pooled vs {CAND} {fmt(rec['stock']['vs_cand'])} bit {fmt(rec['stock']['vs_cand_bit'], '.4f')}, vs oracle "
          f"{fmt(rec['stock']['vs_oracle'])} bit {fmt(rec['stock']['vs_oracle_bit'], '.4f')}", flush=True)
    return rec


def fmt(v, spec: str = ".2e") -> str:
    return format(v, spec) if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)


class ClockReader:
    """NVML reads of the SM clock (MHz) and the clock-event reasons of this process's GPU, with a monotonic stamp (round 6);
    round 7: the EXPECTED SM clock is read once at construction (stage start), independently of the timing reads."""

    def __init__(self):
        import pynvml
        import torch

        self.nv = pynvml
        pynvml.nvmlInit()
        p = torch.cuda.get_device_properties(torch.cuda.current_device())
        try:
            bus = f"{p.pci_domain_id:08X}:{p.pci_bus_id:02X}:{p.pci_device_id:02X}.0"
            self.h, self.how = pynvml.nvmlDeviceGetHandleByPciBusId(bus), f"PCI {bus}"
        except Exception as exc:  # noqa: BLE001
            self.h, self.how = pynvml.nvmlDeviceGetHandleByIndex(0), f"NVML index 0 (PCI lookup: {type(exc).__name__})"
        self._reasons = getattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons", None) or pynvml.nvmlDeviceGetCurrentClocksThrottleReasons
        self.expected, self.expected_source = expected_sm_clock(
            (("NVML applications SM clock", lambda: pynvml.nvmlDeviceGetApplicationsClock(self.h, pynvml.NVML_CLOCK_SM)),
             ("NVML maximum SM clock", lambda: pynvml.nvmlDeviceGetMaxClockInfo(self.h, pynvml.NVML_CLOCK_SM))))

    def read(self) -> tuple:
        return time.monotonic(), int(self.nv.nvmlDeviceGetClockInfo(self.h, self.nv.NVML_CLOCK_SM)), int(self._reasons(self.h))

    def info(self) -> dict:
        nv, h, out = self.nv, self.h, {"handle": self.how}
        for k, f in (("enforced_power_limit_w", lambda: nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000),
                     ("max_sm_mhz", lambda: nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_SM)),
                     ("applications_sm_mhz", lambda: nv.nvmlDeviceGetApplicationsClock(h, nv.NVML_CLOCK_SM))):
            try:
                out[k] = f()
            except Exception as exc:  # noqa: BLE001
                out[k] = f"unavailable: {type(exc).__name__}"
        return out


def expected_sm_clock(sources) -> tuple:
    """Round 7 (b): the first positive reading of (name, getter) sources, in order: (MHz, source); (None, why) if none."""
    why = []
    for name, get in sources:
        try:
            v = int(get())
        except Exception as exc:  # noqa: BLE001
            why.append(f"{name}: {type(exc).__name__}")
            continue
        if v > 0:
            return v, name
        why.append(f"{name}: {v}")
    return None, "no expected SM clock: " + "; ".join(why)


def slow_names(reasons: int) -> list:
    return [n for b, n in CLOCK_SLOW_BITS.items() if reasons & b]


def clock_rule(blocks: list, *, local: bool, expected) -> dict:
    """Timing clock rule (round 6, round 7 (b)-(d); pre-registered). blocks: per timed T {"T", "rounds", "reads":
    [(t0, sm0, rs0, t1, sm1, rs1) per round]}; expected: the independently read expected SM clock (MHz) or None. A read is
    off clock unless its SM clock == expected and it carries no slowdown bit; a round is clean only with no off-clock read
    within CLOCK_WINDOW_S. VALID only if every SERVING_T is timed exactly once with >= max(CLEAN_MIN_ROUNDS,
    ceil(CLEAN_MIN_SHARE x rounds)) clean rounds. Pure Python (CPU fixtures drive it directly)."""
    import bisect

    reads = [(r[0], r[1], r[2]) for b in blocks for r in b["reads"]] + [(r[3], r[4], r[5]) for b in blocks for r in b["reads"]]
    seen = collections.Counter(sm for _, sm, _ in reads)
    rec = {"expected_sm_mhz": expected, "observed_modal_sm_mhz": seen.most_common(1)[0][0] if seen else None,
           "sm_mhz_seen": sorted(seen.items()), "slowdown_reads": dict(collections.Counter(n for _, _, rs in reads for n in slow_names(rs))),
           "reads": len(reads), "window_s": CLOCK_WINDOW_S, "per_T": {}, "why": []}
    counts = collections.Counter(b["T"] for b in blocks)
    for t in SERVING_T:
        if counts[t] != 1 and not local:
            rec["why"].append(f"serving T{t} timed {counts[t]} times (exactly once required)")
    if expected is None and not local:
        rec["why"].append("no independent expected SM clock")
    if not reads and not local:
        rec["why"].append("no NVML clock reads")
    dirty = sorted(t for t, sm, rs in reads if sm != expected or slow_names(rs))
    rec["off_clock_reads"] = len(dirty)
    for b in blocks:
        clean = []
        for t0, _, _, t1, _, _ in b["reads"]:
            i = bisect.bisect_left(dirty, t0 - CLOCK_WINDOW_S)
            clean.append(not (i < len(dirty) and dirty[i] <= t1 + CLOCK_WINDOW_S))
        need = max(CLEAN_MIN_ROUNDS, math.ceil(CLEAN_MIN_SHARE * b["rounds"]))
        ok = len(clean) == b["rounds"] and sum(clean) >= need
        if b["T"] in rec["per_T"]:
            ok = False
        rec["per_T"][b["T"]] = {"clean": sum(clean), "rounds": b["rounds"], "need": need, "verdict": "VALID" if ok else "INVALID",
                                "mask": clean}
        if not ok and b["T"] in SERVING_T:
            rec["why"].append(f"T{b['T']}: {sum(clean)} clean of {b['rounds']} rounds (need {need})")
    rec["verdict"] = "INVALID" if rec["why"] else "VALID"
    return rec


def clock_read(clk, res: dict, t: int, r: int):
    """One NVML read; round 7 (c): a failure is recorded in res["clock_error"] (the stage then ends INVALID, exit 3)."""
    if clk is None:
        return None
    try:
        return clk.read()
    except Exception as exc:  # noqa: BLE001
        res["clock_error"] = f"NVML read, T{t} round {r}: {type(exc).__name__}: {exc}"
        return None


def serving_inventory_problems(shapes: list) -> list:
    """Round 7 (d), the summary's own re-check from the recorded shapes: every SERVING_T exactly once, clocks VALID, and
    >= max(CLEAN_MIN_ROUNDS, ceil(CLEAN_MIN_SHARE x rounds)) clean rounds."""
    why = []
    counts = collections.Counter(sh.get("T") for sh in shapes)
    for t in SERVING_T:
        mine = [sh for sh in shapes if sh.get("T") == t]
        if counts[t] != 1:
            why.append(f"serving T{t} recorded {counts[t]} times (exactly once required)")
            continue
        sh = mine[0]
        rounds, clean = sh.get("rounds"), sh.get("clean_rounds")
        need = max(CLEAN_MIN_ROUNDS, math.ceil(CLEAN_MIN_SHARE * rounds)) if isinstance(rounds, int) else None
        if sh.get("clock") != "VALID" or not isinstance(clean, int) or need is None or clean < need:
            why.append(f"serving T{t}: clocks {sh.get('clock')}, {clean} clean of {rounds} rounds (need {need})")
    return why


def finite_pos(x) -> bool:
    """A finite positive number (fail-closed: NaN, inf, None, bool and non-numbers fail)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0


def timing_stats(ns: dict, mask=None) -> dict:
    """Medians / p10 / p90 per arm and paired ratios, over the rounds mask keeps (all rounds without a mask). Round 9
    (B-R8-1): an arm with ANY duration that is not finite positive gets no statistics and no pair (recorded in
    bad_durations); nothing is filtered out silently."""
    keep = (lambda v: [x for x, k in zip(v, mask) if k]) if mask is not None else (lambda v: list(v))
    sel = {n: keep(v) for n, v in ns.items()}
    out = {"n": min((len(v) for v in sel.values()), default=0), "median_ns": {}, "p10_ns": {}, "p90_ns": {}, "paired_ratio": {},
           "bad_durations": {}}
    if not out["n"]:
        return out
    good = {}
    for n, v in sel.items():
        bad = [x for x in v if not finite_pos(x)]
        if bad:
            out["bad_durations"][n] = f"{len(bad)} of {len(v)} durations not finite positive (first {bad[0]!r})"
        else:
            good[n] = v
    out["median_ns"] = {n: statistics.median(v) for n, v in good.items()}
    out["p10_ns"] = {n: pct(v, 0.1) for n, v in good.items()}
    out["p90_ns"] = {n: pct(v, 0.9) for n, v in good.items()}
    for key, (a, b) in PAIRS.items():
        if a in good and b in good:
            rr = [x / y for x, y in zip(good[a], good[b])]
            out["paired_ratio"][key] = {"median": statistics.median(rr), "p10": pct(rr, 0.1), "p90": pct(rr, 0.9)}
    return out


STOCK_EVIDENCE = ("stock:vs_cand", "stock:vs_cand_row", "stock:vs_cand_bit", "stock:vs_oracle", "stock:vs_oracle_row",
                  "stock:vs_oracle_bit")
GATE_EVIDENCE = tuple(f"{a}:{k}" for a in CAND_ARMS for k in ("oracle", "oracle_row")) + STOCK_EVIDENCE
SMALL_T_ROW_T = tuple(t for t in SMALL_T_GATE_SIZES for _ in range(t))   # the T of each of the 28 pooled rows, in order


def gate_evidence_problems(gate: dict, t, local: bool, arms=CAND_ARMS) -> list:
    """Round 9 (Sol B-R8-1, summary side); round 10 (Sol B-R9-2): one recorded captured-output gate at a timed or
    profiled T must carry, finite and within the bounds, the evidence of every arm in `arms` (every candidate
    configuration, plus every control measured at that T) and of stock (the box's constants; off the box only stock vs
    the oracle is gated, as in gate_captured: the stub kernel's own numbers are meaningless there)."""
    g = gate if isinstance(gate, dict) else {}
    keys = tuple(f"{a}:{k}" for a in arms for k in ("oracle", "oracle_row")) + STOCK_EVIDENCE
    num = (lambda v: isinstance(v, (int, float)) and not isinstance(v, bool))
    finite = keys if not local else tuple(k for k in STOCK_EVIDENCE if k.startswith("stock:vs_oracle"))
    why = [f"T{t}: gate evidence {k} = {g.get(k)!r}" for k in keys
           if not (num(g.get(k)) and (k not in finite or math.isfinite(g.get(k))))]
    if why:
        return why
    if not isinstance(t, int) or isinstance(t, bool) or t < 1:
        return [f"gate evidence recorded for T {t!r}"]
    if not local:  # below SMALL_T_ROWS rows only the rows (the aggregate is the pooled record's)
        for a in arms:
            batch, row = g[f"{a}:oracle"], g[f"{a}:oracle_row"]
            if not (finite_le(row, MODULE_GATES["_ROW_TOL"]) and (t < SMALL_T_ROWS or finite_le(batch, MODULE_GATES["_SELFTEST_TOL"]))):
                why.append(f"T{t}: {a} vs its oracle batch {batch:.2e} / worst row {row:.2e} beyond "
                           f"{MODULE_GATES['_SELFTEST_TOL']} / {MODULE_GATES['_ROW_TOL']}")
    why += [f"T{t}: stock {w}" for w in stock_problems({k[6:]: v for k, v in g.items() if k.startswith("stock:")}, t, local=local)]
    return why


def rederive_rows(norms):
    """Round 10 (Sol B-R9-3): (every row's rel L2, the pooled rel L2) from a record's per-row norms, computed as row_rel()
    and rel() do; None unless exactly the 28 small-T rows with finite non-negative norms."""
    if not isinstance(norms, dict):
        return None
    err, ref = norms.get("err"), norms.get("ref")
    good = (lambda v: isinstance(v, list) and len(v) == len(SMALL_T_ROW_T) and all(
        isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0 for x in v))
    if not (good(err) and good(ref)):
        return None
    rows = [e / n if n > 0 else (math.inf if e > 0 else 0.0) for e, n in zip(err, ref)]
    num, den = math.sqrt(sum(e * e for e in err)), math.sqrt(sum(n * n for n in ref))
    return rows, (num / den if den > 0 else num)


def same(a, b) -> bool:
    """Round 10: a recorded value equals its re-derivation (FP64 summation order aside); NaN never matches."""
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (a, b)):
        return False
    return a == b or (math.isfinite(a) and math.isfinite(b) and abs(a - b) <= 1e-9 * max(abs(a), abs(b)))


def arm_small_t_problems(a, local: bool) -> list:
    """Round 10 (Sol B-R9-3): one FastMoe arm's pooled small-T record, re-derived from its per-row norms: exactly the
    T = 1..7 sizes and 28 rows; the recorded worst row and pooled value equal to the re-derived ones; on the box every
    row within _ROW_TOL and the pool within _POOLED_SMALL_TOL (off the box the stub's values are not bounded)."""
    if not isinstance(a, dict):
        return ["no record"]
    why = []
    if a.get("T") != list(SMALL_T_GATE_SIZES) or a.get("rows") != len(SMALL_T_ROW_T):
        why.append(f"sizes {a.get('T')} with {a.get('rows')} rows, expected {list(SMALL_T_GATE_SIZES)} with {len(SMALL_T_ROW_T)}")
    r = rederive_rows(a.get("norms"))
    if r is None:
        return why + [f"no usable per-row norms ({len(SMALL_T_ROW_T)} finite non-negative pairs required)"]
    rows, pooled = r
    if not same(a.get("pooled"), pooled):
        why.append(f"recorded pooled {a.get('pooled')!r} != re-derived {pooled:.6e}")
    if not same(a.get("row_max"), max(rows)):
        why.append(f"recorded worst row {a.get('row_max')!r} != re-derived {max(rows):.6e}")
    if not local:
        bad = [i for i, x in enumerate(rows) if not finite_le(x, MODULE_GATES["_ROW_TOL"])]
        if bad:
            w = max(bad, key=lambda i: rows[i])
            why.append(f"{len(bad)} row(s) beyond {MODULE_GATES['_ROW_TOL']}: worst {rows[w]:.3e} (a T = {SMALL_T_ROW_T[w]} row)")
        if not finite_le(pooled, MODULE_GATES["_POOLED_SMALL_TOL"]):
            why.append(f"pooled {pooled:.3e} > {MODULE_GATES['_POOLED_SMALL_TOL']}")
    return why


def small_t_evidence_problems(rec, local: bool, unavailable=(), measured=()) -> list:
    """Round 9 (summary side of B-R8-2); round 10 (Sol B-R9-3): the timing / nsys stage's pooled small-T admission
    record, re-derived. Every candidate configuration's record must re-derive within the bounds (any failure FAILs). A
    control's failing (or missing) record is acceptable only for a control recorded UNAVAILABLE and never measured; a
    measured control needs a passing record. Stock's pooled and per-row comparisons with the candidate and with its
    oracle re-derive within the stock floors (off the box: the oracle only), its bit shares at least 0.90."""
    if not isinstance(rec, dict):
        return [f"no pooled small-T gate record (T = 1..{SMALL_T_ROWS - 1})"]
    why = []
    if rec.get("T") != list(SMALL_T_GATE_SIZES):
        why.append(f"small-T gate sizes {rec.get('T')}, expected {list(SMALL_T_GATE_SIZES)}")
    arms = rec.get("arms") if isinstance(rec.get("arms"), dict) else {}
    for name in CAND_ARMS:
        why += [f"{name} small-T: {w}" for w in arm_small_t_problems(arms.get(name), local)]
    for name in CONTROLS:
        a = arms.get(name)
        failing = ["no record"] if a is None else arm_small_t_problems(a, local)
        if failing and (name in measured or name not in unavailable):
            why.append(f"{name} small-T: {failing[:2]}, yet {'measured' if name in measured else 'not recorded UNAVAILABLE'}")
    extra = sorted(set(arms) - set(CAND_ARMS) - set(CONTROLS))
    if extra:
        why.append(f"small-T records for unplanned arms {extra}")
    s = rec.get("stock") if isinstance(rec.get("stock"), dict) else {}
    if s.get("T") != list(SMALL_T_GATE_SIZES) or s.get("rows") != len(SMALL_T_ROW_T):
        why.append(f"stock small-T sizes {s.get('T')} with {s.get('rows')} rows")
    for ref in (("oracle",) if local else ("cand", "oracle")):
        r = rederive_rows(s.get(f"norms_vs_{ref}"))
        if r is None:
            why.append(f"stock small-T vs the {CAND} {ref}: no usable per-row norms")
            continue
        rows, pooled = r
        if not same(s.get(f"vs_{ref}"), pooled):
            why.append(f"stock small-T vs the {CAND} {ref}: recorded pooled {s.get(f'vs_{ref}')!r} != re-derived {pooled:.6e}")
        if not same(s.get(f"row_max_vs_{ref}"), max(rows)):
            why.append(f"stock small-T vs the {CAND} {ref}: recorded worst row {s.get(f'row_max_vs_{ref}')!r} != re-derived "
                       f"{max(rows):.6e}")
        if not finite_le(max(rows), STOCK_CAPTURE["row"]):
            why.append(f"stock small-T vs the {CAND} {ref}: worst row {max(rows):.3e} > {STOCK_CAPTURE['row']}")
    why += [f"stock small-T pool {w}" for w in stock_problems(s, len(SMALL_T_ROW_T), pooled=True, local=local)]
    return why


def timing_measured(d: dict) -> set:
    """Round 10: every FastMoe arm the timing stage measured at any T (medians, bad durations, its final arm list)."""
    out = set(d.get("arms") or []) if isinstance(d.get("arms"), list) else set()
    for sh in d.get("shapes") or []:
        for scope in ((sh, sh.get("all_rounds")) if isinstance(sh, dict) else ()):
            if isinstance(scope, dict):
                out |= set(scope.get("median_ns") or {}) | set(scope.get("bad_durations") or {})
    return out - {"stock"}


def timing_evidence_problems(shapes: list, required, local: bool) -> list:
    """Round 9 (B-R8-1), the stage's and the summary's check: per required T exactly one shape with finite positive
    durations (no bad_durations) and finite positive median / p10 / p90 durations of every MANDATORY arm, and a finite
    positive paired ratio (median, p10, p90) for every MANDATORY pair, in the clean rounds and in all rounds, and the gate
    evidence. Round 11 (Sol B-R10-1): the mandatory arms are stock and every candidate configuration with its A/A arm
    (MANDATORY_ARMS; round 9-10 checked only stock and the default arm), the mandatory pairs M0c / stock, each
    configuration / default and A/A / default (MANDATORY_PAIRS). Off the box only all rounds: a consumer card never runs
    at its expected clock, so it has no clean rounds (MEASURED, r8 local run A)."""
    why = [] if required else ["no timed T recorded"]
    for t in required:
        mine = [sh for sh in shapes if isinstance(sh, dict) and sh.get("T") == t]
        if len(mine) != 1:
            why.append(f"T{t}: {len(mine)} timing records (exactly one required)")
            continue
        sh = mine[0]
        scopes = (("all rounds", sh.get("all_rounds")),) if local else (("clean rounds", sh), ("all rounds", sh.get("all_rounds")))
        for scope, d in scopes:
            d = d if isinstance(d, dict) else {}
            for arm in MANDATORY_ARMS:
                bad = (d.get("bad_durations") or {}).get(arm)
                if bad:
                    why.append(f"T{t} {scope}: {arm} {bad}")
                for stat in ("median_ns", "p10_ns", "p90_ns"):
                    m = (d.get(stat) or {}).get(arm)
                    if not finite_pos(m):
                        why.append(f"T{t} {scope}: {arm} {stat[:-3]} duration {m!r} is not finite positive")
            for key in MANDATORY_PAIRS:
                pr = (d.get("paired_ratio") or {}).get(key)
                pr = pr if isinstance(pr, dict) else {}
                bad_pr = [k for k in ("median", "p10", "p90") if not finite_pos(pr.get(k))]
                if bad_pr:
                    why.append(f"T{t} {scope}: no finite positive {key} paired ratio ({bad_pr} of {pr or 'none'})")
        # round 10: every candidate configuration, and every control measured at this T, passed its gate at this T
        here = set()
        for scope in (sh, sh.get("all_rounds")):
            if isinstance(scope, dict):
                here |= set(scope.get("median_ns") or {}) | set(scope.get("bad_durations") or {})
        if here - set(ARMS):
            why.append(f"T{t}: timings of unplanned arms {sorted(here - set(ARMS))}")
        arms = list(CAND_ARMS) + [a for a in CONTROLS if a in here]
        why += gate_evidence_problems(sh.get("gate"), t, local, arms=arms)
    return why


def stage_timing(args, out: Path) -> dict:
    sys.path.insert(0, str(REPO / "h200"))
    import replica_core as rc
    import torch

    res = {"stage": "timing", "env": env_check(), "server_flags": publish_config(), "prepares": [], "shapes": [],
           "clock_rule_name": TIMING_CLOCK_RULE}
    _PARTIAL["res"] = res   # round 8: an exception's INVALID / CRASH record keeps what this dict holds by then
    try:
        clk = ClockReader()
        res["gpu_clock_info"] = {**clk.info(), "expected_sm_mhz": clk.expected, "expected_source": clk.expected_source}
    except Exception as exc:  # noqa: BLE001 - round 7 (c): an NVML init failure is INVALID (exit 3), never a CRASH
        clk, res["gpu_clock_info"] = None, {"error": f"NVML init: {type(exc).__name__}: {exc}"}
        if not LOCAL and TIMING_CLOCK_RULE == "rounds":
            res["clock_error"] = res["gpu_clock_info"]["error"]
            res["verdict"], res["why"] = "INVALID", [res["clock_error"]]
            print(f"TIMING INVALID before any timing: {res['clock_error']}", flush=True)
            return res
    w = layer_weights("board")
    norm = make_norm(w["post_norm_w"])
    arms = build_arms(w, norm, 96, res)
    names = [n for n in ARMS if n in arms]
    res["arms"] = names
    res["small_t_gate"] = admit_small_t(arms, names, res)   # round 9: before any timed replay; may remove controls
    mandatory_check(names, "timing")
    timer = rc.Timer(flush_mb=args.flush_mb, gate_us=args.gate_us)
    res["replay_overhead"] = timer.overhead()
    sizes = list(args.sizes) + ([PREFILL_T] if args.prefill_rounds else [])
    blocks = []
    with (out / "timing_raw.csv").open("x") as raw, (out / "timing_rounds.csv").open("x") as rlog:
        raw.write("T,round,position,arm,ns\n")
        rlog.write("T,round,t0_s,sm0_mhz,reasons0,t1_s,sm1_mhz,reasons1\n")
        for t in sizes:
            sx, sids, stw = serving_input(t, 96, 4242 + t)
            graphs, outs = {}, {}
            for name in names:
                graphs[name], outs[name] = capture(arms[name][1], sx, sids, stw)
            gate = gate_captured(arms, names, outs, sx, sids, stw, t, res)   # may remove a failing control from names
            res["arms"] = list(names)
            rounds = args.prefill_rounds if t == PREFILL_T else (args.rounds if t in SERVING_T else args.rounds_other)
            ns = {name: [] for name in names}
            reads = []
            for r in range(rounds):
                order = names if r % 2 == 0 else names[::-1]
                c0 = clock_read(clk, res, t, r)
                if "clock_error" in res:
                    break
                for pos, name in enumerate(order):
                    v = timer.time_graph(graphs[name])
                    ns[name].append(v)
                    raw.write(f"{t},{r},{pos},{name},{fmt(v, '.1f')}\n")
                c1 = clock_read(clk, res, t, r)
                if "clock_error" in res:
                    break
                if clk:
                    reads.append(c0 + c1)
                    rlog.write(f"{t},{r},{c0[0]:.4f},{c0[1]},{c0[2]:#x},{c1[0]:.4f},{c1[1]},{c1[2]:#x}\n")
            blocks.append({"T": t, "rounds": rounds, "reads": reads, "ns": ns, "gate": gate})
            del graphs, outs
            torch.cuda.empty_cache()
            if "clock_error" in res:
                break
    rule = clock_rule([{k: b[k] for k in ("T", "rounds", "reads")} for b in blocks], local=LOCAL,
                      expected=clk.expected if clk else None)
    if "clock_error" in res:
        rule["why"].append(res["clock_error"])
        rule["verdict"] = "INVALID"
    for b in blocks:
        pt = rule["per_T"].get(b["T"], {"verdict": "INVALID", "mask": None})
        clean = timing_stats(b["ns"], pt["mask"]) if pt["mask"] else timing_stats({n: [] for n in b["ns"]})
        every = timing_stats(b["ns"])
        sens = {k: v["median"] / every["paired_ratio"][k]["median"] - 1 for k, v in clean["paired_ratio"].items()
                if k in every["paired_ratio"]}
        sh = {"T": b["T"], "rounds": b["rounds"], "gate": b["gate"], "clock": pt["verdict"], "clean_rounds": clean["n"],
              "median_ns": clean["median_ns"], "p10_ns": clean["p10_ns"], "p90_ns": clean["p90_ns"],
              "paired_ratio": clean["paired_ratio"], "bad_durations": clean["bad_durations"], "all_rounds": every,
              "clock_sensitive": {k: round(v, 4) for k, v in sens.items() if abs(v) > CLOCK_SENSITIVITY_FLAG}}
        res["shapes"].append(sh)
        print(f"TIMING T{b['T']} [clocks {pt['verdict']}, {clean['n']}/{b['rounds']} clean rounds]: "
              + " ".join(f"{n} {v / 1e3:.1f}us" for n, v in sh["median_ns"].items()) + " | "
              + " ".join(f"{k} {v['median']:.4f}" for k, v in sh["paired_ratio"].items())
              + (f" | clock-sensitive {sh['clock_sensitive']}" if sh["clock_sensitive"] else "")
              + f" | all rounds: {CAND}/stock {every['paired_ratio'].get(f'{CAND}/stock', {}).get('median', float('nan')):.4f}",
              flush=True)
    res["clock_rule"] = {k: v for k, v in rule.items() if k != "per_T"}
    res["clock_rule"]["per_T"] = {t: {k: v for k, v in pt.items() if k != "mask"} for t, pt in rule["per_T"].items()}
    clk_csv = out.parent / "clk_timing.csv"  # the launcher's 100 ms P4 log of this stage (still being written): reported
    res["p4_self"] = p4_check(clk_csv) if clk_csv.exists() and not LOCAL else {"verdict": "NOT CHECKED (local or no log)"}
    print(f"TIMING clock rule ({TIMING_CLOCK_RULE}): {rule['verdict']} expected SM {rule.get('expected_sm_mhz')} MHz "
          f"({clk.expected_source if clk else 'no NVML'}), observed modal {rule.get('observed_modal_sm_mhz')} MHz, off-clock reads "
          f"{rule.get('off_clock_reads')}/{rule.get('reads')}, slowdown reads {rule.get('slowdown_reads')} {rule['why']} | P4 "
          f"(reported) {res['p4_self']['verdict']}", flush=True)
    # round 9 (B-R8-1): the mandatory evidence at every serving T (locally: at every timed T), also re-checked by the summary
    required = tuple(sorted({b["T"] for b in blocks})) if LOCAL else SERVING_T
    ev = timing_evidence_problems(res["shapes"], required, LOCAL) + small_t_evidence_problems(
        res.get("small_t_gate"), LOCAL, unavailable=set(res.get("unavailable_arms") or {}), measured=timing_measured(res))
    res["timing_evidence"] = {"required_T": list(required), "problems": ev}
    if ev:
        print(f"TIMING evidence: {len(ev)} problem(s): {ev[:6]}", flush=True)
    inv = [] if LOCAL else serving_inventory_problems(res["shapes"])
    if LOCAL:
        res["verdict"] = "INVALID" if ev else "REPORT"  # plumbing: a consumer card's boost clocks are reported, never gated
    elif TIMING_CLOCK_RULE == "p4":
        res["verdict"] = "REPORT" if res["p4_self"]["verdict"] == "VALID" and not ev else "INVALID"
    else:
        res["verdict"] = "REPORT" if rule["verdict"] == "VALID" and not inv and not ev else "INVALID"
    if res["verdict"] == "INVALID":
        res["why"] = ([] if LOCAL else rule["why"]) + inv + ev
    return res


def mandatory_check(names: list, stage: str) -> None:
    """Round 9: stock and the candidate are never UNAVAILABLE; without either the stage is INVALID. Round 10: every
    candidate configuration (and its A/A arm) likewise (MANDATORY_ARMS)."""
    missing = [a for a in MANDATORY_ARMS if a not in names]
    if missing:
        raise RuntimeError(f"[path] gate: {stage}: mandatory arm(s) {missing} missing from {names}")


def stage_nsys(args, out: Path) -> dict:
    """Run under `nsys profile --capture-range=cudaProfilerApi --cuda-graph-trace=node` (the launcher does that). Every
    graph keeps its complete static input tuple and its output alive until after the profiled replays."""
    import torch

    res = {"stage": "nsys", "env": env_check(), "server_flags": publish_config(), "prepares": [], "ranges": [], "gates": []}
    _PARTIAL["res"] = res
    w = layer_weights("board")
    norm = make_norm(w["post_norm_w"])
    arms = build_arms(w, norm, 96, res)
    names = [n for n in ARMS if n in arms]
    res["small_t_gate"] = admit_small_t(arms, names, res)   # round 9: the arms admitted exactly as in timing
    mandatory_check(names, "nsys")
    sys.path.insert(0, str(REPO / "h200"))
    import replica_core as rc
    timer = rc.Timer(flush_mb=args.flush_mb, gate_us=0)
    graphs = {}
    for t in args.sizes:
        sx, sids, stw = serving_input(t, 96, 4242 + t)
        outs = {}
        for name in names:
            g, outs[name] = capture(arms[name][1], sx, sids, stw)
            graphs[(t, name)] = {"graph": g, "inputs": (sx, sids, stw), "out": outs[name]}
        res["gates"].append({"T": t, **gate_captured(arms, names, outs, sx, sids, stw, t, res)})
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    for t in args.sizes:
        for r in range(args.nsys_reps):
            for name in (names if r % 2 == 0 else names[::-1]):
                timer.flush()
                torch.cuda.nvtx.range_push(f"m0q/{name}/T{t}")
                graphs[(t, name)]["graph"].replay()
                torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize()
        res["ranges"].append({"T": t, "reps": args.nsys_reps, "arms": list(names)})
    torch.cuda.profiler.stop()
    torch.cuda.synchronize()
    graphs.clear()
    res["verdict"] = "REPORT"   # round 9: the report's content is checked after this process (nsys_problems)
    return res


def read_csv_rows(path: Path) -> list:
    """An nsys stats CSV as dicts; [] if missing, empty or unreadable (callers treat that as a failure)."""
    import csv

    try:
        with path.open(newline="") as f:
            return [r for r in csv.DictReader(f)]
    except Exception:  # noqa: BLE001
        return []


def nsys_problems(sd: Path, local: bool) -> tuple:
    """Round 9 (B-R8-1, nsys side); round 10 (Sol B-R9-2): the separate nsys pass is evidence only with a non-empty
    report and non-empty stats, and when its range inventory is EXACTLY the plan, fixed independently of the records:
    every planned T (NSYS_PLAN: the box's serving T, off the box the launcher's reduced set) x every arm (stock, every
    candidate configuration and its A/A arm, and the M0 / M0b controls unless recorded UNAVAILABLE), each range once
    (its NVTX instances = the planned replays; one JSON range record per T naming exactly these arms; one gate record
    per T); the WGS kernel in every FastMoe range (off the box the stub's kernels: any) and stock Marlin in every stock
    range, each at least once per replay; neither inside the other's ranges; no unplanned m0q range. Also every profiled
    arm's per-T gate evidence and the pooled small-T record. Returns (problems, per-range summary)."""
    plan = NSYS_PLAN["local" if local else "box"]
    reps = plan["reps"]
    why, seen = [], {}
    rep = sd / "m0qual.nsys-rep"
    if not rep.exists() or rep.stat().st_size == 0:
        why.append("no or empty m0qual.nsys-rep")
    stats = {r: read_csv_rows(sd / f"stats_{r}.csv") for r in NSYS_STATS}
    why += [f"stats_{r}.csv missing or empty (nsys stats failed?)" for r, rows in stats.items() if not rows]
    d = load_json(sd / "run" / "stage_nsys.json")
    ua = d.get("unavailable_arms") if isinstance(d.get("unavailable_arms"), dict) else {}
    if set(ua) - set(CONTROLS):
        why.append(f"arms recorded UNAVAILABLE that may not be: {sorted(set(ua) - set(CONTROLS))}")
    arms = [a for a in ARMS if not (a in CONTROLS and a in ua)]   # the planned profile of this run
    ranges = [r for r in d.get("ranges") or [] if isinstance(r, dict)]
    gates = [g for g in d.get("gates") or [] if isinstance(g, dict)]
    for t in plan["T"]:
        mine = [r for r in ranges if r.get("T") == t]
        if len(mine) != 1:
            why.append(f"T{t}: {len(mine)} profiled-range records (exactly one planned)")
        elif mine[0].get("reps") != reps or sorted(mine[0].get("arms") or []) != sorted(arms):
            why.append(f"T{t}: profiled {mine[0].get('reps')!r} replays of {mine[0].get('arms')}, planned {reps} of {arms}")
        g = [x for x in gates if x.get("T") == t]
        if len(g) != 1:
            why.append(f"T{t}: {len(g)} captured-output gate records (exactly one planned)")
        else:
            why += gate_evidence_problems(g[0], t, local, arms=[a for a in arms if a != "stock"])
    extra = sorted({str(x.get("T")) for x in ranges + gates} - {str(t) for t in plan["T"]})
    if extra:
        why.append(f"unplanned profiled T {extra}")
    why += small_t_evidence_problems(d.get("small_t_gate"), local, unavailable=set(ua),
                                     measured={a for r in ranges for a in (r.get("arms") or [])} - {"stock"})

    def num(r, k):
        try:
            return float(r.get(k))
        except (TypeError, ValueError):
            return math.nan

    by = collections.defaultdict(list)
    for r in stats["nvtx_kern_sum"]:
        tag = (r.get("NVTX Range") or "").lstrip(":")
        if tag.startswith("m0q/"):
            by[tag].append(r)
    expected = {f"m0q/{a}/T{t}": a for t in plan["T"] for a in arms}
    for tag, arm in expected.items():
        rows = by.get(tag, [])
        fast = arm != "stock"
        want = NSYS_KERNELS["stock"] if not fast else ("" if local else NSYS_KERNELS[CAND])
        other = NSYS_KERNELS[CAND] if not fast else NSYS_KERNELS["stock"]
        inst = sorted({num(r, "NVTX Inst") for r in rows})
        hit = [r for r in rows if want in (r.get("Kernel Name") or "") and num(r, "Total Time (ns)") > 0]
        kin = sum(num(r, "Kern Inst") for r in hit)
        foreign = [r.get("Kernel Name") for r in rows if other in (r.get("Kernel Name") or "")]
        seen[tag] = {"range_instances": inst, "kernel": want or "(stub: any)", "kernel_instances": kin, "foreign": foreign[:2]}
        if not rows:
            why.append(f"{tag}: missing (no kernels recorded in this planned range)")
            continue
        if inst != [float(reps)]:
            why.append(f"{tag}: range instances {inst}, planned {reps} (a missing, partial or duplicated range)")
        if not kin >= reps:
            why.append(f"{tag}: {kin} instances of kernel '{want or 'any'}' (at least {reps} required)")
        if foreign:
            why.append(f"{tag}: holds the other arm's kernel {foreign[0][:80]}")
    unplanned = sorted(set(by) - set(expected))
    if unplanned:
        why.append(f"unplanned NVTX ranges {unplanned[:4]}" + (" ..." if len(unplanned) > 4 else ""))
    return why, seen


# ---------------------------------------------------------------------------------------------- stage 5: controls
def tensor_sums(layer) -> dict:
    import torch
    return {n: (p.data_ptr(), hashlib.md5(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest())
            for n, p in layer.named_parameters()}


HOOK_SRC = r'''
import json, os, sys, types
sys.path.insert(0, sys.argv[1])
import m0_box as B
from sglang.srt.layers.quantization.modelopt_quant import ModelOptNvFp4FusedMoEMethod
from sglang.srt.layers.quantization.muse_spark_nvfp4_moe import MuseSparkNvFp4FusedMoEMethod
B.publish_config()
calls = []
ModelOptNvFp4FusedMoEMethod.process_weights_after_loading = lambda self, layer: calls.append("stock")
w = B.layer_weights("board")
layer = B.make_layer(w, 96, B.make_norm(w["post_norm_w"]), clone=True)
inst = object.__new__(MuseSparkNvFp4FusedMoEMethod)
inst.quant_config = types.SimpleNamespace(group_size=int(sys.argv[2]))
ext_dir = os.environ["TORCH_EXTENSIONS_DIR"]
before = set(os.listdir(ext_dir)) if os.path.isdir(ext_dir) else set()
MuseSparkNvFp4FusedMoEMethod._process_weights_for_marlin(inst, layer)
after = set(os.listdir(ext_dir)) if os.path.isdir(ext_dir) else set()
print("HOOK " + json.dumps({"stock_calls": calls, "fast": getattr(layer, "fast_moe", None) is not None,
      "natives_left": [n for n in B.NATIVES if n in layer._parameters],
      "fast_module_imported": any(k.endswith("muse_spark_fast_moe") for k in sys.modules),
      "new_build_dirs": sorted(after - before)}), flush=True)
'''


def run_hook(env: dict, group_size: int) -> dict:
    """The real SGLang hook (MuseSparkNvFp4FusedMoEMethod._process_weights_for_marlin) in a fresh process, with the
    base class's stock repack replaced by a recorder; returns which branch it took."""
    r = subprocess.run([sys.executable, "-c", HOOK_SRC, str(HERE), str(group_size)], capture_output=True, text=True,
                       timeout=900, env={**os.environ, **env})
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith("HOOK ")), None)
    return json.loads(line[5:]) if line else {"rc": r.returncode, "tail": (r.stdout + r.stderr)[-800:]}


def stage_controls(args, out: Path) -> dict:
    import torch

    res = {"stage": "controls", "env": env_check(), "server_flags": publish_config(), "checks": []}

    def check(name, cond, detail=""):
        res["checks"].append({"check": name, "ok": bool(cond), "detail": str(detail)[:600]})
        print(f"CONTROL {'OK ' if cond else 'BAD'} {name} {str(detail)[:300]}", flush=True)

    mod = load_variant(CAND)
    w = layer_weights("board")
    norm = make_norm(w["post_norm_w"])
    eff_bf16 = norm._get_effective_weight().detach().to(torch.bfloat16)
    x, ids, tw = serving_input(32, 96, 9)
    pristine = marlin_stock(w, eff_bf16, 96)(x, ids, tw)
    # 1. the real hook: default on -> fast path; master switch off -> stock, no import, no build; refusal -> stock
    if not LOCAL:  # LOCAL: the hook's fast branch would build the real (sm_90a-only) kernel
        h = run_hook({}, 16)
        check("hook, default on: fast path, natives freed, stock repack not called",
              h.get("fast") is True and not h.get("stock_calls") and not h.get("natives_left"), h)
    h = run_hook({"SGLANG_ENABLE_MUSE_SPARK_FAST_MOE": "0"}, 16)
    check("hook, master switch off: stock repack, fast module never imported, no build",
          h.get("stock_calls") == ["stock"] and h.get("fast") is False and not h.get("fast_module_imported")
          and not h.get("new_build_dirs"), h)
    h = run_hook({}, 32)
    check("hook, refused layer (group size 32): stock repack, no fast path", h.get("stock_calls") == ["stock"]
          and h.get("fast") is False and not h.get("new_build_dirs"), h)
    # 2. refusals in this process: the layer stays untouched and its stock output is the pristine one
    for name, how in (("bad norm eps 1e-6", "eps"), ("permuted expert map", "map"), ("expert TP", "tp"),
                      ("self-test failure (bound 1e-12)", "tight")):
        layer = make_layer(w, 96, make_norm(w["post_norm_w"], eps=1e-6) if how == "eps" else norm, clone=True)
        if how == "map":
            emap = layer._expert_map.clone()
            emap[96], emap[97] = emap[97].item(), emap[96].item()
            layer._expert_map = emap
        if how == "tp":
            layer.expert_tp = True
        saved = mod._SELFTEST_TOL
        if how == "tight":
            mod._SELFTEST_TOL = 0.0 if LOCAL else 1e-12
        before = tensor_sums(layer)
        try:
            fast = mod.prepare_layer(layer, group_size=16)
        finally:
            mod._SELFTEST_TOL = saved
        after = tensor_sums(layer)
        kept = {"w13": layer.gate_up_proj, "w13_sf": layer.gate_up_proj_weight_scale, "w13_gs2": layer.gate_up_proj_weight_scale_2,
                "w2": layer.down_proj, "w2_sf": layer.down_proj_weight_scale, "w2_gs": layer.down_proj_weight_scale_2}
        stock_out = marlin_stock(kept, eff_bf16, 96)(x, ids, tw)
        dev = rel(stock_out, pristine)
        check(f"refusal, {name}: stock, tensors unchanged (md5 + pointer), stock output = pristine stock",
              fast is None and before == after and finite_le(dev, 1e-3),
              f"fast={fast is not None} unchanged={before == after} stock vs pristine {dev:.1e} "
              f"bit-equal {bit_equal(stock_out, pristine):.4f} log {mod._box_log.lines[-1:]}")
    # 3. concurrent-mode guard: refused before any build
    spawned = []
    real = mod._child_build
    mod._child_build = lambda d, timeout_s: spawned.append(d) or real(d, timeout_s)
    try:
        for flag in ("enable_two_batch_overlap", "enable_single_batch_overlap", "enable_pdmux"):
            flags = publish_config(**{flag: True})
            layer = make_layer(w, 96, norm, clone=True)
            before = tensor_sums(layer)
            fast = mod.prepare_layer(layer, group_size=16)
            check(f"guard: {flag} -> stock before any build", fast is None and not spawned and before == tensor_sums(layer),
                  f"{flags} log {mod._box_log.lines[-1:]}")
    finally:
        mod._child_build = real
        publish_config()
    # 4. build failure in a fresh process with an empty extension cache: stock now and for later layers, one attempt
    if not LOCAL:  # LOCAL stubs the build
        code = ("import sys\nsys.path.insert(0, sys.argv[1])\nimport m0_box as B\nB.publish_config()\n"
                "mod = B.load_variant(B.CAND)\ncalls = []\nreal = mod._child_build\n"
                "mod._child_build = lambda d, timeout_s: calls.append(d) or real(d, timeout_s)\n"
                "w = B.layer_weights('board')\nnorm = B.make_norm(w['post_norm_w'])\n"
                "a = mod.prepare_layer(B.make_layer(w, 96, norm, clone=True), group_size=16)\n"
                "b = mod.prepare_layer(B.make_layer(w, 128, norm, clone=True), group_size=16)\n"
                "print('BUILDFAIL', a is None, b is None, len(calls), repr(mod._GIVE_UP[:1])[:300], flush=True)\n")
        env = {**os.environ, "CUDA_HOME": "/nonexistent_cuda", "TORCH_EXTENSIONS_DIR": tempfile.mkdtemp(prefix="m0qual_fail_")}
        r = subprocess.run([sys.executable, "-c", code, str(HERE)], capture_output=True, text=True, timeout=900, env=env)
        line = next((ln for ln in r.stdout.splitlines() if ln.startswith("BUILDFAIL ")), "")
        check("build failure (no nvcc): stock for this and later layers, one build attempt",
              line.startswith("BUILDFAIL True True 1 ") and "extension build" in line, line or (r.stdout + r.stderr)[-500:])
    # 5. hang watchdog: a startup call blocked past deadline + grace exits the process (code 70)
    code = ("import logging, time, sys\nlogging.basicConfig(level=logging.INFO)\nsys.path.insert(0, sys.argv[1])\n"
            "import m0_box as B\nmod = B.load_variant(B.CAND)\n"
            "mod._LAYER_DEADLINE_S = 0\nmod._HANG_GRACE_S = 1\nmod._prepare = lambda *a, **k: time.sleep(60)\n"
            "class L:\n    local_expert_offset = 96\nmod.prepare_layer(L(), group_size=16)\nprint('RETURNED', flush=True)\n")
    t0 = time.time()
    r = subprocess.run([sys.executable, "-c", code, str(HERE)], capture_output=True, text=True, timeout=300)
    check("hang watchdog exits the process with code 70", r.returncode == 70 and "RETURNED" not in r.stdout
          and "device hang" in r.stderr, f"rc {r.returncode} in {time.time() - t0:.1f}s")
    want = 12 if not LOCAL else 10  # box: + the hook's fast branch and the build failure
    res["verdict"] = "PASS" if len(res["checks"]) == want and all(c["ok"] for c in res["checks"]) else "FAIL"
    return res


# ---------------------------------------------------------------------------------------------- stage 6: startup
def stock_chains(w, norm, n: int, chain_t, args) -> dict:
    """Round 13, REPORT ONLY (T3: stock's own determinism is measured; no bit-exact gate): the startup chain with stock
    Marlin as every layer (one prepared copy per EP offset: layer i at OFFSETS[i % 8], as the candidate's), the same
    inputs, structures and replay counts; bit-exactness and spreads recorded. An exception is recorded, never raised."""
    import torch

    rec = {"note": "REPORT ONLY: stock Marlin's chain; never gated (T3, round 13)", "chains": []}
    try:
        eff_bf16 = norm._get_effective_weight().detach().to(torch.bfloat16)
        stock = {lo: marlin_stock(w, eff_bf16, lo) for lo in sorted({OFFSETS[i % 8] for i in range(n)})}
        keep = [types.SimpleNamespace(local_start=OFFSETS[i % 8]) for i in range(n)]
        for t in chain_t:
            x0, ids, tw = serving_input(t, 0, 600 + t)

            def layer_fn(l, x, ids=ids, tw=tw):
                lo = keep[l].local_start
                return stock[lo](x, (ids + lo) % N_GLOBAL, tw)
            for kind in CHAIN_KINDS:
                r = run_chain(None, keep, kind, x0, ids, tw, args.chain_synced, args.chain_replays, layer_fn=layer_fn, recompute=False)
                ex = r["exact"]
                row = {"T": t, "kind": kind, "bit_repeatable": ex["pass"], "first_differing_layer": ex["first_bad_layer"],
                       "differing_layers": ex.get("bad_layers"), "final_identical": ex["final_identical"], "finite": r["finite"],
                       "last_layer_spread": {"synced": r["rule_a"]["synced_spread"][-1], "queued": r["rule_a"]["queued_spread"][-1]},
                       "max_vs_first_queued": r["max_vs_first_queued"]}
                rec["chains"].append(row)
                print(f"STARTUP stock chain (report only) T{t} {kind}: bit-repeatable {row['bit_repeatable']} (first differing layer "
                      f"{row['first_differing_layer']}); last-layer spread synced {fmt(row['last_layer_spread']['synced'])} / queued "
                      f"{fmt(row['last_layer_spread']['queued'])}", flush=True)
                torch.cuda.empty_cache()
        del stock
    except Exception as exc:  # noqa: BLE001 - report only
        rec["error"] = f"{type(exc).__name__}: {exc}"
        print(f"STARTUP stock chain (report only): {rec['error']}", flush=True)
    return rec


def stage_startup(args, out: Path) -> dict:
    import torch

    res = {"stage": "startup", "env": env_check(), "server_flags": publish_config(), "layers": [], "memory": {}}
    mod = load_variant(CAND)
    w = layer_weights("board")
    norm = make_norm(w["post_norm_w"])
    keep = []
    torch.cuda.reset_peak_memory_stats()
    res["memory"]["start"] = mem_gib()
    t_all = time.perf_counter()
    for i in range(args.layers):
        t0 = time.perf_counter()
        layer = make_layer(w, OFFSETS[i % 8], norm, clone=True)  # a freshly "loaded" checkpoint layer
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        fast, rec = prepare(mod, CAND, layer, config="default", kind=f"layer{i}")
        if fast is None or not rec["path_ok"]:
            res["layers"].append({"i": i, "error": rec})
            break
        for name in NATIVES:  # what the hook does after a successful prepare
            del layer._parameters[name]
        keep.append(fast)
        res["layers"].append({"i": i, "load_s": round(t1 - t0, 3), "prepare_s": rec["seconds"], "selftest": rec["selftest"],
                              "small_t": rec.get("small_t"),   # round 9, report only
                              "max_alloc_gib_so_far": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
        del layer
    torch.cuda.synchronize()
    res["memory"]["after_layers"] = mem_gib()
    res["total_s"] = round(time.perf_counter() - t_all, 2)
    res["prepare_sum_s"] = round(sum(r.get("prepare_s", 0) for r in res["layers"]), 2)
    res["banks_gib"] = round(sum(mod._copy_gib(f.weights) for f in keep), 3)
    res["scratch_gib"] = round(sum(t.numel() * t.element_size() for sh in mod._SHARED.values() for t in sh["scratch"]) / 2**30, 4)
    res["scratch_sets"] = len(mod._SHARED)
    print(f"STARTUP {CAND}: {len(keep)}/{args.layers} layers, prepare sum {res['prepare_sum_s']}s, total {res['total_s']}s, "
          f"banks {res['banks_gib']} GiB, scratch {res['scratch_gib']} GiB x {res['scratch_sets']}, memory {res['memory']['after_layers']}",
          flush=True)
    # chain graphs (round 12): all layers once per replay on one scratch set (layer reuse inside one graph), two
    # structures, synced replays as the A/A baseline, queued replays. Round 13: gated bit-exact (chain_exact) at T1, T8,
    # T32 and T256; rules A / B reported only; then stock's chain on the same maps, reported only
    res["chains"] = []
    chain_t = tuple(args.chain_t) if args.chain_t else CHAIN_T
    res["chain_t"] = list(chain_t)
    if len(keep) == args.layers:
        for t in chain_t:
            x0, ids, tw = serving_input(t, 0, 600 + t)
            for kind in CHAIN_KINDS:
                rec = run_chain(mod, keep, kind, x0, ids, tw, args.chain_synced, args.chain_replays)
                rec["memory_after_capture"] = mem_gib()
                res["chains"].append({"T": t, **rec})
                ex = rec["exact"]
                print(f"STARTUP chain T{t} {kind}: {len(keep)} layers in one graph, {rec['synced']} synced / {rec['queued']} queued "
                      f"replays: bit-exact (gated) {'yes' if ex['pass'] else 'NO'} (first differing layer {ex['first_bad_layer']}, "
                      f"{ex.get('bad_layers')} layers; final output identical {ex['final_identical']}) | report only: rule A max "
                      f"ratio {fmt(rec['rule_a']['max_ratio'])}, rule B worst {fmt(rec['rule_b']['max'])}, last-layer spread synced "
                      f"{fmt(rec['rule_a']['synced_spread'][-1])} / queued {fmt(rec['rule_a']['queued_spread'][-1])}; "
                      f"{'PASS' if rec['pass'] else 'FAIL'}", flush=True)
                torch.cuda.empty_cache()
        res["stock_chains"] = stock_chains(w, norm, len(keep), chain_t, args)   # round 13: report only
    res["memory"]["end"] = mem_gib()
    ok = (len(keep) == args.layers and len(res["chains"]) == len(chain_t) * len(CHAIN_KINDS)
          and set(chain_t) >= set(CHAIN_T if not LOCAL else ()) and all(c["pass"] for c in res["chains"]))
    res["verdict"] = "PASS" if ok else "FAIL"
    return res


# Round 12 (T3 after the 4th box session: the round-11 chain compared queued replays with the first one, so M0c's
# MEASURED single-layer nondeterminism at T8 (synced spread 1.32e-4: stream-K units split over >= 3 CTAs merge their
# FP32 partials in arrival order, tests/r12_analysis/streamk_shares.py), amplified through 60 raw layers, failed it
# without any race). Fixed before any run; README "Round 12". Two chain structures over the same 60 prepared layers:
#   raw       y_{i+1} = MoE_i(y_i)                                   (round 11's chain; amplifies to O(1))
#   residual  h_{i+1} = h_i + MoE_i(RMSNorm(h_i)), BF16 residual       (the model's MoE block: pre-norm, MoE with its
#                                                                       post-expert norm, residual add)
# Each is captured with every layer's output kept, replayed CHAIN_SYNCED times with a host sync after each (the A/A
# baseline of the chain's own nondeterminism) and CHAIN_QUEUED times back to back (each replay's outputs copied on the
# stream, one sync at the end). PASS needs, at every layer l of every chain:
#   rule A  Q_l <= CHAIN_C x max(S_l, CHAIN_FLOOR), S_l = max_i rel(synced_i, synced_0), Q_l = max_j rel(queued_j,
#           synced_0) (equal replay counts: the two maxima are exchangeable without a race). GATED on the residual chain
#           only (CHAIN_A_GATED): a nondeterministic event that is rare per replay (the T256 regime: MEASURED single-layer
#           queued-vs-synced <= 2.5e-5) can land in a queued replay and in no synced one; the residual chain amplifies it
#           ~100x over 60 layers (MEASURED, oracle chain), under CHAIN_C x CHAIN_FLOOR = 4e-3, the raw chain to O(1), which
#           no floor absorbs (the round-11 failure mode): reported there;
#   rule B  for every queued replay, rel(its layer-l output, an eager rerun of layer l on its own layer-l input) <=
#           CHAIN_RECOMPUTE_MAX: the single-layer bound, independent of any amplification upstream; gated on both chains.
# Basis: tests/r12_analysis/chain_rule_calibration.py (no-race ratios, power), chain_amplification.py (gains).
# Round 13 (T3, after Kimi's B-R12-1: a 9e-4 early queued-only race passes rules A / B once amplified, so no threshold
# separates small races from nondeterminism). The candidate M0d is bit-repeatable by construction (fixed-order merge),
# so the chain is gated BIT-EXACT, fixed before any run: at every serving T in CHAIN_T, on both structures, every synced
# replay and every queued replay must equal synced replay 0 bit for bit at every layer output and on the final output
# (raw: y_L; residual: y_L and the residual stream h_L); any differing element FAILs (chain_exact). Rules A and B
# (round 12) are kept, computed and REPORTED ONLY (never gated). Stock's chain (one prepared Marlin copy per EP offset,
# the same 60-layer maps) is replayed the same way and reported only (T3: stock gets no bit-exact gate).
CHAIN_T = (1, 8, 32, 256)                  # round 13: + T1 and T32
CHAIN_KINDS = ("raw", "residual")
CHAIN_SYNCED = 20
CHAIN_QUEUED = 20
CHAIN_C = 4.0
CHAIN_FLOOR = SOAK_VS_SYNCED_MAX          # 1e-3: the pre-registered single-layer queued-vs-synced bound
CHAIN_RECOMPUTE_MAX = SOAK_VS_SYNCED_MAX  # MEASURED single-layer nondeterminism <= 4.3e-4 (H200 soak, every T)
CHAIN_EPS = 1e-6                          # the residual chain's RMSNorm epsilon
CHAIN_A_GATED = ("residual",)             # round 12's rule-A scope; since round 13 rules A and B are reported only
CHAIN_RULES_AB_GATED = False              # round 13: True would restore round 12's gate (rule B both, rule A residual)


def rmsnorm_bf16(h, eps: float = CHAIN_EPS):
    hf = h.float()
    return (hf * hf.pow(2).mean(-1, keepdim=True).add(eps).rsqrt()).to(h.dtype)


def chain_layout(kind: str, n: int) -> dict:
    """Where, in one replay's list of kept tensors, layer l's input and output are (raw: [y_1..y_n]; residual: [h_0..h_n,
    y_1..y_n]); the input of a residual layer is RMSNorm(h_l)."""
    if kind == "raw":
        return {"out": lambda l: l, "in": lambda l: None if l == 0 else l - 1, "norm": False}
    return {"out": lambda l: n + 1 + l, "in": lambda l: l, "norm": True}


def chain_rule(synced: list, queued: list, outs: list, c: float = CHAIN_C, floor: float = CHAIN_FLOOR) -> dict:
    """Rule A per layer (pure: tensors in, numbers out). synced / queued: replays, each a list of kept tensors; outs: the
    indices of the layer outputs in that list."""
    if len(synced) < 2 or not queued:
        return {"pass": False, "why": "fewer than 2 synced or no queued replays", "max_ratio": math.nan, "first_bad_layer": None,
                "synced_spread": [math.nan], "queued_spread": [math.nan]}
    S = [worst(rel(r[i], synced[0][i]) for r in synced[1:]) for i in outs]
    Q = [worst(rel(r[i], synced[0][i]) for r in queued) for i in outs]
    ratio = [q / max(s, floor) if math.isfinite(q) and math.isfinite(s) else math.inf for s, q in zip(S, Q)]
    bad = [l for l, r in enumerate(ratio) if not finite_le(r, c)]
    return {"pass": not bad, "max_ratio": worst(ratio), "first_bad_layer": bad[0] + 1 if bad else None, "synced_spread": S,
            "queued_spread": Q, "ratio": ratio, "c": c, "floor": floor}


def chain_exact(synced: list, queued: list, outs: list, extra=()) -> dict:
    """Round 13 (GATED): at every layer output (outs, in layer order) and every extra kept index (the residual stream h_L),
    every synced replay after the first and every queued replay must equal synced replay 0 bit for bit (bits_identical:
    -0 != +0, NaN never equal). Pure: tensors in, counts out. Returns per-index counts of differing replays."""
    if len(synced) < 2 or not queued:
        return {"pass": False, "why": "fewer than 2 synced or no queued replays", "first_bad_layer": None, "synced_differ": [],
                "queued_differ": [], "final_identical": False}
    idx = list(outs) + list(extra)
    s_d = [sum(1 for r in synced[1:] if not bits_identical(r[i], synced[0][i])) for i in idx]
    q_d = [sum(1 for r in queued if not bits_identical(r[i], synced[0][i])) for i in idx]
    q_e = [max((bits_differing(r[i], synced[0][i]) for r in queued), default=0) for i in idx]
    bad = [l for l in range(len(outs)) if s_d[l] or q_d[l]]
    final = s_d[len(outs) - 1] == 0 and q_d[len(outs) - 1] == 0 and all(s_d[k] == 0 and q_d[k] == 0 for k in range(len(outs), len(idx)))
    return {"pass": not bad and final, "first_bad_layer": bad[0] + 1 if bad else None, "bad_layers": len(bad),
            "synced_differ": s_d[:len(outs)], "queued_differ": q_d[:len(outs)], "queued_max_elems": q_e[:len(outs)],
            "extra_differ": {"synced": s_d[len(outs):], "queued": q_d[len(outs):]}, "final_identical": final}


def recompute_rule(queued: list, lay: dict, n: int, x0, run_layer, bound: float = CHAIN_RECOMPUTE_MAX) -> dict:
    """Rule B: every queued replay's layer-l output vs run_layer(l, that replay's own layer-l input)."""
    per = [-math.inf] * n
    for r in queued:
        for l in range(n):
            i = lay["in"](l)
            x = x0 if i is None else r[i]
            got = run_layer(l, rmsnorm_bf16(x) if lay["norm"] else x)
            v = rel(r[lay["out"](l)], got)
            if per[l] == per[l]:   # a NaN, once seen at a layer, stays (fail-closed)
                per[l] = v if v != v else max(per[l], v)
    worst_l = max(range(n), key=lambda l: per[l] if per[l] == per[l] else math.inf) if n else None
    return {"pass": bool(queued) and all(finite_le(v, bound) for v in per), "max": worst(per), "worst_layer": worst_l + 1 if n else None,
            "per_layer": per, "bound": bound}


def run_chain(mod, keep: list, kind: str, x0, ids, tw, n_synced: int, n_queued: int, layer_fn=None, recompute: bool = True) -> dict:
    """One chain structure at one T: capture (every layer's output kept), synced and queued replays; round 13: the
    bit-exact rule (gated), rules A and B (report only). layer_fn(l, x) replaces the candidate's layer (the stock chain,
    report only); recompute=False skips rule B's eager reruns."""
    import torch

    n = len(keep)
    lay = chain_layout(kind, n)

    def run_layer(l, x):
        if layer_fn is not None:
            return layer_fn(l, x)
        f = keep[l]
        return mod._run(f, x, (ids + f.local_start) % N_GLOBAL, tw)

    def chain(a, b, c):
        if kind == "raw":
            ys, y = [], a
            for l in range(n):
                y = run_layer(l, y)
                ys.append(y)
            return ys
        hs, ys, h = [a], [], a
        for l in range(n):
            y = run_layer(l, rmsnorm_bf16(h))
            h = (h.float() + y.float()).to(h.dtype)
            hs.append(h)
            ys.append(y)
        return hs + ys

    sx = x0.clone()
    g, kept = capture(chain, sx, ids, tw)
    synced = []
    for _ in range(n_synced):
        g.replay()
        torch.cuda.synchronize()
        synced.append([k.clone() for k in kept])
    queued = [[torch.empty_like(k) for k in kept] for _ in range(n_queued)]
    for j in range(n_queued):
        g.replay()
        for k, b in zip(kept, queued[j]):
            b.copy_(k)
    torch.cuda.synchronize()
    outs = [lay["out"](l) for l in range(n)]
    finite = all(bool(torch.isfinite(r[i].float()).all()) for r in synced + queued for i in outs)
    exact = chain_exact(synced, queued, outs, extra=(n,) if kind == "residual" else ())   # round 13: gated
    rule_a = chain_rule(synced, queued, outs)
    rule_b = recompute_rule(queued, lay, n, sx, run_layer) if recompute else \
        {"pass": None, "max": None, "worst_layer": None, "per_layer": None, "bound": CHAIN_RECOMPUTE_MAX, "note": "not run"}
    first = [r[outs[-1]] for r in queued]
    r12 = bool(rule_b["pass"]) and (rule_a["pass"] or kind not in CHAIN_A_GATED)
    rec = {"kind": kind, "layers": n, "synced": len(synced), "queued": len(queued), "finite": finite, "exact": exact,
           "rule_a": {k: v for k, v in rule_a.items() if k != "ratio"}, "rule_a_ratio": rule_a.get("ratio"),
           "rule_b": {k: v for k, v in rule_b.items() if k != "per_layer"}, "rule_b_per_layer": rule_b["per_layer"],
           "max_vs_first_queued": worst(rel(q, first[0]) for q in first[1:]) if len(first) > 1 else None,  # round 11's metric
           "rule_a_gated": False, "rules_ab": "report only (round 13: superseded by the bit-exact rule)", "r12_rules_pass": r12,
           "pass": finite and exact["pass"] and (r12 or not CHAIN_RULES_AB_GATED)}
    if kind == "residual":
        hl = n   # h_n: the residual stream after the last layer (report: amplification through the residual structure)
        rec["final_state_spread"] = {"synced": worst(rel(r[hl], synced[0][hl]) for r in synced[1:]),
                                     "queued": worst(rel(r[hl], synced[0][hl]) for r in queued)}
    del g, sx, synced, queued, kept
    return rec


# ---------------------------------------------------------------------------------------------- stage 7: realscan (report)
def _q(t) -> dict:
    """min / p1 / p50 / p99 / max of a tensor (float64, CPU; subsampled above 16 M values)."""
    import torch

    v = t.detach().double().flatten().cpu()
    if v.numel() > 16_000_000:
        v = v[torch.randperm(v.numel())[:16_000_000]]
    qs = torch.quantile(v, torch.tensor([0.0, 0.01, 0.5, 0.99, 1.0], dtype=torch.float64))
    return dict(zip(("min", "p1", "p50", "p99", "max"), (float(x) for x in qs)))


def stage_realscan(args, out: Path) -> dict:
    """R-K, report only (never part of the qualification): with a real Muse Spark NVFP4 checkpoint mounted
    (--real-ckpt -> M0_REAL_CKPT), for every layer's pre-expert norm: its effective gain (|gain| quantiles, RMS) and
    the row RMS of 4,096 random rows through the real MuseSpark1xRMSNorm (any input row gives the gain's RMS up to eps);
    then, where the expert tensors are recognized, the gate/up accumulator magnitudes before the global scale for 4
    experts of up to 3 layers with those rows, and the share below 2^-7 (stock Marlin's 2^-119 decode is subnormal
    there; tests/out/tiny_activation_probe.json). Absent checkpoint: REPORT 'absent'."""
    import re

    import torch

    res = {"stage": "realscan", "env": env_check(), "verdict": "REPORT"}
    ckpt = Path(os.environ.get("M0_REAL_CKPT", "") or "/nonexistent")
    index = ckpt / "model.safetensors.index.json"
    if not index.exists():
        res["present"] = False
        res["note"] = f"no real checkpoint mounted (M0_REAL_CKPT={os.environ.get('M0_REAL_CKPT')!r})"
        print(f"REALSCAN absent: {res['note']}", flush=True)
        return res
    from safetensors import safe_open
    from sglang.srt.layers.muse_spark_layers import MuseSpark1xRMSNorm

    res["present"] = True
    weight_map = json.loads(index.read_text())["weight_map"]
    cfg = json.loads((ckpt / "config.json").read_text()) if (ckpt / "config.json").exists() else {}
    eps = float(cfg.get("text_config", cfg).get("rms_norm_eps", 1e-6))
    res["rms_norm_eps"] = eps
    norms = sorted((int(m.group(1)), k) for k in weight_map if (m := re.search(r"layers\.(\d+)\..*pre_expert_norm\.weight$", k)))
    res["layers"] = []
    gen = torch.Generator(device="cuda").manual_seed(1)
    rows = {}
    for li, name in norms:
        with safe_open(str(ckpt / weight_map[name]), framework="pt", device="cpu") as f:
            w = f.get_tensor(name)
        n = w.numel()
        norm = MuseSpark1xRMSNorm(n, eps=eps, has_weight=True, zero_centered_gamma=True,
                                  residual_id=2 * li + 2).cuda().to(torch.bfloat16)  # the serving dtype
        with torch.no_grad():
            norm.weight.copy_(w.to(norm.weight.dtype))
        norm.precompute_effective_weight()
        g = norm._get_effective_weight().float()
        y = norm(torch.randn((4096, n), generator=gen, device="cuda").to(torch.bfloat16)).float()
        rows[li] = y[:64].to(torch.bfloat16)
        res["layers"].append({"layer": li, "name": name, "dim": n, "gain_abs": _q(g.abs()), "gain_rms": float(g.pow(2).mean().sqrt()),
                              "post_norm_row_rms": _q(y.pow(2).mean(-1).sqrt())})
    if res["layers"]:
        res["post_norm_row_rms_over_layers"] = _q(torch.tensor([r["post_norm_row_rms"]["p50"] for r in res["layers"]]))
        print(f"REALSCAN {len(res['layers'])} pre-expert norms; median post-norm row RMS over layers "
              f"{res['post_norm_row_rms_over_layers']}", flush=True)
    res["accumulators"] = []
    lut = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0), device="cuda")
    for li in [x for x in (2, 31, 59) if x in rows]:
        keys = [k for k in weight_map if f"layers.{li}." in k and "experts" in k]
        codes = [k for k in keys if re.search(r"(gate_up_proj|w13)(\.weight)?$", k)]
        scales = [k for k in keys if re.search(r"(gate_up_proj|w13)(_weight_scale|\.weight_scale)$", k)]
        if len(codes) != 1 or len(scales) != 1:
            res["accumulators"].append({"layer": li, "skipped": f"expert tensors not recognized: {keys[:6]}"})
            continue
        with safe_open(str(ckpt / weight_map[codes[0]]), framework="pt", device="cpu") as fc, \
             safe_open(str(ckpt / weight_map[scales[0]]), framework="pt", device="cpu") as fs:
            for e in range(4):
                c = fc.get_slice(codes[0])[e].cuda().view(torch.uint8).long()
                sf = fs.get_slice(scales[0])[e].cuda().view(torch.float8_e4m3fn).float()
                wq = torch.stack((lut[c & 15], lut[c >> 4]), -1).reshape(c.shape[0], -1) * sf.repeat_interleave(16, dim=1)
                acc = rows[li].float() @ wq.T
                res["accumulators"].append({"layer": li, "expert": e, "abs": _q(acc.abs()),
                                            "share_below_2^-7": float((acc.abs() < 2.0 ** -7).double().mean())})
                print(f"REALSCAN L{li} expert {e}: |acc| {res['accumulators'][-1]['abs']}, below 2^-7 "
                      f"{res['accumulators'][-1]['share_below_2^-7']:.2e}", flush=True)
    return res


# ---------------------------------------------------------------------------------------------- summary (no torch)
STAGE_DIRS = {"1": [("01_build", "build")], "2": [("02_numerics", "numerics")], "3": [("03_soak", "soak")],
              "4": [("04_timing", "timing"), ("04b_nsys", "nsys")], "5": [("05_controls", "controls")],
              "6": [("06_startup", "startup")]}


OK_VERDICTS = {"timing": ("REPORT",), "nsys": ("REPORT",)}  # every other qualification stage must say PASS


def p4_check(csv: Path) -> dict:
    """dev/research/timing_table/tools/p4_validity.py on one stage's clock log: rc 0 VALID, 1 INVALID, 2 INSUFFICIENT;
    anything else (tool error, missing log) is ERROR."""
    tool = REPO / "dev/research/timing_table/tools/p4_validity.py"
    if not csv.exists() or csv.stat().st_size == 0:
        return {"verdict": "ERROR", "detail": f"missing clock log {csv.name}"}
    r = subprocess.run([sys.executable, str(tool), str(csv)], capture_output=True, text=True)
    v = {0: "VALID", 1: "INVALID", 2: "INSUFFICIENT"}.get(r.returncode, "ERROR")
    return {"verdict": v, "rc": r.returncode, "detail": (r.stdout.strip() or r.stderr.strip())[-300:]}


def read_env(root: Path) -> dict:
    env = {}
    p = root / "batch_env.txt"
    if p.exists():
        for line in p.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env


def load_json(path: Path) -> dict:
    """A stage JSON as a dict; {} if missing or unreadable (every check that needs a field then fails closed)."""
    try:
        d = json.loads(path.read_text())
    except Exception:  # noqa: BLE001
        return {}
    return d if isinstance(d, dict) else {}


def stage_status(root: Path, d: str, name: str, local: bool) -> dict:
    """One requested stage: skipped marker, exit code, JSON verdict, clock-log validity; timing needs VALID clocks."""
    st = {"dir": d, "stage": name}
    if (root / f"{d}.skipped").exists():
        st.update(status="SKIPPED", detail=(root / f"{d}.skipped").read_text().strip())
        return st
    sd = root / d
    js = sd / "run" / f"stage_{name}.json"
    ec = sd / "exitcode"
    st["exitcode"] = ec.read_text().strip() if ec.exists() else None
    dj = load_json(js)
    st["verdict"] = dj.get("verdict", "MISSING") if js.exists() else "MISSING"
    st["p4"] = {"verdict": "NOT CHECKED (local)"} if local else p4_check(sd / f"clk_{name}.csv")
    ok = st["verdict"] in OK_VERDICTS.get(name, ("PASS",)) and st["exitcode"] == "0"
    if name == "soak" and js.exists() and not local:
        ok = ok and bool(dj.get("mandatory_soak_complete"))
    if name == "nsys":  # round 9: the report's content, the stage's gate evidence and its pooled small-T record
        why, seen = nsys_problems(sd, local)
        chk = load_json(sd / "nsys_check.json")   # and the launcher's own check of the same directory must have passed
        if chk.get("ok") is not True or chk.get("problems"):
            why.append(f"the launcher's nsys content check: {(chk.get('problems') or ['no nsys_check.json'])[:3]}")
        st["nsys_ranges"] = seen
        if why:
            st["nsys_problems"] = why[:12]
            st["verdict"] = f"{st['verdict']}, content NOT OK ({len(why)}: {why[:3]})"
            ok = False
    if name == "timing":  # round 9 (B-R8-1): durations, ratios and mandatory gate evidence, also off the box
        shapes = dj.get("shapes") if isinstance(dj.get("shapes"), list) else []
        required = tuple(sorted({sh.get("T") for sh in shapes if isinstance(sh, dict) and isinstance(sh.get("T"), int)})) \
            if local else SERVING_T
        ua = dj.get("unavailable_arms") if isinstance(dj.get("unavailable_arms"), dict) else {}
        ev = timing_evidence_problems(shapes, required, local) + small_t_evidence_problems(
            dj.get("small_t_gate"), local, unavailable=set(ua), measured=timing_measured(dj))
        if ev:
            st["timing_evidence"] = ev[:12]
            st["verdict"] = f"{st['verdict']}, evidence NOT OK ({len(ev)}: {ev[:3]})"
            ok = False
    if name == "timing" and not local:
        if TIMING_CLOCK_RULE == "p4" and st["p4"]["verdict"] != "VALID":
            st["verdict"] = f"INVALID (clocks: P4 {st['p4']['verdict']})"
            ok = False
        if TIMING_CLOCK_RULE == "rounds":  # round 6: the stage's own per-round NVML clock rule decides, fail-closed
            cr = dj.get("clock_rule") or {}
            st["clock_rule"] = {k: cr.get(k) for k in ("verdict", "expected_sm_mhz", "observed_modal_sm_mhz", "off_clock_reads",
                                                       "reads", "slowdown_reads", "why")}
            inv = serving_inventory_problems(dj.get("shapes") or [])
            if cr.get("verdict") != "VALID" or inv:
                st["verdict"] = f"INVALID (clocks: per-round rule {cr.get('verdict')}: {(cr.get('why') or []) + inv})"
                ok = False
    gated = (TIMING_CLOCK_RULE == "p4") if name == "timing" else P4_GATES_CORRECTNESS_STAGES
    st["status"] = "OK" if ok else "NOT OK"
    st["p4_gated"] = gated and not local
    st["p4_ok"] = local or not gated or st["p4"]["verdict"] == "VALID"
    return st


def summary_lines(d: dict) -> list:
    st, lines = d.get("stage"), []
    if st == "build":
        lines.append(f"  - 8 ranks racing on the default builds: wall {d.get('ranks_wall_s')} s, per rank "
                     f"{[r.get('wall_s') for r in d.get('ranks', [])]}; build child CUDA contexts {d.get('child_primary_ctx')}")
        lines.append(f"  - other builds in parallel: {d.get('extra_wall_s')} s; stock prepare + first calls {d.get('stock_first_calls_s')} s "
                     f"(prepare {d.get('stock_prepare_s')} s; first / second call per T "
                     f"{[(c['T'], c['first_s'], c['second_s']) for c in d.get('stock_calls', [])]})")
        lines += [f"  - FAILED build {b.get('variant')} {b.get('defines')}: full compiler log `run/{b.get('full_log')}`"
                  for b in d.get("extra_builds", []) if not b.get("ok")]
        lines += [f"  - FAILED rank: full log `run/{r.get('full_log')}`" for r in d.get("ranks", []) if r.get("full_log")]
    if st == "numerics":
        aa = d.get("stock_aa", [])
        if aa:
            lines.append(f"  - stock A/A ({len(aa)} cases): batch max {worst(a['batch'] for a in aa):.2e}, row max "
                         f"{worst(a['row'] for a in aa):.2e}, bit-identical min {min(a['bit'] for a in aa):.4f}")
        for config in CONFIGS:
            g = [c for c in d.get("cases", []) if c["variant"] == CAND and c["config"] == config]
            if g:
                vm = [c["vs_marlin"] for c in g if "vs_marlin" in c]
                be = [c["marlin_bit_equal"] for c in g if "marlin_bit_equal" in c]
                lines.append(f"  - {CAND} {config}: {len(g)} cases; vs oracle max {worst(c['vs_oracle'] for c in g):.2e}, "
                             f"row max {worst(c['row_vs_oracle'] for c in g):.2e}"
                             + (f"; vs stock max {worst(vm):.2e} median {statistics.median(vm):.2e}, row max "
                                f"{worst(c['row_vs_marlin'] for c in g if 'row_vs_marlin' in c):.2e}, bit-identical min "
                                f"{min(be):.3f}" if vm else "")
                             + f"; independent reference = module oracle on {sum(1 for c in g if c.get('indep_bit_equal') == 1.0)}/{len(g)}")
        for v in CONTROLS:
            g = [c for c in d.get("cases", []) if c["variant"] == v and "vs_marlin" in c]
            if g:
                worst_bit = min(g, key=lambda c: c["marlin_bit_equal"] if c["marlin_bit_equal"] == c["marlin_bit_equal"] else -1.0)
                lines.append(f"  - {v} control (report only): {len(g)} stock-compared cases; vs stock median "
                             f"{statistics.median(c['vs_marlin'] for c in g):.2e}; bit-identical min {worst_bit['marlin_bit_equal']:.4f} "
                             f"({worst_bit['config']} {worst_bit['kind']}@{worst_bit['lo']} {worst_bit['case']})")
        pe = [c for c in d.get("cases", []) if c["variant"] == CAND and "m0b_bit_equal" in c]
        if pe:
            no_sub = [c for c in pe if not any((c.get("stock_subnormal_share") or {"x": 1}).values())]
            lines.append(f"  - report only: {CAND} vs the M0b control on identical inputs: {sum(1 for c in pe if c['m0b_bit_equal'] == 1.0)}/"
                         f"{len(pe)} bit-identical; without any completed output below 2^-7: "
                         f"{sum(1 for c in no_sub if c['m0b_bit_equal'] == 1.0)}/{len(no_sub)} bit-identical (M0b's rounding differs "
                         f"only there; M0c's / M0d's merge can differ at >= 3-share units)")
        pc = [c for c in d.get("cases", []) if c["variant"] == CAND and "m0c_bits_identical" in c]
        if pc:
            diff = [c for c in pc if not c["m0c_bits_identical"]]
            lines.append(f"  - report only (round 13): {CAND} vs the M0c control on identical inputs: {len(pc) - len(diff)}/{len(pc)} "
                         f"bit-identical (M0d's merge is M0c's wherever no split unit has >= 3 shares); the others: bit-identical "
                         f"share min {min((c['m0c_bit_equal'] for c in diff), default=1.0):.4f}, rel L2 max "
                         f"{worst(c['vs_m0c'] for c in diff) if diff else 0.0:.2e} (" + ", ".join(c["case"] for c in diff[:8]) + ")")
        ref = [c for c in d.get("cases", []) if c["variant"] == CAND and "exact_marlin_bit_equal" in c and c["class"] != "tiny"]
        if ref:
            def low(k):
                c = min(ref, key=lambda c: c[k] if c[k] == c[k] else -1.0)
                return f"{c[k]:.4f} ({c['config']} {c['kind']}@{c['lo']} {c['case']})"
            sub = max(ref, key=lambda c: c["stock_subnormal_share"]["gemm2"])
            far = max(ref, key=lambda c: c["vs_exact"] if c["vs_exact"] == c["vs_exact"] else math.inf)
            lines.append(f"  - report only: exact model vs stock bit min {low('exact_marlin_bit_equal')}; stock-scale model vs stock "
                         f"bit min {low('stock_scale_marlin_bit_equal')}; down-GEMM outputs < 2^-7 max "
                         f"{sub['stock_subnormal_share']['gemm2']:.3f} ({sub['config']} {sub['kind']}@{sub['lo']} {sub['case']}); "
                         f"{CAND} farthest from the exact model {far['vs_exact']:.2e} ({far['config']} {far['kind']}@{far['lo']} "
                         f"{far['case']})")
        for sd in d.get("stock_defects", []):
            lines.append(f"  - stock defect (reported, not gated; T3 decision before the run) {sd['variant']} {sd['config']} "
                         f"{sd['kind']}@{sd['lo']} {sd['case']}: stock vs that variant's oracle {sd['oracle_vs_marlin']:.2e}, "
                         f"variant vs stock {sd['vs_marlin']:.2e} (bit {sd['marlin_bit_equal']}), variant vs its oracle "
                         f"{sd['vs_oracle']:.2e} (gated)")
    if st in ("timing", "nsys") and d.get("unavailable_arms"):
        lines.append(f"  - UNAVAILABLE control arms (reported, not timed / profiled): {d['unavailable_arms']}")
    if st == "timing":
        if d.get("gpu_clock_info"):
            lines.append(f"  - GPU clocks (NVML): {d['gpu_clock_info']}; P4 of this stage (reported): {d.get('p4_self', {}).get('verdict')}")
        for sh in [s for s in d.get("shapes") or [] if isinstance(s, dict)]:
            g = sh.get("gate") if isinstance(sh.get("gate"), dict) else {}
            lines.append(f"  - T{sh.get('T')} [clocks {sh.get('clock', '-')}, {sh.get('clean_rounds', '-')}/{sh.get('rounds')} clean rounds]: "
                         + ", ".join(f"{n} {fmt(v / 1e3 if finite_pos(v) else v, '.1f')} us" for n, v in (sh.get("median_ns") or {}).items())
                         + " | " + ", ".join(f"{k} {fmt(v.get('median'), '.4f')} [{fmt(v.get('p10'), '.4f')}, {fmt(v.get('p90'), '.4f')}]"
                                             for k, v in (sh.get("paired_ratio") or {}).items() if isinstance(v, dict))
                         + (f" | bad durations {sh['bad_durations']}" if sh.get("bad_durations") else "")
                         + f" | gate: {CAND} vs oracle {fmt(g.get(f'{CAND}:oracle'))} / row {fmt(g.get(f'{CAND}:oracle_row'))}; stock vs "
                         f"{CAND} {fmt(g.get('stock:vs_cand'))} (bit {fmt(g.get('stock:vs_cand_bit'), '.4f')}), vs oracle "
                         f"{fmt(g.get('stock:vs_oracle'))} (bit {fmt(g.get('stock:vs_oracle_bit'), '.4f')})"
                         + (f" | clock-sensitive {sh['clock_sensitive']}" if sh.get("clock_sensitive") else ""))
        ev = (d.get("timing_evidence") or {}).get("problems") if isinstance(d.get("timing_evidence"), dict) else None
        if ev:
            lines.append(f"  - timing evidence problems (stage): {ev[:6]}")
    if st == "soak":
        lines.append(f"  - mandatory_soak_complete: {d.get('mandatory_soak_complete')}")
        for r in d.get("runs", []):
            lines.append(f"  - {CAND} {r.get('config')} T{r.get('T')}: {'PASS' if r.get('pass') else 'FAIL'} fail {r.get('fail')}/"
                         f"{r.get('N')}, synced fail {len(r.get('synced_fail', []))}, max vs synced {r.get('max_vs_synced', 0):.2e}, "
                         f"vs oracle {r.get('max_vs_oracle', 0):.2e}; not bit-identical (round 13, gated): synced "
                         f"{r.get('synced_bits_differ')}, queued {r.get('queued_bits_differ')}")
        if d.get("mixed"):
            mx = d["mixed"]
            lines.append(f"  - mixed: {'PASS' if mx.get('pass') else 'FAIL'} fail {mx.get('fail')}/{mx.get('steps')}, synced fail "
                         f"{len(mx.get('synced_fail', []))}, max vs synced {mx.get('max_vs_synced', 0):.2e}, not bit-identical "
                         f"{mx.get('bits_differ', 0)}")
        for p in d.get("prefill", []):
            lines.append(f"  - prefill T{p['T']}: {'PASS' if p['pass'] else 'FAIL'} max vs synced {p['max_vs_synced']:.2e}, not "
                         f"bit-identical {p.get('bits_differ')}")
        sd = d.get("stock_determinism") if isinstance(d.get("stock_determinism"), dict) else {}
        if sd:
            lines.append(f"  - stock determinism (report only, never gated): " + ("; ".join(
                f"T{r.get('T')} {'bit-repeatable' if r.get('bit_repeatable') else 'NOT bit-repeatable'} (synced "
                f"{r.get('synced_bits_differ')}, queued {r.get('queued_bits_differ')}/{r.get('N')} differ; spread "
                f"{fmt(r.get('synced_spread_max'))})" for r in sd.get("runs") or []) or sd.get("error", "no runs")))
    if st == "controls":
        lines += [f"  - {'OK ' if c['ok'] else 'BAD'} {c['check']}" for c in d.get("checks", [])]
    if st == "startup":
        ls = [r for r in d.get("layers", []) if "prepare_s" in r]
        if ls:
            later = statistics.median(r["prepare_s"] for r in ls[1:]) if len(ls) > 1 else "-"
            lines.append(f"  - {len(ls)} layers: first prepare {ls[0]['prepare_s']} s, later median {later} s, sum "
                         f"{d.get('prepare_sum_s')} s; banks {d.get('banks_gib')} GiB, scratch {d.get('scratch_gib')} GiB x "
                         f"{d.get('scratch_sets')}; memory {d.get('memory')}")
        for c in [x for x in d.get("chains") or [] if isinstance(x, dict)]:
            a = c.get("rule_a") if isinstance(c.get("rule_a"), dict) else {}
            b = c.get("rule_b") if isinstance(c.get("rule_b"), dict) else {}
            ex = c.get("exact") if isinstance(c.get("exact"), dict) else {}
            ss, qs = a.get("synced_spread") or [None], a.get("queued_spread") or [None]
            lines.append(f"  - chain T{c.get('T')} {c.get('kind', 'raw')}: {'PASS' if c.get('pass') else 'FAIL'}; bit-exact (gated, round 13) "
                         f"{ex.get('pass')} (first differing layer {ex.get('first_bad_layer')}, final output identical "
                         f"{ex.get('final_identical')}); report only: rule A max ratio "
                         f"{fmt(a.get('max_ratio'))} (bound {a.get('c')} x max(S, {a.get('floor')}); first bad layer "
                         f"{a.get('first_bad_layer')}), rule B worst {fmt(b.get('max'))} at layer {b.get('worst_layer')} (bound "
                         f"{b.get('bound')}); last-layer spread synced {fmt(ss[-1])} / queued {fmt(qs[-1])}"
                         + (f"; residual stream h_L spread {c['final_state_spread']}" if c.get("final_state_spread") else "")
                         + (f"; round 11's max vs first queued {fmt(c.get('max_vs_first_queued'))}" if "max_vs_first_queued" in c else
                            f"; max vs first {fmt(c.get('max_vs_first'))}"))
        sc = d.get("stock_chains") if isinstance(d.get("stock_chains"), dict) else {}
        if sc:
            lines.append("  - stock chains (report only, never gated): " + ("; ".join(
                f"T{c.get('T')} {c.get('kind')} {'bit-repeatable' if c.get('bit_repeatable') else 'NOT bit-repeatable (first differing layer ' + str(c.get('first_differing_layer')) + ')'}"
                for c in sc.get("chains") or []) or sc.get("error", "none")))
    return lines + small_t_lines(d)


def small_t_lines(d: dict) -> list:
    """Round 9, report only (Kimi's r8 risk note): per prepared layer the module self-test's small-T worst row and pooled
    value next to their bounds, and the timing / nsys stage's own pooled pre-timing gate."""
    lines = []
    recs = [(f"{r.get('variant')} {r.get('config')} {r.get('kind')}", r.get("small_t")) for r in d.get("prepares") or []
            if isinstance(r, dict)]
    recs += [(f"{CAND} layer {r.get('i')}", r.get("small_t")) for r in d.get("layers") or [] if isinstance(r, dict)]
    ran = [(tag, s) for tag, s in recs if isinstance(s, dict) and s.get("ran")]
    if recs:
        lines.append(f"  - small-T margin, module self-test (report only): {len(ran)} of {len(recs)} prepares ran T = 1..7 (the module "
                     f"runs them on the first prepare per (device, defines); later layers run its short sweep)")
    for tag, s in ran:
        lines.append(f"    - {tag}: worst row {fmt(s.get('row_max'))} at T{s.get('row_max_T')} (bound {s.get('row_tol')}, headroom "
                     f"x{s.get('row_headroom')}); pooled {fmt(s.get('pooled'))} over {s.get('pooled_rows')} rows (bound "
                     f"{s.get('pooled_tol')}, headroom x{s.get('pooled_headroom')})")
    g = d.get("small_t_gate")
    if isinstance(g, dict):
        for n, a in (g.get("arms") or {}).items():
            a = a if isinstance(a, dict) else {}
            lines.append(f"  - pre-timing small-T gate {n}: pooled {fmt(a.get('pooled'))} over {a.get('rows')} rows (bound "
                         f"{MODULE_GATES['_POOLED_SMALL_TOL']}), worst row {fmt(a.get('row_max'))} at T{a.get('row_max_T')} (bound "
                         f"{MODULE_GATES['_ROW_TOL']})")
        s = g.get("stock") if isinstance(g.get("stock"), dict) else {}
        lines.append(f"  - pre-timing small-T gate stock ({s.get('rows')} rows): pooled vs {CAND} {fmt(s.get('vs_cand'))} (bit "
                     f"{fmt(s.get('vs_cand_bit'), '.4f')}), vs its oracle {fmt(s.get('vs_oracle'))} (bit {fmt(s.get('vs_oracle_bit'), '.4f')}); "
                     f"bounds {STOCK_CAPTURE}")
    return lines


LOCAL_LABEL = "LOCAL PLUMBING ONLY: stub kernel on a non-box GPU, not a box qualification"   # round 10


def mode_problems(root: Path, env: dict, local: bool, dirs) -> list:
    """Round 10 (Sol B-R9-1; summary and nsyscheck side): the recorded mode must match the recorded hardware. local=1
    only on non-box hardware (the launcher's GPU names and compute capabilities in batch_env.txt, and every listed stage's
    own env record); local=0 only on an H200 (batch_env.txt) with every listed stage's env on SM90 and local false. A
    stage that passed must carry its hardware record."""
    why = []
    if env.get("local") not in ("0", "1"):
        why.append(f"batch_env.txt local={env.get('local')!r} (0 or 1 required)")
    names = ";".join(x for x in (env.get("gpu_all"), env.get("gpu")) if x)
    ccs = [c.strip() for c in (env.get("gpu_cc") or "").split(";") if c.strip()]
    if local and (any(k in names for k in BOX_GPU_NAMES) or "9.0" in ccs):
        why.append(f"local plumbing mode recorded on box hardware ({names}; compute capability {ccs or 'unrecorded'})")
    if not local and "H200" not in (env.get("gpu") or ""):
        why.append(f"box mode recorded on {env.get('gpu')!r}, not an H200")
    for d, name in dirs:
        js = root / d / "run" / f"stage_{name}.json"
        if not js.exists():
            continue
        dj = load_json(js)
        e = dj.get("env")
        if not isinstance(e, dict):
            if dj.get("verdict") in ("PASS", "REPORT"):
                why.append(f"{name}: a {dj.get('verdict')} stage without its hardware record")
            continue
        dev, cap, el = e.get("device"), e.get("capability"), e.get("local")
        if el is not local:
            why.append(f"{name}: stage env local={el!r} contradicts batch_env.txt local={int(local)}")
        if local and box_hardware(dev, cap):
            why.append(f"{name}: local plumbing stage on box hardware {dev} {cap}")
        if not local and not (isinstance(cap, list) and cap == [9, 0] and "H200" in str(dev or "")):
            why.append(f"{name}: box stage on {dev} {cap}, not an SM90 H200")
    return why


def stage_nsyscheck(args) -> int:
    """Round 9: the launcher's content check of the nsys pass, run after `nsys stats` on the stage directory (no torch, no
    GPU work): writes nsys_check.json; exit 0 only if nsys_problems finds nothing. The summary repeats it independently."""
    sd = Path(args.results)
    env = read_env(sd.parent)    # round 10 (Sol B-R9-1): the mode is the run's recorded one, checked against its hardware
    local = env.get("local") == "1"
    why, seen = nsys_problems(sd, local)
    why = [f"mode: {w}" for w in mode_problems(sd.parent, env, local, [(sd.name, "nsys")])] + why
    if "nsyscheck" in FORCE_SET:   # local preflight run D only: proves the launcher's judge and the summary read this check
        if not LOCAL:
            raise SystemExit("M0_BOX_FORCE_FAIL is a local-preflight hook only")
        why.append("injected by M0_BOX_FORCE_FAIL (local preflight)")
    write_json(sd / "nsys_check.json", {"ok": not why, "problems": why, "ranges": seen, "local": local, "utc": now()})
    for w in why[:20]:
        print(f"NSYS_CHECK problem: {w}")
    for k, v in seen.items():
        print(f"NSYS_CHECK {k}: {v}")
    print(f"NSYS_CHECK {'OK' if not why else 'NOT OK'} ({len(seen)} planned ranges, {'local plumbing' if local else 'box'} plan)",
          flush=True)
    return 0 if not why else 1


def stage_summary(args, out) -> int:
    """Authenticates the requested-stage inventory; exit 0 only if every requested stage is OK and every GATED clock check
    of a box run passes (round 6: timing's per-round NVML rule; the P4 logs are reported, gated only with
    P4_GATES_CORRECTNESS_STAGES / TIMING_CLOCK_RULE = "p4"). QUALIFICATION PASS needs all of stages 1-6 requested and OK."""
    root = Path(args.results)
    env = read_env(root)
    local = env.get("local") == "1"
    requested = [s for s in env.get("stages", "").split(",") if s]
    states, problems = [], []
    if not requested:
        problems.append("batch_env.txt has no stages= line")
    for s in requested:
        for d, name in STAGE_DIRS.get(s, [(None, f"unknown stage {s}")]):
            if d is None:
                problems.append(f"unknown stage {s}")
                continue
            st = stage_status(root, d, name, local)
            states.append(st)
            if st["status"] != "OK":
                problems.append(f"{name}: {st['status']} ({st.get('verdict', st.get('detail'))}, exit {st.get('exitcode')})")
            elif not st.get("p4_ok", True):
                problems.append(f"{name}: clock log P4 {st['p4']['verdict']} ({st['p4'].get('detail', '')})")
    # round 10 (Sol B-R9-1): the recorded mode must match the recorded hardware, run-wide and in every stage
    problems += [f"mode: {w}" for w in mode_problems(root, env, local, [x for s in requested for x in STAGE_DIRS.get(s, [])])]
    full = sorted(requested) == sorted(STAGE_DIRS)
    ok = not problems
    qual = ("PASS" if full else "PARTIAL") if ok else "FAIL"
    mode = "local plumbing" if local else "box"
    summary = {"results": str(root), "requested": requested, "local": local, "mode": mode, "stages": states,
               "problems": problems, "qualification": qual, "utc": now()}
    lines = [f"# {CAND.upper()} qualification summary ({summary['utc']})" + (f" -- {LOCAL_LABEL}" if local else ""), "",
             f"results: `{root}`", "",
             f"**QUALIFICATION {qual}** (requested stages {','.join(requested) or '-'}; local={int(local)}; mode: {mode})", ""]
    lines += [f"- problem: {p}" for p in problems] + ([""] if problems else [])
    for st in states:
        p4v = st.get("p4", {}).get("verdict", "-")
        lines.append(f"- **{st['stage']}** ({st['dir']}): {st['status']} -- verdict {st.get('verdict', '-')}, exit "
                     f"{st.get('exitcode', '-')}, P4 {p4v}" + ("" if st.get("p4_gated", True) or p4v in ("-", "VALID")
                                                             else " (reported, not gated: round-6 clock rules)")
                     + (f" -- {st['detail']}" if st.get("detail") else ""))
        if st.get("p4", {}).get("detail") and p4v not in ("-", "VALID", "NOT CHECKED (local)"):
            lines.append(f"  - P4: {st['p4']['detail'][:240]}")
        if st.get("clock_rule"):
            lines.append(f"  - per-round clock rule: {st['clock_rule']}")
        for key in ("timing_evidence", "nsys_problems"):
            if st.get(key):
                lines.append(f"  - {key.replace('_', ' ')} (summary re-check): {st[key][:6]}")
        if st.get("nsys_ranges"):
            lines.append(f"  - nsys mandatory ranges: " + "; ".join(f"{k}: {v.get('kernel_instances')} x {v.get('kernel')}"
                                                                 for k, v in st["nsys_ranges"].items()))
        js = root / st["dir"] / "run" / f"stage_{st['stage']}.json"
        if js.exists():
            d = load_json(js)
            if d.get("why"):
                lines.append(f"  - why: {'; '.join(d['why'][:6])}")
            if d.get("error"):
                lines.append(f"  - error: {d['error']}")
            lines += summary_lines(d)
    rs = root / "07_realscan" / "run" / "stage_realscan.json"
    if rs.exists():
        d = json.loads(rs.read_text())
        summary["realscan"] = {k: d.get(k) for k in ("present", "note", "rms_norm_eps", "post_norm_row_rms_over_layers")}
        lines += ["", f"- realscan (report only, not part of the qualification): present={d.get('present')} "
                      f"{d.get('note', '')} median post-norm row RMS over layers {d.get('post_norm_row_rms_over_layers')}"]
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")
    write_json(root / "SUMMARY.json", summary)
    for st in states:
        print(f"M0QUAL {st['stage']} {st['status']} verdict {st.get('verdict')} exit {st.get('exitcode')} "
              f"P4 {st.get('p4', {}).get('verdict')}")
    for p in problems:
        print(f"M0QUAL problem: {p}")
    print(f"M0QUAL QUALIFICATION {qual}" + (f" ({LOCAL_LABEL})" if local else ""))
    return 0 if ok else 1


STAGES = {"build": stage_build, "numerics": stage_numerics, "soak": stage_soak, "timing": stage_timing,
          "nsys": stage_nsys, "controls": stage_controls, "startup": stage_startup, "realscan": stage_realscan}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=[*STAGES, "summary", "nsyscheck"])
    ap.add_argument("--out", help="the stage's own new directory (created here; must not exist)")
    ap.add_argument("--results", help="summary: the batch results directory; nsyscheck: the nsys stage directory")
    ap.add_argument("--quick", action="store_true", help="local plumbing sizes only")
    ap.add_argument("--sizes", default=None)
    ap.add_argument("--ranks", type=int, default=8)
    ap.add_argument("--rank-timeout", type=int, default=1500)
    ap.add_argument("--build-workers", type=int, default=8)
    ap.add_argument("--replays", type=int, default=2000)
    ap.add_argument("--inputs", type=int, default=16)
    ap.add_argument("--ring", type=int, default=64)
    ap.add_argument("--synced", type=int, default=3)
    ap.add_argument("--flush-mb", type=int, default=512)
    ap.add_argument("--gate-us", type=float, default=300.0)
    ap.add_argument("--rounds", type=int, default=1000)
    ap.add_argument("--rounds-other", type=int, default=300)
    ap.add_argument("--prefill-rounds", type=int, default=30)
    ap.add_argument("--nsys-reps", type=int, default=NSYS_PLAN["box"]["reps"])
    ap.add_argument("--layers", type=int, default=60)
    ap.add_argument("--chain-replays", type=int, default=CHAIN_QUEUED)   # round 12: the queued replays
    ap.add_argument("--chain-synced", type=int, default=CHAIN_SYNCED)
    ap.add_argument("--chain-t", type=lambda s: tuple(int(x) for x in s.split(",")), default=None)   # round 13: local only
    args = ap.parse_args()
    default_sizes = {"soak": DECODE_T, "timing": TIMING_T, "nsys": SERVING_T}.get(args.stage, SERVING_T)
    args.sizes = tuple(int(s) for s in args.sizes.split(",")) if args.sizes else default_sizes
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.stage == "summary":
        return stage_summary(args, None)
    if args.stage == "nsyscheck":
        return stage_nsyscheck(args)
    mode_gate(args.stage)   # round 10: before the stage directory exists
    out = Path(args.out)
    out.mkdir(parents=False, exist_ok=False)  # never reuse a stage directory
    print(f"M0QUAL {args.stage} START {now()} out={out} local={int(LOCAL)}", flush=True)
    try:
        if args.stage in FORCE_SET:
            res = {"stage": args.stage, "env": env_check(),  # refuses the hook off LOCAL; round 10: keeps the hardware record
                   "verdict": "FAIL", "why": ["injected by M0_BOX_FORCE_FAIL (local preflight)"]}
        else:
            res = STAGES[args.stage](args, out)
    except Exception as exc:  # noqa: BLE001
        part = _PARTIAL.pop("res", None) or {}   # round 8: keep what the stage had recorded (clock info, prepares, arms)
        res = {**{k: v for k, v in part.items() if k not in ("verdict", "why")}, "stage": args.stage,
               "verdict": "INVALID" if "[path] gate" in str(exc) else "CRASH",
               "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-4000:]}
    res["args"] = vars(args)
    res["finished_utc"] = now()
    write_json(out / f"stage_{args.stage}.json", res)
    print(f"M0QUAL {args.stage} VERDICT {res['verdict']}" + (f" ({res.get('error')})" if res.get("error") else ""), flush=True)
    return EXIT.get(res["verdict"], 4)


if __name__ == "__main__":
    sys.exit(main())
