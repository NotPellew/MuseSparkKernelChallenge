#!/usr/bin/env python3
"""M0b H200 qualification stages (serving Rank A, round 2 after reviews R-S / R-K, 2026-11-03). Plain scripts.

M0b is the serving release candidate; M0 is only a numerics / timing control arm. Runs inside the judge image
(lmsysorg/sglang:dev-muse-spark-open), started by run_m0_qual.sh, one stage per process, in decision order:
  build     1: cold JIT as 8 concurrent "ranks" racing for torch's build lock on the default builds, the other builds
            in parallel, the build child's CUDA contexts, every build loaded and run once, stock Marlin's first calls
  numerics  2: M0b vs stock Marlin and vs the boundary oracle at all 8 EP offsets, T = 1..1024 and a 16,384-token
            prefill, isolation / one-local / hot / uniform / no-local routes, zero / small / large activations; per
            batch, row and expert errors, bit-identical shares; both Arm A configurations; M0 as a control
  soak      3: CUDA-graph capture + 2,000 queued replays vs synced per decode / verify T, both Arm A configurations;
            a mixed run (two layers sharing scratch, graph / eager and bucket transitions, side-stream traffic);
            prefill tails and multi-chunk prefill repeated eagerly
  timing    4: CUDA-graph replay timing: stock, M0 control, M0b in all four Arm A combinations, M0b A/A
  nsys      4b: one separate nsys pass on the same arms (run under `nsys profile` by the launcher)
  controls  5: refusal / off / failure paths (master switch off, build failure, self-test failure, bad norm / map /
            expert TP, concurrent-mode guard, hang watchdog) and the real SGLang hook's accept / refuse branches
  startup   6: 60 layers prepared in one process: per-layer time, memory ledger, 60-layer chain graphs
  summary   reads the stage JSONs (no torch), writes SUMMARY.json and REPORT.md
Pass rules: README.md (pre-registered before any box run). M0_BOX_LOCAL=1 (local_preflight.sh) runs every stage on a
non-SM90 card with the WGS kernel stubbed (identity on rows with a local route; stage 1 builds a stub extension
through the real build path): plumbing only, never evidence. Tooling, never a submission.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import math
import os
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
ART = {"m0": M0DIR / "out/overlay" / MODULE_REL, "m0b": M0DIR / "out_m0b/overlay" / MODULE_REL}
ART_MD5 = {"m0": "096fc67138b94cfbd1dc6cc14c05e6e9", "m0b": "7af36a5da90cd6a4e7c3a1116cf182cd"}
LOCAL = os.environ.get("M0_BOX_LOCAL") == "1"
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
VS_MARLIN_MAX = 1.5e-3              # pre-registered (README): every gated M0b case vs stock Marlin
VS_MARLIN_MEDIAN_MAX = 1e-3         # pre-registered: median over the gated cases, per Arm A configuration
BIT_EQUAL_MEDIAN_MIN = 0.90         # pre-registered: median bit-identical share M0b vs stock Marlin, per configuration
SOAK_VS_SYNCED_MAX = 1e-3           # pre-registered: queued vs the same input's first synced output
SOAK_ORACLE_MARGIN = 1.5            # pre-registered: queued vs oracle <= 1.5 x the self-test bound
NATIVES = ("gate_up_proj", "gate_up_proj_weight_scale", "gate_up_proj_weight_scale_2", "down_proj",
           "down_proj_weight_scale", "down_proj_weight_scale_2")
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


def env_check() -> dict:
    import torch

    cap = torch.cuda.get_device_capability()
    info = {"device": torch.cuda.get_device_name(), "capability": list(cap), "torch": torch.__version__, "local": LOCAL,
            "module_md5": {v: md5(p) for v, p in ART.items()}, "utc": now()}
    for v, p in ART.items():
        if info["module_md5"][v] != ART_MD5[v]:
            raise SystemExit(f"PIN MISMATCH {v}: {p} md5 {info['module_md5'][v]} != {ART_MD5[v]}")
    if not LOCAL and tuple(cap) != (9, 0):
        raise SystemExit(f"box stages need an SM90 H200, got {info['device']} sm_{cap}")
    if any(name.endswith("muse_spark_fast_moe") for name in sys.modules):
        raise SystemExit("an sglang muse_spark_fast_moe module is already imported")
    spec = importlib.util.find_spec("sglang.srt.layers.moe.muse_spark_fast_moe")
    info["tree_module"] = spec.origin
    if md5(spec.origin) != ART_MD5["m0b"]:
        raise SystemExit(f"PYTHONPATH tree does not carry the M0b overlay: {spec.origin}")
    import sglang.srt.environ as senv
    info["sglang_environ"] = senv.__file__
    if not hasattr(senv.envs, "SGLANG_MUSE_SPARK_FAST_MOE_EAGER_DONE_A_SMALL_T"):
        raise SystemExit(f"{senv.__file__} lacks the M0b overlay's Arm A switches")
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
    text = ART[variant].read_text()
    head = "\nCUDA_SRC = r'''\n"
    i = text.index(head) + len(head)
    j = text.index("\n'''\n", i)
    d = Path(tempfile.gettempdir()) / f"m0qual_stub_{os.getpid()}"
    d.mkdir(exist_ok=True)
    p = d / f"msfm_stub_{variant}.py"
    p.write_text(text[:i] + STUB_CU + text[j:])
    return p


def load_variant(variant: str, *, stub: bool = True):
    """Each variant's module under its own name (M0 and M0b live in one process; their builds have distinct names)."""
    spec = importlib.util.spec_from_file_location(f"msfm_box_{variant}", ART[variant])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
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

    class StubExt:
        def okc_run(self, w, scratch, x, ids, tw, out, lo, nloc, grid):
            loc = ((ids >= lo) & (ids < lo + nloc)).any(-1, keepdim=True)
            out.copy_(torch.where(loc, x, torch.zeros((), dtype=x.dtype, device=x.device)))

    stub = StubExt()
    mod._check_layer = lambda layer, gs: mod._check_shapes(layer, gs) or mod._check_ep(layer) or mod._check_norm(layer)
    mod._load_kernel = lambda defines, deadline: stub
    mod._ext = lambda defines=None: stub
    mod._SELFTEST_TOL = mod._ROW_TOL = mod._EXPERT_TOL = 10.0
    mod._ORACLE_DTYPE = torch.float32  # the local card has slow FP64
    mod._FULL_SIZES = (1, 8, 400)
    mod._LAYER_SIZES = (8,)
    mod._ISOLATION_SIZES = (32,)


def tol(mod, name: str) -> float:
    """The module's self-test bounds; LOCAL (stub kernel): no bound is meaningful."""
    return math.inf if LOCAL else getattr(mod, name)


def set_arm_a(mod, config: str) -> None:
    """Pin the per-process Arm A cache (main range, small-T range) directly; the env plumbing is covered by
    tests/image_check_m0.py."""
    mod._ARM_A.clear()
    mod._ARM_A.append(CONFIGS[config])


def expected_defines(mod, variant: str, *, config: str, prmt: bool, sc6: bool) -> tuple:
    def one(on):
        return (tuple(mod.MAIN_DEFINES) + (("-DOKC_PRMTSC=1",) if prmt else ()) + (("-DOKC_SC6W=1",) if sc6 else ())
                + (() if on else ("-DOKC_WGSDAI=0",)) + (("-DOKC_MRND=1",) if variant == "m0b" else ()))
    return tuple(one(on) for on in CONFIGS[config])


# ---------------------------------------------------------------------------------------------- layers and inputs
def board_module():
    sys.path.insert(0, str(REPO / "problems/moe_w4a16"))
    import reference
    return reference


_BASE = {}


def base_weights():
    """The MoE board's synthetic NVFP4 weights for 32 local experts (no real-weight shard exists on any machine:
    serving/REAL_WEIGHTS_2026-10-27.md range-read them and kept reductions only)."""
    import torch

    if "w" not in _BASE:
        ref = board_module()
        full = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
        _BASE["w"] = {k: (v[:32].clone() if v.dim() and v.shape[0] == 256 else v.clone()) for k, v in full.items()}
        del full
        torch.cuda.empty_cache()
    return _BASE["w"]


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


def layer_weights(kind: str, seed: int = 7) -> dict:
    """board: the board's scales; early / late: scale bytes on the measured L2 / L59 ranges (0x5a-0x7e / 0x44-0x7e) and
    gate/up global-scale ratios ~1 / 0.45..7.08; plain: one byte 0x3f (SC6-ineligible -> plain PRMT build); lut: one
    byte 0x05 (subnormal e4m3 -> non-PRMT, in-kernel LUT build). Real weights are all PRMT + SC6 (REAL_WEIGHTS scan)."""
    import torch

    w = dict(base_weights())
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
    """Stock SGLang Marlin + the Triton finalize on the same experts (the path FastMoe replaces)."""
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
    d = float(b.double().norm())
    e = float((a.double() - b.double()).norm())
    return e / d if d > 0 else e


def bit_equal(a, b) -> float:
    import torch
    return float((a.view(torch.int16) == b.view(torch.int16)).float().mean())


def oracle(mod, layer, fast, x, ids, tw):
    gs13, gs2 = fast.weights[2], fast.weights[5]
    eff = 1.0 + fast.weights[7].float()
    return mod._reference(layer, x, ids, tw, gs13, gs2, eff, fast.local_start)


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
    return fast, rec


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


def mem_gib() -> dict:
    import torch

    free, total = torch.cuda.mem_get_info()
    return {"allocated": round(torch.cuda.memory_allocated() / 2**30, 3), "reserved": round(torch.cuda.memory_reserved() / 2**30, 3),
            "max_allocated": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            "max_reserved": round(torch.cuda.max_memory_reserved() / 2**30, 3), "device_used": round((total - free) / 2**30, 3)}


# ---------------------------------------------------------------------------------------------- stage 1: build
RANK_SRC = r'''
import importlib.util, json, sys, time
t0 = time.monotonic()
spec = importlib.util.spec_from_file_location("msfm_rank_" + sys.argv[2], sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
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


def timed_child_build(mod, defines) -> dict:
    t = time.monotonic()
    try:
        name, _ = mod._child_build(tuple(defines), mod._BUILD_TIMEOUT_S)
        return {"defines": list(defines), "ok": True, "child_s": round(time.monotonic() - t, 2), "name": name}
    except Exception as exc:  # noqa: BLE001
        return {"defines": list(defines), "ok": False, "child_s": round(time.monotonic() - t, 2), "error": f"{type(exc).__name__}: {exc}"}


def stage_build(args, out: Path) -> dict:
    import torch

    res = {"stage": "build", "env": env_check(), "server_flags": publish_config(), "prepares": [], "forwards": [],
           "torch_extensions_dir": os.environ.get("TORCH_EXTENSIONS_DIR")}
    builders = {v: builder(v) for v in ("m0", "m0b")}
    w = layer_weights("board")
    prmt = bool(builders["m0b"]._scales_prmt_exact(w["w13_sf"], w["w2_sf"]))
    sc6 = bool(prmt and builders["m0b"]._sc6_ok(w["w13_sf"], w["w2_sf"]))
    first = expected_defines(builders["m0b"], "m0b", config="default", prmt=prmt, sc6=sc6)
    # a. 8 "ranks" start together on the default first-layer builds (main Arm A on, small-T off): one compiles, the
    #    others' build children wait on torch's build lock; every rank must end with both libraries imported
    path = str(builders["m0b"].__file__)
    t0 = time.monotonic()
    procs = [subprocess.Popen([sys.executable, "-c", RANK_SRC, path, str(r), json.dumps([list(d) for d in first])],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for r in range(args.ranks)]
    res["ranks"] = []
    for p in procs:
        text, _ = p.communicate(timeout=args.rank_timeout)
        line = next((ln for ln in text.splitlines() if ln.startswith("RANK ")), None)
        res["ranks"].append(json.loads(line[5:]) if line else {"rc": p.returncode, "tail": text[-600:]})
    res["ranks_wall_s"] = round(time.monotonic() - t0, 2)
    print(f"BUILD ranks: {sum(1 for r in res['ranks'] if 'wall_s' in r)}/{args.ranks} imported both default builds in "
          f"{res['ranks_wall_s']}s; per-rank wall {[r.get('wall_s') for r in res['ranks']]}", flush=True)
    # b. the build child's CUDA primary contexts after its import (R-S risk 1: a context on device 0)
    r = subprocess.run([sys.executable, "-c", builders["m0b"]._CHILD_SRC + CTX_PROBE, path, *first[0]], capture_output=True,
                       text=True, timeout=600)
    ctx = [ln for ln in r.stdout.splitlines() if ln.startswith("MSFM_CTX ")]
    res["child_primary_ctx"] = json.loads(ctx[0][9:]) if ctx else f"probe rc {r.returncode}: {r.stdout[-300:]}"
    print(f"BUILD child primary context active per device: {res['child_primary_ctx']}", flush=True)
    # c. every other build used later, in parallel (distinct libraries, no shared lock)
    rest = []
    for variant, layouts in (("m0b", ((True, False), (False, False))), ("m0", ((prmt, sc6),))):
        for p_, s_ in layouts:
            for d in expected_defines(builders[variant], variant, config="default", prmt=p_, sc6=s_):
                if (variant, d) not in rest:
                    rest.append((variant, d))
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=min(len(rest), args.build_workers)) as ex:
        futures = [ex.submit(timed_child_build, builders[v], d) for v, d in rest]
        res["extra_builds"] = [dict(f.result(), variant=v) for (v, _), f in zip(rest, futures)]
    res["extra_wall_s"] = round(time.monotonic() - t0, 2)
    print(f"BUILD {len(rest)} more builds in parallel: {res['extra_wall_s']}s, "
          f"{[(b['variant'], b['child_s'], b['ok']) for b in res['extra_builds']]}", flush=True)
    # d. every build loads through prepare_layer and runs (path gate, finite forwards)
    norm = make_norm(w["post_norm_w"])
    for variant, kind in (("m0b", "board"), ("m0b", "plain"), ("m0b", "lut"), ("m0", "board")):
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
    for t in (1, 4) + SERVING_T + (385, 1024):
        stock(*serving_input(t, 96, 5 + t))
    torch.cuda.synchronize()
    res["stock_first_calls_s"] = round(time.perf_counter() - t0, 2)
    ok = (len(res["ranks"]) == args.ranks and all(len(r.get("builds", ())) == 2 for r in res["ranks"])
          and all(b["ok"] for b in res["extra_builds"]) and all(r["path_ok"] for r in res["prepares"])
          and all(f["finite"] for f in res["forwards"]))
    res["verdict"] = "PASS" if ok else "FAIL"
    return res


# ---------------------------------------------------------------------------------------------- stage 2: numerics
def route_cases(mod, lo: int, sizes, *, full: bool) -> list:
    """(name, x, ids, tw, class): std (gated), iso (also per expert), zeros (exact zeros), report (report only)."""
    cases = [(f"T{t}", *serving_input(t, lo, 100 + t), "std") for t in sizes]
    cases += [(f"iso{t}", *mod._isolation(t, N_GLOBAL, lo, 7000 + t, "cuda"), "iso") for t in (32, 128)]
    cases += [("nolocal8", *no_local_input(8, lo, 3), "zeros")]
    if full:
        cases += [(f"T{t}skew", *serving_input(t, lo, 200 + t, "skewed"), "std") for t in SKEW_T]
        cases += [("nolocal256", *no_local_input(256, lo, 4), "zeros")]
        cases += [(f"hot{t}", *hot_input(t, lo, 30 + t), "std") for t in (128, 385)]
        cases += [("onelocal128", *one_local_input(128, lo, 41), "std"), ("uniform256", *uniform_input(256, lo, 42), "std")]
        x, ids, tw = serving_input(32, lo, 77)
        cases += [("x0_T32", x * 0, ids, tw, "zeros"), ("x2^-8_T32", x * 2.0 ** -8, ids, tw, "std"),
                  ("x2^6_T32", x * 2.0 ** 6, ids, tw, "std"), ("x2^-20_T32", x * 2.0 ** -20, ids, tw, "report")]
    return cases


def measure(mod, variant, config, kind, lo, fast, layer, cases, marlin, oracles) -> list:
    import torch

    rows = []
    for name, x, ids, tw, ck in cases:
        y = mod._run(fast, x, ids, tw)
        key = (variant, kind, lo, name)
        if key not in oracles:
            oracles[key] = oracle(mod, layer, fast, x, ids, tw)
        o = oracles[key]
        c = {"variant": variant, "config": config, "kind": kind, "lo": lo, "case": name, "T": int(x.shape[0]), "class": ck,
             "nonfinite": int((~torch.isfinite(y.float())).sum()), "vs_oracle": rel(y, o),
             "row_vs_oracle": float(mod._row_rel(y, o).max()), "oracle_bit_equal": bit_equal(y, o)}
        if ck == "zeros":
            c["zeros"] = bool(y.float().abs().max() == 0)
        m = marlin.get(name)
        if m is not None:
            c.update(vs_marlin=rel(y, m), row_vs_marlin=float(mod._row_rel(y, m).max()), marlin_bit_equal=bit_equal(y, m),
                     oracle_vs_marlin=rel(m, o))
        if ck == "iso":
            r = c["T"] // 32
            per = [rel(y[e * r:(e + 1) * r], o[e * r:(e + 1) * r]) for e in range(32)]
            c.update(expert_vs_oracle=max(per), worst_expert=int(max(range(32), key=per.__getitem__)))
            if m is not None:
                c["expert_vs_marlin"] = max(rel(y[e * r:(e + 1) * r], m[e * r:(e + 1) * r]) for e in range(32))
        rows.append(c)
    return rows


def numerics_plan(quick: bool) -> list:
    """(weights kind, offset, [(variant, Arm A configuration, sizes, full case list)])."""
    plan = []
    for lo in (OFFSETS if not quick else (0, 96)):
        runs = [("m0b", "default", NUM_T if not quick else (8, 385), not quick)]
        if lo in (0, 224) or quick:
            runs += [("m0b", "swapped", NUM_T if not quick else (8, 385), not quick), ("m0", "default", SERVING_T + (1, 385), False)]
        plan.append(("board", lo, runs))
    if not quick:
        plan += [("early", 96, [("m0b", "default", KIND_T, True)]),
                 ("late", 96, [("m0b", "default", KIND_T, True), ("m0b", "swapped", KIND_T, True)]),
                 ("plain", 96, [("m0b", "default", KIND_T, False)]), ("lut", 96, [("m0b", "default", KIND_T, False)])]
    return plan


def stage_numerics(args, out: Path) -> dict:
    import torch

    res = {"stage": "numerics", "env": env_check(), "server_flags": publish_config(), "prepares": [], "cases": []}
    mods = {v: load_variant(v) for v in ("m0", "m0b")}
    norm = make_norm(base_weights()["post_norm_w"])
    eff_bf16 = norm._get_effective_weight().detach().to(torch.bfloat16)
    for kind, lo, runs in numerics_plan(args.quick):
        w = layer_weights(kind)
        stock = marlin_stock(w, eff_bf16, lo) if kind in ("board", "early", "late") else None
        oracles = {}
        for variant, config, sizes, full in runs:
            mod = mods[variant]
            layer = make_layer(w, lo, norm)
            fast, rec = prepare(mod, variant, layer, config=config, kind=f"{kind}@{lo}")
            res["prepares"].append(rec)
            if fast is None:
                print(f"NUMERICS {variant} {config} {kind}@{lo}: STOCK FALLBACK {rec['log']}", flush=True)
                continue
            cases = route_cases(mod, lo, sizes, full=full)
            if kind == "board" and lo == 96 and variant == "m0b" and not args.quick:
                cases.append((f"T{PREFILL_T}", *serving_input(PREFILL_T, lo, 16), "std"))
            marlin = {name: stock(x, ids, tw) for name, x, ids, tw, _ in cases} if stock else {}
            t0 = time.perf_counter()
            rows = measure(mod, variant, config, kind, lo, fast, layer, cases, marlin, oracles)
            res["cases"] += rows
            gated = [c for c in rows if c["class"] in ("std", "iso")]
            vm = [c["vs_marlin"] for c in gated if "vs_marlin" in c]
            print(f"NUMERICS {variant} {config} {kind}@{lo}: path_ok={rec['path_ok']} self-test {rec['selftest']} | "
                  f"{len(rows)} cases {time.perf_counter() - t0:.0f}s | vs oracle max {max(c['vs_oracle'] for c in gated):.2e} "
                  f"row max {max(c['row_vs_oracle'] for c in gated):.2e}"
                  + (f" | vs Marlin max {max(vm):.2e} median {statistics.median(vm):.2e} bit-equal median "
                     f"{statistics.median([c['marlin_bit_equal'] for c in gated if 'marlin_bit_equal' in c]):.3f}" if vm else ""),
                  flush=True)
            del fast, layer, marlin
            torch.cuda.empty_cache()
        del stock, oracles
        torch.cuda.empty_cache()
    res["verdict"], res["why"] = numerics_verdict(res, mods["m0b"])
    return res


def numerics_verdict(res: dict, mod):
    why = []
    for r in res["prepares"]:
        if r["variant"] == "m0b" and not r["path_ok"]:
            why.append(f"path gate: m0b {r['config']} {r['kind']} -> {r.get('path', r.get('defines'))}")
    for c in res["cases"]:
        tag = f"{c['variant']} {c['config']} {c['kind']}@{c['lo']} {c['case']}"
        if c["nonfinite"]:
            why.append(f"{tag}: {c['nonfinite']} non-finite")
        if c["class"] == "zeros" and not c["zeros"]:
            why.append(f"{tag}: not exactly zero")
        if c["variant"] != "m0b" or c["class"] not in ("std", "iso"):
            continue
        if c["vs_oracle"] > tol(mod, "_SELFTEST_TOL") or c["row_vs_oracle"] > tol(mod, "_ROW_TOL"):
            why.append(f"{tag}: vs oracle {c['vs_oracle']:.2e}, worst row {c['row_vs_oracle']:.2e}")
        if c["class"] == "iso" and c["expert_vs_oracle"] > tol(mod, "_EXPERT_TOL"):
            why.append(f"{tag}: local expert {c['worst_expert']} vs oracle {c['expert_vs_oracle']:.2e}")
        if "vs_marlin" in c and not LOCAL and c["vs_marlin"] > VS_MARLIN_MAX:
            why.append(f"{tag}: vs stock Marlin {c['vs_marlin']:.2e} > {VS_MARLIN_MAX}")
    for config in CONFIGS:
        g = [c for c in res["cases"] if c["variant"] == "m0b" and c["config"] == config and c["class"] in ("std", "iso")
             and "vs_marlin" in c]
        if g and not LOCAL:
            med = statistics.median(c["vs_marlin"] for c in g)
            be = statistics.median(c["marlin_bit_equal"] for c in g)
            if med > VS_MARLIN_MEDIAN_MAX:
                why.append(f"m0b {config}: median vs Marlin {med:.2e} > {VS_MARLIN_MEDIAN_MAX}")
            if be < BIT_EQUAL_MEDIAN_MIN:
                why.append(f"m0b {config}: median bit-identical share vs Marlin {be:.3f} < {BIT_EQUAL_MEDIAN_MIN}")
    if not any(r["variant"] == "m0b" for r in res["prepares"]):
        why.append("no m0b prepare ran")
    return ("PASS" if not why else "FAIL"), why[:60]


# ---------------------------------------------------------------------------------------------- stage 3: soak
def soak_inputs(t: int, lo: int, k: int) -> list:
    inputs = [no_local_input(t, lo, 1), hot_input(t, lo, 2)]
    return inputs + [serving_input(t, lo, 1000 + j, "skewed" if j % 2 else "normal") for j in range(k - 2)]


def soak_one(mod, fast, layer, t, args, rc, oracle_cache, config):
    import torch

    k = args.inputs
    inputs = soak_inputs(t, fast.local_start, k)
    sx, sids, stw = (v.clone() for v in inputs[2])
    stream = torch.cuda.Stream()
    graph, out = capture(lambda a, b, c: mod._run(fast, a, b, c), sx, sids, stw, stream)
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
            torch.cuda.synchronize()
            reps.append(out.clone())
        synced.append(reps)
    for j in range(k):  # the oracle does not depend on the Arm A configuration
        if (t, j) not in oracle_cache:
            oracle_cache[(t, j)] = oracle(mod, layer, fast, *inputs[j])
    oracles = [oracle_cache[(t, j)] for j in range(k)]
    torch.cuda.synchronize()
    sp = [max(rel(a, b) for a in reps for b in reps) for reps in synced]
    r = {"config": config, "T": t, "N": args.replays, "K": k, "R": args.ring, "synced": args.synced,
         "synced_spread_max": max(sp), "synced_vs_oracle_max": max(rel(synced[j][0], oracles[j]) for j in range(1, k)),
         "synced_zero_ok": bool(all(s.float().abs().max() == 0 for s in synced[0])),
         "fail": 0, "nonfinite": 0, "max_vs_synced": 0.0, "max_vs_oracle": 0.0, "bit_equal_vs_synced_min": 1.0, "examples": []}
    ring = torch.empty((args.ring, *out.shape), dtype=out.dtype, device="cuda")
    tol_o = SOAK_ORACLE_MARGIN * tol(mod, "_SELFTEST_TOL")
    for begin in range(0, args.replays, args.ring):
        end = min(begin + args.ring, args.replays)
        with torch.cuda.stream(stream):
            for i in range(begin, end):
                load(i % k)
                timer.flush()
                graph.replay()
                ring[i - begin].copy_(out, non_blocking=True)
        torch.cuda.synchronize()
        for i in range(begin, end):
            j, q = i % k, ring[i - begin]
            fin = bool(torch.isfinite(q.float()).all())
            if j == 0:
                bad = not fin or bool(q.float().abs().max() != 0)
                vs, vo, be = 0.0, 0.0, 1.0
            else:
                vs, vo, be = rel(q, synced[j][0]), rel(q, oracles[j]), bit_equal(q, synced[j][0])
                bad = not fin or vs > SOAK_VS_SYNCED_MAX or vo > tol_o
            r["nonfinite"] += int(not fin)
            r["max_vs_synced"] = max(r["max_vs_synced"], vs)
            r["max_vs_oracle"] = max(r["max_vs_oracle"], vo)
            r["bit_equal_vs_synced_min"] = min(r["bit_equal_vs_synced_min"], be)
            if bad:
                r["fail"] += 1
                if len(r["examples"]) < 8:
                    r["examples"].append({"replay": i, "input": j, "vs_synced": vs, "vs_oracle": vo, "finite": fin})
    r["pass"] = bool(r["fail"] == 0 and r["synced_zero_ok"] and r["synced_vs_oracle_max"] <= tol(mod, "_SELFTEST_TOL"))
    del graph, ring
    torch.cuda.empty_cache()
    return r


def soak_mixed(mod, fasts, args, rc) -> dict:
    """Two layers sharing one scratch set: graphs at (L1, 8), (L2, 32), (L1, 128), (L2, 256), (L1, 1) and eager calls
    (L2, 16), (L1, 385) in a fixed random order; every third step a 64 MiB copy on a side stream overlaps the next
    launches. Every output vs its own synced reference (input 0 of each slot has no local route: exact zeros)."""
    import torch

    stream, side = torch.cuda.Stream(), torch.cuda.Stream()
    timer = rc.Timer(flush_mb=args.flush_mb, gate_us=0)
    slots = []
    for li, t, mode in ((0, 8, "graph"), (1, 32, "graph"), (0, 128, "graph"), (1, 256, "graph"), (0, 1, "graph"),
                        (1, 16, "eager"), (0, 385, "eager")):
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

    refs = {}
    for si, slot in enumerate(slots):
        for j in range(len(slot["pool"])):
            with torch.cuda.stream(stream):
                y = run(slot, j).clone()
            torch.cuda.synchronize()
            refs[(si, j)] = y
    order = torch.randint(0, len(slots), (args.replays,), generator=torch.Generator().manual_seed(1234)).tolist()
    junk = torch.empty(64 * 2**20 // 4, dtype=torch.float32, device="cuda")
    junk2 = torch.empty_like(junk)
    r = {"steps": args.replays, "slots": [{"layer": s["layer"], "T": s["T"], "mode": s["mode"]} for s in slots],
         "fail": 0, "max_vs_synced": 0.0, "nonfinite": 0, "examples": []}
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
                r["nonfinite"] += int(not fin)
                r["max_vs_synced"] = max(r["max_vs_synced"], vs)
                if not fin or vs > (SOAK_VS_SYNCED_MAX if jj else 0.0):
                    r["fail"] += 1
                    if len(r["examples"]) < 8:
                        r["examples"].append({"step": st, "slot": s_i, "input": jj, "vs_synced": vs, "finite": fin})
            pending.clear()
    torch.cuda.synchronize()
    r["pass"] = r["fail"] == 0
    return r


def soak_prefill(mod, fast, args) -> list:
    """Prefill tails and multi-chunk prefill, eager: queued repeats vs the first synced output."""
    import torch

    rows = []
    for t, reps in ((383, 50), (384, 50), (385, 50), (768, 50), (1024, 50), (PREFILL_T, 8)):
        if args.quick and t > 1024:
            continue
        x, ids, tw = serving_input(t, fast.local_start, 500 + t)
        ref = mod._run(fast, x, ids, tw).clone()
        torch.cuda.synchronize()
        outs = [mod._run(fast, x, ids, tw).clone() for _ in range(reps if not args.quick else 4)]
        torch.cuda.synchronize()
        worst = max(rel(q, ref) for q in outs)
        fin = all(bool(torch.isfinite(q.float()).all()) for q in outs)
        rows.append({"T": t, "reps": len(outs), "max_vs_synced": worst, "finite": fin, "pass": fin and worst <= SOAK_VS_SYNCED_MAX})
        print(f"SOAK prefill T{t}: {'PASS' if rows[-1]['pass'] else 'FAIL'} {len(outs)} queued eager, max vs synced {worst:.2e}",
              flush=True)
    return rows


def stage_soak(args, out: Path) -> dict:
    sys.path.insert(0, str(REPO / "h200"))
    import replica_core as rc
    import torch

    res = {"stage": "soak", "env": env_check(), "server_flags": publish_config(), "runs": [], "prepares": []}
    w = layer_weights("board")
    norm = make_norm(w["post_norm_w"])
    mod = load_variant("m0b")
    oracle_cache = {}
    fasts = {}
    for config in ("default", "swapped"):
        layer = make_layer(w, 96, norm)
        fast, rec = prepare(mod, "m0b", layer, config=config, kind="board@96")
        res["prepares"].append(rec)
        if fast is None or not rec["path_ok"]:
            res["runs"].append({"config": config, "pass": False, "error": "path gate"})
            continue
        fasts[config] = fast
        for t in args.sizes:
            t0 = time.perf_counter()
            r = soak_one(mod, fast, layer, t, args, rc, oracle_cache, config)
            r["seconds"] = round(time.perf_counter() - t0, 1)
            res["runs"].append(r)
            print(f"SOAK m0b {config} T{t}: {'PASS' if r['pass'] else 'FAIL'} fail={r['fail']}/{r['N']} "
                  f"max vs synced {r['max_vs_synced']:.2e} vs oracle {r['max_vs_oracle']:.2e} "
                  f"synced spread {r['synced_spread_max']:.2e} min bit-equal {r['bit_equal_vs_synced_min']:.3f} {r['seconds']}s",
                  flush=True)
    if "default" in fasts:
        fast2, rec2 = prepare(mod, "m0b", make_layer(w, 160, norm, clone=True), config="default", kind="board@160")
        res["prepares"].append(rec2)
        if fast2 is not None and rec2["path_ok"]:
            t0 = time.perf_counter()
            res["mixed"] = soak_mixed(mod, [fasts["default"], fast2], args, rc)
            res["mixed"]["seconds"] = round(time.perf_counter() - t0, 1)
            print(f"SOAK mixed (2 layers, graph/eager, buckets, side stream): {'PASS' if res['mixed']['pass'] else 'FAIL'} "
                  f"fail={res['mixed']['fail']}/{res['mixed']['steps']} max vs synced {res['mixed']['max_vs_synced']:.2e}", flush=True)
        res["prefill"] = soak_prefill(mod, fasts["default"], args)
    full = all(r.get("N", 0) >= 2000 for r in res["runs"]) and set(args.sizes) >= set(DECODE_T)
    res["mandatory_soak_complete"] = bool(full and not LOCAL and args.flush_mb >= 512 and len(fasts) == 2)
    ok = (bool(res["runs"]) and all(r.get("pass") for r in res["runs"]) and res.get("mixed", {}).get("pass")
          and bool(res.get("prefill")) and all(p["pass"] for p in res["prefill"]))
    res["verdict"] = "PASS" if ok else "FAIL"
    return res


# ---------------------------------------------------------------------------------------------- stage 4: timing
ARMS = ("stock", "m0", "m0b", "m0b_on", "m0b_swapped", "m0b_off", "m0b_aa")
ARM_CONFIG = {"m0": "default", "m0b": "default", "m0b_on": "on", "m0b_swapped": "swapped", "m0b_off": "off", "m0b_aa": "default"}
PAIRS = {"m0b/stock": ("m0b", "stock"), "m0/stock": ("m0", "stock"), "m0b/m0": ("m0b", "m0"), "m0b_aa/m0b": ("m0b_aa", "m0b"),
         "m0b_on/m0b": ("m0b_on", "m0b"), "m0b_swapped/m0b": ("m0b_swapped", "m0b"), "m0b_off/m0b": ("m0b_off", "m0b")}


def build_arms(w, norm, lo, res):
    """stock + M0 control + M0b in the four Arm A combinations (default = main on / small-T off) + an A/A arm with its
    own load and bank. An M0 control that falls back is dropped (reported); an M0b arm that does is INVALID."""
    import torch

    mods = {v: load_variant(v) for v in ("m0", "m0b")}
    eff_bf16 = norm._get_effective_weight().detach().to(torch.bfloat16)
    arms = {"stock": ("stock", marlin_stock(w, eff_bf16, lo), None, None)}
    for name in ARMS[1:]:
        variant = "m0" if name == "m0" else "m0b"
        mod = mods[variant]
        layer = make_layer(w, lo, norm, clone=(name == "m0b_aa"))
        fast, rec = prepare(mod, variant, layer, config=ARM_CONFIG[name], kind=f"board@{lo}:{name}")
        res["prepares"].append(rec)
        if fast is None or not rec["path_ok"]:
            if variant == "m0":
                res["dropped_arms"] = res.get("dropped_arms", []) + [name]
                continue
            raise RuntimeError(f"[path] gate failed for arm {name}: {rec}")
        arms[name] = (variant, (lambda m, f: (lambda x, ids, tw: m._run(f, x, ids, tw)))(mod, fast), mod, (layer, fast))
    return arms


def stage_timing(args, out: Path) -> dict:
    sys.path.insert(0, str(REPO / "h200"))
    import replica_core as rc
    import torch

    res = {"stage": "timing", "env": env_check(), "server_flags": publish_config(), "prepares": [], "shapes": []}
    w = layer_weights("board")
    norm = make_norm(w["post_norm_w"])
    arms = build_arms(w, norm, 96, res)
    names = [n for n in ARMS if n in arms]
    res["arms"] = names
    timer = rc.Timer(flush_mb=args.flush_mb, gate_us=args.gate_us)
    res["replay_overhead"] = timer.overhead()
    sizes = list(args.sizes) + ([PREFILL_T] if args.prefill_rounds else [])
    with (out / "timing_raw.csv").open("x") as raw:
        raw.write("T,round,position,arm,ns\n")
        for t in sizes:
            sx, sids, stw = serving_input(t, 96, 4242 + t)
            graphs, outs = {}, {}
            for name in names:
                graphs[name], outs[name] = capture(arms[name][1], sx, sids, stw)
            gate = {name: rel(outs[name], outs["stock"]) for name in names[1:]}
            for name in names[1:]:
                variant, fn, mod, (layer, fast) = arms[name]
                gate[name + ":oracle"] = rel(outs[name], oracle(mod, layer, fast, sx, sids, stw))
                if gate[name + ":oracle"] > tol(mod, "_SELFTEST_TOL"):
                    raise RuntimeError(f"[path] gate: arm {name} T{t} vs its oracle {gate[name + ':oracle']:.2e}")
            rounds = args.prefill_rounds if t == PREFILL_T else (args.rounds if t in SERVING_T else args.rounds_other)
            ns = {name: [] for name in names}
            for r in range(rounds):
                order = names if r % 2 == 0 else names[::-1]
                for pos, name in enumerate(order):
                    v = timer.time_graph(graphs[name])
                    ns[name].append(v)
                    raw.write(f"{t},{r},{pos},{name},{v:.1f}\n")
            sh = {"T": t, "rounds": rounds, "gate": gate, "median_ns": {n: statistics.median(v) for n, v in ns.items()},
                  "p10_ns": {n: pct(v, 0.1) for n, v in ns.items()}, "p90_ns": {n: pct(v, 0.9) for n, v in ns.items()},
                  "paired_ratio": {}}
            for key, (a, b) in PAIRS.items():
                if a in ns and b in ns:
                    rr = [x / y for x, y in zip(ns[a], ns[b]) if y > 0]
                    sh["paired_ratio"][key] = {"median": statistics.median(rr), "p10": pct(rr, 0.1), "p90": pct(rr, 0.9)}
            res["shapes"].append(sh)
            print(f"TIMING T{t}: " + " ".join(f"{n} {sh['median_ns'][n] / 1e3:.1f}us" for n in names) + " | "
                  + " ".join(f"{k} {v['median']:.4f}" for k, v in sh["paired_ratio"].items()), flush=True)
            del graphs, outs
            torch.cuda.empty_cache()
    res["verdict"] = "REPORT"
    return res


def stage_nsys(args, out: Path) -> dict:
    """Run under `nsys profile --capture-range=cudaProfilerApi --cuda-graph-trace=node` (the launcher does that)."""
    import torch

    res = {"stage": "nsys", "env": env_check(), "server_flags": publish_config(), "prepares": [], "ranges": []}
    w = layer_weights("board")
    norm = make_norm(w["post_norm_w"])
    arms = build_arms(w, norm, 96, res)
    names = [n for n in ARMS if n in arms]
    sys.path.insert(0, str(REPO / "h200"))
    import replica_core as rc
    timer = rc.Timer(flush_mb=args.flush_mb, gate_us=0)
    graphs = {}
    for t in args.sizes:
        sx, sids, stw = serving_input(t, 96, 4242 + t)
        for name in names:
            graphs[(t, name)] = (capture(arms[name][1], sx, sids, stw)[0], sx)
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    for t in args.sizes:
        for r in range(args.nsys_reps):
            for name in (names if r % 2 == 0 else names[::-1]):
                timer.flush()
                torch.cuda.nvtx.range_push(f"m0q/{name}/T{t}")
                graphs[(t, name)][0].replay()
                torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize()
        res["ranges"].append({"T": t, "reps": args.nsys_reps, "arms": names})
    torch.cuda.profiler.stop()
    res["verdict"] = "REPORT"
    return res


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

    mod = load_variant("m0b")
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
        check(f"refusal, {name}: stock, tensors unchanged (md5 + pointer), stock output = pristine stock",
              fast is None and before == after and rel(stock_out, pristine) <= 1e-3,
              f"fast={fast is not None} unchanged={before == after} stock vs pristine {rel(stock_out, pristine):.1e} "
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
                "mod = B.load_variant('m0b')\ncalls = []\nreal = mod._child_build\n"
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
            "import m0_box as B\nmod = B.load_variant('m0b')\n"
            "mod._LAYER_DEADLINE_S = 0\nmod._HANG_GRACE_S = 1\nmod._prepare = lambda *a, **k: time.sleep(60)\n"
            "class L:\n    local_expert_offset = 96\nmod.prepare_layer(L(), group_size=16)\nprint('RETURNED', flush=True)\n")
    t0 = time.time()
    r = subprocess.run([sys.executable, "-c", code, str(HERE)], capture_output=True, text=True, timeout=300)
    check("hang watchdog exits the process with code 70", r.returncode == 70 and "RETURNED" not in r.stdout
          and "device hang" in r.stderr, f"rc {r.returncode} in {time.time() - t0:.1f}s")
    res["verdict"] = "PASS" if all(c["ok"] for c in res["checks"]) else "FAIL"
    return res


# ---------------------------------------------------------------------------------------------- stage 6: startup
def stage_startup(args, out: Path) -> dict:
    import torch

    res = {"stage": "startup", "env": env_check(), "server_flags": publish_config(), "layers": [], "memory": {}}
    mod = load_variant("m0b")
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
        fast, rec = prepare(mod, "m0b", layer, config="default", kind=f"layer{i}")
        if fast is None or not rec["path_ok"]:
            res["layers"].append({"i": i, "error": rec})
            break
        for name in NATIVES:  # what the hook does after a successful prepare
            del layer._parameters[name]
        keep.append(fast)
        res["layers"].append({"i": i, "load_s": round(t1 - t0, 3), "prepare_s": rec["seconds"], "selftest": rec["selftest"],
                              "max_alloc_gib_so_far": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
        del layer
    torch.cuda.synchronize()
    res["memory"]["after_layers"] = mem_gib()
    res["total_s"] = round(time.perf_counter() - t_all, 2)
    res["prepare_sum_s"] = round(sum(r.get("prepare_s", 0) for r in res["layers"]), 2)
    res["banks_gib"] = round(sum(mod._copy_gib(f.weights) for f in keep), 3)
    res["scratch_gib"] = round(sum(t.numel() * t.element_size() for sh in mod._SHARED.values() for t in sh["scratch"]) / 2**30, 4)
    res["scratch_sets"] = len(mod._SHARED)
    print(f"STARTUP m0b: {len(keep)}/{args.layers} layers, prepare sum {res['prepare_sum_s']}s, total {res['total_s']}s, "
          f"banks {res['banks_gib']} GiB, scratch {res['scratch_gib']} GiB x {res['scratch_sets']}, memory {res['memory']['after_layers']}",
          flush=True)
    # chain graphs: all layers once per replay on one scratch set (layer reuse inside one graph); queued vs the first
    res["chains"] = []
    if len(keep) == args.layers:
        for t in (8, 256):
            x0, ids, tw = serving_input(t, 0, 600 + t)

            def chain(a, b, c):
                y = a
                for f in keep:
                    y = mod._run(f, y, (b + f.local_start) % N_GLOBAL, c)
                return y

            g, yout = capture(chain, x0.clone(), ids, tw)
            ref = yout.clone()
            outs = []
            for _ in range(args.chain_replays):
                g.replay()
                outs.append(yout.clone())
            torch.cuda.synchronize()
            worst = max(rel(q, ref) for q in outs)
            res["chains"].append({"T": t, "replays": len(outs), "max_vs_first": worst, "finite": bool(torch.isfinite(ref.float()).all()),
                                  "memory_after_capture": mem_gib()})
            print(f"STARTUP chain T{t}: {len(keep)} layers in one graph, {len(outs)} queued replays, max vs first {worst:.2e}", flush=True)
            del g
    res["memory"]["end"] = mem_gib()
    ok = len(keep) == args.layers and res["chains"] and all(c["finite"] and c["max_vs_first"] <= SOAK_VS_SYNCED_MAX for c in res["chains"])
    res["verdict"] = "PASS" if ok else "FAIL"
    return res


# ---------------------------------------------------------------------------------------------- summary (no torch)
def summary_lines(d: dict) -> list:
    st, lines = d.get("stage"), []
    if st == "build":
        lines.append(f"  - 8 ranks racing on the default builds: wall {d.get('ranks_wall_s')} s, per rank "
                     f"{[r.get('wall_s') for r in d.get('ranks', [])]}; build child CUDA contexts {d.get('child_primary_ctx')}")
        lines.append(f"  - other builds in parallel: {d.get('extra_wall_s')} s; stock first calls {d.get('stock_first_calls_s')} s")
    if st == "numerics":
        for config in CONFIGS:
            g = [c for c in d.get("cases", []) if c["variant"] == "m0b" and c["config"] == config and c["class"] in ("std", "iso")]
            if g:
                vm = [c["vs_marlin"] for c in g if "vs_marlin" in c]
                be = [c["marlin_bit_equal"] for c in g if "marlin_bit_equal" in c]
                lines.append(f"  - m0b {config}: {len(g)} gated cases; vs oracle max {max(c['vs_oracle'] for c in g):.2e}, "
                             f"row max {max(c['row_vs_oracle'] for c in g):.2e}"
                             + (f", vs Marlin max {max(vm):.2e} median {statistics.median(vm):.2e}, bit-equal median "
                                f"{statistics.median(be):.3f}" if vm else ""))
        m0 = [c for c in d.get("cases", []) if c["variant"] == "m0" and "vs_marlin" in c]
        if m0:
            lines.append(f"  - m0 control: vs Marlin median {statistics.median(c['vs_marlin'] for c in m0):.2e} (report only)")
    if st == "timing":
        for sh in d.get("shapes", []):
            lines.append(f"  - T{sh['T']}: " + ", ".join(f"{n} {v / 1e3:.1f} us" for n, v in sh["median_ns"].items())
                         + " | " + ", ".join(f"{k} {v['median']:.4f} [{v['p10']:.4f}, {v['p90']:.4f}]" for k, v in sh["paired_ratio"].items()))
    if st == "soak":
        for r in d.get("runs", []):
            lines.append(f"  - m0b {r.get('config')} T{r.get('T')}: {'PASS' if r.get('pass') else 'FAIL'} "
                         f"fail {r.get('fail')}/{r.get('N')}, max vs synced {r.get('max_vs_synced', 0):.2e}, vs oracle {r.get('max_vs_oracle', 0):.2e}")
        if d.get("mixed"):
            mx = d["mixed"]
            lines.append(f"  - mixed: {'PASS' if mx.get('pass') else 'FAIL'} fail {mx.get('fail')}/{mx.get('steps')}, "
                         f"max vs synced {mx.get('max_vs_synced', 0):.2e}")
        for p in d.get("prefill", []):
            lines.append(f"  - prefill T{p['T']}: {'PASS' if p['pass'] else 'FAIL'} max vs synced {p['max_vs_synced']:.2e}")
    if st == "controls":
        lines += [f"  - {'OK ' if c['ok'] else 'BAD'} {c['check']}" for c in d.get("checks", [])]
    if st == "startup":
        ls = [r for r in d.get("layers", []) if "prepare_s" in r]
        if ls:
            later = statistics.median(r["prepare_s"] for r in ls[1:]) if len(ls) > 1 else "-"
            lines.append(f"  - {len(ls)} layers: first prepare {ls[0]['prepare_s']} s, later median {later} s, sum "
                         f"{d.get('prepare_sum_s')} s; banks {d.get('banks_gib')} GiB, scratch {d.get('scratch_gib')} GiB x "
                         f"{d.get('scratch_sets')}; memory {d.get('memory')}")
        lines += [f"  - chain T{c['T']}: max vs first {c['max_vs_first']:.2e}, memory after capture {c['memory_after_capture']}"
                  for c in d.get("chains", [])]
    return lines


def stage_summary(args, out: Path) -> dict:
    root = Path(args.results)
    rows, verdicts = [], {}
    for js in sorted(root.rglob("stage_*.json")):
        d = json.loads(js.read_text())
        verdicts[d.get("stage", js.stem)] = d.get("verdict")
        rows.append((js.parent.parent.name, d))
    p4 = []
    tool = REPO / "dev/research/timing_table/tools/p4_validity.py"
    if tool.exists():
        for csv in sorted(root.rglob("clk_*.csv")):
            r = subprocess.run([sys.executable, str(tool), str(csv)], capture_output=True, text=True)
            p4.append(r.stdout.strip())
    summary = {"results": str(root), "verdicts": verdicts, "p4": p4, "utc": now()}
    lines = [f"# M0b qualification summary ({summary['utc']})", "", f"results: `{root}`", ""]
    for name, d in rows:
        lines.append(f"- **{d.get('stage')}** ({name}): {d.get('verdict')}" + (f" -- {'; '.join(d['why'][:6])}" if d.get("why") else "")
                     + (f" -- {d['error']}" if d.get("error") else ""))
        lines += summary_lines(d)
    lines += ["", "P4 clock validity:", *[f"    {x}" for x in p4]]
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")
    write_json(root / "SUMMARY.json", summary)
    for k, v in verdicts.items():
        print(f"M0QUAL {k} VERDICT {v}")
    return summary


STAGES = {"build": stage_build, "numerics": stage_numerics, "soak": stage_soak, "timing": stage_timing,
          "nsys": stage_nsys, "controls": stage_controls, "startup": stage_startup}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=[*STAGES, "summary"])
    ap.add_argument("--out", help="the stage's own new directory (created here; must not exist)")
    ap.add_argument("--results", help="summary: the batch results directory")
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
    ap.add_argument("--nsys-reps", type=int, default=30)
    ap.add_argument("--layers", type=int, default=60)
    ap.add_argument("--chain-replays", type=int, default=20)
    args = ap.parse_args()
    default_sizes = {"soak": DECODE_T, "timing": TIMING_T, "nsys": SERVING_T}.get(args.stage, SERVING_T)
    args.sizes = tuple(int(s) for s in args.sizes.split(",")) if args.sizes else default_sizes
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.stage == "summary":
        stage_summary(args, None)
        return 0
    out = Path(args.out)
    out.mkdir(parents=False, exist_ok=False)  # never reuse a stage directory
    print(f"M0QUAL {args.stage} START {now()} out={out} local={int(LOCAL)}", flush=True)
    try:
        res = STAGES[args.stage](args, out)
    except Exception as exc:  # noqa: BLE001
        res = {"stage": args.stage, "verdict": "INVALID" if "[path] gate" in str(exc) else "CRASH",
               "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-4000:]}
    res["args"] = vars(args)
    res["finished_utc"] = now()
    write_json(out / f"stage_{args.stage}.json", res)
    print(f"M0QUAL {args.stage} VERDICT {res['verdict']}" + (f" ({res.get('error')})" if res.get("error") else ""), flush=True)
    return {"PASS": 0, "REPORT": 0, "FAIL": 0, "INVALID": 3}.get(res["verdict"], 1)


if __name__ == "__main__":
    sys.exit(main())
