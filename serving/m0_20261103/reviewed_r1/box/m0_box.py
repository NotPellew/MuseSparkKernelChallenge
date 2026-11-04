#!/usr/bin/env python3
"""M0 / M0b H200 qualification stages (serving Rank A, 2026-11-03). Plain scripts (final-push rule, no sealed packets).

Runs inside the judge image (lmsysorg/sglang:dev-muse-spark-open), started by run_m0_qual.sh, one stage per process:
  warmup    stage 1: cold builds of every module variant used later (timed), one prepare + forward each, stock Marlin JIT
  numerics  stage 2: prepare_layer (= the load-time self-test) of M0 and M0b x Arm A on/off x layer types; kernel vs the
            variant's oracle and vs stock Marlin (rel L2, bit-identical share) at the serving T and EP offsets
  soak      stage 3: CUDA-graph capture + 2,000 queued replays vs synced per serving T (M0, M0b; Arm A on and off)
  timing    stage 4: CUDA-graph replay timing, stock vs M0 vs M0b (Arm A on / off) + an A/A arm, balanced order
  nsys      stage 4b: one separate nsys pass on the same arms (run under `nsys profile` by the launcher)
  startup   stage 5: 60 layers prepared in one process (repack + self-test), per-layer time and memory peak
  summary   reads the stage JSONs (no torch), prints the verdict lines, writes SUMMARY.json and REPORT.md

The pass rules are fixed in README.md (pre-registered before any box run). M0_BOX_LOCAL=1 (local_preflight.sh) runs
every stage on a non-SM90 card with the WGS kernel stubbed (identity on rows with a local route): plumbing only, never
evidence. Tooling, never a submission.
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
import sys
import time
import traceback
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
M0DIR = REPO / "serving/m0_20261103"
MODULE_REL = "python/sglang/srt/layers/moe/muse_spark_fast_moe.py"
ART = {"m0": M0DIR / "out/overlay" / MODULE_REL, "m0b": M0DIR / "out_m0b/overlay" / MODULE_REL}
ART_MD5 = {"m0": "5453ff5a867766b302044c4b38dd9d66", "m0b": "e90eed55f46c6bc2f66b48912273c6bc"}
LOCAL = os.environ.get("M0_BOX_LOCAL") == "1"
SERVING_T = (8, 32, 128, 256)          # T = 8c at c = 1 / 4 / 16 / 32 (SERVING_PLAN, verify-first)
EXTRA_T = (1, 385)                     # one-token decode and the 384-token chunk tail
N_GLOBAL = 256
TOL = {"m0": 1e-3, "m0b": 6e-4}        # the tail's self-test bounds (kernel vs its own oracle)
M0B_VS_MARLIN_MAX = 1e-3               # pre-registered (README): every M0b case vs stock Marlin
M0B_BIT_EQUAL_MEDIAN_MIN = 0.90        # pre-registered: median bit-identical share M0b vs stock Marlin
SOAK_VS_SYNCED_MAX = 1e-3              # pre-registered: queued vs the same input's first synced output
SOAK_ORACLE_MARGIN = 1.5               # pre-registered: queued vs oracle <= 1.5 x TOL
NATIVES = ("gate_up_proj", "gate_up_proj_weight_scale", "gate_up_proj_weight_scale_2", "down_proj",
           "down_proj_weight_scale", "down_proj_weight_scale_2")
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
    import sglang.srt.environ as senv
    if any(name.endswith("muse_spark_fast_moe") for name in sys.modules):
        raise SystemExit("an sglang muse_spark_fast_moe module is already imported")
    info["sglang_environ"] = senv.__file__
    if not hasattr(senv.envs, "SGLANG_MUSE_SPARK_FAST_MOE_EAGER_DONE_A"):
        raise SystemExit(f"PYTHONPATH does not carry the M0 overlay: {senv.__file__} lacks the Arm A switch")
    return info


class LogCapture(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def load_variant(variant: str):
    """Each variant's module under its own name, so M0 and M0b live in one process (their builds have distinct names)."""
    spec = importlib.util.spec_from_file_location(f"msfm_box_{variant}", ART[variant])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cap = LogCapture()
    mod.logger.addHandler(cap)
    mod.logger.setLevel(logging.INFO)
    mod._box_log = cap
    if LOCAL:
        stub_install(mod)
    return mod


def stub_install(mod) -> None:
    """Local plumbing run only: no SM90 check, no WGS build; okc_run copies x on rows with a local route, zero elsewhere
    (graph-capturable, finite, exact zeros without local routes); self-test bound opened."""
    import torch

    class StubExt:
        def okc_run(self, w, scratch, x, ids, tw, out, lo, nloc, grid):
            loc = ((ids >= lo) & (ids < lo + nloc)).any(-1, keepdim=True)
            out.copy_(torch.where(loc, x, torch.zeros((), dtype=x.dtype, device=x.device)))

    stub = StubExt()
    mod._check_layer = lambda layer, gs: mod._check_shapes(layer, gs) or mod._check_ep(layer) or mod._check_norm(layer)
    mod._build_module = lambda defines: stub
    mod._ext = lambda defines=None: stub
    mod._SELFTEST_TOL = 10.0
    mod._ORACLE_DTYPE = torch.float32  # the local card has slow FP64
    mod._FULL_SIZES = (1, 8, 385)
    mod._LAYER_SIZES = (8,)


def set_arm_a(mod, on: bool) -> None:
    """Pin the per-process Arm A cache directly (the env plumbing itself is covered by tests/image_check_m0.py)."""
    mod._EAGER_DONE_A.clear()
    mod._EAGER_DONE_A.append(bool(on))


def expected_defines(mod, variant: str, *, arm_a: bool, prmt: bool, sc6: bool) -> tuple:
    return (tuple(mod.MAIN_DEFINES) + (("-DOKC_PRMTSC=1",) if prmt else ()) + (("-DOKC_SC6W=1",) if sc6 else ())
            + (() if arm_a else ("-DOKC_WGSDAI=0",)) + (("-DOKC_MRND=1",) if variant == "m0b" else ()))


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


LAYER_KINDS = ("board", "early", "late", "plain", "lut")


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


def make_norm(w_raw):
    import torch
    from sglang.srt.layers.muse_spark_layers import MuseSpark1xRMSNormWithInputScale

    n = MuseSpark1xRMSNormWithInputScale(4096, eps=1e-8, has_weight=True, is_post_norm=True, zero_centered_gamma=True,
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

    m = make_layer(w, offset, _Norm())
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


def hot_input(t: int, offset: int, seed: int):
    """Every token routes local expert offset + 3 (one expert with T tokens: split jobs above 64) plus 7 non-local."""
    import torch

    x, _, tw = serving_input(t, offset, seed)
    ids = torch.empty((t, 8), dtype=torch.int32, device="cuda")
    ids[:, 0] = offset + 3
    for k in range(1, 8):
        ids[:, k] = (offset + 32 + 7 * k + torch.arange(t, device="cuda")) % N_GLOBAL
    bad = (ids[:, 1:] >= offset) & (ids[:, 1:] < offset + 32)
    ids[:, 1:] = torch.where(bad, (ids[:, 1:] + 64) % N_GLOBAL, ids[:, 1:])
    return x, ids.contiguous(), tw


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


def prepare(mod, variant, layer, *, arm_a, kind):
    """prepare_layer = the load-time path incl. the self-test; then the [path] gate on the build it chose."""
    import torch

    set_arm_a(mod, arm_a)
    n0 = len(mod._box_log.lines)
    t0 = time.perf_counter()
    fast = mod.prepare_layer(layer, group_size=16)
    torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    lines = mod._box_log.lines[n0:]
    rec = {"variant": variant, "arm_a": arm_a, "kind": kind, "seconds": round(sec, 3), "log": lines[-3:]}
    if fast is None:
        rec["path"] = "STOCK (prepare_layer returned None)"
        return None, rec
    s13, s2 = layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale
    prmt = bool(mod.PRMT_SCALES and mod._scales_prmt_exact(s13, s2))
    sc6 = bool(prmt and mod.SC6_WGS and mod._sc6_ok(s13, s2))
    want = expected_defines(mod, variant, arm_a=arm_a, prmt=prmt, sc6=sc6)
    rec.update(prmt=prmt, sc6=sc6, defines=list(fast.defines), path_ok=tuple(fast.defines) == want,
               selftest=next((ln.split("self-test ", 1)[1] for ln in reversed(lines) if "self-test " in ln), None))
    return fast, rec


# ---------------------------------------------------------------------------------------------- stage 1
def stage_warmup(args, out: Path) -> dict:
    import torch

    res = {"stage": "warmup", "env": env_check(), "prepares": [], "forwards": [], "stock": []}
    w = layer_weights("board")
    norm = make_norm(w["post_norm_w"])
    for variant in ("m0", "m0b"):
        mod = load_variant(variant)
        for arm_a in (True, False):
            for kind in ("board", "plain", "lut") if arm_a else ("board",):
                wk = w if kind == "board" else layer_weights(kind)
                layer = make_layer(wk, 96, norm)
                fast, rec = prepare(mod, variant, layer, arm_a=arm_a, kind=kind)
                res["prepares"].append(rec)
                print(f"WARMUP prepare {variant} armA={int(arm_a)} {kind}: {rec.get('path', 'fast')} "
                      f"{rec['seconds']}s path_ok={rec.get('path_ok')}", flush=True)
                if fast is not None and kind == "board":
                    for t in SERVING_T:
                        x, ids, tw = serving_input(t, 96, 11 + t)
                        y = mod._run(fast, x, ids, tw)
                        torch.cuda.synchronize()
                        res["forwards"].append({"variant": variant, "arm_a": arm_a, "T": t, "finite": bool(torch.isfinite(y.float()).all())})
                del fast, layer
                torch.cuda.empty_cache()
    eff = norm._get_effective_weight().detach().to(torch.bfloat16)
    t0 = time.perf_counter()
    stock = marlin_stock(w, eff, 96)
    for t in SERVING_T + EXTRA_T:
        x, ids, tw = serving_input(t, 96, 5 + t)
        stock(x, ids, tw)
    torch.cuda.synchronize()
    res["stock"].append({"seconds_incl_jit": round(time.perf_counter() - t0, 2)})
    ok = all(r.get("path_ok") for r in res["prepares"]) and all(f["finite"] for f in res["forwards"])
    res["verdict"] = "PASS" if ok else "FAIL"
    return res


# ---------------------------------------------------------------------------------------------- stage 2
def stage_numerics(args, out: Path) -> dict:
    import torch

    res = {"stage": "numerics", "env": env_check(), "prepares": [], "cases": []}
    mods = {v: load_variant(v) for v in ("m0", "m0b")}
    norm = make_norm(base_weights()["post_norm_w"])
    eff_bf16 = norm._get_effective_weight().detach().to(torch.bfloat16)
    kinds = ("board", "early", "late", "plain", "lut") if not args.quick else ("board", "late")
    for kind in kinds:
        w = layer_weights(kind)
        offsets = (0, 224) if kind == "board" else (96,)
        sizes = SERVING_T + EXTRA_T if kind in ("board", "late") else SERVING_T
        for lo in offsets:
            stock = marlin_stock(w, eff_bf16, lo) if kind in ("board", "early", "late") else None
            inputs = [(t, s, *serving_input(t, lo, 100 * t + s, "skewed" if s else "normal")) for t in sizes for s in (0, 1)]
            inputs.append((8, 99, *no_local_input(8, lo, 3)))
            marlin_out = {(t, s): stock(x, ids, tw) for t, s, x, ids, tw in inputs} if stock else {}
            for variant, mod in mods.items():
                oracle_cache = {}
                for arm_a in (True, False) if kind in ("board", "early", "late") else (True,):
                    layer = make_layer(w, lo, norm)
                    fast, rec = prepare(mod, variant, layer, arm_a=arm_a, kind=f"{kind}@{lo}")
                    res["prepares"].append(rec)
                    if fast is None:
                        print(f"NUMERICS {variant} armA={int(arm_a)} {kind}@{lo}: STOCK FALLBACK {rec['log']}", flush=True)
                        continue
                    for t, s, x, ids, tw in inputs:
                        y = mod._run(fast, x, ids, tw)
                        key = (t, s)
                        if key not in oracle_cache:
                            oracle_cache[key] = oracle(mod, layer, fast, x, ids, tw)
                        o = oracle_cache[key]
                        c = {"variant": variant, "arm_a": arm_a, "kind": kind, "lo": lo, "T": t, "seed": s,
                             "finite": bool(torch.isfinite(y.float()).all()), "vs_oracle": rel(y, o), "oracle_bit_equal": bit_equal(y, o)}
                        if s == 99:
                            c["zeros"] = bool(y.float().abs().max() == 0)
                        elif key in marlin_out:
                            c["vs_marlin"] = rel(y, marlin_out[key])
                            c["marlin_bit_equal"] = bit_equal(y, marlin_out[key])
                        res["cases"].append(c)
                    print(f"NUMERICS {variant} armA={int(arm_a)} {kind}@{lo}: path_ok={rec['path_ok']} self-test {rec['selftest']} "
                          f"| vs oracle max {max(c['vs_oracle'] for c in res['cases'][-len(inputs):]):.2e}"
                          + (f" | vs Marlin max {max(c.get('vs_marlin', 0) for c in res['cases'][-len(inputs):]):.2e}" if stock else ""),
                          flush=True)
                    del fast, layer
                    torch.cuda.empty_cache()
            del stock, marlin_out
            torch.cuda.empty_cache()
    res["verdict"], res["why"] = numerics_verdict(res)
    return res


def numerics_verdict(res: dict):
    why = []
    if not res["prepares"] or not all(r.get("path_ok") for r in res["prepares"]):
        why.append("path gate: a prepare fell back to stock or chose an unexpected build")
    for c in res["cases"]:
        tag = f"{c['variant']} armA={int(c['arm_a'])} {c['kind']}@{c['lo']} T{c['T']} s{c['seed']}"
        if not c["finite"]:
            why.append(f"{tag}: non-finite")
        if "zeros" in c and not c["zeros"]:
            why.append(f"{tag}: no-local batch not zero")
        if "zeros" not in c and not LOCAL and c["vs_oracle"] > TOL[c["variant"]]:
            why.append(f"{tag}: vs oracle {c['vs_oracle']:.2e} > {TOL[c['variant']]}")
        if c["variant"] == "m0b" and "vs_marlin" in c and not LOCAL and c["vs_marlin"] > M0B_VS_MARLIN_MAX:
            why.append(f"{tag}: vs stock Marlin {c['vs_marlin']:.2e} > {M0B_VS_MARLIN_MAX}")
    for arm_a in (True, False):
        be = [c["marlin_bit_equal"] for c in res["cases"] if c["variant"] == "m0b" and c["arm_a"] == arm_a and "marlin_bit_equal" in c]
        if be and not LOCAL and statistics.median(be) < M0B_BIT_EQUAL_MEDIAN_MIN:
            why.append(f"m0b armA={int(arm_a)}: median bit-identical share vs Marlin {statistics.median(be):.3f} < {M0B_BIT_EQUAL_MEDIAN_MIN}")
    return ("PASS" if not why else "FAIL"), why[:40]


# ---------------------------------------------------------------------------------------------- stage 3
def soak_one(mod, variant, fast, layer, t, args, rc, oracle_cache):
    import torch

    lo = fast.local_start
    k = args.inputs
    inputs = [no_local_input(t, lo, 1), hot_input(t, lo, 2)]
    inputs += [serving_input(t, lo, 1000 + j, "skewed" if j % 2 else "normal") for j in range(k - 2)]
    sx, sids, stw = (v.clone() for v in inputs[2])
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        mod._run(fast, sx, sids, stw)
        mod._run(fast, sx, sids, stw)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = mod._run(fast, sx, sids, stw)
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
    for j in range(k):  # inputs and weights are the same for both Arm A states: one oracle per (variant, T, input)
        if (variant, t, j) not in oracle_cache:
            oracle_cache[(variant, t, j)] = oracle(mod, layer, fast, *inputs[j])
    oracles = [oracle_cache[(variant, t, j)] for j in range(k)]
    torch.cuda.synchronize()
    sp = [max(rel(a, b) for a in reps for b in reps) for reps in synced]
    r = {"variant": variant, "T": t, "N": args.replays, "K": k, "R": args.ring, "synced": args.synced,
         "synced_spread_max": max(sp), "synced_vs_oracle_max": max(rel(synced[j][0], oracles[j]) for j in range(1, k)),
         "synced_zero_ok": bool(all(s.float().abs().max() == 0 for s in synced[0])),
         "fail": 0, "nonfinite": 0, "max_vs_synced": 0.0, "max_vs_oracle": 0.0, "bit_equal_vs_synced_min": 1.0, "examples": []}
    ring = torch.empty((args.ring, *out.shape), dtype=out.dtype, device="cuda")
    tol_o = (math.inf if LOCAL else SOAK_ORACLE_MARGIN * TOL[variant])  # the local stub has no oracle to meet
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
    r["pass"] = bool(r["fail"] == 0 and r["synced_zero_ok"] and (LOCAL or r["synced_vs_oracle_max"] <= TOL[variant]))
    del graph, ring
    torch.cuda.empty_cache()
    return r


def stage_soak(args, out: Path) -> dict:
    sys.path.insert(0, str(REPO / "h200"))
    import replica_core as rc
    import torch

    res = {"stage": "soak", "env": env_check(), "runs": [], "prepares": []}
    w = layer_weights("board")
    norm = make_norm(w["post_norm_w"])
    oracle_cache = {}
    for variant in ("m0", "m0b"):
        mod = load_variant(variant)
        for arm_a in (True, False):
            layer = make_layer(w, 96, norm)
            fast, rec = prepare(mod, variant, layer, arm_a=arm_a, kind="board@96")
            res["prepares"].append(rec)
            if fast is None or not rec["path_ok"]:
                res["runs"].append({"variant": variant, "arm_a": arm_a, "pass": False, "error": "path gate"})
                continue
            for t in args.sizes:
                t0 = time.perf_counter()
                r = soak_one(mod, variant, fast, layer, t, args, rc, oracle_cache)
                r.update(arm_a=arm_a, seconds=round(time.perf_counter() - t0, 1))
                res["runs"].append(r)
                print(f"SOAK {variant} armA={int(arm_a)} T{t}: {'PASS' if r['pass'] else 'FAIL'} fail={r['fail']}/{r['N']} "
                      f"max vs synced {r['max_vs_synced']:.2e} vs oracle {r['max_vs_oracle']:.2e} "
                      f"synced spread {r['synced_spread_max']:.2e} min bit-equal {r['bit_equal_vs_synced_min']:.3f} {r['seconds']}s",
                      flush=True)
            del fast, layer
            torch.cuda.empty_cache()
    full = all(r.get("N", 0) >= 2000 for r in res["runs"]) and set(args.sizes) >= set(SERVING_T)
    res["mandatory_soak_complete"] = bool(full and not LOCAL and args.flush_mb >= 512)
    res["verdict"] = "PASS" if res["runs"] and all(r.get("pass") for r in res["runs"]) else "FAIL"
    return res


# ---------------------------------------------------------------------------------------------- stage 4
ARMS = ("stock", "m0", "m0_off", "m0b", "m0b_off", "m0b_aa")


def build_arms(w, norm, lo, res):
    import torch

    mods = {v: load_variant(v) for v in ("m0", "m0b")}
    eff_bf16 = norm._get_effective_weight().detach().to(torch.bfloat16)
    arms = {"stock": ("stock", marlin_stock(w, eff_bf16, lo), None, None)}
    for name in ARMS[1:]:
        variant = "m0b" if name.startswith("m0b") else "m0"
        mod = mods[variant]
        layer = make_layer(w, lo, norm, clone=(name == "m0b_aa"))  # the A/A arm: its own load and bank
        fast, rec = prepare(mod, variant, layer, arm_a=not name.endswith("_off"), kind=f"board@{lo}:{name}")
        res["prepares"].append(rec)
        if fast is None or not rec["path_ok"]:
            raise RuntimeError(f"[path] gate failed for arm {name}: {rec}")
        arms[name] = (variant, (lambda m, f: (lambda x, ids, tw: m._run(f, x, ids, tw)))(mod, fast), mod, (layer, fast))
    return arms


def capture(fn, sx, sids, stw):
    import torch

    stream = torch.cuda.Stream()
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


def stage_timing(args, out: Path) -> dict:
    sys.path.insert(0, str(REPO / "h200"))
    import replica_core as rc
    import torch

    res = {"stage": "timing", "env": env_check(), "prepares": [], "shapes": [], "arms": list(ARMS)}
    w = layer_weights("board")
    norm = make_norm(w["post_norm_w"])
    arms = build_arms(w, norm, 96, res)
    timer = rc.Timer(flush_mb=args.flush_mb, gate_us=args.gate_us)
    res["replay_overhead"] = timer.overhead()
    raw_path = out / "timing_raw.csv"
    with raw_path.open("x") as raw:
        raw.write("T,round,position,arm,ns\n")
        for t in args.sizes:
            sx, sids, stw = serving_input(t, 96, 4242 + t)
            graphs, outs = {}, {}
            for name, (variant, fn, mod, lf) in arms.items():
                graphs[name], outs[name] = capture(fn, sx, sids, stw)
            gate = {name: rel(outs[name], outs["stock"]) for name in ARMS[1:]}
            for name in ARMS[1:]:
                variant, fn, mod, (layer, fast) = arms[name]
                o = oracle(mod, layer, fast, sx, sids, stw)
                gate[name + ":oracle"] = rel(outs[name], o)
                if not LOCAL and gate[name + ":oracle"] > TOL[variant]:
                    raise RuntimeError(f"[path] gate: arm {name} T{t} vs its oracle {gate[name + ':oracle']:.2e}")
            ns = {name: [] for name in ARMS}
            for r in range(args.rounds):
                order = list(ARMS) if r % 2 == 0 else list(ARMS)[::-1]
                for pos, name in enumerate(order):
                    v = timer.time_graph(graphs[name])
                    ns[name].append(v)
                    raw.write(f"{t},{r},{pos},{name},{v:.1f}\n")
            sh = {"T": t, "rounds": args.rounds, "gate": gate, "median_ns": {n: statistics.median(v) for n, v in ns.items()},
                  "p10_ns": {n: pct(v, 0.1) for n, v in ns.items()}, "p90_ns": {n: pct(v, 0.9) for n, v in ns.items()}}
            pairs = {"m0/stock": ("m0", "stock"), "m0b/stock": ("m0b", "stock"), "m0b/m0": ("m0b", "m0"),
                     "m0_off/m0": ("m0_off", "m0"), "m0b_off/m0b": ("m0b_off", "m0b"), "m0b_aa/m0b": ("m0b_aa", "m0b")}
            sh["paired_ratio"] = {}
            for key, (a, b) in pairs.items():
                rr = [x / y for x, y in zip(ns[a], ns[b]) if y > 0]
                sh["paired_ratio"][key] = {"median": statistics.median(rr), "p10": pct(rr, 0.1), "p90": pct(rr, 0.9)}
            res["shapes"].append(sh)
            print(f"TIMING T{t}: " + " ".join(f"{n} {sh['median_ns'][n] / 1e3:.1f}us" for n in ARMS) + " | "
                  + " ".join(f"{k} {v['median']:.4f}" for k, v in sh["paired_ratio"].items()), flush=True)
            del graphs, outs
            torch.cuda.empty_cache()
    res["verdict"] = "REPORT"
    return res


def stage_nsys(args, out: Path) -> dict:
    """Run under `nsys profile --capture-range=cudaProfilerApi --cuda-graph-trace=node` (the launcher does that)."""
    import torch

    res = {"stage": "nsys", "env": env_check(), "prepares": [], "ranges": []}
    w = layer_weights("board")
    norm = make_norm(w["post_norm_w"])
    arms = build_arms(w, norm, 96, res)
    sys.path.insert(0, str(REPO / "h200"))
    import replica_core as rc
    timer = rc.Timer(flush_mb=args.flush_mb, gate_us=0)
    graphs = {}
    for t in args.sizes:
        sx, sids, stw = serving_input(t, 96, 4242 + t)
        for name, (variant, fn, mod, lf) in arms.items():
            graphs[(t, name)] = (capture(fn, sx, sids, stw)[0], sx)
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    for t in args.sizes:
        for r in range(args.nsys_reps):
            order = list(ARMS) if r % 2 == 0 else list(ARMS)[::-1]
            for name in order:
                timer.flush()
                torch.cuda.nvtx.range_push(f"m0q/{name}/T{t}")
                graphs[(t, name)][0].replay()
                torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize()
        res["ranges"].append({"T": t, "reps": args.nsys_reps, "arms": list(ARMS)})
    torch.cuda.profiler.stop()
    res["verdict"] = "REPORT"
    return res


# ---------------------------------------------------------------------------------------------- stage 5
def stage_startup(args, out: Path) -> dict:
    import torch

    res = {"stage": "startup", "env": env_check(), "layers": []}
    mod = load_variant(args.startup_variant)
    set_arm_a(mod, True)
    w = layer_weights("board")
    norm = make_norm(w["post_norm_w"])
    keep = []
    torch.cuda.reset_peak_memory_stats()
    t_all = time.perf_counter()
    for i in range(args.layers):
        t0 = time.perf_counter()
        layer = make_layer(w, 96, norm, clone=True)  # a freshly "loaded" checkpoint layer
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        fast, rec = prepare(mod, args.startup_variant, layer, arm_a=True, kind=f"layer{i}")
        if fast is None or not rec["path_ok"]:
            res["layers"].append({"i": i, "error": rec})
            break
        for name in NATIVES:  # what the hook does after a successful prepare
            del layer._parameters[name]
        keep.append(fast)
        res["layers"].append({"i": i, "load_s": round(t1 - t0, 3), "prepare_s": rec["seconds"], "selftest": rec["selftest"]})
        del layer
    torch.cuda.synchronize()
    res["total_s"] = round(time.perf_counter() - t_all, 2)
    res["prepare_sum_s"] = round(sum(r.get("prepare_s", 0) for r in res["layers"]), 2)
    res["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    res["banks_gib"] = round(sum(mod._copy_gib(f.weights) for f in keep), 2)
    res["verdict"] = "PASS" if len(keep) == args.layers else "FAIL"
    print(f"STARTUP {args.startup_variant}: {len(keep)}/{args.layers} layers, prepare sum {res['prepare_sum_s']}s, "
          f"total {res['total_s']}s, banks {res['banks_gib']} GiB, peak {res['peak_gib']} GiB", flush=True)
    return res


# ---------------------------------------------------------------------------------------------- summary (no torch)
def stage_summary(args, out: Path) -> dict:
    root = Path(args.results)
    rows, verdicts = [], {}
    for js in sorted(root.rglob("stage_*.json")):
        if js.name.startswith("stage_"):
            d = json.loads(js.read_text())
            verdicts[d.get("stage", js.stem)] = d.get("verdict")
            rows.append((js.parent.name, d))
    p4 = []
    tool = REPO / "dev/research/timing_table/tools/p4_validity.py"
    if tool.exists():
        import subprocess
        for csv in sorted(root.rglob("clk_*.csv")):
            r = subprocess.run([sys.executable, str(tool), str(csv)], capture_output=True, text=True)
            p4.append(r.stdout.strip())
    summary = {"results": str(root), "verdicts": verdicts, "p4": p4, "utc": now()}
    lines = [f"# M0 / M0b qualification summary ({summary['utc']})", "", f"results: `{root}`", ""]
    for name, d in rows:
        lines.append(f"- **{d.get('stage')}** ({name}): {d.get('verdict')}" + (f" — {'; '.join(d['why'][:5])}" if d.get("why") else ""))
        if d.get("stage") == "timing":
            for sh in d.get("shapes", []):
                lines.append(f"  - T{sh['T']}: " + ", ".join(f"{n} {v / 1e3:.1f} us" for n, v in sh["median_ns"].items())
                             + " | " + ", ".join(f"{k} {v['median']:.4f} [{v['p10']:.4f}, {v['p90']:.4f}]" for k, v in sh["paired_ratio"].items()))
        if d.get("stage") == "soak":
            for r in d.get("runs", []):
                lines.append(f"  - {r.get('variant')} armA={int(bool(r.get('arm_a')))} T{r.get('T')}: {'PASS' if r.get('pass') else 'FAIL'} "
                             f"fail {r.get('fail')}/{r.get('N')}, max vs synced {r.get('max_vs_synced', 0):.2e}, vs oracle {r.get('max_vs_oracle', 0):.2e}")
    lines += ["", "P4 clock validity:", *[f"    {x}" for x in p4]]
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")
    write_json(root / "SUMMARY.json", summary)
    for k, v in verdicts.items():
        print(f"M0QUAL {k} VERDICT {v}")
    return summary


STAGES = {"warmup": stage_warmup, "numerics": stage_numerics, "soak": stage_soak, "timing": stage_timing,
          "nsys": stage_nsys, "startup": stage_startup}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=[*STAGES, "summary"])
    ap.add_argument("--out", help="the stage's own new directory (created here; must not exist)")
    ap.add_argument("--results", help="summary: the batch results directory")
    ap.add_argument("--quick", action="store_true", help="local plumbing sizes only")
    ap.add_argument("--sizes", default=",".join(map(str, SERVING_T)))
    ap.add_argument("--replays", type=int, default=2000)
    ap.add_argument("--inputs", type=int, default=16)
    ap.add_argument("--ring", type=int, default=64)
    ap.add_argument("--synced", type=int, default=3)
    ap.add_argument("--flush-mb", type=int, default=512)
    ap.add_argument("--gate-us", type=float, default=300.0)
    ap.add_argument("--rounds", type=int, default=1000)
    ap.add_argument("--nsys-reps", type=int, default=30)
    ap.add_argument("--layers", type=int, default=60)
    ap.add_argument("--startup-variant", default="m0b", choices=("m0", "m0b"))
    args = ap.parse_args()
    args.sizes = tuple(int(s) for s in args.sizes.split(","))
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
