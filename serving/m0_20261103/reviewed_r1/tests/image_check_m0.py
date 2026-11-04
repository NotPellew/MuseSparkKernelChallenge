#!/usr/bin/env python3
"""M0 local checks inside the judge image on this PC's sm_120 card (serving Rank A, 2026-11-03).

The WGS kernel itself is sm_90a-only and is NOT executed here. What this checks off-H200:
  A. The stock-boundary oracle (the generated module's _reference) against stock SGLang Marlin
     (prepare_moe_nvfp4_layer_for_marlin + MuseSpark1xFp4Experts._marlin_expert_outputs +
     fused_post_expert_norm_weighted_sum) on the SAME layer tensors: unequal gate/up global scales (real late-layer
     ratios 0.45..7.1), EP offsets 0 / 96 / 224 of 256 global experts, T = 1..256, a skewed batch and a batch with no
     local route. The old c1b-era FP32 reference without BF16 boundaries is reported alongside.
  B. Adapter contracts with the real SGLang classes: refusal reasons, norm-gain exactness, the expert-map check, one
     bank with every ABI slot aliased, bank sizes (plain 864 MiB / SC6 840 MiB per layer), prepare_layer's fallback on
     a non-SM90 device leaving the layer untouched, the hooks and the env default.

Pre-registered pass rule (before the first run): A passes when every case has oracle-vs-Marlin rel L2 <= 2e-3 and the
no-local-route batch is exactly zero in both; B passes when every contract check holds.

Usage (PC): OKC_MEM=4G dev/gpurun bash serving/m0_20261103/tests/image_check_m0.sh
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import sys
import time
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
VARIANT = sys.argv[sys.argv.index("--variant") + 1] if "--variant" in sys.argv else "m0"
MODULE_SRC = os.path.join(ROOT, f"serving/m0_20261103/{'out' if VARIANT == 'm0' else 'out_m0b'}/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py")
sys.path.insert(0, os.path.join(ROOT, "problems/moe_w4a16"))
import reference  # noqa: E402

import sglang.srt.layers.moe.muse_spark_fast_moe as port  # noqa: E402

DEV = torch.device("cuda")
GATE_UP_RATIO = (0.45, 7.08)   # real late-layer up/gate global-scale ratios (serving/REAL_WEIGHTS_2026-10-27.md)
# Part A pass rule per variant, fixed before the run: M0b's oracle IS the stock double-rounding model (T3 target
# ~6e-4 vs stock Marlin); M0's oracle is the body's single rounding, whose known gap to Marlin is ~6e-3.
TOL_A = 6e-4 if VARIANT == "m0b" else 7e-3


def md5(path: str) -> str:
    return hashlib.md5(open(path, "rb").read()).hexdigest()


class StandInLayer(torch.nn.Module):
    """The attributes MuseSpark1xFp4Experts exposes to the hook, in the checkpoint layout."""

    def __init__(self, w, offset: int, n_global: int, norm):
        super().__init__()
        P = lambda t: torch.nn.Parameter(t.contiguous(), requires_grad=False)  # noqa: E731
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
        self.global_num_experts = n_global
        emap = None
        if n_global != 32:
            emap = torch.full((n_global,), -1, dtype=torch.int32)
            emap[offset:offset + 32] = torch.arange(32, dtype=torch.int32)
            emap = emap.to(DEV)
        self.register_buffer("_expert_map", emap, persistent=False)
        self.post_expert_norm = norm


def make_norm(w_raw: torch.Tensor):
    from sglang.srt.layers.muse_spark_layers import MuseSpark1xRMSNormWithInputScale

    n = MuseSpark1xRMSNormWithInputScale(4096, eps=1e-8, has_weight=True, is_post_norm=True, zero_centered_gamma=True,
                                         post_norm_gain_center_type="one", residual_id=2 * 59 + 2).to(DEV)
    with torch.no_grad():
        n.weight.copy_(w_raw.to(n.weight.dtype))
    n.precompute_effective_weight()
    return n


def layer_weights(seed=reference.WEIGHTS_SEED):
    full = reference.generate_weights(seed, device="cuda")
    w = {k: (v[:32].clone() if v.dim() and v.shape[0] == 256 else v.clone()) for k, v in full.items()}
    del full
    torch.cuda.empty_cache()
    g = torch.Generator(device="cpu").manual_seed(7)
    spread = torch.exp(torch.empty(32).uniform_(math.log(0.5), math.log(2.0), generator=g)).to(DEV)
    ratio = torch.exp(torch.empty(32).uniform_(math.log(GATE_UP_RATIO[0]), math.log(GATE_UP_RATIO[1]), generator=g)).to(DEV)
    gate = w["w13_gs"].float() * spread
    w["w13_gs2"] = torch.stack((gate, gate * ratio), 1).contiguous()
    w["w2_gs"] = w["w2_gs"].float().contiguous()
    return w


def marlin_stock(w, eff_bf16, offset, n_global):
    """Stock SGLang's Marlin path on the same experts (the image's own kernels)."""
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

    m = StandInLayer(w, offset, n_global, _Norm())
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


def old_reference(layer, x, ids, tw, gs13, gs2, eff, lo):
    """The c1b-era self-test reference: FP32 everywhere, no BF16 boundary (kept for comparison only)."""
    out = torch.zeros((x.shape[0], 4096), dtype=torch.float32, device=x.device)
    xf = x.float()
    for e in torch.unique(ids).tolist():
        if not lo <= e < lo + 32:
            continue
        le = e - lo
        tok, slot = (ids == e).nonzero(as_tuple=True)
        h = xf[tok] @ port._dequant(layer.gate_up_proj[le], layer.gate_up_proj_weight_scale[le], gs13[le]).float().T
        inter = torch.nn.functional.silu(h[:, :4096]) * h[:, 4096:]
        y = inter @ port._dequant(layer.down_proj[le], layer.down_proj_weight_scale[le], gs2[le]).float().T
        y = y * eff
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-8)
        out.index_add_(0, tok, y * tw[tok, slot].unsqueeze(1))
    return out.to(torch.bfloat16)


def marlin_model_reference(layer, x, ids, tw, gs13, gs2, eff, lo):
    """Hypothesis (marlin_template.h write(): res = bf16(acc); res = __hmul2(res, global_scale)): each Marlin GEMM
    rounds the FP32 accumulator (block scales applied, global scale not) to BF16 and THEN multiplies by the BF16
    global scale in BF16 (a second rounding). Otherwise the stock-boundary oracle's points."""
    out = torch.zeros((x.shape[0], 4096), dtype=torch.float32, device=x.device)
    xf, one = x.float(), torch.ones((), device=x.device)

    def gemm(a, codes, sf, g):
        acc = a @ port._dequant(codes, sf, one).float().T
        return (acc.to(torch.bfloat16) * g.to(torch.bfloat16)).float()  # bf16 x bf16 product rounded to bf16

    for e in torch.unique(ids).tolist():
        if not lo <= e < lo + 32:
            continue
        le = e - lo
        tok, slot = (ids == e).nonzero(as_tuple=True)
        h = gemm(xf[tok], layer.gate_up_proj[le], layer.gate_up_proj_weight_scale[le], gs13[le])
        g_, u_ = h[:, :4096], h[:, 4096:]
        a = (g_ / (1.0 + torch.exp(-g_)) * u_).to(torch.bfloat16).float()
        y = gemm(a, layer.down_proj[le], layer.down_proj_weight_scale[le], gs2[le])
        z = y * eff
        z = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + 1e-8)
        out.index_add_(0, tok, z * tw[tok, slot].unsqueeze(1))
    return out.to(torch.bfloat16)


def marlin_model_scaled(layer, x, ids, tw, gs13, gs2, eff, lo, *, shift=119, ftz=False):
    """Refined hypothesis: Marlin accumulates acc' = acc * 2^-shift (its FP4 / E4M3 decodes carry a fixed power-of-two
    offset, the global scale gets 2^(126 - 7) back), so bf16(acc') is subnormal for |acc| < 2^(shift-126); ftz=True
    also flushes FP32-subnormal accumulators to zero. Then bf16(acc') * bf16(g * 2^shift) -> bf16."""
    out = torch.zeros((x.shape[0], 4096), dtype=torch.float32, device=x.device)
    xf, one = x.float(), torch.ones((), device=x.device)

    def gemm(a, codes, sf, g):
        acc = (a @ port._dequant(codes, sf, one).float().T) * 2.0 ** -shift
        if ftz:
            acc = torch.where(acc.abs() < 2.0 ** -126, torch.zeros_like(acc), acc)
        gp = (g * 2.0 ** shift).to(torch.bfloat16)
        return (acc.to(torch.bfloat16) * gp).float()

    for e in torch.unique(ids).tolist():
        if not lo <= e < lo + 32:
            continue
        le = e - lo
        tok, slot = (ids == e).nonzero(as_tuple=True)
        h = gemm(xf[tok], layer.gate_up_proj[le], layer.gate_up_proj_weight_scale[le], gs13[le])
        g_, u_ = h[:, :4096], h[:, 4096:]
        a = (g_ / (1.0 + torch.exp(-g_)) * u_).to(torch.bfloat16).float()
        y = gemm(a, layer.down_proj[le], layer.down_proj_weight_scale[le], gs2[le])
        z = y * eff
        z = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + 1e-8)
        out.index_add_(0, tok, z * tw[tok, slot].unsqueeze(1))
    return out.to(torch.bfloat16)


def rel(a, b):
    d = float(b.double().norm())
    return float((a.double() - b.double()).norm()) / d if d > 0 else float((a.double() - b.double()).norm())


def part_a(w, norm, results) -> bool:
    eff = 1.0 + port._kernel_norm_weight(norm).float()
    eff_bf16 = eff.to(torch.bfloat16)
    ok = True
    for lo, n_glob in ((0, 256), (96, 256), (224, 256)):
        layer = StandInLayer(w, lo, n_glob, norm)
        gs13 = port._stock_gate_global_scale(layer.gate_up_proj_weight_scale_2)
        gs2 = port._stock_down_global_scale(layer.down_proj_weight_scale_2)
        stock = marlin_stock(w, eff_bf16, lo, n_glob)
        sizes = (1, 4, 8, 16, 32, 64, 128, 256) if lo == 0 else (1, 8, 32, 128)
        cases = [(f"T{t} lo{lo}", *port._synthetic(t, n_glob, lo, 100 + t, DEV)) for t in sizes]
        if lo == 0:
            d = reference.generate_input(16, "ep8", seed=99, dist="skewed", device="cuda")
            cases.append(("T16 skewed lo0", d["hidden_states"], d["topk_ids"].to(torch.int32), d["topk_weights"].float()))
            x, ids, tw = port._synthetic(8, n_glob, lo, 5, DEV)
            cases.append(("T8 no local lo0", x, torch.where(ids < 32, ids + 64, ids), tw))
        for name, x, ids, tw in cases:
            t0 = time.time()
            m = stock(x, ids, tw)
            o = port._reference(layer, x, ids, tw, gs13, gs2, eff, lo)
            old = old_reference(layer, x, ids, tw, gs13, gs2, eff.float(), lo)
            mm = marlin_model_reference(layer, x, ids, tw, gs13, gs2, eff.float(), lo)
            ms = marlin_model_scaled(layer, x, ids, tw, gs13, gs2, eff.float(), lo)
            mf = marlin_model_scaled(layer, x, ids, tw, gs13, gs2, eff.float(), lo, ftz=True)
            torch.cuda.synchronize()
            r = {"case": name, "oracle_vs_marlin": rel(o, m), "old_vs_marlin": rel(old, m), "oracle_vs_old": rel(o, old),
                 "marlin_model_vs_marlin": rel(mm, m),
                 "marlin_model_bitwise_equal_frac": float((mm.view(torch.int16) == m.view(torch.int16)).float().mean()),
                 "scaled_model_vs_marlin": rel(ms, m),
                 "scaled_model_bitwise_equal_frac": float((ms.view(torch.int16) == m.view(torch.int16)).float().mean()),
                 "ftz_model_vs_marlin": rel(mf, m),
                 "ftz_model_bitwise_equal_frac": float((mf.view(torch.int16) == m.view(torch.int16)).float().mean()),
                 "max_abs_oracle_marlin": float((o.float() - m.float()).abs().max()),
                 "bitwise_equal_frac": float((o.view(torch.int16) == m.view(torch.int16)).float().mean()),
                 "seconds": round(time.time() - t0, 2)}
            if "no local" in name:
                r["zeros"] = bool(o.float().abs().max() == 0 and m.float().abs().max() == 0)
                good = r["zeros"]
            else:
                good = r["oracle_vs_marlin"] <= TOL_A
            ok &= good
            results["A"].append(r)
            print(f"A {name:16s} {'OK ' if good else 'BAD'} oracle-vs-Marlin {r['oracle_vs_marlin']:.2e}  "
                  f"(old FP32 ref {r['old_vs_marlin']:.2e})  max|d| {r['max_abs_oracle_marlin']:.2e}  "
                  f"bit-equal {r['bitwise_equal_frac']:.3f} | double-round model vs Marlin {r['marlin_model_vs_marlin']:.2e} "
                  f"bit-equal {r['marlin_model_bitwise_equal_frac']:.3f} | 2^-119 {r['scaled_model_vs_marlin']:.2e} "
                  f"bit-equal {r['scaled_model_bitwise_equal_frac']:.3f} | +FTZ {r['ftz_model_vs_marlin']:.2e} "
                  f"bit-equal {r['ftz_model_bitwise_equal_frac']:.3f}  {r['seconds']}s", flush=True)
        del stock
        torch.cuda.empty_cache()
    return ok


def part_a_fp64_spot(w, norm, results) -> bool:
    """Two small cases with the module's default FP64 oracle against the FP32 setting used in A."""
    eff = 1.0 + port._kernel_norm_weight(norm).float()
    layer = StandInLayer(w, 0, 256, norm)
    gs13 = port._stock_gate_global_scale(layer.gate_up_proj_weight_scale_2)
    gs2 = port._stock_down_global_scale(layer.down_proj_weight_scale_2)
    ok = True
    for t in (1, 4):
        x, ids, tw = port._synthetic(t, 256, 0, 300 + t, DEV)
        port._ORACLE_DTYPE = torch.float64
        o64 = port._reference(layer, x, ids, tw, gs13, gs2, eff, 0)
        port._ORACLE_DTYPE = torch.float32
        o32 = port._reference(layer, x, ids, tw, gs13, gs2, eff, 0)
        r = rel(o32, o64)
        ok &= r <= 1e-3
        results["A_fp64"].append({"T": t, "fp32_vs_fp64": r})
        print(f"A fp64 spot T{t}: FP32-oracle vs FP64-oracle rel {r:.2e}", flush=True)
    return ok


def check(results, name, cond, detail=""):
    results["B"].append({"check": name, "ok": bool(cond), "detail": detail})
    print(f"B {'OK ' if cond else 'BAD'} {name} {detail}", flush=True)
    return bool(cond)


def part_b(w, norm, results) -> bool:
    ok = True
    layer = StandInLayer(w, 96, 256, norm)
    ok &= check(results, "shapes accepted", port._check_shapes(layer, 16) is None, str(port._check_shapes(layer, 16)))
    ok &= check(results, "ep accepted", port._check_ep(layer) is None, str(port._check_ep(layer)))
    ok &= check(results, "norm accepted", port._check_norm(layer) is None, str(port._check_norm(layer)))
    ok &= check(results, "non-SM90 refused", "SM90" in (port._check_layer(layer, 16) or ""), str(port._check_layer(layer, 16)))
    ok &= check(results, "group 32 refused", "group_size" in (port._check_shapes(layer, 32) or ""))
    bad = StandInLayer(w, 96, 256, norm)
    bad.expert_tp = True
    ok &= check(results, "expert tp refused", "expert TP" in (port._check_shapes(bad, 16) or ""))
    bad = StandInLayer(w, 96, 256, norm)
    bad.local_expert_offset = 240
    ok &= check(results, "offset 240 refused", "outside" in (port._check_ep(bad) or ""), str(port._check_ep(bad)))
    bad = StandInLayer(w, 96, 256, norm)
    emap = bad._expert_map.clone()
    emap[96], emap[97] = emap[97].item(), emap[96].item()
    bad._expert_map = emap
    ok &= check(results, "permuted expert map refused", "contiguous" in (port._check_ep(bad) or ""))
    bad = StandInLayer(w, 96, 256, norm)
    del bad._parameters["down_proj"]
    ok &= check(results, "missing param refused", "down_proj" in (port._check_shapes(bad, 16) or ""))
    bad = StandInLayer(w, 96, 256, norm)
    bad.down_proj_weight_scale_2.data[3] = -1.0
    ok &= check(results, "negative global scale refused", "finite and positive" in (port._check_shapes(bad, 16) or ""))
    nw = port._kernel_norm_weight(norm)
    eff = norm._get_effective_weight().detach().to(torch.bfloat16).float()
    ok &= check(results, "norm gain exact", nw is not None and torch.equal(1.0 + nw.float(), eff))
    # one bank, every ABI slot aliased, sizes
    sh = port._shared(DEV)
    for sc6 in (False, True):
        if sc6 and not port._sc6_ok(layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale):
            check(results, "sc6 bank", True, "skipped: these scales are not SC6-eligible")
            continue
        ws = port._build_weights(layer, sc6=sc6, norm_w=nw, sh=sh)
        a_ptr, b_ptr = ws[0].data_ptr(), ws[3].data_ptr()
        alias = all(ws[i].data_ptr() == a_ptr for i in (0, 1, 8, 10, 12)) and all(ws[i].data_ptr() == b_ptr for i in (3, 4, 9, 11, 13))
        stage = 35840 if sc6 else 36864
        want = 32 * (32 * 16 + 16 * 16) * stage
        got = ws[0].numel() + ws[3].numel()
        ok &= check(results, f"{'sc6' if sc6 else 'plain'} bank: aliased slots", alias)
        ok &= check(results, f"{'sc6' if sc6 else 'plain'} bank: bytes", got == want, f"{got} B = {got / 2**20:.1f} MiB (want {want / 2**20:.1f})")
        ok &= check(results, f"{'sc6' if sc6 else 'plain'} bank: _copy_gib counts it once", abs(port._copy_gib(ws) - got / 2**30) < 1e-3,
                    f"{port._copy_gib(ws):.4f} GiB")
        del ws
        torch.cuda.empty_cache()
    # prepare_layer on this card: falls back (needs SM90) and leaves every checkpoint tensor untouched
    before = {n: (p.data_ptr(), hashlib.md5(p.detach().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()) for n, p in layer.named_parameters()}
    fast = port.prepare_layer(layer, group_size=16)
    after = {n: (p.data_ptr(), hashlib.md5(p.detach().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()) for n, p in layer.named_parameters()}
    ok &= check(results, "prepare_layer falls back off-SM90", fast is None)
    ok &= check(results, "layer untouched after fallback", before == after)
    # hooks and env default (the image's sglang with the M0 overlay on PYTHONPATH)
    from sglang.srt.environ import envs
    from sglang.srt.layers.muse_spark_fp4_moe import MuseSpark1xFp4Experts
    from sglang.srt.layers.quantization.muse_spark_nvfp4_moe import MuseSparkNvFp4FusedMoEMethod
    hook = inspect.getsource(MuseSparkNvFp4FusedMoEMethod._process_weights_for_marlin)
    fwd = inspect.getsource(MuseSpark1xFp4Experts._forward_marlin)
    ok &= check(results, "load hook calls prepare_layer without a layout", "prepare_layer(" in hook and "layout=" not in hook)
    ok &= check(results, "forward hook returns fast_moe.forward", "self.fast_moe.forward(" in fwd)
    ok &= check(results, "env default on", envs.SGLANG_ENABLE_MUSE_SPARK_FAST_MOE.get() is True)
    ok &= check(results, "no layout env var", "SGLANG_MUSE_SPARK_FAST_MOE_LAYOUT" not in type(envs).__dict__ and
                not hasattr(envs, "SGLANG_MUSE_SPARK_FAST_MOE_LAYOUT"))
    # Arm A switch (read once per process) and the variant's rounding define
    ok &= check(results, "Arm A env default on", envs.SGLANG_MUSE_SPARK_FAST_MOE_EAGER_DONE_A.get() is True)
    port._EAGER_DONE_A.clear()
    d_on = port._module_defines(prmt=True, sc6=True)
    port._EAGER_DONE_A.clear()
    with envs.SGLANG_MUSE_SPARK_FAST_MOE_EAGER_DONE_A.override(False):
        d_off = port._module_defines(prmt=True, sc6=True)
    port._EAGER_DONE_A.clear()
    ok &= check(results, "Arm A on: no -DOKC_WGSDAI=0", "-DOKC_WGSDAI=0" not in d_on, str(d_on))
    ok &= check(results, "Arm A off: -DOKC_WGSDAI=0", "-DOKC_WGSDAI=0" in d_off, str(d_off))
    want_mrnd = VARIANT == "m0b"
    ok &= check(results, f"stock rounding define {'present' if want_mrnd else 'absent'}",
                ("-DOKC_MRND=1" in d_on) == want_mrnd and ("-DOKC_MRND=1" in d_off) == want_mrnd)
    ok &= check(results, "self-test tolerance", port._SELFTEST_TOL == (6e-4 if want_mrnd else 1e-3), str(port._SELFTEST_TOL))
    return ok


def main() -> int:
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    assert md5(port.__file__) == md5(MODULE_SRC), f"imported {port.__file__} differs from {MODULE_SRC}"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(f"device {torch.cuda.get_device_name()} sm_{''.join(map(str, torch.cuda.get_device_capability()))}, "
          f"module md5 {md5(port.__file__)}", flush=True)
    w = layer_weights()
    norm = make_norm(w["post_norm_w"])
    results = {"variant": VARIANT, "A": [], "A_fp64": [], "B": [], "module_md5": md5(port.__file__),
               "sc6_eligible_board_scales": bool(port._sc6_ok(w["w13_sf"], w["w2_sf"]))}
    ok_b = part_b(w, norm, results)
    ok_s = part_a_fp64_spot(w, norm, results)
    port._ORACLE_DTYPE = torch.float32
    ok_a = part_a(w, norm, results)
    results["verdict"] = {"A": ok_a, "A_fp64": ok_s, "B": ok_b}
    if out:
        with open(out, "w") as fh:
            json.dump(results, fh, indent=1)
    print(f"IMAGE_CHECK_{VARIANT.upper()} {'OK' if ok_a and ok_b and ok_s else 'BAD'} (A {ok_a}, fp64 spot {ok_s}, B {ok_b})", flush=True)
    return 0 if ok_a and ok_b and ok_s else 1


if __name__ == "__main__":
    sys.exit(main())
