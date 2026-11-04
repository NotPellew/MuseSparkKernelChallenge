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

Round 2 (fix round after reviews R-S / R-K, rules fixed 2026-11-03 ~02:45 UTC before the run):
  A also reports stock Marlin vs the variant's oracle per output row and per local expert (isolation batches: T / 32
     tokens per expert, routed to it alone; T = 32 and 128 at every offset). A_bounds (M0b only; for M0 the oracle
     differs from Marlin by design): the self-test's row and expert bounds stand if Marlin's worst row <= _ROW_TOL / 2
     and worst expert block <= _EXPERT_TOL / 2 in every case (a 2x margin for a kernel with Marlin-like FP32
     accumulation); otherwise the bound is raised to 2x the worst proxy value (recorded, then regenerated).
     Outcome of the first run: both raised (row 2.4e-3 -> 5.2e-3, expert 1.2e-3 -> 2.8e-3); the same rule applied to
     the batch bound (Marlin up to 5.96e-4 vs a bound of 6e-4: no margin) raised it to 1.2e-3. Later runs gate on it.
  C  round-2 contracts: per-range Arm A defines and env defaults; chunk dispatch between the two builds; the
     concurrent-mode guard against a published server config; the 64-expert EP floor; the self-test's row / expert /
     deadline gates with an oracle-writing stub kernel (one perturbed expert or row must be caught while the batch
     norm passes); the give-up latch; the hang watchdog's process exit.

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
# The generated module's row / expert bounds as fixed in round 2 by the a_bounds rule (2x the worst Marlin proxy of the
# first round-2 run, rounded up; the batch bound 1.2e-3 by the same rule on Part A's worst batch, 5.96e-4).
ROW_EXPERT_TOL = {"m0b": (5.2e-3, 2.8e-3), "m0": (5.2e-3, 2.8e-3)}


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
                 "marlin_row_max": float(port._row_rel(m, o).max()),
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
                  f"bit-equal {r['ftz_model_bitwise_equal_frac']:.3f} | worst row {r['marlin_row_max']:.2e}  {r['seconds']}s",
                  flush=True)
        for t in (32, 128):  # isolation batches: T / 32 rows per local expert, each routed to it alone
            x, ids, tw = port._isolation(t, n_glob, lo, 7000 + t, DEV)
            m = stock(x, ids, tw)
            o = port._reference(layer, x, ids, tw, gs13, gs2, eff, lo)
            r_ = t // 32
            per = [rel(m[e * r_:(e + 1) * r_], o[e * r_:(e + 1) * r_]) for e in range(32)]
            r = {"case": f"iso{t} lo{lo}", "oracle_vs_marlin": rel(o, m), "marlin_row_max": float(port._row_rel(m, o).max()),
                 "marlin_expert_max": max(per), "worst_expert": int(max(range(32), key=per.__getitem__)),
                 "bitwise_equal_frac": float((o.view(torch.int16) == m.view(torch.int16)).float().mean())}
            good = r["oracle_vs_marlin"] <= TOL_A
            ok &= good
            results["A_iso"].append(r)
            print(f"A {r['case']:16s} {'OK ' if good else 'BAD'} oracle-vs-Marlin {r['oracle_vs_marlin']:.2e}  worst row "
                  f"{r['marlin_row_max']:.2e}  worst expert {r['marlin_expert_max']:.2e} (local {r['worst_expert']})  "
                  f"bit-equal {r['bitwise_equal_frac']:.3f}", flush=True)
        del stock
        torch.cuda.empty_cache()
    return ok


def a_bounds(results) -> dict:
    """Pre-registered (round 2): the row / expert bounds stand if stock Marlin's worst row and worst expert block vs
    the M0b oracle stay within half of them; else the bound becomes 2x the worst proxy value. M0: report only."""
    cases = [r for r in results["A"] + results["A_iso"] if "no local" not in r["case"]]
    v = {"worst_row": max(r["marlin_row_max"] for r in cases), "worst_expert": max(r["marlin_expert_max"] for r in results["A_iso"]),
         "worst_batch": max(r["oracle_vs_marlin"] for r in cases), "row_tol": port._ROW_TOL, "expert_tol": port._EXPERT_TOL,
         "batch_tol": port._SELFTEST_TOL}
    if VARIANT == "m0b":
        v["row_ok"] = v["worst_row"] <= port._ROW_TOL / 2
        v["expert_ok"] = v["worst_expert"] <= port._EXPERT_TOL / 2
        v["batch_ok"] = v["worst_batch"] <= port._SELFTEST_TOL / 2
        v["row_tol_if_raised"] = max(port._ROW_TOL, 2 * v["worst_row"])
        v["expert_tol_if_raised"] = max(port._EXPERT_TOL, 2 * v["worst_expert"])
    print(f"A_bounds ({VARIANT}): Marlin worst batch {v['worst_batch']:.2e} (bound {port._SELFTEST_TOL:.1e}), worst row "
          f"{v['worst_row']:.2e} (bound {port._ROW_TOL:.1e}), worst expert {v['worst_expert']:.2e} (bound {port._EXPERT_TOL:.1e})"
          + (f" -> batch {'stands' if v['batch_ok'] else 'RAISE'}, row {'stands' if v['row_ok'] else 'RAISE'}, expert "
             f"{'stands' if v['expert_ok'] else 'RAISE'}" if VARIANT == "m0b" else " (report only)"), flush=True)
    return v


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
    # Arm A per chunk-size range (read once per process) and the variant's rounding define
    ok &= check(results, "Arm A env defaults: main on, small-T off", envs.SGLANG_MUSE_SPARK_FAST_MOE_EAGER_DONE_A.get() is True
                and envs.SGLANG_MUSE_SPARK_FAST_MOE_EAGER_DONE_A_SMALL_T.get() is False)
    port._ARM_A.clear()
    d_main, d_small = port._kernel_defines(prmt=True, sc6=True)
    port._ARM_A.clear()
    with envs.SGLANG_MUSE_SPARK_FAST_MOE_EAGER_DONE_A.override(False), envs.SGLANG_MUSE_SPARK_FAST_MOE_EAGER_DONE_A_SMALL_T.override(True):
        s_main, s_small = port._kernel_defines(prmt=True, sc6=True)
    port._ARM_A.clear()
    ok &= check(results, "default: main build Arm A on (no -DOKC_WGSDAI=0)", "-DOKC_WGSDAI=0" not in d_main, str(d_main))
    ok &= check(results, "default: small-T build Arm A off (-DOKC_WGSDAI=0)", "-DOKC_WGSDAI=0" in d_small, str(d_small))
    ok &= check(results, "switched: main off, small-T on", "-DOKC_WGSDAI=0" in s_main and "-DOKC_WGSDAI=0" not in s_small)
    ok &= check(results, "builds differ only in the Arm A define",
                [d for d in d_small if d != "-DOKC_WGSDAI=0"] == list(d_main) and len(d_small) == len(d_main) + 1)
    want_mrnd = VARIANT == "m0b"
    ok &= check(results, f"stock rounding define {'present' if want_mrnd else 'absent'}",
                all(("-DOKC_MRND=1" in d) == want_mrnd for d in (d_main, d_small, s_main, s_small)))
    ok &= check(results, "self-test tolerance", port._SELFTEST_TOL == 1.2e-3, str(port._SELFTEST_TOL))
    ok &= check(results, "row / expert bounds", (port._ROW_TOL, port._EXPERT_TOL) == ROW_EXPERT_TOL[VARIANT],
                f"{port._ROW_TOL:.2e} / {port._EXPERT_TOL:.2e}")
    return ok


def check_c(results, name, cond, detail=""):
    results["C"].append({"check": name, "ok": bool(cond), "detail": detail})
    print(f"C {'OK ' if cond else 'BAD'} {name} {detail}", flush=True)
    return bool(cond)


class RecordingExt:
    """okc_run stand-in for the dispatch check: records (build, chunk tokens) and writes zeros."""

    def __init__(self, tag, log):
        self.tag, self.log = tag, log

    def okc_run(self, w, scratch, x, ids, tw, out, lo, nloc, grid):
        self.log.append((self.tag, x.shape[0]))
        out.zero_()


class OracleExt:
    """okc_run stand-in for the self-test gates: writes the variant's own oracle for the chunk; on the rows `pick`
    selects, a `frac` share of the elements moves `step` bf16 ulps away from zero (exact bf16 perturbations)."""

    def __init__(self, layer, gs13, gs2, eff, lo, pick=None, frac=0.0, step=1):
        self.layer, self.gs13, self.gs2, self.eff, self.lo = layer, gs13, gs2, eff, lo
        self.pick, self.frac, self.step = pick, frac, step

    def okc_run(self, w, scratch, x, ids, tw, out, lo, nloc, grid):
        ref = port._reference(self.layer, x, ids, tw, self.gs13, self.gs2, self.eff, self.lo)
        if self.pick is not None:
            sel = self.pick(ids)
            bits = ref.view(torch.int16)
            gen = torch.Generator(device=ref.device).manual_seed(11)
            bump = (torch.rand(bits.shape, generator=gen, device=ref.device) < self.frac) & sel[:, None] & ((bits & 0x7FFF) != 0)
            ref = torch.where(bump, bits + self.step, bits).view(torch.bfloat16)
        out.copy_(ref)


def gate_error(fn):
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        return exc
    return None


def part_c(w, norm, results) -> bool:
    import subprocess

    from sglang.srt.runtime_context import SpawnRanks, get_context, publish, reset_context
    from sglang.srt.server_args import ServerArgs

    ok = True
    lo, n_glob = 96, 256
    layer = StandInLayer(w, lo, n_glob, norm)
    nw = port._kernel_norm_weight(norm)
    ws = port._build_weights(layer, sc6=False, norm_w=nw, sh=port._shared(DEV))
    gs13, gs2, eff = ws[2], ws[5], 1.0 + ws[7].float()

    # 1. chunk dispatch: 4..32-token chunks run the small-T build, every other chunk the main build
    log = []
    fast = port.FastMoe(weights=ws, local_start=lo, defines=("main", "small"),
                        exts=(RecordingExt("main", log), RecordingExt("small", log)), post_expert_norm=norm, device=DEV)
    bad = []
    for t in (1, 3, 4, 31, 32, 33, 128, 384, 385, 388, 400, 416, 417, 768, 800):
        log.clear()
        x, ids, tw = port._synthetic(t, n_glob, lo, 1, DEV)
        port._run(fast, x, ids, tw)
        chunks = [min(384, t - i) for i in range(0, t, 384)]
        want = [("small" if 4 <= c <= 32 else "main", c) for c in chunks]
        if log != want:
            bad.append((t, log[:], want))
    ok &= check_c(results, "chunk dispatch main / small-T (T = 1..800)", not bad, str(bad[:2]))

    # 2. the concurrent-mode guard against a published server config
    reset_context()
    r_unpub = port._check_serving_mode()
    publish(ServerArgs(model_path="dummy"), role="test", ranks=SpawnRanks(world_rank=0, dp_rank=None))
    r_default = port._check_serving_mode()
    reasons = {}
    for flag, field in (("--enable-two-batch-overlap", "enable_two_batch_overlap"),
                        ("--enable-single-batch-overlap", "enable_single_batch_overlap"), ("--enable-pdmux", "enable_pdmux")):
        get_context().override("m0-image-check", **{field: True})
        reasons[flag] = port._check_serving_mode() or ""
        get_context().override("m0-image-check", **{field: False})
    ok &= check_c(results, "guard: unpublished config refused", r_unpub is not None and "unreadable" in r_unpub, str(r_unpub))
    ok &= check_c(results, "guard: default flags accepted", r_default is None, str(r_default))
    for flag, why in reasons.items():
        ok &= check_c(results, f"guard: {flag} refused", flag in why, why)
    # end to end on this card: _check_layer stubbed to pass; the guard must refuse before any build or weight change
    real_check_layer, real_child_build = port._check_layer, port._child_build
    builds = []
    port._check_layer = lambda layer_, gs_: None
    port._child_build = lambda defines, timeout_s: builds.append(defines) or (_ for _ in ()).throw(RuntimeError("stub: no build here"))
    try:
        get_context().override("m0-image-check", enable_two_batch_overlap=True)
        before = {n: p.data_ptr() for n, p in layer.named_parameters()}
        f1 = port.prepare_layer(layer, group_size=16)
        ok &= check_c(results, "prepare_layer under --enable-two-batch-overlap: stock, no build, weights kept",
                      f1 is None and not builds and before == {n: p.data_ptr() for n, p in layer.named_parameters()})
        get_context().override("m0-image-check", enable_two_batch_overlap=False)
        # 3. give-up latch: a failed build disables every later layer without another build attempt
        f2 = port.prepare_layer(layer, group_size=16)
        n_after_first = len(builds)
        f3 = port.prepare_layer(layer, group_size=16)
        ok &= check_c(results, "give-up latch: build failure -> stock now and for later layers, one attempt",
                      f2 is None and f3 is None and n_after_first == 1 and len(builds) == 1 and bool(port._GIVE_UP),
                      f"attempts {len(builds)}, latch {port._GIVE_UP[:1]}")
    finally:
        port._check_layer, port._child_build = real_check_layer, real_child_build
        port._GIVE_UP.clear()
        port._LOADED.clear()
        reset_context()

    # 4. EP floor
    small = StandInLayer(w, 0, 32, norm)
    ok &= check_c(results, "32 global experts refused (self-test routes around the rank)",
                  "at least 64" in (port._check_ep(small) or ""), str(port._check_ep(small)))

    # 5. the self-test gates with an oracle-writing stub kernel
    def stub_fast(**kw):
        ext = OracleExt(layer, gs13, gs2, eff, lo, **kw)
        return port.FastMoe(weights=ws, local_start=lo, defines=("stub", "stub"), exts=(ext, ext), post_expert_norm=norm,
                            device=DEV)

    t0 = time.time()
    summary = port._self_test(stub_fast(), layer, full=True)
    labels = [f"T{t}:" for t in port._FULL_SIZES] + ["iso32:", "iso128:", "empty:0"]
    ok &= check_c(results, "exact stub passes the full sweep", all(lb in summary for lb in labels),
                  f"{summary[:160]}... ({time.time() - t0:.0f}s)")
    exc = gate_error(lambda: port._self_test(stub_fast(), layer, full=False, deadline=time.monotonic() - 1))
    ok &= check_c(results, "past deadline -> _StartupDeadline", isinstance(exc, port._StartupDeadline), repr(exc))

    # one local expert off by an error between the expert and row bounds: the expert gate must catch it
    target = (port._EXPERT_TOL * port._ROW_TOL) ** 0.5
    one_expert = lambda ids: (ids[:, 0] == lo + 5) & (((ids >= lo) & (ids < lo + 32)).sum(1) == 1)  # noqa: E731
    frac = (target / 5.6e-3) ** 2
    x, ids, tw = port._isolation(32, n_glob, lo, 7032, DEV)
    for _ in range(2):  # measure, then rescale the bump share once
        out = port._run(stub_fast(pick=one_expert, frac=frac), x, ids, tw)
        ref = port._reference(layer, x, ids, tw, gs13, gs2, eff, lo)
        e_rel = rel(out[5:6], ref[5:6])
        frac *= (target / max(e_rel, 1e-9)) ** 2
    b_rel = rel(out, ref)
    fixture = port._EXPERT_TOL < e_rel < port._ROW_TOL and b_rel < port._SELFTEST_TOL
    exc = gate_error(lambda: port._self_test(stub_fast(pick=one_expert, frac=frac), layer, full=False))
    ok &= check_c(results, "one expert off: caught by the expert gate (row and batch gates pass)",
                  fixture and exc is not None and "local expert 5" in str(exc),
                  f"expert rel {e_rel:.2e} in ({port._EXPERT_TOL:.1e}, {port._ROW_TOL:.1e}), batch {b_rel:.2e}; raised: {exc}")

    # one row off by 1.5x the row bound in a 128-token batch: the row gate must catch it (batch gate passes)
    target = 1.5 * port._ROW_TOL
    row7 = lambda ids: torch.arange(ids.shape[0], device=ids.device) == (7 if ids.shape[0] >= 128 else -1)  # noqa: E731
    frac, step = (target / 1.12e-2) ** 2, 2
    x, ids, tw = port._synthetic(128, n_glob, lo, 4242 + 128, DEV)
    for _ in range(2):
        out = port._run(stub_fast(pick=row7, frac=frac, step=step), x, ids, tw)
        ref = port._reference(layer, x, ids, tw, gs13, gs2, eff, lo)
        r_rel = rel(out[7:8], ref[7:8])
        frac = min(1.0, frac * (target / max(r_rel, 1e-9)) ** 2)
    b_rel = rel(out, ref)
    fixture = r_rel > port._ROW_TOL and b_rel < port._SELFTEST_TOL
    exc = gate_error(lambda: port._self_test(stub_fast(pick=row7, frac=frac, step=step), layer, full=False))
    ok &= check_c(results, "one row off: caught by the row gate (batch gate passes)",
                  fixture and exc is not None and "self-test T128" in str(exc) and "worst row" in str(exc),
                  f"row rel {r_rel:.2e} > {port._ROW_TOL:.1e}, batch {b_rel:.2e}; raised: {exc}")
    del ws
    torch.cuda.empty_cache()

    # 6. hang watchdog: a startup call blocked past deadline + grace exits the process with code 70
    code = ("import time\nimport sglang.srt.layers.moe.muse_spark_fast_moe as p\n"
            "p._LAYER_DEADLINE_S = 0\np._HANG_GRACE_S = 1\np._prepare = lambda *a, **k: time.sleep(60)\n"
            "class L:\n    local_expert_offset = 96\n"
            "p.prepare_layer(L(), group_size=16)\nprint('RETURNED', flush=True)\n")
    t0 = time.time()
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    dt = time.time() - t0
    ok &= check_c(results, "hang watchdog exits the process (code 70) with a log line",
                  r.returncode == port._HANG_EXIT_CODE and "RETURNED" not in r.stdout and "device hang" in r.stderr and dt < 30,
                  f"rc {r.returncode} in {dt:.1f}s; stderr {r.stderr.strip()[-160:]!r}")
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
    results = {"variant": VARIANT, "A": [], "A_iso": [], "A_fp64": [], "B": [], "C": [], "module_md5": md5(port.__file__),
               "sc6_eligible_board_scales": bool(port._sc6_ok(w["w13_sf"], w["w2_sf"]))}
    ok_b = part_b(w, norm, results)
    ok_s = part_a_fp64_spot(w, norm, results)
    port._ORACLE_DTYPE = torch.float32
    ok_c = part_c(w, norm, results)
    ok_a = part_a(w, norm, results)
    results["A_bounds"] = a_bounds(results)
    results["verdict"] = {"A": ok_a, "A_fp64": ok_s, "B": ok_b, "C": ok_c}
    if out:
        with open(out, "w") as fh:
            json.dump(results, fh, indent=1)
    ab = results["A_bounds"]
    ok_bounds = VARIANT != "m0b" or (ab["batch_ok"] and ab["row_ok"] and ab["expert_ok"])
    results["verdict"]["A_bounds"] = ok_bounds
    good = ok_a and ok_b and ok_s and ok_c and ok_bounds
    print(f"IMAGE_CHECK_{VARIANT.upper()} {'OK' if good else 'BAD'} (A {ok_a}, fp64 spot {ok_s}, B {ok_b}, C {ok_c}, bounds {ok_bounds})", flush=True)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
