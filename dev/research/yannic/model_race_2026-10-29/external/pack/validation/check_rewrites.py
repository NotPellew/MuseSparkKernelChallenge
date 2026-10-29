"""CPU checks for the model race; not a replacement for the missing CUDA judge."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import platform
import re
import sys
import traceback
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
EPS = 1e-8
D = 4096
N = 8192
U32 = 2.0**-24
CODEBOOK = torch.tensor([-6, -4, -3, -2, -1.5, -1, -0.5, 0,
                         0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)


def load_reference_functions(filename, names, constants):
    """Compile the supplied function bodies unchanged, without missing imports."""
    path = ROOT / filename
    tree = ast.parse(path.read_text(encoding="utf-8"))
    functions = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in functions} == set(names)
    namespace = {"torch": torch, **constants}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"),
         namespace)
    return namespace


MOE = load_reference_functions(
    "moe_w4a16_reference.py", {"post_expert_norm", "ref_kernel"},
    {"POST_NORM_EPS": EPS, "D_EXPERT": 64},
)
DECODE = load_reference_functions(
    "decode_layer_reference.py",
    {"post_expert_norm", "_rms", "residual_coefficients", "_experts"},
    {"POST_NORM_EPS": EPS, "RMS_EPS": 1e-5,
     "RESIDUAL_TEMPERATURE": 0.3, "RESIDUAL_GATE_EPS": 1e-3,
     "D_EXPERT": 64, "LOCAL_EXPERTS": 2},
)


def relative_l2(actual, expected):
    delta = (actual.double() - expected.double()).norm().item()
    denominator = expected.double().norm().item()
    if denominator == 0:
        return 0.0 if delta == 0 else "infinite"
    return delta / denominator


def assert_close(actual, expected, tolerance=1e-5):
    error = relative_l2(actual, expected)
    assert isinstance(error, float) and error <= tolerance, error
    return error


def rms(value, eps=EPS):
    return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)


def codes(shape, generator):
    return CODEBOOK[torch.randint(len(CODEBOOK), shape, generator=generator)]


def block_scales(shape, generator):
    return (0.125 + torch.rand(shape, generator=generator)).to(
        torch.float8_e4m3fn).float()


def synthetic_decode(code_values, scales, global_scale):
    # This is NOT the unavailable nvfp4.dequantize or a packed-code decoder.
    assert code_values.shape[-1] == scales.shape[-1] * 16
    return (code_values.float() * scales.repeat_interleave(16, dim=-1)) * global_scale


def finding(verdict, statement, **metrics):
    return {"claim_verdict": verdict, "statement": statement, "metrics": metrics}


def projection_grouping():
    generator = torch.Generator().manual_seed(4101)
    x = torch.randn(D, generator=generator).to(torch.bfloat16).float()
    c = codes((8, D), generator)
    s = block_scales((8, D // 16), generator)
    g = torch.tensor(1.3)
    reference = x @ synthetic_decode(c, s, g).T
    grouped = ((c.reshape(8, -1, 16) * x.reshape(1, -1, 16)).sum(-1)
               * s).sum(-1) * g
    lhs64 = x.double() @ (
        c.double() * s.double().repeat_interleave(16, dim=-1) * g.double()).T
    rhs64 = ((c.double().reshape(8, -1, 16) * x.double().reshape(1, -1, 16))
             .sum(-1) * s.double()).sum(-1) * g.double()
    return finding(
        "supported_on_samples", "P1 grouped scales preserve the real projection.",
        fp64_relative_l2=assert_close(rhs64, lhs64, 1e-12),
        fp32_relative_l2=assert_close(grouped, reference, 1e-4),
        reduction_width=D, tested_output_rows=8,
    )


def projection_relative_bound_counterexample():
    generator = torch.Generator().manual_seed(4102)
    for attempt in range(128):
        x = torch.randn(D, generator=generator)
        c = codes((1, D), generator)
        s = block_scales((1, D // 16), generator)
        c[0, -1] = 1
        s[0, -1] = 1
        g = torch.tensor(1.3)
        weight = synthetic_decode(c, s, g)[0]
        x[-1] = -(x[:-1].double() * weight[:-1].double()).sum() / weight[-1]
        lhs = x @ weight
        rhs = ((x.reshape(-1, 16) * c.reshape(-1, 16)).sum(-1)
               * s[0]).sum() * g
        gap = abs((rhs - lhs).item())
        if gap > 9.5e-7 * abs(lhs.item()) and gap > 1e-8:
            return finding(
                "counterexample", "A uniform 9.5e-7 FP32 relative bound is false "
                "without a dot-product condition number.",
                reference=lhs.item(), rewrite=rhs.item(), absolute_difference=gap,
                relative_difference=relative_l2(rhs, lhs), attempt=attempt,
                scope="constructed cancellation; not a generator-distribution test",
            )
    raise AssertionError("The deterministic cancellation search found no witness.")


def silu_rewrites():
    generator = torch.Generator().manual_seed(4201)
    a = torch.randn(D, generator=generator)
    v = torch.randn(D, generator=generator)
    maximum = 0.0
    for g in (-2.0, -0.25, 0.0, 0.25, 1.0, 2.0):
        reference = torch.nn.functional.silu(g * a) * (g * v)
        up_moved = g * (torch.nn.functional.silu(g * a) * v)
        both_moved = g * g * (a * torch.sigmoid(g * a) * v)
        maximum = max(maximum, assert_close(up_moved, reference),
                      assert_close(both_moved, reference))
    return finding("supported_on_samples", "P2 keeps g inside the sigmoid.",
                   maximum_relative_l2=maximum, scales_include_negative_and_zero=True)


def silu_false_homogeneity():
    a, v, g = torch.tensor(1.0), torch.tensor(1.0), 2.0
    reference = torch.nn.functional.silu(g * a) * (g * v)
    wrong = g * g * torch.nn.functional.silu(a) * v
    error = relative_l2(wrong, reference)
    assert error > 0.075
    return finding("counterexample", "SiLU cannot drop g from its nonlinear argument.",
                   relative_l2=error, reference=reference.item(), wrong=wrong.item())


def norm_scale_rewrites():
    generator = torch.Generator().manual_seed(4301)
    y = torch.randn(4, D, generator=generator)
    w = (0.1 * torch.randn(D, generator=generator)).to(torch.bfloat16)
    maximum = 0.0
    for amplitude in (-10.0, -0.25, 0.0, 1e-6, 0.25, 2.0, 10.0):
        reference = MOE["post_expert_norm"](amplitude * y, w)
        if amplitude == 0:
            rewritten = torch.zeros_like(y)
        else:
            rewritten = math.copysign(1, amplitude) * DECODE["_rms"](
                y * (1 + w.float()), EPS / amplitude**2)
        maximum = max(maximum, assert_close(rewritten, reference))
    assert torch.equal(MOE["post_expert_norm"](y, w),
                       DECODE["post_expert_norm"](y, w))
    return finding("supported_on_samples", "P3 signed amplitude cancellation "
                   "with adjusted epsilon matches both supplied norm functions.",
                   maximum_relative_l2=maximum, width=D)


def unchanged_epsilon_counterexample():
    generator = torch.Generator().manual_seed(4302)
    y = 1e-5 * torch.randn(1, D, generator=generator)
    w = torch.zeros(D, dtype=torch.bfloat16)
    reference = MOE["post_expert_norm"](10 * y, w)
    wrong = MOE["post_expert_norm"](y, w)
    error = relative_l2(wrong, reference)
    assert error > 0.075
    return finding("counterexample", "Removing amplitude without changing epsilon "
                   "is not uniformly tolerance-safe.",
                   relative_l2=error, amplitude=10.0, input_scale=1e-5)


def routing_norm_fusion():
    generator = torch.Generator().manual_seed(4401)
    y = torch.randn(3, D, generator=generator)
    w = (0.1 * torch.randn(D, generator=generator)).to(torch.bfloat16)
    p = torch.tensor([0.1, 0.4, 0.5]).unsqueeze(1)
    reference = MOE["post_expert_norm"](y, w) * p
    u = y * (1 + w.float())
    rewritten = u * (p * torch.rsqrt(u.square().mean(-1, keepdim=True) + EPS))
    return finding("supported_on_samples", "P4 scalar coefficient fusion matches "
                   "the supplied normalization and routing order numerically.",
                   relative_l2=assert_close(rewritten, reference),
                   reference_multiplies=2 * D, rewritten_multiplies=D + 1,
                   multiplies_saved=D - 1)


def tiled_norm():
    generator = torch.Generator().manual_seed(4501)
    y = torch.randn(5, D, generator=generator)
    w = (0.1 * torch.randn(D, generator=generator)).to(torch.bfloat16)
    u = y * (1 + w.float())
    partials = u.reshape(5, 16, 256).square().sum(-1)
    sums = partials.sum(-1, keepdim=True)
    rewritten = u * torch.rsqrt(sums / D + EPS)
    return finding("supported_on_samples", "P5 disjoint completed tiles can supply "
                   "the row energy; this does not test GPU synchronization.",
                   relative_l2=assert_close(rewritten, MOE["post_expert_norm"](y, w)),
                   tiles_per_pair=16, conditional_norm_reread_bytes=D * 4)


def shared_diagonal():
    generator = torch.Generator().manual_seed(4601)
    y = torch.randn(8, D, generator=generator)
    w = (0.1 * torch.randn(D, generator=generator)).to(torch.bfloat16)
    p = torch.rand(8, 1, generator=generator)
    p /= p.sum()
    reference = (MOE["post_expert_norm"](y, w) * p).sum(0)
    d = 1 + w.float()
    coefficients = p * torch.rsqrt((y * d).square().mean(-1, keepdim=True) + EPS)
    rewritten = d * (coefficients * y).sum(0)
    return finding(
        "supported_identity_but_saving_not_established",
        "P6 numerator factoring is correct; d*y is still needed for each norm. "
        "A fused baseline already reuses that vector for the numerator.",
        relative_l2=assert_close(rewritten, reference),
        baseline_vector_multiplies=3 * 8 * D,
        straightforward_deferred_vector_multiplies=3 * 8 * D + D,
        apparent_numerator_only_saving=7 * D,
    )


def approximate_diagonal_counterexample():
    y = torch.zeros(1, D)
    y[0, 0] = 1
    w = torch.zeros(D, dtype=torch.bfloat16)
    w[0] = 0.3
    d = 1 + w.float()
    omega2 = d.square().mean()
    reference = MOE["post_expert_norm"](y, w)
    approximate = d / omega2.sqrt() * DECODE["_rms"](y, EPS / omega2.item())
    error = relative_l2(approximate, reference)
    assert error > 0.075
    return finding("counterexample_to_uniform_safety",
                   "P6 replacing the weighted energy by a mean diagonal is unsafe "
                   "for concentrated output energy, as Gemini itself cautions.",
                   relative_l2=error, scope="synthetic concentrated-output stress case")


def synthetic_reference_kernel():
    generator = torch.Generator().manual_seed(4701)
    width, experts = 64, 3
    weights = {
        "w13": codes((experts, 2 * width, width), generator),
        "w13_sf": block_scales((experts, 2 * width, width // 16), generator),
        "w13_gs": torch.tensor([0.25, 1.3, -0.75]),
        "w2": codes((experts, width, width), generator),
        "w2_sf": block_scales((experts, width, width // 16), generator),
        "w2_gs": torch.tensor([0.5, 1.7, -1.0]),
        "post_norm_w": (0.1 * torch.randn(width, generator=generator)).to(torch.bfloat16),
    }
    data = {
        "hidden_states": torch.randn(2, width, generator=generator).to(torch.bfloat16),
        "topk_ids": torch.tensor([[0, 1], [1, 2]], dtype=torch.int32),
        "topk_weights": torch.tensor([[0.3, 0.7], [0.4, 0.6]]),
        "config": {"local_start": 0, "local_count": 2},
    }
    MOE["dequantize"] = synthetic_decode
    DECODE["dequantize"] = synthetic_decode
    weights["post_expert_norm"] = weights["post_norm_w"]
    expected_bf16 = MOE["ref_kernel"](data, weights)
    expected_fp32 = DECODE["_experts"](
        data["hidden_states"].float(), data["topk_ids"], data["topk_weights"], weights)
    assert torch.equal(expected_bf16, expected_fp32.to(torch.bfloat16))
    maximum = 0.0
    for extract_gate_numerator in (False, True):
        output = torch.zeros(2, width)
        for expert in (0, 1):
            token, slot = (data["topk_ids"] == expert).nonzero(as_tuple=True)
            g, g2 = weights["w13_gs"][expert], weights["w2_gs"][expert]
            h0 = data["hidden_states"][token].float() @ synthetic_decode(
                weights["w13"][expert], weights["w13_sf"][expert], 1.0).T
            a0, v0 = h0[:, :width], h0[:, width:]
            if extract_gate_numerator:
                inter = a0 * v0 * torch.sigmoid(g * a0)
                amplitude = g * g * g2
            else:
                inter = torch.nn.functional.silu(g * a0) * v0
                amplitude = g * g2
            y0 = inter @ synthetic_decode(
                weights["w2"][expert], weights["w2_sf"][expert], 1.0).T
            normalized = torch.sign(amplitude) * DECODE["_rms"](
                y0 * (1 + weights["post_norm_w"].float()), EPS / amplitude.square())
            output.index_add_(0, token,
                              normalized * data["topk_weights"][token, slot, None])
        maximum = max(maximum, assert_close(output, expected_fp32, 1e-4))
        assert_close(output.to(torch.bfloat16), expected_bf16, 0.015)
        for actual_row, expected_row in zip(output, expected_fp32):
            assert_close(actual_row, expected_row, 0.075)
    return finding(
        "supported_with_explicit_adapter",
        "Combined P1-P4 rewrites match the original ref_kernel and _experts bodies "
        "with an injected synthetic decoder and reduced dimensions, not the real judge.",
        maximum_fp32_relative_l2=maximum, fixture_hidden_and_expert_width=width,
        tokens=2, routes_per_token=2, local_experts=2, nonlocal_route_tested=True,
        decoder="unpacked synthetic code*block_scale*global_scale, NOT nvfp4.dequantize",
    )


def unpool_paths(yhat, probabilities, weights):
    tokens = probabilities.shape[0]
    normalized = MOE["post_expert_norm"](yhat, torch.zeros(D))
    combined = (normalized * probabilities.reshape(-1, 1)).reshape(
        tokens, 8, D).sum(1)
    reference = combined @ weights.T
    prologue = combined.to(torch.bfloat16).float() @ weights.T
    coefficient = probabilities.reshape(-1, 1) * torch.rsqrt(
        yhat.square().mean(-1, keepdim=True) + EPS)
    projected = yhat.to(torch.bfloat16).float() @ weights.T
    epilogue = (projected * coefficient).reshape(tokens, 8, -1).sum(1)
    return reference, prologue, epilogue


def unpool_normal():
    generator = torch.Generator().manual_seed(4801)
    weights = (torch.randn(1024, D, generator=generator) / math.sqrt(D)).to(
        torch.bfloat16).float()
    metrics = {}
    for tokens in (1, 8):
        yhat = torch.randn(tokens * 8, D, generator=generator)
        probabilities = torch.rand(tokens, 8, generator=generator)
        probabilities /= probabilities.sum(-1, keepdim=True)
        reference, prologue, epilogue = unpool_paths(yhat, probabilities, weights)
        metrics[f"T{tokens}"] = {
            "O7_vs_fp32_reference_relative_l2": relative_l2(prologue, reference),
            "E9_vs_fp32_reference_relative_l2": relative_l2(epilogue, reference),
            "E9_vs_O7_relative_l2": relative_l2(epilogue, prologue),
        }
        assert_close(prologue, reference, 0.03)
        assert_close(epilogue, reference, 0.03)
    return finding(
        "supported_on_normal_samples_only",
        "P7 normal synthetic rows meet 3% in this CPU experiment. "
        "BF16-rounded operands use FP32 CPU matmul, NOT NVIDIA MMA; "
        "the supplied ref_back uses FP32 activations, not this optimized BF16 path.",
        **metrics,
    )


def unpool_rounding_counterexample():
    yhat = torch.zeros(8, D)
    yhat[0] = 1.0
    yhat[0, 0] = 1.003
    yhat[1] = -1.0
    probabilities = torch.tensor([[0.5, 0.5, 0, 0, 0, 0, 0, 0]])
    weights = torch.zeros(8, D)
    weights[:, :8] = torch.eye(8)
    reference, prologue, epilogue = unpool_paths(yhat, probabilities, weights)
    error = relative_l2(epilogue, reference)
    assert error > 0.03
    assert not torch.equal(epilogue, prologue)
    return finding(
        "counterexample",
        "P7 casting before the expert combine is not the same rounding map "
        "and is not uniformly 3%-safe.",
        E9_vs_fp32_reference_relative_l2=error,
        E9_vs_O7_relative_l2=relative_l2(epilogue, prologue),
        O7_vs_fp32_reference_relative_l2=relative_l2(prologue, reference),
        scope="constructed cancellation and selector U, not generated benchmark weights",
    )


def accounting():
    table = []
    for tokens in (1, 8):
        pairs = 8 * tokens
        for m_bytes in (2, 4):
            table.append({
                "tokens": tokens, "pairs": pairs, "baseline_m_bytes_per_value": m_bytes,
                "U_bytes_per_CTA": 8 * D * 3 // 2,
                "U_bytes_total": 1024 * D * 3 // 2,
                "today_S5_yhat_bytes_total": pairs * D * 4,
                "today_m_bytes_per_CTA": tokens * D * m_bytes,
                "today_m_bytes_all_128_CTAs": 128 * tokens * D * m_bytes,
                "O7_or_E9_fp32_yhat_bytes_per_CTA": pairs * D * 4,
                "O7_or_E9_fp32_yhat_bytes_all_CTAs": 128 * pairs * D * 4,
                "E9_optional_bf16_buffer_bytes_all_CTAs": 128 * pairs * D * 2,
                "ss_bytes_per_consumer_CTA": pairs * 4,
                "ss_bytes_all_consumer_CTAs": 128 * pairs * 4,
                "today_or_O7_padded_MMA_rows": 8,
                "E9_padded_MMA_rows": pairs,
                "O7_combine_FMAs_all_CTAs": 128 * pairs * D,
                "E9_combine_FMAs_all_CTAs": pairs * 1024,
                "compute_launches_each_original_variant": 2,
            })
    return finding(
        "accounting_only",
        "P7 counts distinguish logical CTA/L2 traffic from unique HBM bytes. "
        "A BF16 operand is not automatically a BF16 memory buffer. "
        "These counts do not measure runtime or establish a wall-clock winner.",
        rows=table,
    )


def residual_case(seed, residual_fraction=None, outliers=False):
    generator = torch.Generator().manual_seed(seed)
    gate = (0.3 * torch.randn(N, generator=generator)).to(torch.bfloat16)
    alpha, beta = DECODE["residual_coefficients"](gate)
    n = DECODE["_rms"](torch.randn(N, generator=generator), EPS)
    if residual_fraction is None:
        mean = torch.randn(N, generator=generator)
        shared = torch.randn(4, N, generator=generator)
        coefficient = torch.randn(1, 4, generator=generator)
        s = (0.7 * mean + math.sqrt(0.9 / 4) * (coefficient @ shared)[0]
             + math.sqrt(0.1) * torch.randn(N, generator=generator))
        if outliers:
            indices = torch.randperm(N, generator=generator)[:N // 100]
            s[indices] *= 10
    else:
        s = -(beta / alpha) * n * (1 - residual_fraction)
    a64, b64 = alpha.double() * s.double(), beta.double() * n.double()
    A, B, C = a64.square().sum(), (a64 * b64).sum(), b64.square().sum()
    Q = (a64 + b64).square().sum()
    H = (a64 * b64).abs().sum()
    kappa = ((A + 2 * B.abs() + C) / Q).item()
    kappa_abs = ((A + 2 * H + C) / Q).item()
    assert kappa_abs <= kappa + 1 + 1e-6 * max(1, kappa)
    aa = (alpha.square() * s.square()).numpy()
    bb = (alpha * beta * s * n).numpy()
    cc = (beta.square() * n.square()).numpy()
    As = np.cumsum(aa, dtype=np.float32)[-1]
    Bs = np.cumsum(bb, dtype=np.float32)[-1]
    Cs = np.cumsum(cc, dtype=np.float32)[-1]
    Qhat = float(np.float32(np.float32(As + np.float32(2) * Bs) + Cs))
    eta = 8196 * U32 / (1 - 8196 * U32)
    bound_absolute = eta * (kappa + 1) * Q.item()
    actual_absolute = abs(Qhat - Q.item())
    assert actual_absolute <= bound_absolute * (1 + 1e-10)
    rho = math.sqrt(Q.item() / N + 1e-5)
    radicand = Qhat / N + 1e-5
    rho_error = (abs(math.sqrt(radicand) / rho - 1)
                 if radicand >= 0 else "negative_radicand")
    return {
        "seed": seed, "residual_fraction": residual_fraction, "outliers": outliers,
        "kappa": kappa, "kappa_abs": kappa_abs, "Q_float64_oracle": Q.item(),
        "Q_serial_float32": Qhat, "actual_absolute_Q_error": actual_absolute,
        "conservative_absolute_Q_error_bound": bound_absolute,
        "rho_relative_error": rho_error,
    }


def residual_tests():
    normal = [residual_case(seed, outliers=outliers)
              for seed in range(4901, 4913) for outliers in (False, True)]
    stresses = [residual_case(4951, residual_fraction=fraction)
                for fraction in (0.1, 0.01, 0.001, 0.0001, 0.00001)]
    assert max(case["kappa"] for case in stresses) > 1e6
    return finding(
        "bound_supported_on_samples_no_uniform_kappa_cap",
        "P8 uses the supplied residual_coefficients and _rms functions at 8192 "
        "channels. Serial FP32 sums satisfy the conservative absolute-cross-term "
        "bound. Adversarial branch correlation can make kappa arbitrarily large; "
        "the stress rows are NOT samples from the full attention/input generator.",
        normal_distribution_like_samples=normal, constructed_cancellation_samples=stresses,
        note="Independent synthetic unit-RMS branches, not executed attention or routing.",
    )


def rho_transfer():
    eta_serial = 8196 * U32 / (1 - 8196 * U32)
    eta_tree = 18 * U32 / (1 - 18 * U32)
    decrease_energy = 1 - 0.97**2
    increase_energy = 1.03**2 - 1
    actual_negative_error = 1 - math.sqrt(1 - 0.06)
    assert actual_negative_error > 0.06 / 2
    return finding(
        "exact_transfer_and_first_order_bound_correction",
        "P8 3% RMS change requires -5.91% or +6.09% radicand change. "
        "Half the relative energy error is first-order, not a rigorous upper bound "
        "for negative perturbations. Thresholds permit worst-case error, not predict it.",
        required_decrease=decrease_energy, required_increase=increase_energy,
        serial_kappa_safety_threshold_tau_near_one=decrease_energy / eta_serial - 1,
        balanced_tree_kappa_safety_threshold_tau_near_one=decrease_energy / eta_tree - 1,
        error_for_negative_six_percent=actual_negative_error,
    )


TESTS = [
    ("P1-grouping", projection_grouping),
    ("P1-relative-bound", projection_relative_bound_counterexample),
    ("P2-scale-extraction", silu_rewrites),
    ("P2-false-homogeneity", silu_false_homogeneity),
    ("P3-adjusted-epsilon", norm_scale_rewrites),
    ("P3-unchanged-epsilon", unchanged_epsilon_counterexample),
    ("P4-coefficient-fusion", routing_norm_fusion),
    ("P5-tile-reduction", tiled_norm),
    ("P6-shared-diagonal", shared_diagonal),
    ("P6-mean-diagonal", approximate_diagonal_counterexample),
    ("P1-P4-reference-kernel-adapter", synthetic_reference_kernel),
    ("P7-normal-rows", unpool_normal),
    ("P7-rounding-counterexample", unpool_rounding_counterexample),
    ("P7-accounting", accounting),
    ("P8-residual-bound", residual_tests),
    ("P8-rho-transfer", rho_transfer),
]


def submission_metadata(arguments):
    submissions = []
    for argument in arguments:
        model, separator, filename = argument.partition("=")
        if not separator:
            raise ValueError("--submission must be MODEL=PATH")
        path = Path(filename)
        contents = path.read_bytes()
        text = contents.decode("utf-8-sig")
        claims = [line.strip() for line in text.splitlines()
                  if re.match(r"^C\d+\s*\|", line.strip())]
        submissions.append({
            "model": model, "path": str(path),
            "sha256": hashlib.sha256(contents).hexdigest(),
            "puzzle_headings": re.findall(r"^## Puzzle ([1-8])\b", text, re.MULTILINE),
            "claim_count": len(claims), "claims": claims,
            "coverage_note": "Tests check manually transcribed mathematical proposals. "
            "They do not automatically execute prose or certify every ledger line.",
        })
    return submissions


def write_report(report, directory):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = [
        "# CPU rewrite validation",
        "",
        "**Scope:** numerical and accounting checks, not a CUDA benchmark or the official judge.",
        "",
        "The original reference files are unchanged. Function bodies are loaded with AST "
        "extraction to avoid the missing `checks` and `nvfp4` imports. The reduced-width "
        "kernel smoke test explicitly injects a synthetic unpacked decoder. No result "
        "certifies real NVFP4 decoding, actual generated workloads, GPU synchronization, "
        "routing correctness, hardware MMA rounding, or wall-clock savings.",
        "",
        "| Check | Test execution | Claim assessment |",
        "|---|---|---|",
    ]
    for result in report["results"]:
        lines.append(f"| {result['id']} | {result['execution']} | "
                     f"{result.get('claim_verdict', 'test failure')} |")
    lines.extend(["", "## Findings", ""])
    for result in report["results"]:
        lines.extend([f"### {result['id']}", "", result["statement"], ""])
        lines.extend(["```json", json.dumps(result.get("metrics", {}), indent=2,
                                            allow_nan=False), "```", ""])
    lines.extend(["## Frozen submissions", "",
                  "Hashes identify the read submissions; not every prose claim is executable.", ""])
    for submission in report["submissions"]:
        lines.append(f"- **{submission['model']}**: {submission['claim_count']} claims; "
                     f"SHA-256 `{submission['sha256']}`.")
    lines.extend(["", "## Environment and limitations", "", "```json",
                  json.dumps(report["environment"], indent=2), "```", ""])
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "validation" / "results")
    parser.add_argument("--submission", action="append", default=[], metavar="MODEL=PATH")
    args = parser.parse_args()
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.use_deterministic_algorithms(True)
    source_hashes = {
        filename: hashlib.sha256((ROOT / filename).read_bytes()).hexdigest()
        for filename in ("moe_w4a16_reference.py", "decode_layer_reference.py", "PROMPT.md")
    }
    report = {
        "environment": {
            "python": sys.version, "platform": platform.platform(),
            "torch": torch.__version__, "numpy": np.__version__,
            "cuda_available_in_this_environment": torch.cuda.is_available(),
            "torch_threads": torch.get_num_threads(),
            "missing_pack_modules": [name for name in ("checks.py", "nvfp4.py")
                                     if not (ROOT / name).exists()],
            "reference_sha256": source_hashes,
            "reference_functions_executed": [
                "moe.post_expert_norm", "decode.post_expert_norm",
                "decode._rms", "decode.residual_coefficients",
                "moe.ref_kernel [synthetic decoder, reduced dimensions]",
                "decode._experts [synthetic decoder, reduced dimensions]",
            ],
        },
        "submissions": submission_metadata(args.submission),
        "results": [],
    }
    failures = 0
    with torch.inference_mode():
        for identifier, test in TESTS:
            try:
                result = {"id": identifier, "execution": "passed", **test()}
            except (AssertionError, RuntimeError, ValueError) as error:
                failures += 1
                traceback.print_exc()
                result = {"id": identifier, "execution": "failed",
                          "statement": f"{type(error).__name__}: {error}"}
            report["results"].append(result)
            print(f"{result['execution']}: {identifier} "
                  f"[{result.get('claim_verdict', 'unexpected failure')}]")
    for filename, original_hash in source_hashes.items():
        assert hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == original_hash
    report["test_execution_failures"] = failures
    write_report(report, args.output)
    print(f"Report: {args.output / 'report.md'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
