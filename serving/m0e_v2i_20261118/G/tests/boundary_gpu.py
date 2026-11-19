"""GPU probe of the stock Muse boundary called by B and E, plus a BF16 sum-order sensitivity experiment."""
import argparse
import gc
import hashlib
import inspect
import json
import statistics
from pathlib import Path

import torch

from sglang.kernels import fused_op
from sglang.kernels.ops.layernorm import muse_spark_norm_residual as boundary_impl
from sglang.kernels.ops.layernorm import muse_spark_norm_residual_jit as jit_impl
from sglang.kernels.spec import KernelBackend
from sglang.srt.layers.muse_spark import muse_spark_layers as modules

H = 8192
W = 8
BF16 = torch.bfloat16
F32 = torch.float32
DEVICE = "cuda"


def build(which):
    # The two templates in MuseSpark1xDecoderLayer. Representative hidden
    # width, gain/eps settings and high-M router-input policy; synthetic weights.
    is_ffn = which == "ffn"
    post_cls = modules.MuseSpark1xRMSNormWithInputScale if is_ffn else modules.MuseSpark1xRMSNorm
    post = post_cls(H, eps=1e-8, has_weight=is_ffn, is_post_norm=True,
                    zero_centered_gamma=True, post_norm_gain_center_type="one",
                    residual_id=20 if is_ffn else 19).to(DEVICE, BF16)
    pre = modules.MuseSpark1xRMSNorm(H, eps=1e-5, has_weight=True,
                                      zero_centered_gamma=True, residual_id=21 if is_ffn else 20).to(DEVICE, BF16)
    gate = modules.MuseSpark1xNormPreservingResidualConnection(H, temperature=0.3).to(DEVICE, BF16)
    for mod in (post, pre):
        if mod.weight is not None:
            mod.weight.normal_(0, 0.2)
            mod.precompute_effective_weight()
    gate.gate.normal_(0, 0.3)
    gate.precompute_coefficients()
    return boundary_impl.FusedPostNormResidualPreNorm(
        post, gate, pre, post_norm_is_input_scale=is_ffn, use_residual_gate=True)


def errors(full, stream, branch, op):
    args = op.jit_kernel_kwargs()
    h = lambda x: x.double() if x is not None else None
    alpha, beta = h(args["alpha"]), h(args["beta"])
    pre_w, post_w = h(args["pre_weight"]), h(args["post_weight"])
    output_error = torch.zeros(4, device=DEVICE, dtype=torch.double)
    for start in range(0, len(branch), 128):
        part = slice(start, start + 128)
        x = branch[part].double()
        if post_w is not None:
            assert args["post_norm_is_input_scale"]
            x = (x * post_w).bfloat16().double()
        z = (x * (x.square().mean(dim=-1, keepdim=True) + args["post_eps"]).rsqrt()).bfloat16().double()
        new = alpha * stream[part].double() + beta * z
        pre = new * (new.square().mean(dim=-1, keepdim=True) + args["pre_eps"]).rsqrt() * pre_w
        # Final BF16 and FP32 rounding are included in the observed error.
        output_error += torch.stack(((full[0][part].double() - pre).square().sum(), pre.square().sum(),
                                    (full[1][part].double() - new).square().sum(), new.square().sum()))
    eo, no, er, nr = output_error.tolist()
    return {"bf16_output_relative_l2": (eo / no)**0.5, "fp32_residual_relative_l2": (er / nr)**0.5}


def profile_one(fn, trace_path):
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=activities) as p:
        out = fn()
        torch.cuda.synchronize()
    del out
    p.export_chrome_trace(str(trace_path))
    events = json.loads(trace_path.read_text())["traceEvents"]
    kernels = sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    assert kernels, f"no CUDA activity in separate Kineto pass {trace_path.name}"
    last = kernels[0]["ts"]
    result = []
    for e in kernels:
        start, duration = e["ts"], e["dur"]
        result.append({"kernel": e["name"], "stream": e.get("args", {}).get("stream"),
                       "begin_us": start - kernels[0]["ts"], "duration_us": duration,
                       "gap_from_previous_end_us": start - last})
        last = start + duration
    return result


def check_op(op, which, stream, branch, work):
    rows = stream.size(0)
    stride = rows // W
    def call(arm, rank):
        part = slice(None) if arm == "full" else slice(rank * stride, (rank + 1) * stride)
        return op(stream[part], branch[part], branch_dtype=BF16)
    details = {}
    for arm, length in (("full", rows), ("shard", stride)):
        fused_op.clear_fused_op_trace()
        fused_op.enable_fused_op_trace()
        try:
            result = call(arm, 0)
        finally:
            fused_op.disable_fused_op_trace()
        del result
        torch.cuda.synchronize()
        record, = fused_op.get_fused_op_trace()
        details[arm] = {"actual_rows": length, "backend": record.backend,
                        "jit_eligible": op.backend_eligible(KernelBackend.JIT, stream[:length], branch[:length]),
                        "triton_eligible": op.backend_eligible(KernelBackend.TRITON, stream[:length], branch[:length]),
                        "activation_io_bytes": length * H * (4 + 2 + 4 + 2)}
    full = call("full", 0)
    assert full[0].dtype == BF16 and full[1].dtype == F32 and full[2] is None
    widened = None
    if which == "attention":
        # The non-split model retains the full stock call on both arms.
        # The JIT backend emits the pre-rounded activation for its FP32 router.
        old = op(stream, branch, branch_dtype=BF16, router_dtype=F32)
        fallback = op(stream, branch, branch_dtype=BF16, router_dtype=F32)
        assert old[2] is not None and old[2].dtype == F32
        assert all(torch.equal(a, b) for a, b in zip(old, fallback))
        assert torch.equal(old[0], full[0]) and torch.equal(old[1], full[1])
        mismatch = torch.zeros((), device=DEVICE, dtype=torch.int64)
        max_error = torch.zeros((), device=DEVICE)
        for start in range(0, rows, 128):
            batch = slice(start, start + 128)
            delta = (old[2][batch] - full[0][batch].float()).abs()
            mismatch += torch.count_nonzero(delta)
            max_error = torch.maximum(max_error, delta.max())
        assert mismatch.item() > 0, "discarding the stock FP32 norm result must fail the JIT control"
        widened = {"full_fallback_all_three_results_equal": True, "native_elements": rows * H,
                   "wrong_widening_mismatches": mismatch.item(), "wrong_widening_max_abs": max_error.item()}
        del old, fallback
    for rank in range(W):
        part = slice(rank * stride, (rank + 1) * stride)
        out = call("shard", rank)
        assert out[2] is None
        for idx in (0, 1):
            assert torch.equal(out[idx], full[idx][part]), (which, rows, rank, idx)
    del out
    error = errors(full, stream, branch, op)
    assert error["bf16_output_relative_l2"] < 0.005, error
    assert error["fp32_residual_relative_l2"] < 0.001, error
    del full
    # Alternate full/shard order. Rotate sharded input addresses across ranks,
    # so repeated shard calls need not read the same 1/8 tensor from L2.
    times = {"full": [], "shard": []}
    for i in range(12):
        arms = ("full", "shard") if i % 2 == 0 else ("shard", "full")
        for arm in arms:
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            out = call(arm, i % W)
            stop.record()
            stop.synchronize()
            if i >= 2:
                times[arm].append(start.elapsed_time(stop))
            del out
    for arm in times:
        row = details[arm]
        row["unprofiled_event_ms"] = times[arm]
        row["median_ms"] = statistics.median(times[arm])
        row["logical_GB_per_s"] = row["activation_io_bytes"] / (row["median_ms"] * 1e6)
        tracepath = work / f"trace-{which}-{rows}-{arm}.json"
        row["profile"] = profile_one(lambda: call(arm, 3), tracepath)
        row["measured_kernel_launch_count"] = len(row["profile"])
    return {"operator": which, "T": rows, "arms": details, "errors_vs_FP64_both_arms": error,
            "shards_bit_equal_to_matching_full_rows": W, "non_split_router_fallback_control": widened}


def partial_sensitivity():
    # Generate dense BF16 attention O partials with the actual TP8 K and N.
    # Pairing and accumulation order here are illustrative, not an NCCL model.
    t, k = 384, 1024
    data = []
    for rank in range(W):
        activ = torch.randn(t, k, device=DEVICE, dtype=BF16)
        weight = torch.randn(H, k, device=DEVICE, dtype=BF16).mul_(1 / k**0.5)
        data.append(torch.mm(activ, weight.T))
    source = torch.stack(data)
    del data, activ, weight
    results = []
    for family in ("independent", "rank_scale_skew"):
        if family == "rank_scale_skew":
            scale = torch.tensor([1/4, 1/2, 1, 2, 1/8, 4, 1, 1/2], device=DEVICE, dtype=BF16)
            source = source * scale[:, None, None]
        reference = source.double().sum(0)
        denom = reference.square().sum().item()
        def rel(tensor):
            return ((tensor.double() - reference).square().sum().item() / denom)**0.5
        ordered = {}
        for offset in range(W):
            parts = [source[(j + offset) % W] for j in range(W)]
            mixed = parts[0]
            for x in parts[1:]:
                mixed = mixed + x
            ordered[f"cyclic_bf16_{offset}"] = rel(mixed)
        level = list(source.unbind(0))
        while len(level) > 1:
            level = [a + b for a, b in zip(level[::2], level[1::2])]
        ordered["balanced_bf16"] = rel(level[0])
        ordered["fp32_then_bf16"] = rel(source.float().sum(0).bfloat16())
        ratios = {order: val / ordered["cyclic_bf16_0"] for order, val in ordered.items()}
        assert all(torch.isfinite(torch.tensor(list(ordered.values())))) and all(v > 0 for v in ordered.values())
        results.append({"family": family, "T": t, "K_per_rank": k, "N": H, "ranks": W,
                        "relative_l2_per_order": ordered, "ratio_to_cyclic_0": ratios})
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(73019)
    torch.cuda.set_per_process_memory_fraction(min(1., 7.75 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    files = {}
    for module in (fused_op, boundary_impl, jit_impl, modules):
        src = Path(inspect.getfile(module))
        rel = Path(*module.__name__.split(".")).with_suffix(".py")
        digest = hashlib.sha256(src.read_bytes()).hexdigest()
        assert src.read_bytes() == (args.base / "python" / rel).read_bytes(), str(rel)
        files[str(rel)] = digest
    summary = {"device": torch.cuda.get_device_name(0), "capability": torch.cuda.get_device_capability(),
               "torch": str(torch.__version__), "sources_sha256": files, "cells": []}
    with torch.inference_mode():
        for which in ("attention", "ffn"):
            op = build(which)
            for t in (4096, 8192, 16384):
                stream = torch.randn(t, H, device=DEVICE, dtype=F32)
                branch = torch.randn(t, H, device=DEVICE, dtype=BF16)
                cell = check_op(op, which, stream, branch, args.work)
                summary["cells"].append(cell)
                print("BOUNDARY_CELL", which, t, {arm: (v["backend"], v["median_ms"], v["measured_kernel_launch_count"])
                      for arm, v in cell["arms"].items()}, cell["errors_vs_FP64_both_arms"], flush=True)
                del stream, branch
                gc.collect()
                torch.cuda.empty_cache()
        summary["reduction_order_probe"] = partial_sensitivity()
    summary["peak_allocated_MiB"] = torch.cuda.max_memory_allocated() / 2**20
    path = args.work / "boundary_results.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print("BOUNDARY_PROBE_PASS", path, flush=True)


if __name__ == "__main__":
    main()
