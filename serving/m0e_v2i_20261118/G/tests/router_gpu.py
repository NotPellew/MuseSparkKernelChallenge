"""Exercise the full router and G's rank-owned projection plus FP32 gather.

A single GPU runs the full split2 projection on reconstructed BF16 rows and the
native FP32 fallback on unrounded replicated rows. Both use the production
router side stream and fused sigmoid/bias/top-8 kernel. Eight device-resident input shards stand
in for eight ranks at the GroupCoordinator transport boundary. The independent
Gloo fixture exercises the physical cross-process transfer on CPU.
"""
import argparse
import ast
import contextlib
import functools
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import torch
from sglang.kernels.ops.gemm.muse_spark_router_gemm import MAX_TOKENS
from sglang.kernels.ops.gemm.muse_spark_router_gemv_cutedsl import (
    router_gemv_cute, router_gemv_cute_eligible,
)
from sglang.kernels.ops.moe.muse_spark_routing import fused_muse_spark_routing
from sglang.srt.utils.common import get_device_capability, is_cuda

from router_local_gpu import (REL, ROWS, RANKS, changed_set_rows, error_ratio,
                              read_tensor, router_class)


def functions(path, names, scope, owner=None):
    body = ast.parse(path.read_text()).body
    if owner is not None:
        body = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == owner).body
    fns = [n for n in body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(fns) == len(names), names
    exec(compile(ast.Module(body=fns, type_ignores=[]), str(path), "exec"), scope)
    return SimpleNamespace(**{fn.name: scope[fn.name] for fn in fns})


class EightRankInputs:
    world_size = RANKS

    def all_gather_into_tensor(self, output, local):
        parts = list(self.logit_shards)
        parts[self.rank_in_group] = local
        if self.rotate:
            parts = parts[1:] + parts[:1]
        assert all(p.dtype == local.dtype and p.shape == local.shape for p in parts)
        assert local.dtype == torch.float32 and output.shape[1] == 256
        torch.cat(parts, out=output)
        self.gathers += 1


class ExpertsTerminal:
    post_expert_norm = None

    def __call__(self, expert_input, scores, ids, norm, *, packed_topk_ids, **kwargs):
        return scores, ids, packed_topk_ids


def execute_branch(tree, row_file, group, *, force_hopper=True):
    row_scope = {"torch": torch, "Optional": Optional,
                 "get_parallel": lambda: SimpleNamespace(tp_group=group)}
    from sglang.srt.utils.common import ceil_align
    row_scope["ceil_align"] = ceil_align
    rows = functions(row_file, ("shard_token_rows", "_group_size_rank", "all_gather_token_rows"), row_scope)
    scope = {"torch": torch, "F": torch.nn.functional, "Optional": Optional, "contextlib": contextlib,
             "get_parallel": lambda: SimpleNamespace(tp_group=group),
             "layernorm_sp": rows, "get_global_experts_capturer": lambda: None, "_is_cpu": False,
             "get_forward": lambda: SimpleNamespace(sp_active=False),
             # Hopper selection only; exercise its GEMM implementation on the local CUDA device.
             "_split_bf16_router_supported": lambda: True, "ROUTER_GEMM_MAX_TOKENS": MAX_TOKENS}
    if not force_hopper:
        scope.update(functools=functools, is_cuda=is_cuda, get_device_capability=get_device_capability)
        functions(tree / REL, ("_split_bf16_router_supported",), scope)
        assert not scope["_split_bf16_router_supported"](), "local FP32 branch requires a non-Hopper GPU"
    functions(tree / REL, ("_use_split_bf16_router",), scope)
    if "def _owned_router_logits(" in (tree / REL).read_text():
        fn = functions(tree / REL, ("_owned_router_logits",), scope, owner="MuseSpark1xMoE")
        group.owned_fn = fn._owned_router_logits
    forward = functions(tree / REL, ("_forward_experts",), scope, owner="MuseSpark1xMoE")._forward_experts
    return forward, rows.shard_token_rows


def run(args):
    props = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(1, (8 << 30) / props.total_memory))
    receipts = json.loads((args.weights / "slices.json").read_text())
    config = json.loads(args.config.read_text())["text_config"]
    assert (config["hidden_size"], config["num_local_experts"], config["num_experts_per_tok"]) == (8192, 256, 8)
    group = EightRankInputs()
    classes, shas = zip(*(router_class(tree) for tree in (args.baseline, args.candidate)))
    row_rel = Path("python/sglang/srt/layers/layernorm_sp.py")
    b_forward, _ = execute_branch(args.baseline, args.baseline / row_rel, group)
    e_forward, shard = execute_branch(args.candidate, args.candidate / row_rel, group)
    b_fp32, _ = execute_branch(args.baseline, args.baseline / row_rel, group, force_hopper=False)
    e_fp32, _ = execute_branch(args.candidate, args.candidate / row_rel, group, force_hopper=False)
    gen = torch.Generator(device="cuda").manual_seed(181139)
    side = torch.cuda.Stream()
    records, controls, fp32_cases = [], [], []
    for layer_index, layer in enumerate((0, 30, 59, "seeded")):
        if layer == "seeded":
            weight = torch.randn((256, 8192), device="cuda", generator=gen) / 8192**0.5
            bias = torch.randn((256,), device="cuda", generator=gen) * 0.01
        else:
            prefix = f"model.language_model.layers.{layer}.mlp.gate."
            weight = read_tensor(args.weights, receipts["slices"], prefix + "weight")
            bias = read_tensor(args.weights, receipts["slices"], prefix + "e_score_correction_bias")
        wide = weight.double().T

        def route(logits):
            return fused_muse_spark_routing(logits, bias, 8, config["routed_scaling_factor"],
                                            config["output_multiplier"], router_score_division_eps=1e-15,
                                            want_packed=True)

        expected_route_stream = [side]
        def capture(_, logits, topk, renormalize, *, want_packed):
            assert topk == 8 and renormalize and want_packed
            assert logits.dtype == torch.float32 and torch.cuda.current_stream() == expected_route_stream[0]
            captured.append(logits)
            return route(logits)

        gates = [cls(8192, 256, torch.float32) for cls in classes]
        models = []
        fp32_operands = []

        def record_fp32_operand(module, operands):
            (operand,) = operands
            assert operand.dtype == torch.float32 and torch.cuda.current_stream() == side
            # Retain a host copy only. Holding two full FP32 inputs on GPU would
            # measure fixture memory instead of the serving path.
            fp32_operands.append(operand.cpu())

        for gate in gates:
            # Resolve the extracted router class's globals as the production model module does.
            gate.forward.__globals__.update(F=torch.nn.functional, router_gemv_cute=router_gemv_cute,
                                            router_gemv_cute_eligible=router_gemv_cute_eligible)
            gate.register_forward_pre_hook(record_fp32_operand)
            gate.weight = torch.nn.Parameter(weight, requires_grad=False)
            gate.e_score_correction_bias = bias
            gate._build_split2()
            models.append(SimpleNamespace(gate=gate, router_in_fp32=True, nvfp4_checkpoint=True,
                                          pre_expert_proj=None, pre_expert_norm=None, top_k=8,
                                          _side_stream=lambda: side, _routing_op=lambda: capture,
                                          experts=ExpertsTerminal()))
        x_raw = torch.randn((max(ROWS), 8192), device="cuda", generator=gen)
        x_cpu = x_raw.cpu()
        del x_raw
        for cell, t in enumerate(ROWS):
            x = x_cpu[:t].to(dtype=torch.bfloat16, device="cuda")
            c = (t + RANKS - 1) // RANKS
            group.rank_in_group = (len(ROWS) * layer_index + cell) % RANKS
            padded = torch.nn.functional.pad(x, (0, 0, 0, c * RANKS - t)) if t % RANKS else x
            group.shards = padded.chunk(RANKS)
            group.rotate = False
            group.gathers = 0
            owned = shard(x, group=group)
            captured = []
            models[1]._owned_router_logits = group.owned_fn.__get__(models[1])
            selected_rank = group.rank_in_group
            group.logit_shards = []
            router_buffer = torch.zeros_like(x)
            for rank, part in enumerate(padded.chunk(RANKS)):
                group.rank_in_group = rank
                router_buffer.zero_()  # Each simulated rank starts with an independent scratch.
                group.logit_shards.append(models[1]._owned_router_logits(part, None, router_buffer, True).clone())
            group.rank_in_group = selected_rank
            router_buffer.zero_()
            expected_route_stream[0] = side
            baseline = b_forward(models[0], x)
            expected_route_stream[0] = torch.cuda.current_stream()
            candidate = e_forward(models[1], owned, row_shard=True, total_rows=t, router_buffer=router_buffer)
            b, e = captured
            assert b.shape == e.shape == (t, 256) and group.gathers == 1
            def reference(rows):
                return torch.cat([block.to(device=wide.device, dtype=torch.float64) @ wide
                                  for block in rows.split(128)])
            refs = [reference(p[:max(0, min(c, t - i*c))]) for i, p in enumerate(group.shards)]
            ratios = [error_ratio(e[i*c:i*c+len(ref)], b[i*c:i*c+len(ref)], ref) for i, ref in enumerate(refs)]
            _, ideal_ids, _ = route(torch.cat(refs).float())
            eq = [torch.equal(left, right) for left, right in zip(baseline, candidate)]
            entry = {"layer": layer, "rows": t, "active_rank": group.rank_in_group, "gathers": group.gathers,
                     "logits_bit_equal": torch.equal(b, e), "mixture_bit_equal": eq[0],
                     "ordered_ids_equal": eq[1], "packed_bit_equal": eq[2], "fp64_error_ratio_by_rank": ratios,
                     "b_vs_fp64_top8_set_changed_rows": changed_set_rows(baseline[1], ideal_ids),
                     "e_vs_fp64_top8_set_changed_rows": changed_set_rows(candidate[1], ideal_ids)}
            entry["pass"] = entry["logits_bit_equal"] and all(eq) and max(ratios) <= 1.25
            records.append(entry)
            if layer == 59:
                captured.clear()
                assert not fp32_operands
                group.gathers = 0
                # Model the JIT boundary's separate outputs: BF16 for the experts and the
                # same normalized value before rounding for the native FP32 router.
                del router_buffer
                unrounded = x_cpu[:t].cuda()
                assert torch.equal(x_cpu[:t].to(torch.bfloat16), x.cpu())
                expected_route_stream[0] = side
                full_out = b_fp32(models[0], x, router_input=unrounded, row_shard=True)
                native_out = e_fp32(models[1], x, router_input=unrounded, row_shard=True, total_rows=None)
                del unrounded
                # Simulate discarding the unrounded third output. _forward_experts widens x instead.
                mutant_out = e_fp32(models[1], x, router_input=None, row_shard=True, total_rows=None)
                left, right, mutant = captured
                left_input, right_input, mutant_input = fp32_operands
                assert left.shape == right.shape == mutant.shape == (t, 256) and group.gathers == 0
                refs32 = [reference(x_cpu[i*c:min(t, (i+1)*c)]) for i in range(RANKS)]
                high_ratios = [error_ratio(right[i*c:i*c+len(ref)], left[i*c:i*c+len(ref)], ref)
                               for i, ref in enumerate(refs32)]
                eq32 = [torch.equal(a, b) for a, b in zip(full_out, native_out)]
                flips = changed_set_rows(full_out[1], mutant_out[1])
                mutant_caught = (torch.equal(mutant_input, x.cpu().float()) and not torch.equal(mutant_input, x_cpu[:t])
                                 and not torch.equal(left, mutant) and flips > 0)
                fentry = {"layer": layer, "rows": t, "mode": "B fallback with distinct unrounded FP32 operand",
                          "operand_dtype": str(left_input.dtype), "logits_dtype": str(left.dtype),
                          "input_matches_unrounded": torch.equal(left_input, x_cpu[:t])
                                                     and torch.equal(right_input, x_cpu[:t]),
                          "router_gathers": group.gathers, "logits_bit_equal": torch.equal(left, right),
                          "mixture_bit_equal": eq32[0], "ordered_ids_equal": eq32[1],
                          "packed_bit_equal": eq32[2], "fp64_error_ratio_by_rank": high_ratios,
                          "bf16_upcast_mutant_set_changes": flips, "bf16_upcast_mutant_caught": mutant_caught}
                fentry["pass"] = (fentry["input_matches_unrounded"] and fentry["logits_bit_equal"]
                                  and all(eq32) and max(high_ratios) <= 1.25 and mutant_caught)
                fp32_cases.append(fentry)
                print(f"native FP32 fallback layer {layer} rows {t} exact={fentry['pass']} "
                      f"fp64_ratio={max(high_ratios):.6f} upcast_control_flips={flips}", flush=True)
                fp32_operands.clear()
                del left_input, right_input, mutant_input, full_out, native_out, mutant_out, left, right, mutant, refs32
            if layer == 59:
                router_buffer = torch.zeros_like(x) if t == 4096 else None
            if t == 4096:
                expected_route_stream[0] = torch.cuda.current_stream()
                group.rotate = True
                defect = e_forward(models[1], owned, row_shard=True, total_rows=t, router_buffer=router_buffer)
                controls.append({"layer": layer, "rotated_changed_routes": changed_set_rows(defect[1], baseline[1])})
            print(f"layer {layer} rows {t} rank {group.rank_in_group} exact={entry['pass']} "
                  f"fp64_ratio={max(ratios):.6f}", flush=True)
            del captured, baseline, candidate, b, e, refs, ideal_ids, owned, padded, x, part, router_buffer
            group.shards = group.logit_shards = ()
            torch.cuda.empty_cache()
    assert len(records) == 16 and {c["active_rank"] for c in records} == set(range(RANKS))
    assert len(fp32_cases) == len(ROWS) and {c["rows"] for c in fp32_cases} == set(ROWS)
    passed = all(c["pass"] for c in records + fp32_cases) and all(c["rotated_changed_routes"] > 0 for c in controls)
    result = {"device": props.name, "torch": torch.__version__, "source_sha256": dict(zip(("b", "e"), shas)),
              "row_helper_sha256": hashlib.sha256((args.candidate / row_rel).read_bytes()).hexdigest(),
              "real_weights": receipts, "cases": records, "native_fp32_cases": fp32_cases, "negative_controls": controls,
              "scope": "single-GPU row transport fixture; exact model router branch and real projection and fused top8",
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "pass": passed}
    args.out.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    return int(not passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("baseline", "candidate", "weights", "config", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    with torch.no_grad():
        raise SystemExit(run(parser.parse_args()))
