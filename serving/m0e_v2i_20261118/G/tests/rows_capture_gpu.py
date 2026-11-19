"""B/E model loop, side stream, DFLASH consumer and real breakable capture on one GPU.

Small-shape projections and a repeated rank-0 tile stand in for remote ranks.
Every eager break uses B's production wrapper and a deterministic expert stand-in.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import gc
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.kernels.ops.moe.muse_spark_routing import fused_muse_spark_routing
from sglang.srt.layers import layernorm_sp as stock_sp
from sglang.srt.layers.aux_hidden_states import pack_aux_hidden_states
from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import BreakableCudaGraphBackend
from sglang.srt.model_executor.runner_utils.pool import GraphPoolPrecarve
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph, enable_breakable_cuda_graph,
)

import boundary_gpu
from router_local_gpu import router_class
from rows_integration import CLASSES, Forward, MODEL, Module, SP, functions

H, P, L = 1024, 128, 2
W, BF16 = 8, torch.bfloat16
MOE = "python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py"


class RepeatRankGroup:
    """One logical rank; other ranks hold the same tile and additive partial."""
    world_size = W
    rank_in_group = 0
    ca_comm = None

    def all_gather_into_tensor(self, dest, src):
        dest.view(W, *src.shape).copy_(src.expand(W, *src.shape))

    def reduce_scatter_tensor(self, dest, src):
        torch.mul(src[:len(dest)], W, out=dest)


class Experts:
    use_marlin = True
    post_expert_norm = None

    def __init__(self, tree):
        ns = {"torch": torch, "eager_on_graph": eager_on_graph}
        body = next(n for n in ast.parse((tree / MOE).read_text()).body
                    if isinstance(n, ast.ClassDef) and n.name == "MuseSpark1xFp4Experts").body
        methods = {"_large_call_capture_stub", "_large_call_impl"}
        body = [n for n in body if (isinstance(n, ast.FunctionDef) and n.name in methods) or
                (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_large_call_node" for t in n.targets))]
        assert len(body) == 3
        cls = ast.ClassDef(name="Node", bases=[], keywords=[], body=body, decorator_list=[])
        exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])),
                     str(tree / MOE), "exec"), ns)
        self.calls = 0
        self.owner = ns["Node"]()
        self.owner.fast_moe = self

    def forward_regrouped(self, hidden_states, topk_ids, topk_weights, post_expert_norm, out):
        self.calls += 1
        gain = (topk_weights * (0.5 + topk_ids.float() / 256)).sum(-1, keepdim=True)
        out.copy_(hidden_states.float() * gain / W)

    def __call__(self, hidden, scores, ids, post, **kw):
        if kw["pre_expert_norm"] is not None:
            hidden = kw["pre_expert_norm"](hidden)
        dest = torch.empty_like(hidden)
        if len(hidden) >= 8192:
            self.owner._large_call_node(hidden, scores, ids, post, dest)
        else:
            self.owner._large_call_impl(hidden, scores, ids, post, dest)
        return dest


def setup(tree, base, rows):
    group = RepeatRankGroup()
    fwd = Forward(sp_active=False)
    ns = dict(torch=torch, F=torch.nn.functional, contextlib=contextlib, ForwardMode=ForwardMode,
              _is_cpu=False, _ROW_SHARD_MIN_TOKENS=4096,
              get_parallel=lambda: SimpleNamespace(tp_group=group, attn_tp_group=group),
              get_forward=lambda: fwd, _use_split_bf16_router=lambda n: n > 128,
              is_cp_active=lambda b: False, is_dp_attention_enabled=lambda: False,
              should_skip_mlp_all_reduce=lambda: False, get_global_experts_capturer=lambda: None,
              pack_aux_hidden_states=pack_aux_hidden_states,
              ceil_align=lambda x, d: (x + d - 1) // d * d,
              _row_shard_gemm=lambda x, w: torch.nn.functional.linear(x, w),
              bf16_gemm_dispatch=lambda x, w, b: torch.nn.functional.linear(x, w),
              tensor_model_parallel_all_reduce=lambda x: x * W,
              gemm_ag_supported=lambda *args: False)
    helpers = functions(base / SP, {"_group_size_rank", "shard_token_rows", "reduce_scatter_token_rows",
                                    "all_gather_token_rows"}, ns)
    ns["layernorm_sp"] = SimpleNamespace(**helpers, runs_sp=lambda m: False)
    classes = {}
    names = {"forward", "self_attn_input_norm", "_runs_row_sharded", "_forward_tp",
             "_forward_experts", "_reduce_and_unpool", "_owned_router_logits"}
    for cls in (*CLASSES, "MuseSparkTextForCausalLM"):
        classes[cls] = type(cls, (Module,), {**functions(tree / MODEL, names, ns, cls), "_row_shard_sizes": set()})
        ns[cls] = classes[cls]
    causal = classes["MuseSparkTextForCausalLM"]()
    target = classes[CLASSES[0]]()
    causal.model = target
    causal.capture_aux_hidden_states = True
    target.embed_norm = None
    target._row_sharded_boundaries, target._boundary_row_sizes = True, set()
    target.operator_dtype, target.residual_dtype = BF16, torch.float32
    target.layers = []
    target.layers_to_capture = list(range(L))
    boundary_gpu.H = H
    torch.manual_seed(32611)
    side = torch.cuda.Stream()
    Router, _ = router_class(tree)
    for idx in range(L):
        layer = classes[CLASSES[1]]()
        target.layers.append(layer)
        layer.is_moe_layer, layer.operator_dtype, layer._router_dtype = True, BF16, torch.float32
        layer._fused_attn_boundary = boundary_gpu.build("attention")
        ffn = boundary_gpu.build("ffn")
        layer._fused_ffn_boundary = ffn if idx < L - 1 else None
        layer.post_feedforward_layernorm, layer.post_feedforward_residual_gate = ffn._post_norm, ffn._residual_add
        layer.input_layernorm = ffn._pre_norm
        target.norm = ffn._pre_norm
        layer.self_attn = attn = classes[CLASSES[2]]()
        attn.q_size = attn.kv_size = 64
        attn.use_o_gate = False
        attn._fused_qk_norm = attn.rotary_emb = None
        def weights(n, k):
            return torch.randn(n, k, device="cuda", dtype=BF16).mul_(1 / k**0.5)
        qkv, o = weights(192, H), weights(H, 64)
        attn.qkv_proj = lambda x, w=qkv: (torch.nn.functional.linear(x, w), None)
        attn.attn = lambda q, k, v, batch, save_kv_cache: (q + v) * k
        attn._fused_o_norm_gate = lambda x, gate: x
        def o_proj(x, skip_all_reduce=False, w=o):
            part = torch.nn.functional.linear(x, w)
            return (part if skip_all_reduce else part * W), None
        attn.o_proj = o_proj

        layer.mlp = moe = classes[CLASSES[3]]()
        moe.finalize_ar_workspace = None
        moe.tp_size, moe.moe_tp_size, moe.layer_idx = W, 1, idx
        moe._row_shard_projections, moe.router_in_fp32, moe.nvfp4_checkpoint = True, True, True
        moe.pre_expert_proj = SimpleNamespace(weight=weights(P, H))
        moe.post_expert_proj = SimpleNamespace(weight=weights(H, P))
        moe.pre_expert_norm = boundary_gpu.modules.MuseSpark1xRMSNorm(
            P, eps=1e-5, zero_centered_gamma=True
        ).to("cuda", BF16)
        moe.pre_expert_norm.weight.copy_(torch.linspace(-0.4, 0.4, P, device="cuda"))
        moe.pre_expert_norm.precompute_effective_weight()
        moe.top_k = 8
        moe.expert_hidden_size = P
        moe.gate = Router(H, 256, torch.float32).cuda()
        moe.gate.weight.normal_(0, 0.04)
        moe.gate._build_split2()
        moe._side_stream = lambda: side
        exchange = hasattr(moe, "_owned_router_logits") and rows >= 4096
        def routing(_, logits, topk, renorm, *, want_packed, gate=moe.gate):
            assert (torch.cuda.current_stream() != side) == exchange
            assert logits.shape == (rows, 256) and logits.dtype == torch.float32
            return fused_muse_spark_routing(
                logits, gate.e_score_correction_bias, topk, 1., router_output_multiplier=1.,
                router_score_division_eps=1e-15, want_packed=want_packed)
        moe._routing_op = lambda routing=routing: routing
        moe.experts = Experts(base)

    proc = LogitsProcessor.__new__(LogitsProcessor)
    torch.nn.Module.__init__(proc)
    proc.expected_aux_hidden_states = L
    proc._aux_hidden_states_checked = False
    proc.keep_last_hidden_states = True
    lm_weight = weights(97, H)
    proc._get_logits = lambda x, head, md: torch.nn.functional.linear(x, head).float()
    causal.lm_head, causal.logits_processor = lm_weight, proc
    return causal, target


SIZES = (8193, 8192, 4096, 4095)


def capture_backend():
    # Install a single-rank transport and runner limits. capture_one/replay
    # and the shared-buffer shape/dispatch methods run unmodified.
    backend = BreakableCudaGraphBackend.__new__(BreakableCudaGraphBackend)
    backend._device_module = torch.cuda
    backend._cuda_graph_runner = SimpleNamespace(cuda_graph_output_capacity_rows=lambda _: max(SIZES),
                                                 cuda_graph_output_rows=lambda _: None)
    backend._graphs, backend._outputs, backend._capture_inputs = {}, {}, {}
    backend._pool = torch.cuda.graph_pool_handle()
    backend._capture_stream = torch.cuda.Stream()
    backend._precarve = GraphPoolPrecarve()
    backend._debug_eager = False
    backend._shared_output_buffer = None
    backend._tp_group = SimpleNamespace(barrier=lambda: None)
    return backend


def prepare_cell(tree, base, rows, backend):
    model, target = setup(tree, base, rows)
    stride = (rows + W - 1) // W
    data = []
    for k in (17, 28, 37):
        rng = torch.Generator(device="cuda").manual_seed(k)
        tile = torch.randn(stride, H, device="cuda", dtype=BF16, generator=rng)
        data.append(tile.repeat(W, 1)[:rows].contiguous())
    buf = data[0].clone()
    positions = torch.arange(rows, device="cuda")
    split = rows // 3
    meta = LogitsMetadata(forward_mode=ForwardMode.EXTEND, capture_hidden_mode=CaptureHiddenMode.FULL,
                          extend_seq_lens=torch.tensor([split, rows - split], dtype=torch.int32, device="cuda"))
    def inner():
        return target(None, positions, meta, input_embeds=buf)
    def read_outer(raw):
        # The public causal LM runs on the body result. Its original forward
        # and the logits processor consume clipped full-context DFLASH taps.
        # The scheduler retains the model and all captured constant addresses.
        # Replace its body only while the outer consumer reads this invocation.
        assert model.model is target
        with patch.object(model, "model", lambda *a, **kw: raw):
            out = model(None, positions, meta, input_embeds=buf)
        assert model.model is target
        return out.next_token_logits, out.hidden_states, out.last_hidden_states
    eager = []
    for x in data:
        buf.copy_(x)
        raw = inner()
        assert isinstance(raw, tuple) and isinstance(raw[1], list)
        eager.append(tuple(t.cpu() for t in read_outer(raw)))
    assert tuple(t.shape for t in eager[0]) == ((2, 97), (rows, L * H), (rows, H))
    assert all(not torch.equal(a, b) for a, b in zip(eager[0], eager[1]))
    del raw
    shape = ShapeKey(size=rows)
    torch.cuda.reset_peak_memory_stats()
    mem0 = torch.cuda.memory_allocated()
    before = [layer.mlp.experts.calls for layer in target.layers]
    torch.cuda.synchronize()
    with torch.cuda.stream(backend._capture_stream):
        backend.capture_one(shape, inner, capture_inputs=(target, model, buf, positions, meta))
    torch.cuda.synchronize()
    graph = backend._graphs[shape]
    breaks = L if rows >= 8192 else 0
    # Two eager warmups. During actual capture only the small inline experts
    # run in Python; the capture stub replaces each large eager node.
    assert [layer.mlp.experts.calls - c for layer, c in zip(target.layers, before)] == [2 + int(not breaks)] * L
    assert len(graph._segments) == breaks+1 and len(graph._break_fns) == breaks
    stored = backend._outputs[shape]
    ptrs = [x.untyped_storage().data_ptr() for x in (stored[0], *stored[1])]
    assert [x.shape for x in stored[1]] == [(rows, H)] * L
    receipt = {"rows": rows, "rank_tile_rows": stride, "segments": len(graph._segments), "breaks": breaks,
               "capture_alloc_growth_MiB": (torch.cuda.memory_allocated()-mem0)/2**20,
               "capture_peak_growth_MiB": (torch.cuda.max_memory_allocated()-mem0)/2**20,
               "peak_capture_MiB": torch.cuda.max_memory_allocated()/2**20,
               "target_boundary_buckets_taken": sorted(target._boundary_row_sizes)}
    return SimpleNamespace(data=data, buf=buf, meta=meta, shape=shape, eager=eager, read_outer=read_outer,
                           receipt=receipt, ptrs=ptrs)


def stress(backend, cells):
    # Compare every output of every queued replay to its synchronous eager oracle.
    # Copy the oracle once per input. Keep mismatches on device until the stream drains.
    for rows, cell in cells.items():
        flags = torch.zeros((), dtype=torch.bool, device="cuda")
        expected = [tuple(v.cuda() for v in outputs) for outputs in cell.eager]
        for i in range(2000):
            k = i % len(expected)
            cell.buf.copy_(cell.data[k])
            outputs = cell.read_outer(backend.replay(cell.shape, cell.meta))
            for actual, reference in zip(outputs, expected[k], strict=True):
                flags.logical_or_((actual != reference).any())
        assert not flags.item(), ("queued replay diverged", rows)
        del expected
        cell.receipt["queued_replays_vs_eager"] = 2000


def run_arm(tree, base):
    backend = capture_backend()
    with enable_breakable_cuda_graph(), patch.object(stock_sp, "layernorm_sp_enabled", return_value=False):
        cells = {t: prepare_cell(tree, base, t, backend) for t in SIZES}
        assert all(c.ptrs == cells[max(SIZES)].ptrs for c in cells.values())
        # Reproduce the released backend's response to the former E type
        # mismatch at the actual cross-size shared-buffer boundary.
        small = cells[4095]
        old = backend._outputs[cells[4096].shape]
        try:
            backend._copy_output_to_buffer((old[0], torch.cat(old[1], dim=-1)),
                                           backend._shared_output_buffer, 4096)
        except TypeError as exc:
            assert "Unsupported BCG output buffer pair" in str(exc) and "list" in str(exc)
        else:
            raise AssertionError("packed tensor accepted in the shared list buffer")
        legacy_buffer = backend._alloc_full_buffer((old[0], torch.cat(old[1], dim=-1)), max(SIZES))
        try:
            backend._copy_output_to_buffer(backend._outputs[small.shape], legacy_buffer, 4095)
        except TypeError as exc:
            assert "Unsupported BCG output buffer pair" in str(exc) and "list" in str(exc)
        else:
            raise AssertionError("small-bucket tap list accepted in former large-bucket tensor buffer")
        del legacy_buffer
        order = (4095, 4096, 8193, 8192, 4096, 4095, 8192, 8193)
        # Snapshots preserve values before the next graph overwrites the common
        # output buffer. The entire sequence is queued before comparing.
        for sweep in range(3):
            snapshots = []
            for j, t in enumerate(order):
                k = (sweep + j) % 3
                c = cells[t]
                c.buf.copy_(c.data[k])
                raw = backend.replay(c.shape, c.meta)
                snapshots.append((t, k, tuple(v.clone() for v in c.read_outer(raw))))
            torch.cuda.synchronize()
            for t, k, outputs in snapshots:
                for out, ref in zip(outputs, cells[t].eager[k]):
                    host = out.cpu()
                    assert torch.equal(host, ref), (tree, t, k, out.shape, "mismatches", int((host != ref).sum()),
                                                    "max_abs", (host.float() - ref.float()).abs().max().item())
            del snapshots
        if tree != base:
            stress(backend, cells)
    receipts = {t: c.receipt for t, c in cells.items()}
    refs = {t: c.eager for t, c in cells.items()}
    return receipts, refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    report = {"gpu": torch.cuda.get_device_name(0), "transport": "one repeated rank tile per virtual TP8 group",
              "rows": [], "inputs": {k: hashlib.sha256((p / MODEL).read_bytes()).hexdigest()
                                     for k, p in (("B", args.baseline), ("E", args.candidate))}}
    torch.cuda.set_per_process_memory_fraction(min(1., 7.75 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    with torch.no_grad():
        b, refs = run_arm(args.baseline, args.baseline)
        gc.collect()
        torch.cuda.empty_cache()
        e, actual = run_arm(args.candidate, args.baseline)
        for t in SIZES:
            assert not b[t]["target_boundary_buckets_taken"]
            assert e[t]["target_boundary_buckets_taken"] == ([t] if t >= 4096 else [])
            for result, reference in zip(actual[t], refs[t]):
                for out, ref in zip(result, reference):
                    assert torch.equal(out, ref), (t, out.shape, (out.float()-ref.float()).abs().max().item())
            report["rows"].append({"T": t, "B": b[t], "E": e[t]})
            print("ROWS_CAPTURE_CELL", t, b[t], e[t], flush=True)
    report.update(shared_buffer_pointer_identity=True, released_negative_controls=["tensor_into_list", "list_into_tensor"],
                  alternating_replays_per_arm=24, output_oracles=["last-token logits", "DFLASH full taps", "final hidden"])
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print("ROWS_CAPTURE_PASS")


if __name__ == "__main__":
    main()
