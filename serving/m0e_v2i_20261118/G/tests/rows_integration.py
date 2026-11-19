"""Execute the applied Muse forward methods on eight Gloo ranks with CPU operator fixtures.

The source supplies the model loop, attention wrapper, TP/EP MoE control flow and
padded collectives. The small deterministic operators below replace CUDA kernels,
checkpoint parameters, and fused norms. Run with CUDA_VISIBLE_DEVICES empty.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import datetime
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD = 8
WIDTH = 64
POOL = 8
EXPERTS = 16
LAYERS = 4
BF16 = torch.bfloat16
F32 = torch.float32
MODEL = "python/sglang/srt/models/muse_spark.py"
SP = "python/sglang/srt/layers/layernorm_sp.py"
CLASSES = ("MuseSpark1xModel", "MuseSpark1xDecoderLayer", "MuseSpark1xAttention", "MuseSpark1xMoE")


def functions(path, names, namespace, class_name=None):
    body = ast.parse(path.read_text()).body
    if class_name:
        body = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == class_name).body
    selected = [n for n in body if isinstance(n, ast.FunctionDef) and n.name in names]
    for node in selected:
        assert not node.decorator_list, (class_name, node.name)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return {n.name: namespace[n.name] for n in selected}


class Group:
    """SGLang's group API over actual Gloo collectives, with one optional fault."""
    world_size = WORLD
    ca_comm = None

    def __init__(self, rank, events, fault, streams):
        self.rank_in_group = rank
        self.events = events
        self.fault = fault
        self.streams = streams

    def all_gather_object(self, vote):
        result = [None] * WORLD
        dist.all_gather_object(result, vote)
        return result

    def all_gather_into_tensor(self, dst, src):
        self.events.append(("ag", src.size(0), src.size(1), str(src.dtype)))
        dist.all_gather_into_tensor(dst, src)
        assert self.streams.active is self.streams.main
        if src.dtype == F32 and src.shape[1] == EXPERTS:
            assert self.streams.main.seen >= 0, "router projection must join before gathering logits"
            if self.fault == "router_rank_order":
                dst.copy_(dst.roll(src.size(0), dims=0))
        elif self.streams.router_source is src:
            self.streams.router_full_ptr = dst.data_ptr()
            self.streams.router_full_tensor = dst
            self.streams.router_ready = len(self.events)
            if self.fault == "router_rank_order":
                dst.copy_(dst.roll(src.size(0), dims=0))

    def reduce_scatter_tensor(self, dst, src):
        self.events.append(("rs", dst.size(0), src.size(1), str(src.dtype)))
        dist.reduce_scatter_tensor(dst, src)


class Stream:
    def __init__(self, events):
        self.events = events
        self.seen = -1

    def wait_stream(self, producer):
        assert self is not producer
        self.seen = len(self.events)
        self.events.append(("stream_wait",))


class Streams:
    """Check enqueue dependencies in host control flow; CPU execution stays synchronous."""
    def __init__(self, events):
        self.main = Stream(events)
        self.side = Stream(events)
        self.active = self.main
        self.router_source = None
        self.router_buffers = []
        self.router_full_ptr = None
        self.router_full_tensor = None
        self.router_ready = -1

    @contextlib.contextmanager
    def stream(self, stream):
        assert self.active is self.main and stream is self.side
        self.active = stream
        try:
            yield
        finally:
            self.active = self.main

    def current_stream(self):
        return self.active

    def get_device_capability(self, device):
        return (9, 0)

    def is_available(self):
        return True

    def is_current_stream_capturing(self):
        return True


class TorchFacade:
    def __init__(self, streams):
        self.cuda = streams

    def __getattr__(self, name):
        return getattr(torch, name)


class Forward(SimpleNamespace):
    def set(self, name, value):
        setattr(self, name, value)


class Module:
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class Mode:
    EXTEND = "EXTEND"


def mm(x, w):
    assert x.dtype == BF16 and w.dtype == BF16
    return (x.float() @ w.float().T).bfloat16()


def norm(x):
    dtype = x.dtype
    work = x.float()
    return (work * (work.square().mean(-1, keepdim=True) + 0.01).rsqrt()).to(dtype)


class Boundary:
    def __init__(self, record, key, gain, streams):
        self.record = record
        self.key = key
        self.gain = gain
        self.streams = streams

    def __call__(self, stream, branch, branch_dtype, router_dtype=None):
        assert stream.dtype == F32 and branch.dtype == branch_dtype == BF16
        assert stream.shape == branch.shape
        combined = stream + norm(branch).float() * self.gain
        normalized = norm(combined)
        next_input = normalized.to(branch_dtype)
        if self.key.startswith("attn/"):
            self.streams.router_source = next_input
        self.record[self.key] = (next_input.clone(), combined.clone())
        return next_input, combined, normalized.to(router_dtype) if router_dtype is not None else None


class FakeGate:
    """CPU split2 stand-in; the global row threshold must select this on both arms."""
    def __init__(self, weight, record, index, streams, expect_gather, split_router):
        self.weight, self.record, self.index = weight, record, index
        self.streams, self.expect_gather = streams, expect_gather
        self.split_router = split_router

    def forward_split2(self, x):
        assert self.split_router and x.dtype == BF16 and self.streams.active is self.streams.side
        if self.expect_gather and 2 * EXPERTS >= WIDTH:
            assert self.streams.side.seen >= self.streams.router_ready >= 0
            assert torch.equal(self.streams.router_full_tensor[:x.shape[0]], x)
        elif self.expect_gather:
            # G keeps the parent row positions and leaves other ranks' rows zero.
            local = self.streams.router_source
            first = dist.get_rank() * local.shape[0]
            stop = min(first + local.shape[0], len(x))
            assert self.streams.side.seen >= 0 and self.streams.router_full_ptr is None
            self.streams.router_buffers.append(x)
            assert torch.equal(x[first:stop], local[:stop-first])
            assert torch.count_nonzero(x[:first]) == 0 and torch.count_nonzero(x[stop:]) == 0
        self.record[f"router_rows/{self.index}"] = x.shape[0]
        hi = self.weight.bfloat16().float()
        lo = (self.weight - hi).bfloat16().float()
        return x.float() @ hi.T + x.float() @ lo.T

    def __call__(self, x):
        assert not self.split_router and x.dtype == F32 and self.streams.active is self.streams.side
        assert not torch.equal(x, x.bfloat16().float()), "discarded low FP32 bits of native router operand"
        if self.expect_gather:
            assert self.streams.side.seen >= self.streams.router_ready >= 0
            assert torch.equal(self.streams.router_full_tensor[:x.shape[0]].float(), x)
        self.record[f"router_rows/{self.index}"] = x.shape[0]
        return x @ self.weight.T


class SharedOutputs:
    def __init__(self, tree, capacity):
        path = tree / "python/sglang/srt/model_executor/runner_backend/breakable_cuda_graph_backend.py"
        methods = functions(path, {"_alloc_full_buffer", "_copy_output_to_buffer", "_slice_output"},
                            dict(torch=torch, PPProxyTensors=type("PPProxyTensors", (), {})),
                            "BreakableCudaGraphBackend")
        self.backend = type("Backend", (), methods)()
        self.buffer = None
        self.capacity = capacity
        self.rejected = False

    def store(self, raw, rows):
        if self.buffer is None:
            self.buffer = self.backend._alloc_full_buffer(raw, self.capacity)
        self.backend._copy_output_to_buffer(raw, self.buffer, rows)
        stored = self.backend._slice_output(self.buffer, rows)
        if rows >= 4096 and not self.rejected:
            try:
                self.backend._copy_output_to_buffer((raw[0], torch.cat(raw[1], dim=-1)), self.buffer, rows)
            except TypeError as exc:
                assert "Unsupported BCG output buffer pair" in str(exc) and "list" in str(exc)
                self.rejected = True
            else:
                raise AssertionError("shared buffer accepted the former packed-tensor/list mismatch")
        return stored


def run(tree, rank, embedding, fault=None, fallback=None, split_router=True, shared=None):
    rows = len(embedding)
    forward = Forward(sp_active=False, mlp_reduce_scatter=False)
    group_events, record = [], {}
    streams = Streams(group_events)
    group = Group(rank, group_events, fault, streams)
    parallel = SimpleNamespace(tp_group=group, attn_tp_group=group, attn_dp_size=1,
                               tp_size=WORLD, moe_ep_size=WORLD)
    def all_reduce(x):
        group_events.append(("ar", x.size(0), x.size(1), str(x.dtype)))
        dist.all_reduce(x)
        return x
    ns = dict(torch=TorchFacade(streams), F=torch.nn.functional, bf16_gemm_dispatch=lambda x, w, b: mm(x, w),
              gemm_ag_supported=lambda *a: False, tensor_model_parallel_all_reduce=all_reduce, dist=dist, contextlib=contextlib, ForwardMode=Mode,
              _is_cpu=False, _ROW_SHARD_MIN_TOKENS=4096, _row_shard_gemm=mm,
              get_forward=lambda: forward, get_parallel=lambda: parallel,
              get_lora=lambda: SimpleNamespace(enable_lora=False, lora_paths=None),
              is_dp_attention_enabled=lambda: False, is_cp_active=lambda fb: fallback == "context_parallel",
              should_skip_mlp_all_reduce=lambda: fallback == "upstream_reduction",
              _use_split_bf16_router=lambda global_rows: split_router and global_rows > 1024,
              _split_bf16_router_supported=lambda: split_router,
              envs=SimpleNamespace(SGLANG_ENABLE_MUSE_SPARK_ROW_SHARDED_BOUNDARIES=SimpleNamespace(
                  get=lambda: fallback != "switch_off")),
              get_global_experts_capturer=lambda: None,
              ceil_align=lambda x, y: (x + y - 1) // y * y)
    helpers = functions(tree / SP,
                        {"_group_size_rank", "shard_token_rows", "reduce_scatter_token_rows",
                         "all_gather_token_rows"}, ns)
    sp = SimpleNamespace(**helpers, runs_sp=lambda mode: False)
    ns["layernorm_sp"] = sp
    # The public logits consumer packs either representation with this helper.
    # It is inherited unchanged by both trees.
    aux = tree / "python/sglang/srt/layers/aux_hidden_states.py"
    if not aux.is_file():
        aux = tree.parent / "b/python/sglang/srt/layers/aux_hidden_states.py"
    functions(aux, {"pack_aux_hidden_states"}, ns)
    methods = {"forward", "self_attn_input_norm", "_runs_row_sharded", "_forward_tp",
               "_forward_experts", "_reduce_and_unpool", "forward_sharded_rows", "_owned_router_logits"}
    classes = {}
    for name in CLASSES:
        methods_here = functions(tree / MODEL, methods, ns, name)
        classes[name] = type(name, (Module,), {**methods_here, "_row_shard_sizes": set()})
        ns[name] = classes[name]
    expect_gather = "total_rows" in classes[CLASSES[1]].forward.__code__.co_varnames and rows >= 4096 and split_router and fallback is None
    model = classes[CLASSES[0]]()
    model.operator_dtype, model.residual_dtype = BF16, F32
    model._row_sharded_boundaries = fallback != "switch_off"
    model._boundary_row_sizes = set()
    model.layers_to_capture = [1, 2, 3] if fault == "wrong_tap" else [0, 2, 3]
    model.embed_norm = None
    model.norm = norm
    model.layers = []
    norm_calls = []
    gen = torch.Generator().manual_seed(741)
    def weights(n, d):
        return torch.randn(n, d, generator=gen) * 0.23

    for i in range(LAYERS):
        layer = classes[CLASSES[1]]()
        model.layers.append(layer)
        layer.is_moe_layer, layer.operator_dtype, layer._router_dtype = True, BF16, F32
        layer.input_layernorm = norm
        layer._fused_attn_boundary = Boundary(record, f"attn/{i}", 0.25 + 0.125 * i, streams)
        layer._fused_ffn_boundary = Boundary(record, f"ffn/{i}", 0.5 + 0.125 * i, streams)
        if i == LAYERS - 1:
            layer._fused_ffn_boundary = None
            layer.post_feedforward_layernorm = norm
            layer.post_feedforward_residual_gate = lambda residual, x: residual + x.float() * 0.875
        layer.self_attn = attn = classes[CLASSES[2]]()
        attn.q_size = attn.kv_size = WIDTH
        attn.use_o_gate = False
        attn._fused_qk_norm = attn.rotary_emb = None
        attn.qkv_proj = lambda x: (torch.cat((x, x.roll(1, -1), x.roll(-2, -1)), dim=-1), None)

        def attention(q, k, v, batch, *, save_kv_cache):
            assert q.shape == (rows, WIDTH) and k.shape == v.shape == q.shape
            mean = v.float().cumsum(0) / torch.arange(1, rows + 1)[:, None]
            return (mean + q.float() * k.float()).bfloat16()
        attn.attn = attention
        attn._fused_o_norm_gate = lambda x, gate: norm(x)

        def output_projection(x, *, skip_all_reduce=False):
            # Small integral partials make the eight-way BF16 sum exact while
            # giving every rank a nonzero and rank-specific contribution.
            partial = (x.roll(rank, dims=-1).float() * 3).round().clamp(-12, 12).bfloat16()
            if not skip_all_reduce:
                group_events.append(("ar", partial.shape[0], partial.shape[1], str(partial.dtype)))
                dist.all_reduce(partial)
            return partial, None
        attn.o_proj = output_projection

        layer.mlp = moe = classes[CLASSES[3]]()
        moe.layer_idx = i
        moe.finalize_ar_workspace = None
        moe._row_shard_projections = True
        moe.router_in_fp32 = True
        moe.nvfp4_checkpoint = i in (1, 2)
        moe.ep_size, moe.tp_size, moe.moe_tp_size = WORLD, WORLD, 1
        moe.expert_hidden_size = POOL
        moe.top_k = 2
        moe.gate = FakeGate(weights(EXPERTS, WIDTH), record, i, streams, expect_gather, split_router)
        moe._side_stream = lambda: streams.side
        moe.pre_expert_proj = SimpleNamespace(weight=weights(POOL, WIDTH).bfloat16())
        moe.post_expert_proj = SimpleNamespace(weight=weights(WIDTH, POOL).bfloat16())
        def pooled_norm(x, i=i):
            norm_calls.append((i, len(x)))
            # A nonuniform weight distinguishes an omitted or doubled norm.
            return (norm(x) * torch.linspace(0.5, 1.5, POOL)).bfloat16()
        moe.pre_expert_norm = pooled_norm if i < 3 else None

        def route(_, logits, k, renorm, *, want_packed, i=i):
            assert logits.shape == (rows, EXPERTS) and logits.dtype == F32
            record[f"logits/{i}"] = logits.clone()
            scores, ids = logits.sigmoid().topk(k)
            scores = scores / scores.sum(-1, keepdim=True)
            record[f"ids/{i}"] = ids.clone()
            record[f"scores/{i}"] = scores.clone()
            return scores, ids, ids
        moe._routing_op = lambda route=route: route

        def experts(x, scores, ids, post_norm, *, i=i, **kwargs):
            assert x.shape == (rows, POOL) and x.dtype == BF16
            assert torch.equal(ids, kwargs["packed_topk_ids"])
            if kwargs.get("pre_expert_norm") is not None:
                x = kwargs["pre_expert_norm"](x)
            record[f"pool/{i}"] = x.clone()
            owned = ids % WORLD == rank
            gains = torch.where(owned, scores * (1 + ids.float() / 16), 0).sum(-1)
            return (x.float() * gains[:, None]).bfloat16()
        experts.use_marlin = i == 1
        experts.post_expert_norm = None
        moe.experts = experts

    if "total_rows" in classes[CLASSES[1]].forward.__code__.co_varnames:
        model._row_sharded_boundaries = eval(admission_code(tree), dict(ns, self=model))
    if fault == "leaked_padding":
        # A missing trim on a returned model activation is otherwise invisible
        # when rows divide the world size. Keep internal attention calls valid.
        gather = sp.all_gather_token_rows
        def wrong_output(x, **kwargs):
            import sys
            if sys._getframe(1).f_code.co_name == "forward" and sys._getframe(1).f_locals.get("self") is model:
                kwargs["total_rows"] = None
            return gather(x, **kwargs)
        sp.all_gather_token_rows = wrong_output
    final, taps = model(None, torch.arange(rows), SimpleNamespace(forward_mode=Mode.EXTEND),
                        input_embeds=embedding)
    if expect_gather and WIDTH > 2 * EXPERTS:
        assert len(streams.router_buffers) == LAYERS
        assert all(buffer is streams.router_buffers[0] for buffer in streams.router_buffers)
    else:
        assert not streams.router_buffers
    owned_rows = (rows + WORLD - 1) // WORLD
    assert norm_calls == [(0, rows), (1, owned_rows if expect_gather else rows), (2, rows)], norm_calls
    assert isinstance(taps, list) and len(taps) == 3
    if expect_gather:
        assert len({t.untyped_storage().data_ptr() for t in taps}) == 1
        assert [t.storage_offset() for t in taps] == [0, WIDTH, WIDTH * 2]
    if shared is not None:
        final, taps = shared.store((final, taps), rows)
    packed = ns["pack_aux_hidden_states"](taps)
    return record, final, packed, group_events


def same(name, tensor, reference):
    assert tensor.dtype == reference.dtype and tensor.shape == reference.shape, (
        name, tensor.shape, reference.shape, tensor.dtype, reference.dtype)
    assert torch.equal(tensor, reference), (name, float((tensor.float() - reference.float()).abs().max()))


def compare(old, new, rank, rows):
    before, final, taps, baseline_events = old
    after, result, captured, events = new
    assert taps.shape == (rows, 3 * WIDTH)
    same("final", result, final)
    same("packed_taps", captured, taps)
    size = (rows + WORLD - 1) // WORLD
    assert before.keys() == after.keys()
    for key, val in before.items():
        if key.startswith("router_rows"):
            assert val == rows and after[key] == rows, (key, val, after[key])
        elif isinstance(val, tuple):
            for actual, full in zip(after[key], val):
                # Check every physical row including the rank's padded tail.
                padded = torch.nn.functional.pad(full, (0, 0, 0, WORLD * size - rows))
                same(key, actual, padded[rank * size:(rank + 1) * size])
        else:
            same(key, after[key], val)
    assert sum(c[0] == "ar" for c in baseline_events) == LAYERS
    assert sum(c[0] == "ar" for c in events) == 0
    assert sum(c[0] == "rs" and c[2] == WIDTH for c in events) == LAYERS
    assert sum(c[0] == "ag" and c[2] == EXPERTS and c[3] == str(F32) for c in events) == LAYERS * (2 * EXPERTS < WIDTH)
    assert sum(c[0] == "ag" and c[2] == WIDTH and c[3] == str(BF16) for c in events) == LAYERS + 1 + LAYERS * (2 * EXPERTS >= WIDTH)
    assert sum(c[0] == "ag" and c[2] == 3 * WIDTH for c in events) == 1
    assert sum(c[0] == "stream_wait" for c in events) == 2 * LAYERS


def compare_fallback(before, after):
    old, final, taps, events = before
    new, actual, captured, trace = after
    assert trace == events and set(old) == set(new)
    same("fallback final", actual, final)
    same("fallback packed tap", captured, taps)
    for k, val in old.items():
        if isinstance(val, tuple):
            for part, ref in zip(new[k], val):
                same(k, part, ref)
        elif isinstance(val, int):
            assert new[k] == val
        else:
            same(k, new[k], val)


def worker(rank, rendezvous, btree, etree):
    global WIDTH
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=WORLD,
                            timeout=datetime.timedelta(seconds=90))
    try:
        passed = []
        shared = SharedOutputs(btree, 4101)
        for rows in (4095, 4096, 4101):
            embed = torch.randn(rows, WIDTH, generator=torch.Generator().manual_seed(904 + rows)).bfloat16()
            old = run(btree, rank, embed)
            new = run(etree, rank, embed, shared=shared)
            if rows < 4096:
                compare_fallback(old, new)
            else:
                compare(old, new, rank, rows)
            passed.append(rows)
        for split, topology in [(False, "native_group"), (rank != 2, "mixed_group")]:
            compare_fallback(run(btree, rank, embed, split_router=split, fallback=topology),
                             run(etree, rank, embed, split_router=split, fallback=topology))
        fallbacks = ("switch_off", "context_parallel", "upstream_reduction")
        for fallback in fallbacks:
            compare_fallback(old, run(etree, rank, embed, fallback=fallback))
        rejected = []
        for fault in ("router_rank_order", "wrong_tap", "leaked_padding"):
            broken = run(etree, rank, embed, fault)
            try:
                compare(old, broken, rank, rows)
            except AssertionError:
                rejected.append(fault)
            else:
                raise AssertionError(f"fault survived: {fault}")
        # Shape-only break-even falls back to the parent's wide gather.
        WIDTH = 2 * EXPERTS
        rows = 4101
        narrow = torch.randn(rows, WIDTH, generator=torch.Generator().manual_seed(854)).bfloat16()
        compare(run(btree, rank, narrow), run(etree, rank, narrow), rank, rows)
        assert shared.rejected
        rejected.append("mixed_bucket_tensor_in_list_buffer")
        dist.barrier()
        if rank == 0:
            print(json.dumps(dict(ranks=WORLD, shapes=passed, layers=LAYERS, taps=[0, 2, 3],
                                  rejected=rejected, fallback_equivalence=fallbacks, width_break_even_tested=WIDTH, router_modes=["split2", "fp32"], distributed="gloo", qualified="row-layout fixture")))
    finally:
        dist.destroy_process_group()


def admission_code(tree):
    model = next(c for c in ast.parse((tree / MODEL).read_text()).body
                 if isinstance(c, ast.ClassDef) and c.name == "MuseSpark1xModel")
    init = next(f for f in model.body if isinstance(f, ast.FunctionDef) and f.name == "__init__")
    predicate, = [n.value for n in ast.walk(init) if isinstance(n, ast.Assign)
                  and any(isinstance(a, ast.Attribute) and a.attr == "_row_sharded_boundaries" for a in n.targets)]
    return compile(ast.Expression(predicate), str(tree / MODEL), "eval")


def static_guard(tree):
    code = admission_code(tree)
    def check(case, rank=0):
        votes = [case != "all_native" and not (case == "mixed_group" and i == 2) for i in range(WORLD)]
        def gather(vote):
            assert vote == votes[rank]
            return votes
        group = SimpleNamespace(all_gather_object=gather)
        moe = SimpleNamespace(_row_shard_projections=case != "ineligible_projection")
        instance = SimpleNamespace(operator_dtype=torch.float16 if case == "fp16" else BF16,
                                   layers=[SimpleNamespace(is_moe_layer=case != "dense_layer", mlp=moe)])
        envs = SimpleNamespace(SGLANG_ENABLE_MUSE_SPARK_ROW_SHARDED_BOUNDARIES=SimpleNamespace(
            get=lambda: case != "disabled"))
        par = SimpleNamespace(tp_group=group, attn_tp_group=object() if case == "different_group" else group)
        lora = SimpleNamespace(enable_lora=case == "lora_enabled", lora_paths=["fixture"] if case == "lora_paths" else [])
        return eval(code, dict(torch=torch, self=instance, envs=envs, get_parallel=lambda: par,
                               get_lora=lambda: lora, _split_bf16_router_supported=lambda: votes[rank],
                               is_dp_attention_enabled=lambda: case == "dp_attention"))
    assert check("eligible")
    blocked = ["different_group", "lora_enabled", "lora_paths", "fp16", "ineligible_projection",
               "dense_layer", "dp_attention", "disabled", "all_native", "mixed_group"]
    for name in blocked:
        assert not any(check(name, rank) for rank in range(WORLD)), name
    print("STATIC_GUARD_CASES", blocked, flush=True)


def main():
    global WORLD
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("btree", type=Path)
    parser.add_argument("etree", type=Path)
    parser.add_argument("--world", type=int, choices=(4, 8), default=8)
    args = parser.parse_args()
    WORLD = Group.world_size = args.world
    static_guard(args.etree)
    assert not torch.cuda.is_available(), "set CUDA_VISIBLE_DEVICES empty"
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "rendezvous"
        mp.start_processes(worker, (path.as_uri(), args.btree, args.etree),
                           nprocs=WORLD, start_method="fork")


if __name__ == "__main__":
    main()
