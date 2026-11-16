#!/usr/bin/env python3
"""V2G T7 (DECISION_fable.md 3.4), in the release image on the local GPU (tools/image_run.sh gpu): the tree's real
MuseSpark1xMoE forward with the row-sharded projections, captured in a real BreakableCUDAGraphCapture and replayed,
one process acting as rank 3 of 8.

- Loopback group (layernorm_sp's and the model's get_parallel(), the model's all-reduce): this rank's block is its
  own; the 7 peers' blocks come from static buffers the test fills before every run with what the peers would send
  (computed here for all 8 ranks with the same real bf16_gemm_dispatch and stand-in experts). The copies and adds are
  ordinary CUDA ops, so they are captured; the buffers are allocated in the warm-up, outside the graph pool.
- Stand-in experts: rank q's partial = the routes to its 32 of 256 experts, weighted, times an integer per expert;
  at 8,192 tokens and more they run as an eager_on_graph node (as v2e's large-call node), below inline.
- Real pieces: the model's forward / _forward_tp / _forward_experts / _reduce_and_unpool, layernorm_sp's helpers,
  bf16_gemm_dispatch (cuBLAS), the router's side stream, SGLang's BreakableCUDAGraph and eager_on_graph.
- Integer data (sparse +-1 projection weights, inputs in -2..2), so every result is exact and sharded = replicated.
Checks: buckets 4,096 (one segment) and 8,192 (two segments, one break): the capture pass issues 2 gathers and 1
reduce-scatter; 6 replays over 3 input sets in turn equal the replicated reference (and the warm-up eager runs do);
the 3 sets differ. Graph-pool size at 16,384 tokens with the flag on against off: at most 64 MiB more.
Prints CAPTURE_IMAGE <ok>/<n> OK; exit 0 only if all pass.
"""
import argparse
import json
import sys
import types
from pathlib import Path

import torch
from torch import nn

RESULTS = []
W, R, HIDDEN, EH, N_EXP, TOP_K = 8, 3, 8192, 4096, 256, 8
MIB = 1 << 20


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), str(detail)[:700]))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{str(detail)[:400]}]" if detail != "" else ""), flush=True)


class Loopback:
    """Rank R of W; peers' contributions from static buffers, filled by the test (fill()) before each run."""

    def __init__(self):
        self.world_size, self.rank_in_group, self.ca_comm = W, R, None
        self.peers = {}  # (kind, index) -> static buffer
        self.calls = {"all_gather": 0, "reduce_scatter": 0, "all_reduce": 0}
        self.order = []

    def begin(self):
        self.idx = {"all_gather": 0, "reduce_scatter": 0, "all_reduce": 0}

    def _buf(self, kind, shape, like):
        key = (kind, self.idx[kind])
        self.idx[kind] += 1
        self.calls[kind] += 1
        if key not in self.peers:
            assert not torch.cuda.is_current_stream_capturing(), "peer buffers are made in the warm-up"
            self.peers[key] = torch.zeros(shape, dtype=like.dtype, device=like.device)
        return key, self.peers[key]

    def all_gather_into_tensor(self, output, input_):
        c = input_.shape[0]
        key, peer = self._buf("all_gather", (W, c, *input_.shape[1:]), input_)
        self.order.append(key)
        view = output.view(W, c, *input_.shape[1:])
        for q in range(W):
            view[q].copy_(input_ if q == R else peer[q])

    def reduce_scatter_tensor(self, output, input_):
        c = output.shape[0]
        key, peer = self._buf("reduce_scatter", output.shape, input_)
        self.order.append(key)
        torch.add(input_.view(W, c, *output.shape[1:])[R], peer, out=output)

    def all_reduce(self, input_):
        key, peer = self._buf("all_reduce", input_.shape, input_)
        self.order.append(key)
        return input_ + peer


class Gate(nn.Module):
    def forward(self, router_input):
        return router_input[:, :N_EXP].float()


def route(_, logits, top_k, renorm, *, want_packed=False):
    key = logits * 512 + torch.arange(logits.shape[1], device=logits.device, dtype=torch.float32)
    ids = key.topk(top_k, dim=1).indices.to(torch.int32)
    scores = (torch.arange(top_k, device=logits.device, dtype=torch.float32) % 3 + 1).expand(logits.shape[0], top_k)
    return scores.contiguous(), ids, None


def partial(rank, x, scores, ids):
    per = N_EXP // W
    mine = (ids >= rank * per) & (ids < (rank + 1) * per)
    coef = (((ids.to(torch.int64) % 3) - 1).float() * scores * mine.float()).sum(1, keepdim=True)
    return (x.float() * coef).to(torch.bfloat16)


def make_experts(eager_on_graph):
    class Experts(nn.Module):
        def __init__(self, rank):
            super().__init__()
            self.rank, self.post_expert_norm = rank, nn.Identity()

        def _stub(self, x, scores, ids, out):
            out.zero_()

        def _impl(self, x, scores, ids, out):
            out.copy_(partial(self.rank, x, scores, ids))

        _node = eager_on_graph(capture_stub=_stub)(_impl)

        def forward(self, x, scores, ids, post_expert_norm, *, packed_topk_ids=None, ar_workspace=None, **kw):
            if x.shape[0] >= 8192:
                out = torch.empty_like(x)
                self._node(x, scores, ids, out)
                return out
            return partial(self.rank, x, scores, ids)

    return Experts


def make_moe(ms, experts_cls, wpre, wpost, *, flag):
    m = ms.MuseSpark1xMoE.__new__(ms.MuseSpark1xMoE)
    nn.Module.__init__(m)
    m.tp_size, m.moe_tp_size, m.finalize_ar_workspace, m.side_stream = W, 1, None, None
    m.router_in_fp32, m.nvfp4_checkpoint, m.pre_expert_norm = False, False, None
    m.pre_expert_proj = types.SimpleNamespace(weight=wpre)
    m.post_expert_proj = types.SimpleNamespace(weight=wpost)
    m.gate, m.experts = Gate(), experts_cls(R)
    m.expert_hidden_size, m.top_k, m.layer_idx = EH, TOP_K, 0
    m._routing_op = lambda: route
    m._row_shard_projections = flag
    return m


def sparse(rows, cols, gen, dev):
    w = torch.zeros((rows, cols), dtype=torch.bfloat16, device=dev)
    j = torch.rand((rows, cols), generator=gen, device=dev).argsort(1)[:, :2]
    w.scatter_(1, j[:, :1], 1.0)
    w.scatter_(1, j[:, 1:], -1.0)
    return w


def peers_and_reference(gemm, x, wpre, wpost, *, flag):
    """What the 7 peers send, per collective in call order, and the replicated result (all exact)."""
    t = x.shape[0]
    c = -(-t // W)
    xp = torch.nn.functional.pad(x, (0, 0, 0, c * W - t))
    if flag:
        pooled = [gemm(xp[q * c:(q + 1) * c], wpre, None) for q in range(W)]
        expert_input = torch.cat(pooled)[:t]
    else:
        expert_input = gemm(x, wpre, None)
    scores, ids, _ = route(None, x[:, :N_EXP].float(), TOP_K, True)
    parts = [partial(q, expert_input, scores, ids) for q in range(W)]
    total = parts[0]
    for p in parts[1:]:
        total = total + p
    ref = gemm(total, wpost, None)
    if not flag:
        others = torch.zeros_like(total)
        for q in range(W):
            if q != R:
                others = others + parts[q]
        return {("all_reduce", 0): others}, ref
    tp = torch.nn.functional.pad(total, (0, 0, 0, c * W - t))
    unpooled = [gemm(tp[q * c:(q + 1) * c], wpost, None) for q in range(W)]
    rs = torch.zeros((c, EH), dtype=torch.bfloat16, device=x.device)
    for q in range(W):
        if q != R:
            rs = rs + torch.nn.functional.pad(parts[q], (0, 0, 0, c * W - t))[R * c:(R + 1) * c]
    return {("all_gather", 0): torch.stack(pooled), ("reduce_scatter", 0): rs,
            ("all_gather", 1): torch.stack(unpooled)}, ref


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import sglang.srt.models.muse_spark as ms
    from sglang.srt.layers import layernorm_sp
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
        BreakableCUDAGraph,
        BreakableCUDAGraphCapture,
        eager_on_graph,
        enable_breakable_cuda_graph,
    )

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    gen = torch.Generator(device=dev).manual_seed(77)
    wpre, wpost = sparse(EH, HIDDEN, gen, dev), sparse(HIDDEN, EH, gen, dev)
    group = Loopback()
    par = types.SimpleNamespace(tp_group=group, attn_dp_size=1)
    saved = {k: getattr(ms, k) for k in ("get_parallel", "get_forward", "tensor_model_parallel_all_reduce",
                                          "is_dp_attention_enabled", "get_global_experts_capturer", "gemm_ag_supported")}
    saved_ln = layernorm_sp.get_parallel
    ms.get_parallel, layernorm_sp.get_parallel = (lambda: par), (lambda: par)
    ms.get_forward = lambda: types.SimpleNamespace(sp_active=False)
    ms.tensor_model_parallel_all_reduce = group.all_reduce
    ms.is_dp_attention_enabled, ms.get_global_experts_capturer = (lambda: False), (lambda: None)
    ms.gemm_ag_supported = lambda *args, **kw: False
    experts_cls = make_experts(eager_on_graph)
    fb = types.SimpleNamespace(forward_mode=ForwardMode.EXTEND)
    rec = {"device": torch.cuda.get_device_name(dev)}
    mm = torch.backends.cuda.matmul
    policy = lambda: (mm.allow_bf16_reduced_precision_reduction, mm.allow_bf16_reduced_precision_reduction_split_k)  # noqa: E731
    default_flag = policy()  # V2G-R1: both fields
    try:
        with enable_breakable_cuda_graph():
            def run_bucket(t):  # V2G: a defect that raises fails the bucket's checks (it must print its lines)
                m = make_moe(ms, experts_cls, wpre, wpost, flag=True)
                group.peers.clear()  # this bucket's peer buffers
                sets = [torch.randint(-2, 3, (t, HIDDEN), generator=gen, device=dev).to(torch.bfloat16) for _ in range(3)]
                x_in = sets[0].clone()

                def load(k):
                    x_in.copy_(sets[k])
                    want, ref = peers_and_reference(bf16_gemm_dispatch, sets[k], wpre, wpost, flag=True)
                    for key, val in want.items():
                        group.peers[key].copy_(val)
                    return ref

                refs, eager_ok = [], []
                for k in range(3):
                    group.begin()
                    if k == 0:  # first warm-up: the loopback makes its peer buffers, then they get the peers' data
                        m.forward(x_in, None, fb)
                    ref = load(k)
                    group.begin()
                    out = m.forward(x_in, None, fb)
                    torch.cuda.synchronize()
                    eager_ok.append(torch.equal(out, ref))
                    refs.append(ref)
                calls0 = dict(group.calls)
                g = BreakableCUDAGraph()
                pool, stream, barriers = torch.cuda.graph_pool_handle(), torch.cuda.Stream(), []
                load(0)
                group.begin()
                with BreakableCUDAGraphCapture(cuda_graph=g, pool=pool, stream=stream,
                                               barrier_fn=lambda: barriers.append(1)):
                    out = m.forward(x_in, None, fb)
                torch.cuda.synchronize()
                cap = {k: group.calls[k] - calls0[k] for k in calls0}
                same = []
                for k in (0, 1, 2, 0, 1, 2):
                    load(k)
                    g.replay()
                    torch.cuda.synchronize()
                    same.append(torch.equal(out, refs[k]))
                segs, breaks = len(g._segments), len(g._break_fns)
                flag_default = policy() == default_flag  # V2G-T3, V2G-R1
                want_segs, want_breaks = (1, 0) if t < 8192 else (2, 1)
                check(f"T7 bucket {t}: a real BreakableCUDAGraphCapture of the row-sharded MoE forward: {segs} segment(s), "
                      f"{breaks} break(s); the capture pass issued 2 gathers and 1 reduce-scatter, no all-reduce",
                      (segs, breaks) == (want_segs, want_breaks) and cap == {"all_gather": 2, "reduce_scatter": 1,
                                                                            "all_reduce": 0} and t in ms.MuseSpark1xMoE._row_shard_sizes,
                      {"segments": segs, "breaks": breaks, "capture_calls": cap})
                check(f"T7 bucket {t}: 6 replays over 3 input sets in turn equal the replicated reference bit for bit, as "
                      "the 3 warm-up eager runs do; the sets give different outputs",
                      all(same) and all(eager_ok) and not torch.equal(refs[0], refs[1]) and not torch.equal(refs[1], refs[2])
                      and flag_default, {"replays": same, "eager": eager_ok, "flag_at_default": flag_default})
                del g, out, sets, refs

            for t in (4096, 8192):
                try:
                    run_bucket(t)
                except Exception as exc:  # noqa: BLE001 - reported as failed checks; the next bucket still runs
                    import traceback

                    traceback.print_exc()
                    err = f"{type(exc).__name__}: {exc}"[:200]
                    check(f"T7 bucket {t}: a real BreakableCUDAGraphCapture of the row-sharded MoE forward ran to its end", False, err)
                    check(f"T7 bucket {t}: 6 replays over 3 input sets in turn equal the replicated reference (not reached)", False, err)
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

            # graph-pool size at 16,384 tokens, flag on against off
            t = 16384
            x = torch.randint(-2, 3, (t, HIDDEN), generator=gen, device=dev).to(torch.bfloat16)
            pools = {}
            for flag in (False, True):
                m = make_moe(ms, experts_cls, wpre, wpost, flag=flag)
                group.peers.clear()
                group.begin()
                m.forward(x, None, fb)  # warm-up: peer buffers outside the pool
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                before = torch.cuda.memory_reserved(dev)
                g = BreakableCUDAGraph()
                group.begin()
                with BreakableCUDAGraphCapture(cuda_graph=g, pool=torch.cuda.graph_pool_handle(), stream=torch.cuda.Stream(),
                                               barrier_fn=lambda: None):
                    out = m.forward(x, None, fb)
                torch.cuda.synchronize()
                pools[flag] = torch.cuda.memory_reserved(dev) - before
                del g, out
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            rec["pool_bytes"] = {"off": pools[False], "on": pools[True]}
            check(f"T7 graph pool at 16,384 tokens: {pools[True] / MIB:.0f} MiB with the row-sharded projections against "
                  f"{pools[False] / MIB:.0f} MiB with stock's path (growth at most 64 MiB)",
                  pools[True] - pools[False] <= 64 * MIB, rec["pool_bytes"])
    finally:
        for k, v in saved.items():
            setattr(ms, k, v)
        layernorm_sp.get_parallel = saved_ln
    n_ok = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"CAPTURE_IMAGE {n_ok}/{len(RESULTS)} OK  {rec['device']}")
    rec["results"] = RESULTS
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
