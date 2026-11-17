#!/usr/bin/env python3
"""V2G T2 (DECISION_fable.md 3.4), in the release image on CPU (tools/image_run.sh cpu): the tree's real
MuseSpark1xMoE.forward / _forward_tp / _forward_experts / _reduce_and_unpool on 8 lockstep ranks (8 threads, a barrier),
with stand-ins only where the experts, the router and the GEMM would need a GPU:
  - group stand-in (layernorm_sp's and the model's get_parallel(), the model's tensor_model_parallel_all_reduce):
    world_size, rank_in_group, ca_comm None, all_gather_into_tensor, reduce_scatter_tensor, all-reduce; calls counted;
  - experts stand-in: rank r returns its partial, the routes of tokens to its 4 of 32 experts, weighted, times an
    integer per expert; router: integer logits from the full hidden states, top-4; GEMM: exact (FP64, then BF16).
Every value is a small integer, so sharded and replicated results must be bit-identical (C5).
Checks:
  - T = 4096, 4100, 8704 (EXTEND): with the projections row-sharded (the flag on) every rank returns the same [T, 8192],
    equal bit for bit to the stock path (flag off: all-reduce, replicated unpooler) and to the direct formula; the
    sharded run issues 2 gathers and 1 reduce-scatter and no all-reduce, the stock run 1 all-reduce and none of them;
  - T = 4095 EXTEND and T = 4096 DECODE take the stock path with the flag on;
  - the gate's truth table: modes EXTEND, DECODE, TARGET_VERIFY, MIXED, DRAFT_EXTEND_V2, no batch x T 4095 / 4096 x
    flag x sp_active x dtype x compiling; the __init__ flag (evaluated from its source) over switch x TP 1 / 8 x expert
    TP x pooler x CPU; the switch's default and SGLANG_ENABLE_MUSE_SPARK_ROW_SHARDED_PROJ=0;
  - the [row-shard] startup line: on (layers, TP, the sizes taken), off (TP1), off (switch), off (no MoE layer).
Prints FORWARD_TP_IMAGE <ok>/<n> OK; writes --out; exit 0 only if all pass.
"""
import argparse
import ast
import inspect
import itertools
import json
import logging
import os
import sys
import textwrap
import threading
import types
from pathlib import Path

import torch
from torch import nn

RESULTS = []
W, HIDDEN, EH, N_EXP, TOP_K = 8, 64, 32, 32, 4


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), str(detail)[:600]))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{str(detail)[:300]}]" if detail != "" else ""), flush=True)


class Lockstep:
    def __init__(self, w):
        self.w, self.barrier, self.slots = w, threading.Barrier(w), [None] * w
        self.calls = {"all_gather": 0, "reduce_scatter": 0, "all_reduce": 0}
        self.lock = threading.Lock()

    def count(self, kind, rank):
        if rank == 0:
            with self.lock:
                self.calls[kind] += 1

    def exchange(self, rank, t):
        self.slots[rank] = t.clone()
        self.barrier.wait()
        got = list(self.slots)
        self.barrier.wait()
        return got


class RankGroup:
    def __init__(self, ls, rank):
        self.ls, self.world_size, self.rank_in_group, self.ca_comm = ls, ls.w, rank, None

    def all_gather_into_tensor(self, output, input_):
        assert output.shape[0] == self.world_size * input_.shape[0] and output.dtype == input_.dtype
        self.ls.count("all_gather", self.rank_in_group)
        output.copy_(torch.cat(self.ls.exchange(self.rank_in_group, input_)))

    def reduce_scatter_tensor(self, output, input_):
        assert input_.shape[0] == self.world_size * output.shape[0] and output.dtype == input_.dtype
        self.ls.count("reduce_scatter", self.rank_in_group)
        parts = self.ls.exchange(self.rank_in_group, input_)
        c, r = output.shape[0], self.rank_in_group
        output.copy_(sum(p[r * c:(r + 1) * c].double() for p in parts).to(output.dtype))

    def all_reduce(self, input_):
        self.ls.count("all_reduce", self.rank_in_group)
        parts = self.ls.exchange(self.rank_in_group, input_)
        return sum(p.double() for p in parts).to(input_.dtype)


LOCAL = threading.local()


class Experts(nn.Module):
    def __init__(self, rank):
        super().__init__()
        self.rank, self.post_expert_norm = rank, nn.Identity()

    def forward(self, x, scores, ids, post_expert_norm, *, packed_topk_ids=None, ar_workspace=None, **kw):
        per = N_EXP // W
        mine = (ids >= self.rank * per) & (ids < (self.rank + 1) * per)
        coef = ((ids.to(torch.int64) % 3) - 1).double() * scores.double() * mine.double()
        return (x.double() * coef.sum(1, keepdim=True)).to(torch.bfloat16)


class Gate(nn.Module):
    def forward(self, router_input):
        return router_input[:, :N_EXP].float()


def route(_, logits, top_k, renorm, *, want_packed=False):
    key = logits.double() * 4096 + torch.arange(logits.shape[1], dtype=torch.float64)
    ids = key.topk(top_k, dim=1).indices.to(torch.int32)
    scores = (torch.arange(top_k, dtype=torch.float32) % 3 + 1).expand(logits.shape[0], top_k).contiguous()
    return scores, ids, None


def exact_gemm(x, w, bias):
    assert bias is None
    return (x.double() @ w.double().T).to(torch.bfloat16)


def make_moe(ms, rank, wpre, wpost, *, flag):
    m = ms.MuseSpark1xMoE.__new__(ms.MuseSpark1xMoE)
    nn.Module.__init__(m)
    m.tp_size, m.moe_tp_size, m.finalize_ar_workspace = W, 1, None
    m.router_in_fp32, m.nvfp4_checkpoint, m.pre_expert_norm = False, False, None
    m.pre_expert_proj = types.SimpleNamespace(weight=wpre)
    m.post_expert_proj = types.SimpleNamespace(weight=wpost)
    m.gate, m.experts = Gate(), Experts(rank)
    m.expert_hidden_size, m.top_k, m.layer_idx = EH, TOP_K, 0
    m._routing_op = lambda: route
    m._row_shard_projections = flag
    return m


def direct(x, wpre, wpost):
    pooled = exact_gemm(x, wpre, None)
    scores, ids, _ = route(None, x[:, :N_EXP].float(), TOP_K, True)
    coef = (((ids.to(torch.int64) % 3) - 1).double() * scores.double()).sum(1, keepdim=True)
    return exact_gemm((pooled.double() * coef).to(torch.bfloat16), wpost, None)


def run_ranks(ms, x, mode, *, flag, wpre, wpost):
    ls = Lockstep(W)
    out, errs = [None] * W, []
    fb = types.SimpleNamespace(forward_mode=mode)

    def rank(r):
        try:
            LOCAL.group, LOCAL.sp = RankGroup(ls, r), False
            m = make_moe(ms, r, wpre, wpost, flag=flag)
            out[r] = m.forward(x.clone(), None, fb)
        except Exception as exc:  # noqa: BLE001 - a defect that raises is a failed case
            errs.append(f"rank {r}: {type(exc).__name__}: {exc}"[:240])
            ls.barrier.abort()

    threads = [threading.Thread(target=rank, args=(r,)) for r in range(W)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return out, ls.calls, errs


def weights(gen):
    def sparse(rows, cols):
        w = torch.zeros((rows, cols), dtype=torch.float64)
        for i in range(rows):
            j = torch.randperm(cols, generator=gen)[:2]
            w[i, j] = torch.tensor([1.0, -1.0], dtype=torch.float64)
        return w.to(torch.bfloat16)
    return sparse(EH, HIDDEN), sparse(HIDDEN, EH)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    import sglang.srt.models.muse_spark as ms
    from sglang.srt.environ import envs
    from sglang.srt.layers import layernorm_sp
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    fwd = lambda: types.SimpleNamespace(sp_active=getattr(LOCAL, "sp", False))  # noqa: E731
    par = lambda: types.SimpleNamespace(tp_group=LOCAL.group, attn_dp_size=1)  # noqa: E731
    saved = {k: getattr(ms, k) for k in ("get_parallel", "get_forward", "bf16_gemm_dispatch", "tensor_model_parallel_all_reduce",
                                          "is_dp_attention_enabled", "get_global_experts_capturer", "gemm_ag_supported")}
    saved_ln, saved_cap = layernorm_sp.get_parallel, torch.cuda.get_device_capability
    ms.get_parallel, ms.get_forward, ms.bf16_gemm_dispatch = par, fwd, exact_gemm
    ms.tensor_model_parallel_all_reduce = lambda t: LOCAL.group.all_reduce(t)
    ms.is_dp_attention_enabled, ms.get_global_experts_capturer = (lambda: False), (lambda: None)
    ms.gemm_ag_supported = lambda *args, **kw: False
    layernorm_sp.get_parallel = par
    torch.cuda.get_device_capability = lambda *args, **kw: (9, 0)
    try:
        gen = torch.Generator().manual_seed(42)
        wpre, wpost = weights(gen)
        for t in (4096, 4100, 8704):
            x = torch.randint(-2, 3, (t, HIDDEN), generator=gen).to(torch.bfloat16)
            want = direct(x, wpre, wpost)
            on, c_on, e_on = run_ranks(ms, x, ForwardMode.EXTEND, flag=True, wpre=wpre, wpost=wpost)
            off, c_off, e_off = run_ranks(ms, x, ForwardMode.EXTEND, flag=False, wpre=wpre, wpost=wpost)
            ok = not e_on and not e_off and all(o.shape == (t, HIDDEN) and torch.equal(o, want) for o in on) \
                and all(torch.equal(o, want) for o in off)
            check(f"T2 T = {t} EXTEND, 8 ranks: row-sharded = stock path = the direct formula bit for bit on every rank, "
                  f"[T, {HIDDEN}] returned; sharded calls {c_on}, stock calls {c_off}",
                  ok and c_on == {"all_gather": 2, "reduce_scatter": 1, "all_reduce": 0}
                  and c_off == {"all_gather": 0, "reduce_scatter": 0, "all_reduce": 1},
                  {"errors": (e_on + e_off)[:2], "on": c_on, "off": c_off})
        for t, mode in ((4095, ForwardMode.EXTEND), (4096, ForwardMode.DECODE)):
            x = torch.randint(-2, 3, (t, HIDDEN), generator=gen).to(torch.bfloat16)
            out, calls, errs = run_ranks(ms, x, mode, flag=True, wpre=wpre, wpost=wpost)
            check(f"T2 T = {t} {mode.name} with the flag on takes the stock path (1 all-reduce, no gather), same result",
                  not errs and calls == {"all_gather": 0, "reduce_scatter": 0, "all_reduce": 1}
                  and all(torch.equal(o, direct(x, wpre, wpost)) for o in out), {"calls": calls, "errors": errs[:1]})

        # the gate's truth table
        m = make_moe(ms, 0, wpre, wpost, flag=True)
        modes = [ForwardMode.EXTEND, ForwardMode.DECODE, ForwardMode.TARGET_VERIFY, ForwardMode.MIXED,
                 ForwardMode.DRAFT_EXTEND_V2, None]
        bad, n = [], 0
        saved_comp = torch.compiler.is_compiling
        try:
            for mode, t, flag, sp, dt, comp in itertools.product(modes, (4095, 4096), (True, False), (False, True),
                                                                   (torch.bfloat16, torch.float16), (False, True)):
                m._row_shard_projections = flag
                LOCAL.sp = sp
                torch.compiler.is_compiling = (lambda: True) if comp else saved_comp
                fb = None if mode is None else types.SimpleNamespace(forward_mode=mode)
                got = m._runs_row_sharded(torch.empty((t, 4), dtype=dt), fb)
                want = flag and mode == ForwardMode.EXTEND and t >= 4096 and dt == torch.bfloat16 and not sp and not comp
                n += 1
                if bool(got) != want:
                    bad.append((getattr(mode, "name", None), t, flag, sp, str(dt), comp, got))
        finally:
            torch.compiler.is_compiling = saved_comp
            LOCAL.sp = False
        check(f"T2 the gate's truth table ({n} cases: 6 modes x T 4095 / 4096 x flag x sp_active x dtype x compiling): "
              "on exactly for EXTEND, T >= 4096, BF16, flag on, no SP, not compiling", not bad and n == 192, bad[:4])

        src = textwrap.dedent(inspect.getsource(ms.MuseSpark1xMoE.__init__))
        stmt = next(s for s in ast.walk(ast.parse(src)) if isinstance(s, ast.Assign)
                    and any(isinstance(t, ast.Attribute) and t.attr == "_row_shard_projections" for t in s.targets))
        code = compile(ast.Module(body=[stmt], type_ignores=[]), "flag", "exec")
        bad, n = [], 0
        for switch, tp, moe_tp, pooler, cpu in itertools.product((True, False), (1, 8), (1, 2), (True, False), (False, True)):
            env = types.SimpleNamespace(SGLANG_ENABLE_MUSE_SPARK_ROW_SHARDED_PROJ=types.SimpleNamespace(get=lambda s=switch: s))
            self_ = types.SimpleNamespace(tp_size=tp, moe_tp_size=moe_tp, pre_expert_proj=object() if pooler else None)
            exec(code, {"envs": env, "_is_cpu": cpu, "self": self_})
            want = switch and not cpu and pooler and tp > 1 and moe_tp == 1
            n += 1
            if bool(self_._row_shard_projections) != want:
                bad.append((switch, tp, moe_tp, pooler, cpu))
        check(f"T2 the __init__ flag (its statement from the source) over switch x TP x expert TP x pooler x CPU ({n} "
              "cases): on exactly with the switch, not CPU, a pooler, TP > 1 and expert TP 1", not bad and n == 32, bad[:4])
        name = "SGLANG_ENABLE_MUSE_SPARK_ROW_SHARDED_PROJ"
        prev = os.environ.pop(name, None)
        default = envs.SGLANG_ENABLE_MUSE_SPARK_ROW_SHARDED_PROJ.get()
        os.environ[name] = "0"
        zero = envs.SGLANG_ENABLE_MUSE_SPARK_ROW_SHARDED_PROJ.get()
        os.environ.pop(name)
        if prev is not None:
            os.environ[name] = prev
        check("T2 the switch defaults to on and SGLANG_ENABLE_MUSE_SPARK_ROW_SHARDED_PROJ=0 turns it off",
              default is True and zero is False, {"default": default, "zero": zero})

        # V2G-T3 (DECISION_fable_t3.md 6): _row_shard_gemm with a stub dispatch
        mm = torch.backends.cuda.matmul
        seen, prev_flag = [], mm.allow_bf16_reduced_precision_reduction

        def stub(x, w, bias):
            seen.append(mm.allow_bf16_reduced_precision_reduction)
            return x

        def boom(x, w, bias):
            seen.append(mm.allow_bf16_reduced_precision_reduction)
            raise RuntimeError("planted")

        raised = False
        try:
            mm.allow_bf16_reduced_precision_reduction = True
            ms.bf16_gemm_dispatch = stub
            ms._row_shard_gemm(torch.ones(2, 2), torch.ones(2, 2))
            after_return = mm.allow_bf16_reduced_precision_reduction
            ms.bf16_gemm_dispatch = boom
            try:
                ms._row_shard_gemm(torch.ones(2, 2), torch.ones(2, 2))
            except RuntimeError:
                raised = True
            after_raise = mm.allow_bf16_reduced_precision_reduction
            mm.allow_bf16_reduced_precision_reduction = False
            ms.bf16_gemm_dispatch = stub
            ms._row_shard_gemm(torch.ones(2, 2), torch.ones(2, 2))
            after_false = mm.allow_bf16_reduced_precision_reduction
        finally:
            mm.allow_bf16_reduced_precision_reduction = prev_flag
            ms.bf16_gemm_dispatch = exact_gemm
        check("T2 _row_shard_gemm: the dispatch sees the reduced-precision flag False; the flag is restored after a "
              "return and after an exception; a previous False stays False",
              seen == [False, False, False] and after_return is True and raised and after_raise is True
              and after_false is False, {"seen": seen, "after_return": after_return, "raised": raised,
                                         "after_raise": after_raise, "after_false": after_false})

        # V2G-R1 (REVIEW_sol.md F1): PyTorch's BF16 policy has two fields, (reduced precision, split-K). For each
        # policy the pinned PyTorch accepts, the helper must run the GEMM with (False, the caller's split-K) and
        # restore the policy exactly, after a return and after an exception. (True, False) is refused by PyTorch
        # itself ("allow_splitk=False is not supported when reduced precision reductions are enabled").
        def policy():
            return (mm.allow_bf16_reduced_precision_reduction, mm.allow_bf16_reduced_precision_reduction_split_k)

        inside, bad = [], []
        try:
            for start in ((False, False), (True, True), (False, True)):
                for dispatch in ("return", "raise"):
                    mm.allow_bf16_reduced_precision_reduction = start

                    def probe(x, w, bias, kind=dispatch):
                        inside.append(policy())
                        if kind == "raise":
                            raise RuntimeError("planted")
                        return x

                    ms.bf16_gemm_dispatch = probe
                    try:
                        ms._row_shard_gemm(torch.ones(2, 2), torch.ones(2, 2))
                    except RuntimeError:
                        pass
                    if inside[-1] != (False, start[1]) or policy() != start:
                        bad.append({"start": start, "dispatch": dispatch, "inside": inside[-1], "after": policy()})
        finally:
            mm.allow_bf16_reduced_precision_reduction = (prev_flag, True)
            ms.bf16_gemm_dispatch = exact_gemm
        refused = False
        try:
            mm.allow_bf16_reduced_precision_reduction = (True, False)
        except RuntimeError:
            refused = True
        finally:
            mm.allow_bf16_reduced_precision_reduction = (prev_flag, True)
        check("T2 _row_shard_gemm keeps both policy fields: for (False, False), (True, True) and (False, True) the GEMM "
              "runs with (False, the caller's split-K) and the policy is restored exactly after a return and after an "
              "exception (REVIEW_sol.md F1); PyTorch refuses (True, False)", not bad and len(inside) == 6 and refused,
              {"bad": bad[:3], "true_false_refused": refused})

        # the startup line
        lines = []
        h = logging.Handler()
        h.emit = lambda rec: lines.append(rec.getMessage())
        lg = logging.getLogger(ms.__name__)
        lg.addHandler(h)
        lg.setLevel(logging.INFO)
        saved_sizes = set(ms.MuseSpark1xMoE._row_shard_sizes)
        try:
            def model(flags, tp=W):
                mdl = ms.MuseSparkTextForCausalLM.__new__(ms.MuseSparkTextForCausalLM)
                nn.Module.__init__(mdl)
                for i, f in enumerate(flags):
                    layer = make_moe(ms, 0, wpre, wpost, flag=f)
                    layer.tp_size = tp
                    mdl.add_module(f"moe{i}", layer)
                return mdl

            ms.MuseSpark1xMoE._row_shard_sizes.clear()
            ms.MuseSpark1xMoE._row_shard_sizes.update(range(4096, 16385, 512))
            model([True] * 60)._log_row_shard_summary()
            ms.MuseSpark1xMoE._row_shard_sizes.clear()
            model([False] * 2, tp=1)._log_row_shard_summary()
            os.environ[name] = "0"
            model([False] * 2)._log_row_shard_summary()
            os.environ.pop(name)
            model([])._log_row_shard_summary()
        finally:
            os.environ.pop(name, None)
            if prev is not None:
                os.environ[name] = prev
            ms.MuseSpark1xMoE._row_shard_sizes.clear()
            ms.MuseSpark1xMoE._row_shard_sizes.update(saved_sizes)
            lg.removeHandler(h)
        head = "[row-shard] MoE pooler and unpooler on token-row shards for prefill passes of 4096 tokens or more: "
        want = [head + "on (60 layers, TP8, taken at 25 sizes from 4096 to 16384 tokens)", head + "off (TP1)",
                head + "off (SGLANG_ENABLE_MUSE_SPARK_ROW_SHARDED_PROJ=0)", head + "off (no MoE layer)"]
        check("T2 the [row-shard] startup line: on (60 layers, TP8, 25 sizes 4096-16384), off (TP1), off (the switch), "
              "off (no MoE layer)", lines == want, lines)
    finally:
        for k, v in saved.items():
            setattr(ms, k, v)
        layernorm_sp.get_parallel, torch.cuda.get_device_capability = saved_ln, saved_cap
    n_ok = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"FORWARD_TP_IMAGE {n_ok}/{len(RESULTS)} OK")
    Path(a.out).write_text(json.dumps({"results": RESULTS}, indent=1) + "\n")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
