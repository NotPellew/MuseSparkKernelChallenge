#!/usr/bin/env python3
"""V2G T1 (DECISION_fable.md 3.4): the backported row helpers of the tree's layers/layernorm_sp.py under a W-rank
lockstep stand-in group (W threads and a barrier), CPU only.

  .venv-judge/bin/python -I -B serving/m0e_v2g_20261116/tests/rows_cpu.py --tree <v2g tree> [--out FILE]

The three helpers (and _group_size_rank) are taken from the tree's file by AST, exactly as written, and run with torch,
torch.distributed, the tree's own ceil_align (utils/common.py, also by AST) and a stand-in get_parallel. The group
stand-in has world_size, rank_in_group, all_gather_into_tensor and reduce_scatter_tensor (shape-checked as NCCL is).
Fresh buffers are NaN-poisoned (Tensor.new_empty patched). For W in {2, 4, 8} and T in {8, 4096 .. 4103, 8704, 16384}
(every residue mod W), with integer-valued tensors (exact in BF16):
  - pooler pipeline: shard -> f (an exact row-wise op) -> all_gather(total_rows=T) equals f(x) on every rank;
  - unpooler pipeline: per-rank partials -> reduce_scatter -> g -> all_gather(total_rows=T) equals g(sum of partials);
  - shard rows are x's rows r*c .. r*c+c-1 of the zero-padded x (padding rows zero: I6); outputs hold no NaN.
Planted defects must fail (each on at least one case): the group's gather in rotated rank order, a reduce-scatter
without the sum, the gather without the trim, an off-by-one shard, the padding on the wrong side.
Prints ROWS_CPU <ok>/<n> OK; exit 0 only if all pass.
"""
import argparse
import ast
import json
import sys
import threading
import types
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist

LN = "python/sglang/srt/layers/layernorm_sp.py"
HELPERS = ("_group_size_rank", "shard_token_rows", "all_gather_token_rows", "reduce_scatter_token_rows")
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), str(detail)[:600]))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{str(detail)[:300]}]" if detail != "" else ""), flush=True)


def function_sources(path: Path, names) -> dict:
    text = path.read_text()
    tree = ast.parse(text)
    out = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            out[node.name] = ast.get_source_segment(text, node)
    return out


class Lockstep:
    """W ranks in W threads: each collective deposits its input, waits for all, then reads."""

    def __init__(self, w: int, *, rotate=False, no_sum=False):
        self.w, self.rotate, self.no_sum = w, rotate, no_sum
        self.barrier = threading.Barrier(w)
        self.slots = [None] * w


class RankGroup:
    def __init__(self, ls: Lockstep, rank: int):
        self.ls, self.world_size, self.rank_in_group = ls, ls.w, rank

    def all_gather_into_tensor(self, output, input_):
        ls = self.ls
        assert output.shape[0] == ls.w * input_.shape[0] and output.shape[1:] == input_.shape[1:]
        assert output.dtype == input_.dtype and input_.is_contiguous() and output.is_contiguous()
        ls.slots[self.rank_in_group] = input_.clone()
        ls.barrier.wait()
        order = list(range(ls.w))
        if ls.rotate:
            order = order[1:] + order[:1]
        output.copy_(torch.cat([ls.slots[q] for q in order]))
        ls.barrier.wait()

    def reduce_scatter_tensor(self, output, input_):
        ls = self.ls
        assert input_.shape[0] == ls.w * output.shape[0] and output.shape[1:] == input_.shape[1:]
        assert output.dtype == input_.dtype and input_.is_contiguous() and output.is_contiguous()
        ls.slots[self.rank_in_group] = input_.clone()
        ls.barrier.wait()
        c = output.shape[0]
        r = self.rank_in_group
        if ls.no_sum:
            part = ls.slots[r][r * c:(r + 1) * c]
        else:
            part = sum(ls.slots[q][r * c:(r + 1) * c].float() for q in range(ls.w)).to(output.dtype)
        output.copy_(part)
        ls.barrier.wait()


def make_helpers(tree: Path, mutate=None) -> types.SimpleNamespace:
    src = function_sources(tree / LN, HELPERS)
    ceil = function_sources(tree / "python/sglang/srt/utils/common.py", ("ceil_div", "ceil_align"))
    local = threading.local()
    ns = {"torch": torch, "dist": dist, "Optional": Optional, "get_parallel": lambda: types.SimpleNamespace(tp_group=local.group)}
    for name in ("ceil_div", "ceil_align"):
        exec(compile(ceil[name], "common.py", "exec"), ns)
    for name in HELPERS:
        text = src[name]
        if mutate and mutate[0] == name:
            assert text.count(mutate[1]) == 1, (name, mutate[1])
            text = text.replace(mutate[1], mutate[2])
        exec(compile("from __future__ import annotations\n" + text, LN, "exec"), ns)
    ns["_local"] = local
    return types.SimpleNamespace(**{k: ns[k] for k in HELPERS + ("_local",)})


def f_pool(x):  # an exact row-wise op standing in for the pooler GEMM (small integers stay exact in BF16)
    return (x[:, : x.shape[1] // 2] * 2 + x[:, x.shape[1] // 2:]).to(torch.bfloat16)


def g_unpool(y):
    return torch.cat([y, y - 1], dim=1).to(torch.bfloat16)


def run_case(h, w, t, *, width=16, rotate=False, no_sum=False):
    """Run both pipelines on w lockstep ranks; return (ok, detail)."""
    gen = torch.Generator().manual_seed(1000 * w + t)
    x = torch.randint(-4, 5, (t, width), generator=gen).to(torch.bfloat16)
    partials = [torch.randint(-3, 4, (t, width // 2), generator=gen).to(torch.bfloat16) for _ in range(w)]
    want_pool = f_pool(x)
    want_unpool = g_unpool(sum(p.float() for p in partials).to(torch.bfloat16))
    ls = Lockstep(w, rotate=rotate, no_sum=no_sum)
    res, errs = [None] * w, []

    def rank(r):
        try:
            h._local.group = RankGroup(ls, r)
            shard = h.shard_token_rows(x)
            pooled = h.all_gather_token_rows(f_pool(shard), total_rows=t)
            red = h.reduce_scatter_token_rows(partials[r])
            unpooled = h.all_gather_token_rows(g_unpool(red), total_rows=t)
            res[r] = (shard, pooled, red, unpooled)
        except Exception as exc:  # noqa: BLE001 - a defect that raises is a failed case
            errs.append(f"rank {r}: {type(exc).__name__}: {exc}"[:200])
            ls.barrier.abort()

    threads = [threading.Thread(target=rank, args=(r,)) for r in range(w)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if errs:
        return False, {"error": errs[0]}
    c = -(-t // w)
    xp = torch.cat([x, torch.zeros((c * w - t, width), dtype=x.dtype)])
    bad = []
    for r, (shard, pooled, red, unpooled) in enumerate(res):
        if not torch.equal(shard, xp[r * c:(r + 1) * c]):
            bad.append(f"rank {r}: shard rows")
        if pooled.shape[0] != t or not torch.equal(pooled, want_pool):
            bad.append(f"rank {r}: pooled")
        if unpooled.shape[0] != t or not torch.equal(unpooled, want_unpool):
            bad.append(f"rank {r}: unpooled")
        if any(bool(torch.isnan(v.float()).any()) for v in (shard, pooled, red, unpooled)):
            bad.append(f"rank {r}: NaN")
    return not bad, {"bad": bad[:3]}


SIZES = (8, 4096, 4097, 4098, 4099, 4100, 4101, 4102, 4103, 8704, 16384)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "out/rows_cpu.json"))
    a = ap.parse_args()
    tree = Path(a.tree)
    torch.set_num_threads(1)
    orig_new_empty = torch.Tensor.new_empty

    def poisoned(self, *size, **kw):
        out = orig_new_empty(self, *size, **kw)
        return out.fill_(float("nan")) if out.is_floating_point() else out.fill_(-(1 << 30))

    torch.Tensor.new_empty = poisoned
    try:
        h = make_helpers(tree)
        for w in (2, 4, 8):
            fails = []
            for t in SIZES:
                ok, det = run_case(h, w, t)
                if not ok:
                    fails.append((t, det))
            check(f"T1 W = {w}: shard -> exact op -> all_gather and partials -> reduce_scatter -> exact op -> all_gather "
                  f"equal the replicated pipeline bit for bit on every rank, shards are the padded rows, no NaN; "
                  f"T in {SIZES}", not fails, fails[:2])
        ok, det = run_case(h, 8, 4096, width=8192)
        check("T1 W = 8, T = 4096 at the real width (8,192 in, 4,096 pooled / 4,096 partials, 8,192 out)", ok, det)
        mutants = (
            ("the group's gather in rotated rank order", None, {"rotate": True}),
            ("a reduce-scatter without the sum", None, {"no_sum": True}),
            ("the gather without the trim", ("all_gather_token_rows", "output if total_rows is None else output[:total_rows]", "output"), {}),
            ("an off-by-one shard", ("shard_token_rows", ".tensor_split(world_size, dim=0)[rank]", ".tensor_split(world_size, dim=0)[(rank + 1) % world_size]"), {}),
            ("the padding on the wrong side", ("shard_token_rows", "(0, 0, 0, padded_rows - tensor.shape[0])", "(0, 0, padded_rows - tensor.shape[0], 0)"), {}),
        )
        for name, mut, kw in mutants:
            hm = make_helpers(tree, mut) if mut else h
            caught = [t for t in SIZES if not run_case(hm, 8, t, **kw)[0]]
            check(f"T1 planted defect, {name}: the pipelines fail (W = 8, {len(caught)} of {len(SIZES)} sizes)", caught, caught)
    finally:
        torch.Tensor.new_empty = orig_new_empty
    n_ok = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"ROWS_CPU {n_ok}/{len(RESULTS)} OK")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"results": RESULTS}, indent=1) + "\n")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
