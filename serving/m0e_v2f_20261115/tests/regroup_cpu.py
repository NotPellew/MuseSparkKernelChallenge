#!/usr/bin/env python3
"""V2E stage 1 tests on CPU (DECISION_fable.md 3.8): T1 plan_routes invariants, T2 the run_regrouped pipeline against
the direct per-token formula bit for bit, T4a the predicate audit (AST), T6 the couplings with csrc, T8 the planted
defects through the wrappable hooks (runner.plan_routes, runner.copy_route_rows). No GPU, no compiler, no weights.

  CUDA_VISIBLE_DEVICES= OKC_NOLOCK=1 OKC_MEM=10G dev/gpurun .venv-judge/bin/python -I -B \
      serving/m0e_v2e_20261114/tests/regroup_cpu.py --tree <v2e tree> --ref-tree <v2d tree> [--out FILE]

T1/T2/T8 run the tree's own runner.py: the launch is tests/standin_wgs.py's StandInExt (exact per-route arithmetic,
route()'s expert sort, ybuf at the csrc offset) and the finalize is its torch RefFinalize (the Triton kernel is T3,
tests/finalize_gpu.py). shared_state runs for real on CPU (torch.cuda.current_device / get_device_properties are
faked). T4's break counts need SGLang's eager_on_graph and run in the release image (tests/node_image.py --mode cpu).
Prints one OK / FAIL line per check and REGROUP_CPU <ok>/<n> OK; writes --out (default tests/out/regroup_cpu.json);
exit 0 only if every check passed.
"""
import argparse
import ast
import contextlib
import hashlib
import json
import sys
import time
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import standin_wgs as SW  # noqa: E402

PKG = "python/sglang/srt/layers/moe/muse_spark_wgs"
FP4 = "python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py"
HOOK = "python/sglang/srt/layers/muse_spark/muse_spark_nvfp4_moe.py"
V2D_TREE_MD5 = REPO / "serving/m0e_v2d_20261113/evidence/tree_v2d.md5"
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), str(detail)[:600]))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{str(detail)[:300]}]" if detail != "" else ""), flush=True)


def load_runner(tree: Path):
    root = tree / "python/sglang"
    for name, path in (("sglang", root), ("sglang.srt", root / "srt"), ("sglang.srt.layers", root / "srt/layers"),
                       ("sglang.srt.layers.moe", root / "srt/layers/moe")):
        m = types.ModuleType(name)
        m.__path__ = [str(path)]
        sys.modules[name] = m
    import sglang.srt.layers.moe.muse_spark_wgs.finalize as fin  # noqa: E402
    import sglang.srt.layers.moe.muse_spark_wgs.runner as runner  # noqa: E402
    return runner, fin


@contextlib.contextmanager
def cpu_device_facts():
    saved = torch.cuda.current_device, torch.cuda.get_device_properties
    torch.cuda.current_device = lambda: 0
    torch.cuda.get_device_properties = lambda dev: types.SimpleNamespace(multi_processor_count=132)
    try:
        yield
    finally:
        torch.cuda.current_device, torch.cuda.get_device_properties = saved


# ------------------------------------------------------------------------------------------------ routing sets
def routing(kind: str, m: int, lo: int, seed: int, n_glob=256, nloc=32):
    g = torch.Generator().manual_seed(seed)
    if kind == "uniform":  # top-8 distinct over all experts: about one local route per token
        return torch.rand((m, n_glob), generator=g).argsort(1)[:, :8].to(torch.int32)
    if kind == "skewed":  # local experts weighted 1/(r+1)^1.2 and the rank's block favoured: many local routes
        w = torch.ones(n_glob)
        ranks = torch.randperm(nloc, generator=g)
        w[lo:lo + nloc] = 12.0 / (ranks.float() + 1.0) ** 1.2
        return torch.multinomial(w.expand(m, n_glob), 8, replacement=False, generator=g).to(torch.int32)
    if kind == "hot":  # slot 3 of every token is local expert 7, the others are outside the rank
        others = torch.cat((torch.arange(0, lo), torch.arange(lo + nloc, n_glob)))
        ids = others[torch.rand((m, others.numel()), generator=g).argsort(1)[:, :8]]
        ids[:, 3] = lo + 7
        return ids.to(torch.int32)
    if kind == "empty":
        others = torch.cat((torch.arange(0, lo), torch.arange(lo + nloc, n_glob)))
        return others[torch.rand((m, others.numel()), generator=g).argsort(1)[:, :8]].to(torch.int32)
    if kind == "one":  # one local route in the whole call
        ids = routing("empty", m, lo, seed)
        ids[m // 2, 5] = lo + 19
        return ids
    if kind == "alllocal":  # 8 distinct local experts per token
        return (lo + torch.rand((m, nloc), generator=g).argsort(1)[:, :8]).to(torch.int32)
    raise KeyError(kind)


# ------------------------------------------------------------------------------------------------ T1
def plan_invariants(runner, ids, lo):
    """Every invariant of DECISION 3.3 for one call; returns (ok, detail)."""
    m = ids.shape[0]
    le, counts, host = runner.count_routes(ids, lo)
    v = ids.to(torch.int64) - lo
    local = (v >= 0) & (v < 32)
    bad = []
    if host != torch.bincount(torch.where(local, v, 32).view(-1), minlength=33)[:32].tolist():
        bad.append("counts")
    if sum(host) == 0:
        return not bad, {"routes": 0}
    p = runner.plan_routes(le, counts, host, lo=lo)
    slot = [64 * -(-c // 64) for c in host]
    if p.rows != sum(slot) or p.rows % 64:
        bad.append("rows")
    if tuple(p.row_token.shape) != (p.rows,) or tuple(p.row_ids.shape) != (p.rows, 8) or tuple(p.pos.shape) != (m, 8):
        bad.append("shapes")
    if bad:  # the checks below index with these sizes: a defect here is reported, not raised
        return False, {"rows": p.rows, "routes": sum(host), "bad": bad}
    if p.row_ids.dtype != torch.int32 or p.pos.dtype != torch.int32 or p.row_tw.dtype != torch.float32:
        bad.append("dtypes")
    if bool(p.row_tw.any()) or bool((p.row_ids[:, 1:] != -1).any()):
        bad.append("row_tw zero / columns 1-7 -1")
    # pos: exactly the local (token, slot)s, distinct rows, each row's token and expert
    if not torch.equal(p.pos >= 0, local):
        bad.append("pos marks other slots")
    q = p.pos[local].to(torch.int64)
    if q.numel() != sum(host) or torch.unique(q).numel() != q.numel() or bool((q >= p.rows).any()) or bool((q < 0).any()):
        bad.append("pos rows not distinct / in range")
        return False, {"rows": p.rows, "routes": sum(host), "bad": bad}
    tt = torch.arange(m).unsqueeze(1).expand(m, 8)[local]
    if not torch.equal(p.row_token[q], tt) or not torch.equal(p.row_ids[q, 0].to(torch.int64), ids.to(torch.int64)[local]):
        bad.append("row token / expert of a route")
    # rows sorted by expert, expert blocks in slots of 64 rows, each expert's block exactly its padded size
    ex = p.row_ids[:, 0].to(torch.int64) - lo
    if bool((ex[1:] < ex[:-1]).any()) or bool((ex < 0).any()) or bool((ex >= 32).any()):
        bad.append("rows not in expert order")
    if torch.bincount(ex, minlength=32).tolist() != slot:
        bad.append("expert block sizes")
    if not bool((ex.view(-1, 64) == ex.view(-1, 64)[:, :1]).all()):
        bad.append("a 64-row slot holds two experts")
    # within an expert, routes in (token, slot) order; padding rows (no route points at them) are token 0
    routed = torch.zeros(p.rows, dtype=torch.bool)
    routed[q] = True
    entry_of_row = torch.full((p.rows,), -1, dtype=torch.int64)
    entry_of_row[q] = (torch.arange(m * 8).view(m, 8))[local]
    for e in range(32):
        r = (ex == e) & routed
        er = entry_of_row[r]
        if er.numel() and (bool((er[1:] <= er[:-1]).any()) or int(r.nonzero()[0]) != int((ex == e).nonzero()[0])):
            bad.append(f"expert {e}: routes not first and in entry order")
            break
    if bool((p.row_token[~routed] != 0).any()):
        bad.append("padding rows not token 0")
    if p.rows <= runner.REGROUP_MAX_ROWS and p.rows > runner.regroup_rows_cap(m):
        bad.append(f"rows {p.rows} > regroup_rows_cap({m}) {runner.regroup_rows_cap(m)}")
    return not bad, {"rows": p.rows, "routes": sum(host), "bad": bad}


def fixtures_plan(runner):
    lo_cases = (0, 64, 224)
    ms = (1, 2, 7, 64, 383, 384, 385, 1000, 2820, 4096, 8192, 16384)
    for kind in ("uniform", "skewed", "hot", "empty", "one", "alllocal"):
        fails = []
        for i, m in enumerate(ms):
            if kind == "one" and m < 1:
                continue
            lo = lo_cases[i % 3]
            ok, det = plan_invariants(runner, routing(kind, m, lo, 1000 + i), lo)
            if not ok:
                fails.append((m, lo, det))
        check(f"T1 plan_routes invariants, {kind} routing, M = 1 .. 16,384 ({len(ms)} sizes, lo 0 / 64 / 224)", not fails, fails[:2])
    # the bound regroup_rows_cap must hold for padding-heavy routing (the deviation from 3.3's formula, REPORT.md)
    ids = (64 + (torch.arange(100 * 8) % 32)).view(100, 8).to(torch.int32)  # 25 routes per expert: 64 rows each
    le, c, h = runner.count_routes(ids, 64)
    p = runner.plan_routes(le, c, h, lo=64)
    spec_cap = min(runner.REGROUP_MAX_ROWS, 384 * -(-8 * 100 // 384))
    check("T1 the pass buffer bound counts padding: M = 100 tokens, 8 local routes each spread over 32 experts give "
          "2,048 rows, above 3.3's 384 x ceil(8M/384) = 1,152 and within regroup_rows_cap(100)",
          p.rows == 2048 and spec_cap == 1152 and p.rows <= runner.regroup_rows_cap(100),
          {"rows": p.rows, "spec_cap": spec_cap, "cap": runner.regroup_rows_cap(100)})
    check("T1 regroup_min_tokens(8, 256) == 8192, and the rule is tokens x top_k >= 4 x 64 x experts",
          runner.regroup_min_tokens(8, 256) == 8192 and runner.regroup_min_tokens(8, 255) == 8160
          and all((t * 8 >= 4 * 64 * 256) == (t >= runner.regroup_min_tokens(8, 256)) for t in range(8150, 8250)))


def split_record(runner, fin, ids, lo, cap=None):
    """run_regrouped with a record-only launch and a finalize that records its token ranges; returns the passes."""
    ext = SW.StandInExt(CONSTS, lo=lo)
    ext.record_only = True
    fast = make_fast(runner, ext, lo)
    passes = []
    saved = fin.route_norm_weighted_sum, runner.REGROUP_MAX_ROWS
    fin.route_norm_weighted_sum = lambda y, pos, s, out, *, eps: passes.append(
        {"tokens": pos.shape[0], "rows_y": y.shape[0], "rows": int(pos.max()) + 1 if bool((pos >= 0).any()) else 0,
         "out_ptr": out.data_ptr()})
    if cap is not None:
        runner.REGROUP_MAX_ROWS = cap
    try:
        m = ids.shape[0]
        x = torch.zeros((m, 4096), dtype=torch.bfloat16)
        out = torch.zeros((m, 4096), dtype=torch.bfloat16)
        with cpu_device_facts():
            runner.run_regrouped(fast, x=x, ids=ids, tw=torch.full((m, 8), 0.125), out=out)
        return passes, ext.launches, out
    finally:
        fin.route_norm_weighted_sum, runner.REGROUP_MAX_ROWS = saved


def fixtures_split(runner, fin):
    for kind, m in (("alllocal", 16384), ("uniform", 16384), ("alllocal", 2821)):
        passes, launches, out = split_record(runner, fin, routing(kind, m, 64, 7), 64)
        cap = runner.REGROUP_MAX_ROWS
        tokens = sum(p["tokens"] for p in passes)
        depth = max(1, (len(passes) - 1).bit_length())
        check(f"T1 split: {kind} M = {m}: every pass within REGROUP_MAX_ROWS and its buffer, token ranges cover the "
              f"call once, every launch at most 384 rows of one local route each (slot 0), every job 64 tokens",
              all(p["rows"] <= cap and p["rows"] <= p["rows_y"] for p in passes) and tokens == m
              and all(L["rows"] <= 384 and L["rows"] % 64 == 0 and L["local_slot0"] and set(L["jobs"]) == {64} for L in launches)
              and depth <= 3,
              {"passes": len(passes), "tokens": tokens, "max_rows": max(p["rows"] for p in passes), "launches": len(launches)})


# ------------------------------------------------------------------------------------------------ T2
class FakeNorm:
    eps = 1e-8


def make_fast(runner, ext, lo):
    w = [torch.zeros(1) for _ in range(5)]
    return runner.FastMoe(weights=w, local_start=lo, defines=(), ext=ext, post_expert_norm=FakeNorm, device=torch.device("cpu"))


def pipeline_case(runner, fin, kind, m, lo, seed, *, cap=None, hooks=None):
    """run_regrouped (stand-in launch, torch finalize) against the direct per-token formula; True iff bit-identical."""
    ids = routing(kind, m, lo, seed)
    g = torch.Generator().manual_seed(seed + 1)
    x = torch.randn((m, 4096), generator=g).to(torch.bfloat16)
    tw = torch.rand((m, 8), generator=g)
    tw = tw / tw.sum(1, keepdim=True)
    yd, live = SW.direct_rows(x, ids, lo)
    want = SW.ref_dense(yd, live, tw, runner.POST_NORM_EPS)
    out = torch.full((m, 4096), float("nan"), dtype=torch.bfloat16)
    ext = SW.StandInExt(CONSTS, lo=lo)
    fast = make_fast(runner, ext, lo)
    ref = SW.RefFinalize()
    saved = fin.route_norm_weighted_sum, runner.REGROUP_MAX_ROWS, runner.plan_routes, runner.copy_route_rows
    fin.route_norm_weighted_sum = ref
    if cap is not None:
        runner.REGROUP_MAX_ROWS = cap
    if hooks:
        for name, wrap in hooks.items():
            setattr(runner, name, wrap(getattr(runner, name)))
    error = None
    try:
        with cpu_device_facts():
            fast.forward_regrouped(hidden_states=x, topk_ids=ids, topk_weights=tw, post_expert_norm=FakeNorm, out=out)
    except Exception as exc:  # noqa: BLE001 - a defect that raises (e.g. a row index past the buffer) is a failed case
        error = f"{type(exc).__name__}: {exc}"[:200]
    finally:
        fin.route_norm_weighted_sum, runner.REGROUP_MAX_ROWS, runner.plan_routes, runner.copy_route_rows = saved
    if error is not None:
        return False, {"error": error, "passes": len(ref.gathered), "launches": len(ext.launches), "jobs64": False}
    same = torch.equal(out.view(torch.int16), want.view(torch.int16))
    if bool(live.any()) and not ref.gathered:
        same = False
    return same, {"passes": len(ref.gathered), "launches": len(ext.launches),
                  "jobs64": all(set(L["jobs"]) <= {64} for L in ext.launches),
                  "rows_off": int((out.view(torch.int16) != want.view(torch.int16)).any(1).sum())}


T2_CASES = (("uniform", 3000, 64, None), ("skewed", 2500, 0, None), ("hot", 1000, 224, None), ("alllocal", 700, 64, None),
            ("one", 513, 160, None), ("empty", 300, 64, None), ("one", 1, 64, None), ("uniform", 3000, 64, 1536),
            ("alllocal", 900, 32, 1536), ("skewed", 2049, 96, 2048), ("alllocal", 4096, 64, None))


def fixtures_pipeline(runner, fin):
    for i, (kind, m, lo, cap) in enumerate(T2_CASES):
        ok, det = pipeline_case(runner, fin, kind, m, lo, 50 + i, cap=cap)
        split = det["passes"] > 1
        check(f"T2 run_regrouped == the direct per-token formula bit for bit: {kind} M = {m} lo = {lo}"
              + (f", REGROUP_MAX_ROWS {cap}" if cap else "") + (" (split)" if split else ""),
              ok and det["jobs64"], det)
    # the empty call writes exact +0 (bits 0), and the zero-token call writes nothing
    ext = SW.StandInExt(CONSTS, lo=64)
    fast = make_fast(runner, ext, 64)
    out = torch.full((40, 4096), float("nan"), dtype=torch.bfloat16)
    with cpu_device_facts():
        fast.forward_regrouped(hidden_states=torch.randn((40, 4096)).to(torch.bfloat16), topk_ids=routing("empty", 40, 64, 3),
                               topk_weights=torch.full((40, 8), 0.125), post_expert_norm=FakeNorm, out=out)
    check("T2 a call without a local route writes exactly +0 and launches nothing",
          int(out.view(torch.int16).abs().max()) == 0 and not ext.launches)
    # the process flag: a failed load-time check sends large calls through the chunk loop (the same launches as run)
    ext = SW.StandInExt(CONSTS, lo=64)
    fast = make_fast(runner, ext, 64)
    x = torch.randn((800, 4096)).to(torch.bfloat16)
    ids, tw = routing("uniform", 800, 64, 4), torch.full((800, 8), 0.125)
    out = torch.full((800, 4096), float("nan"), dtype=torch.bfloat16)
    runner.REGROUP_FAILED.append("planted")
    try:
        with cpu_device_facts():
            fast.forward_regrouped(hidden_states=x, topk_ids=ids, topk_weights=tw, post_expert_norm=FakeNorm, out=out)
            loop = runner.run(fast, x=x, ids=ids, tw=tw)
    finally:
        runner.REGROUP_FAILED.clear()
    check("T2 with REGROUP_FAILED set, forward_regrouped writes run()'s result (the chunk loop: 384 + 384 + 32 rows)",
          torch.equal(out.view(torch.int16), loop.view(torch.int16))
          and [L["rows"] for L in ext.launches] == [384, 384, 32, 384, 384, 32])
    # forward_regrouped refuses a wrong output, as forward refuses wrong inputs
    bad = []
    for o in (torch.empty((800, 4096), dtype=torch.float32), torch.empty((799, 4096), dtype=torch.bfloat16),
              torch.empty((4096, 800), dtype=torch.bfloat16).t()):
        try:
            with cpu_device_facts():
                fast.forward_regrouped(hidden_states=x, topk_ids=ids, topk_weights=tw, post_expert_norm=FakeNorm, out=o)
            bad.append(tuple(o.shape))
        except RuntimeError:
            pass
    check("T2 forward_regrouped refuses an FP32, a mis-shaped and a non-contiguous output", not bad, bad)


# ------------------------------------------------------------------------------------------------ T8
def shift_pos(orig):
    def wrapped(*a, **k):
        p = orig(*a, **k)
        return p._replace(pos=torch.where(p.pos >= 0, p.pos + 1, p.pos))
    return wrapped


def skip_second_copy(orig):
    calls = [0]

    def wrapped(y, ybuf, a, b):
        calls[0] += 1
        if calls[0] != 2:
            orig(y, ybuf, a, b)
    return wrapped


def swap_slots(orig):
    def wrapped(*a, **k):
        p = orig(*a, **k)
        ex = p.row_ids[::64, 0].clone()
        j = int((ex != ex[0]).nonzero()[0]) if bool((ex != ex[0]).any()) else None
        if j is not None:
            ids = p.row_ids.clone()
            ids[0:64, 0], ids[j * 64:(j + 1) * 64, 0] = p.row_ids[j * 64, 0], p.row_ids[0, 0]
            p = p._replace(row_ids=ids)
        return p
    return wrapped


def fixtures_planted(runner, fin):
    for name, hooks in (("a shifted pos (plan_routes wrapped)", {"plan_routes": shift_pos}),
                        ("one skipped ybuf copy (copy_route_rows wrapped)", {"copy_route_rows": skip_second_copy}),
                        ("a swapped expert slot (plan_routes wrapped)", {"plan_routes": swap_slots})):
        res = [pipeline_case(runner, fin, kind, m, lo, 900, cap=cap, hooks=hooks)[0]
               for kind, m, lo, cap in (("uniform", 3000, 64, None), ("skewed", 2500, 0, None))]
        check(f"T8 T2 fails with {name}, on uniform M = 3000 and skewed M = 2500", not any(res), res)


# ------------------------------------------------------------------------------------------------ T4a
ALLOWED_SELF = {"_fast_moe_eligible", "top_k", "global_num_experts"}
ALLOWED_NAMES = {"self", "num_tokens", "regroup_min_tokens", "is_in_breakable_cuda_graph", "get_is_capture_mode",
                 "is_in_tc_piecewise_cuda_graph"}


def predicate_reads(src: str):
    cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "MuseSpark1xFp4Experts")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_takes_large_call_node")
    attrs, names, other = set(), set(), []
    for node in ast.walk(ast.Module(body=fn.body, type_ignores=[])):
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "self":
                attrs.add(node.attr)
            else:
                other.append(ast.dump(node)[:80])
        elif isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, (ast.Subscript, ast.Lambda, ast.Await, ast.Yield, ast.NamedExpr)):
            other.append(type(node).__name__)
    return attrs, names, other


def audit_predicate(src: str) -> tuple:
    attrs, names, other = predicate_reads(src)
    ok = attrs <= ALLOWED_SELF and names <= ALLOWED_NAMES and not other and "_fast_moe_eligible" in attrs
    return ok, {"attrs": sorted(attrs), "names": sorted(names), "other": other}


def fixtures_predicate(tree: Path, ref_tree: Path):
    src = (tree / FP4).read_text()
    ok, det = audit_predicate(src)
    check("T4a _takes_large_call_node reads only self._fast_moe_eligible, self.top_k, self.global_num_experts, the "
          "token count, regroup_min_tokens and the three capture-mode getters (no fast_moe, device, tensor or admission fact)",
          ok, det)
    mutants = {
        "reads self.fast_moe": ("            self._fast_moe_eligible\n",
                                "            self._fast_moe_eligible\n            and self.fast_moe is not None\n"),
        "reads the device": ("            self._fast_moe_eligible\n",
                             "            self._fast_moe_eligible\n            and torch.cuda.get_device_capability() == (9, 0)\n"),
        "reads a tensor value": ("            self._fast_moe_eligible\n",
                                 "            self._fast_moe_eligible\n            and bool(self._expert_map.any())\n"),
    }
    caught = {}
    for label, (old, new) in mutants.items():
        assert src.count(old) == 1, label
        caught[label] = not audit_predicate(src.replace(old, new, 1))[0]
    check("T4a the audit fails on predicates that read self.fast_moe, the device or a tensor value", all(caught.values()), caught)
    # the module-level names it calls are the SGLang getters and runner's rule
    imports = {a.asname or a.name: n.module for n in ast.parse(src).body if isinstance(n, ast.ImportFrom) for a in n.names}
    want = {"regroup_min_tokens": "sglang.srt.layers.moe.muse_spark_wgs.runner",
            "eager_on_graph": "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph",
            "is_in_breakable_cuda_graph": "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context",
            "is_in_tc_piecewise_cuda_graph": "sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph",
            "get_is_capture_mode": "sglang.srt.model_executor.runner_utils.capture_mode"}
    check("T4a its names are imported from SGLang's capture-mode modules (as ep_moe/layer.py) and runner.regroup_min_tokens",
          all(imports.get(k) == v for k, v in want.items()), {k: imports.get(k) for k in want})
    # those getters read process flags only
    getters = (("srt/model_executor/runner_backend_utils/breakable_cuda_graph/context.py", "is_in_breakable_cuda_graph"),
               ("srt/model_executor/runner_backend_utils/tc_piecewise_cuda_graph/context_manager.py", "is_in_tc_piecewise_cuda_graph"),
               ("srt/model_executor/runner_utils/capture_mode.py", "get_is_capture_mode"))
    flags = {}
    for rel, name in getters:
        t = ast.parse((tree / "python/sglang" / rel).read_text())
        fn = next(n for n in t.body if isinstance(n, ast.FunctionDef) and n.name == name)
        body = [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
        flags[name] = ast.unparse(body[0]) if len(body) == 1 else "more than one statement"
    check("T4a the getters return process flags: _in_breakable_cuda_graph, _in_tc_piecewise_cuda_graph, "
          "is_capture_mode or is_in_breakable_cuda_graph()",
          flags == {"is_in_breakable_cuda_graph": "return _in_breakable_cuda_graph",
                    "is_in_tc_piecewise_cuda_graph": "return _in_tc_piecewise_cuda_graph",
                    "get_is_capture_mode": "return is_capture_mode or is_in_breakable_cuda_graph()"}, flags)
    runner_src = (tree / PKG / "runner.py").read_text()
    fn = next(n for n in ast.parse(runner_src).body if isinstance(n, ast.FunctionDef) and n.name == "regroup_min_tokens")
    rn = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
    check("T4a regroup_min_tokens reads its two arguments and two module constants only",
          rn <= {"top_k", "global_experts", "routes", "REGROUP_JOBS_PER_EXPERT", "JOB_TOKENS", "int"}, sorted(rn))
    # the hook stores the policy value itself, before any optional preparation, and the policy function is v2d's
    hook = ast.parse((tree / HOOK).read_text())
    ref_hook = ast.parse((ref_tree / HOOK).read_text())
    fn_new = next(n for n in hook.body if isinstance(n, ast.FunctionDef) and n.name == "_fast_moe_eligible")
    fn_ref = next(n for n in ref_hook.body if isinstance(n, ast.FunctionDef) and n.name == "_fast_moe_eligible")
    cls = next(n for n in hook.body if isinstance(n, ast.ClassDef) and n.name == "MuseSparkNvFp4FusedMoEMethod")
    pw = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_process_weights_for_marlin")
    stmts = [ast.unparse(s).splitlines()[0] for s in pw.body]
    i = stmts.index("eligible = _fast_moe_eligible(layer, group_size=group_size)")
    check("T4a the hook sets layer._fast_moe_eligible = eligible right after the policy call, before admission; "
          "_fast_moe_eligible is v2d's function (AST-identical)",
          stmts[i + 1] == "layer._fast_moe_eligible = eligible" and stmts.index("if _fast_moe_may_run():") > i + 1
          and ast.dump(fn_new) == ast.dump(fn_ref), stmts[i:i + 3])
    # dispatch: the node is chosen before any read of self.fast_moe, and the node body has both outcomes inside
    cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "MuseSpark1xFp4Experts")
    meth = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    fm = [ast.unparse(s) for s in meth["_forward_marlin"].body]
    node_at = next(k for k, s in enumerate(fm) if s.startswith("if self._takes_large_call_node(hidden_states.shape[0]):"))
    first_fast = next(k for k, s in enumerate(fm) if "self.fast_moe" in s)
    node_if = meth["_forward_marlin"].body[node_at]
    impl = ast.unparse(meth["_large_call_impl"])
    check("T4a _forward_marlin takes the node before reading self.fast_moe; the node call is unconditional in its "
          "branch; _large_call_impl runs forward_regrouped or stock's _marlin_finalized, nothing else",
          node_at < first_fast and not any(isinstance(s, ast.If) for s in node_if.body)
          and "self.fast_moe.forward_regrouped(" in impl and "self._marlin_finalized(" in impl
          and impl.count("return") == 0 and len(meth["_large_call_impl"].body) == 1,
          {"node_at": node_at, "first_fast_moe": first_fast})
    stub = ast.unparse(meth["_large_call_capture_stub"]).splitlines()
    check("T4a the capture stub only zeroes the output (no launch, no collective)", stub[-1].strip() == "output.zero_()"
          and len(meth["_large_call_capture_stub"].body) == 1, stub)


# ------------------------------------------------------------------------------------------------ T6
def fixtures_couplings(runner, tree: Path):
    c = CONSTS
    src = (tree / PKG / "runner.py").read_text()
    check("T6 couplings with csrc: JOB_TOKENS == FT_T (64), CHUNK_TOKENS == MMAX (384), TOP_K == the EMAX factor (8), "
          "runner._EMAX == EMAX (3,072), HIDDEN == HD (4,096), JOB_TOKENS > SK_T (a 64-row expert block is full jobs)",
          runner.JOB_TOKENS == c["FT_T"] == 64 and runner.CHUNK_TOKENS == c["MMAX"] == 384 and runner.TOP_K == c["TOPK"] == 8
          and runner._EMAX == c["EMAX"] == 3072 and runner.HIDDEN == c["HD"] == 4096 and runner.JOB_TOKENS > c["SK_T"], c)
    check("T6 the ybuf view starts where the launcher puts ybuf: scratch[1] (p.ss) from float EMAX on, CHUNK_TOKENS rows",
          c["YBUF_AFTER"] == "EMAX" and c["SS_SCRATCH"] == 1
          and 'ybuf = sh["scratch"][1][_EMAX : _EMAX + CHUNK_TOKENS * HIDDEN].view(' in src)
    pipe = (tree / PKG / "csrc/wgs_pipeline.cuh").read_text()
    common = (tree / PKG / "csrc/wgs_common.cuh").read_text()
    check("T6 the kernel writes a route's row at its expert-sorted position (ybuf + (jst + tk) x HD, jS = off + q x FT_T) "
          "and route() orders entries stably (warp chunks in order, lane rank among peers)",
          "st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0)" in pipe and "S.jS[fj + q] = off + q * FT_T" in common
          and "const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));" in common)
    sums = {f: h for h, f in (ln.split("  ", 1) for ln in V2D_TREE_MD5.read_text().splitlines() if "  " in ln)}
    csrc = sorted(f for f in sums if "/csrc/" in f)
    same = {f.rsplit("/", 1)[1]: hashlib.md5((tree / f).read_bytes()).hexdigest() == sums[f] for f in csrc}
    check("T6 the five csrc files are byte-identical to v2d's (evidence/tree_v2d.md5 of the v2d packet)",
          len(same) == 5 and all(same.values()), same)


CONSTS = None


def main() -> int:
    global CONSTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--ref-tree", required=True)  # a v2d tree (T4a: the policy function is v2d's)
    ap.add_argument("--out", default=str(HERE / "out/regroup_cpu.json"))
    a = ap.parse_args()
    tree, ref = Path(a.tree), Path(a.ref_tree)
    t0 = time.time()
    torch.manual_seed(0)
    CONSTS = SW.csrc_constants(tree)
    runner, fin = load_runner(tree)
    for fn, args in ((fixtures_couplings, (runner, tree)), (fixtures_predicate, (tree, ref)), (fixtures_plan, (runner,)),
                     (fixtures_split, (runner, fin)), (fixtures_pipeline, (runner, fin)), (fixtures_planted, (runner, fin))):
        try:
            fn(*args)
        except Exception as exc:  # noqa: BLE001 - a group that raises is a failed check; the other groups still run
            check(f"{fn.__name__} ran to its end", False, f"{type(exc).__name__}: {exc}")
    n_ok = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"REGROUP_CPU {n_ok}/{len(RESULTS)} OK in {time.time() - t0:.0f}s")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"results": RESULTS, "consts": CONSTS}, indent=1) + "\n")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
