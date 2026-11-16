#!/usr/bin/env python3
"""V2F stage 1 tests on CPU (DECISION_fable.md 3.8): T5 plan_hot_rows and the merged pos, T6 the whole run_regrouped
with stand-ins against the direct per-token formula bit for bit and, with no hot expert, v2e's exact call log, T8's
CPU defects through the hooks (runner.plan_hot_rows, runner._hot_group), T9 the identity with v2e's tree, and the S-set
checks on the v28 H200 run's route counts (tests/sset.py): T5's invariants for every set (S, R, U), item and size, and
T6 on S at 8,192 .. 16,384 tokens through the production entry (the experts decoded once are the ones with 2,048 routes
or more).

  CUDA_VISIBLE_DEVICES= OKC_NOLOCK=1 OKC_MEM=10G dev/gpurun .venv-judge/bin/python -I -B \
      serving/m0e_v2f_20261115/tests/hot_cpu.py --tree <v2f tree> --ref-tree <v2e tree> [--out FILE]

The launch is tests/standin_wgs.py's StandInExt (exact per-route arithmetic y = x (1 + e / 64), route()'s expert sort,
ybuf at the csrc offset), the finalize its torch RefFinalize. For hot experts the stand-ins replace decode and the
GEMMs: decode records its calls, gate_up_silu copies the gathered x rows, down_gain multiplies them by the factor of the
tile's expert (tile_expert), so a hot route's row equals the stand-in launch's row for the same (token, expert), and
the direct formula covers both. shared_state runs for real on CPU (torch.cuda device facts faked). The call log of
--emit-log (run on the v2e tree in a child process) records count_routes, plan_routes, every launch, copy_route_rows
and the finalize. Prints HOT_CPU <ok>/<n> OK; exit 0 only if all pass.
"""
import argparse
import ast
import contextlib
import hashlib
import json
import subprocess
import sys
import time
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sset  # noqa: E402
import standin_wgs as SW  # noqa: E402

PKG = "python/sglang/srt/layers/moe/muse_spark_wgs"
BASE_FILES = ("python/sglang/srt/environ.py", "python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py",
              "python/sglang/srt/layers/muse_spark/muse_spark_nvfp4_moe.py", "python/sglang/srt/managers/scheduler.py",
              "python/sglang/srt/models/muse_spark.py")
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), str(detail)[:600]))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{str(detail)[:300]}]" if detail != "" else ""), flush=True)


def load(tree: Path):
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


def routing(kind, m, lo, seed, n_glob=256, nloc=32):
    """As v2e's tests/regroup_cpu.py, plus "twohot": two local experts in every token's slots 1 and 4."""
    g = torch.Generator().manual_seed(seed)
    if kind == "uniform":
        return torch.rand((m, n_glob), generator=g).argsort(1)[:, :8].to(torch.int32)
    if kind == "skewed":
        w = torch.ones(n_glob)
        ranks = torch.randperm(nloc, generator=g)
        w[lo:lo + nloc] = 12.0 / (ranks.float() + 1.0) ** 1.2
        return torch.multinomial(w.expand(m, n_glob), 8, replacement=False, generator=g).to(torch.int32)
    others = torch.cat((torch.arange(0, lo), torch.arange(lo + nloc, n_glob)))
    if kind in ("hot", "empty", "one", "twohot"):
        ids = others[torch.rand((m, others.numel()), generator=g).argsort(1)[:, :8]].to(torch.int32)
        if kind == "hot":
            ids[:, 3] = lo + 7
        elif kind == "one":
            ids[m // 2, 5] = lo + 19
        elif kind == "twohot":
            ids[:, 1], ids[:, 4] = lo + 2, lo + 30
        return ids
    if kind == "alllocal":
        return (lo + torch.rand((m, nloc), generator=g).argsort(1)[:, :8]).to(torch.int32)
    raise KeyError(kind)


class FakeNorm:
    eps = 1e-8


def make_fast(runner, ext, lo, prmt=True):
    return runner.FastMoe(weights=[torch.zeros(1) for _ in range(5)], local_start=lo, defines=(), ext=ext,
                          post_expert_norm=FakeNorm, device=torch.device("cpu"), prmt=prmt, sc6=True)


class StandIns:
    """Torch stand-ins for decode.decode_experts and the two GEMMs (see the module docstring); they record calls."""

    def __init__(self):
        self.decoded, self.gemms = [], []

    def decode_experts(self, bank, experts, out, *, gated, sc6):
        self.decoded.append((tuple(experts), gated))

    def gate_up_silu(self, x, rows, w, tile_slot, tile_expert, gs, *, out, slot_base, block_m):
        assert out.shape[0] == tile_slot.numel() * block_m and rows.numel() == out.shape[0]
        out.copy_(x[rows])
        self.gemms.append(("gate_up", out.shape[0], slot_base))

    def down_gain(self, a, w, tile_slot, tile_expert, gs, norm_weight, *, out, slot_base, block_m):
        assert out.shape[0] == a.shape[0] == tile_slot.numel() * block_m and out.dtype == torch.float32
        e = tile_expert.to(torch.int64).repeat_interleave(block_m)
        out.copy_(a.to(torch.float32) * SW.route_factor(e, a.shape[1]))
        self.gemms.append(("down", out.shape[0], slot_base))


@contextlib.contextmanager
def patched(runner, fin, stand, ref=None, cap=None, hooks=None):
    saved = (runner.decode.decode_experts, runner.gemm.gate_up_silu, runner.gemm.down_gain, fin.route_norm_weighted_sum,
             runner.REGROUP_MAX_ROWS, runner.plan_hot_rows, runner._hot_group, runner.plan_routes, runner.copy_route_rows)
    runner.decode.decode_experts, runner.gemm.gate_up_silu, runner.gemm.down_gain = (
        stand.decode_experts, stand.gate_up_silu, stand.down_gain)
    if ref is not None:
        fin.route_norm_weighted_sum = ref
    if cap is not None:
        runner.REGROUP_MAX_ROWS = cap
    for name, wrap in (hooks or {}).items():
        setattr(runner, name, wrap(getattr(runner, name)))
    try:
        with cpu_device_facts():
            yield
    finally:
        (runner.decode.decode_experts, runner.gemm.gate_up_silu, runner.gemm.down_gain, fin.route_norm_weighted_sum,
         runner.REGROUP_MAX_ROWS, runner.plan_hot_rows, runner._hot_group, runner.plan_routes,
         runner.copy_route_rows) = saved


# ------------------------------------------------------------------------------------------------ T5
def hot_invariants(runner, ids, lo, min_routes):
    m = ids.shape[0]
    fast = make_fast(runner, None, lo)
    le, counts, host = runner.count_routes(ids, lo)
    hot = runner.decode_once_experts(fast, host, min_routes)
    bad = []
    want_hot = [] if min_routes is None else [e for e, c in enumerate(host) if c and c >= min_routes]
    if hot != want_hot:
        bad.append("hot set")
    if not hot:
        return not bad, {"hot": 0}
    v = ids.to(torch.int64) - lo
    local = (v >= 0) & (v < 32)
    is_hot_entry = local & torch.isin(v, torch.tensor(hot))
    cold_le, cold_counts, cold_host = runner.mask_experts(le, counts, host, hot)
    cold = runner.plan_routes(cold_le, cold_counts, cold_host, lo=lo)
    # the same cold plan from an independently masked routing: hot routes made non-local
    ids_c = torch.where(is_hot_entry, torch.full_like(ids, -1), ids)
    le2, c2, h2 = runner.count_routes(ids_c, lo)
    ref = runner.plan_routes(le2, c2, h2, lo=lo)
    if not (cold.rows == ref.rows and all(torch.equal(a, b) for a, b in zip(cold[1:], ref[1:]))):
        bad.append("cold plan != plan_routes on the masked routing")
    hp = runner.plan_hot_rows(le, counts, host, hot, base=cold.rows)
    padded = [128 * -(-host[e] // 128) for e in hot]
    if hp.rows != sum(padded) or hp.rows % 128 or hp.first_row != [sum(padded[:i]) for i in range(len(hot) + 1)]:
        bad.append("hot rows / first_row")
    if hp.base != cold.rows or hp.experts != hot:
        bad.append("base / experts")
    if not torch.equal(hp.pos >= 0, is_hot_entry):
        bad.append("pos_hot marks other slots")
    q = hp.pos[is_hot_entry].to(torch.int64) - cold.rows
    if q.numel() != sum(host[e] for e in hot) or torch.unique(q).numel() != q.numel() or bool((q < 0).any()) \
            or bool((q >= hp.rows).any()):
        bad.append("hot rows not distinct / in range")
        return False, {"bad": bad}
    te = hp.tile_expert.to(torch.int64).repeat_interleave(128)
    ts = hp.tile_slot.to(torch.int64)
    if not torch.equal(hp.tile_expert.to(torch.int64), torch.tensor(hot)[ts]) or bool((ts[1:] < ts[:-1]).any()):
        bad.append("tile tables")
    tt = torch.arange(m).unsqueeze(1).expand(m, 8)[is_hot_entry]
    if not torch.equal(hp.token[q], tt) or not torch.equal(te[q], v[is_hot_entry]):
        bad.append("row token / expert of a hot route")
    routed = torch.zeros(hp.rows, dtype=torch.bool)
    routed[q] = True
    if bool((hp.token[~routed] != 0).any()):
        bad.append("padding rows not token 0")
    entry_of_row = torch.full((hp.rows,), -1, dtype=torch.int64)
    entry_of_row[q] = torch.arange(m * 8).view(m, 8)[is_hot_entry]
    for i, e in enumerate(hot):
        er = entry_of_row[hp.first_row[i]:hp.first_row[i] + host[e]]
        if bool((er < 0).any()) or bool((er[1:] <= er[:-1]).any()):
            bad.append(f"expert {e}: routes not first and in entry order")
            break
    merged = torch.where(cold.pos >= 0, cold.pos, hp.pos)
    mq = merged[local].to(torch.int64)
    if not torch.equal(merged >= 0, local) or torch.unique(mq).numel() != mq.numel() or bool((mq >= cold.rows + hp.rows).any()):
        bad.append("merged pos")
    return not bad, {"hot": len(hot), "cold_rows": cold.rows, "hot_rows": hp.rows, "bad": bad}


def fixtures_plan(runner):
    ms = (1, 7, 128, 385, 1000, 2048, 2820, 4096, 8192, 16384)
    for min_routes in (1, 1024, 2048, None):
        for kind in ("uniform", "skewed", "hot", "empty", "one", "alllocal", "twohot"):
            fails, n_hot = [], 0
            for i, m in enumerate(ms):
                lo = (0, 64, 224)[i % 3]
                ok, det = hot_invariants(runner, routing(kind, m, lo, 500 + i), lo, min_routes)
                n_hot += det.get("hot", 0)
                if not ok:
                    fails.append((m, lo, det))
            check(f"T5 plan_hot_rows, mask_experts and the merged pos, {kind} routing, min_routes={min_routes}, "
                  f"M = 1 .. 16,384 ({len(ms)} sizes; {n_hot} hot experts in all)", not fails, fails[:2])


def fixtures_split(runner, fin):
    for kind, m, min_routes in (("hot", 16384, 2048), ("twohot", 16384, 2048), ("alllocal", 16384, 1),
                                ("skewed", 8192, 1024)):
        ext = SW.StandInExt(CONSTS, lo=64)
        ext.record_only = True
        stand = StandIns()
        passes = []
        orig_plan = runner.plan_routes

        def rec_plan(le, counts, host_counts, *, lo):
            p = orig_plan(le, counts, host_counts, lo=lo)
            passes.append({"m": le.shape[0], "cold": p.rows})
            return p

        orig_hot = runner.plan_hot_rows

        def rec_hot(le, counts, host_counts, hot, *, base):
            hp = orig_hot(le, counts, host_counts, hot, base=base)
            passes[-1]["hot"] = hp.rows
            return hp

        fake_fin = lambda y, pos, s, out, *, eps: passes[-1].update(y_rows=y.shape[0], tokens=pos.shape[0])  # noqa: E731
        fast = make_fast(runner, ext, 64)
        ids = routing(kind, m, 64, 9)
        with patched(runner, fin, stand, ref=fake_fin, hooks={"plan_routes": lambda f: rec_plan, "plan_hot_rows": lambda f: rec_hot}):
            runner.run_regrouped(fast, torch.zeros((m, 4096), dtype=torch.bfloat16), ids, torch.full((m, 8), 0.125),
                                 torch.zeros((m, 4096), dtype=torch.bfloat16), min_routes=min_routes)
        cap = runner.REGROUP_MAX_ROWS
        check(f"T5 split with hot experts: {kind} M = {m}, min_routes={min_routes}: every pass's cold + hot rows within "
              f"REGROUP_MAX_ROWS and its Y, the passes cover the call once",
              passes and all(p["cold"] + p.get("hot", 0) <= cap and p["cold"] + p.get("hot", 0) <= p["y_rows"] for p in passes)
              and sum(p["tokens"] for p in passes) == m and all(set(L["jobs"]) <= {64} for L in ext.launches),
              {"passes": len(passes), "hot_rows": [p.get("hot", 0) for p in passes][:8], "max": max((p["cold"] + p.get("hot", 0) for p in passes), default=0)})


# ------------------------------------------------------------------------------------------------ T6
PIECE = 2048  # tokens per piece of the per-token references (ref_dense is per token)


class PiecewiseRefFinalize(SW.RefFinalize):
    """SW.RefFinalize in PIECE-token pieces, keeping only each pass's live mask (dense rows of a 16,384-token pass
    would take 2 GiB); ref_dense works per token, so the output is the same."""

    def __call__(self, y, pos, scores, out, *, eps):
        assert y.dtype == torch.float32 and pos.dtype == torch.int32 and scores.dtype == torch.float32
        assert y.is_contiguous() and pos.is_contiguous() and scores.is_contiguous() and out.is_contiguous()
        assert tuple(out.shape) == (pos.shape[0], y.shape[1])
        live = pos >= 0
        for i in range(0, pos.shape[0], PIECE):
            yd = y[pos[i:i + PIECE].clamp(min=0).to(torch.int64)]
            out[i:i + PIECE].copy_(SW.ref_dense(yd, live[i:i + PIECE], scores[i:i + PIECE], eps))
        self.gathered.append((None, live))


def direct_want(x, ids, tw, lo, eps):
    """The direct per-token formula (SW.direct_rows, then SW.ref_dense) in PIECE-token pieces."""
    want = torch.empty(x.shape, dtype=torch.bfloat16)
    for i in range(0, x.shape[0], PIECE):
        yd, live = SW.direct_rows(x[i:i + PIECE], ids[i:i + PIECE], lo)
        want[i:i + PIECE] = SW.ref_dense(yd, live, tw[i:i + PIECE], eps)
    return want


def pipeline_case(runner, fin, kind, m, lo, seed, *, min_routes, cap=None, hooks=None, ids=None):
    if ids is None:
        ids = routing(kind, m, lo, seed)
    g = torch.Generator().manual_seed(seed + 1)
    x = torch.randn((m, 4096), generator=g).to(torch.bfloat16)
    tw = torch.rand((m, 8), generator=g)
    tw = tw / tw.sum(1, keepdim=True)
    want = direct_want(x, ids, tw, lo, runner.POST_NORM_EPS)
    out = torch.full((m, 4096), float("nan"), dtype=torch.bfloat16)
    ext = SW.StandInExt(CONSTS, lo=lo)
    stand = StandIns()
    ref = PiecewiseRefFinalize()
    fast = make_fast(runner, ext, lo)
    error = None
    with patched(runner, fin, stand, ref=ref, cap=cap, hooks=hooks):
        try:
            fast.forward_regrouped(hidden_states=x, topk_ids=ids, topk_weights=tw, post_expert_norm=FakeNorm, out=out) \
                if min_routes == "default" else runner.run_regrouped(fast, x, ids, tw, out, min_routes=min_routes)
        except Exception as exc:  # noqa: BLE001 - a defect that raises is a failed case
            error = f"{type(exc).__name__}: {exc}"[:200]
    if error:
        return False, {"error": error}
    same = torch.equal(out.view(torch.int16), want.view(torch.int16))
    return same, {"passes": len(ref.gathered), "launches": len(ext.launches), "decoded": len(stand.decoded),
                  "gemms": len(stand.gemms), "rows_off": int((out.view(torch.int16) != want.view(torch.int16)).any(1).sum()),
                  "hot_decoded": sorted(e for experts, gated in stand.decoded if gated for e in experts)}


T6_CASES = (("hot", 3000, 64, 1, None), ("hot", 3000, 64, 1024, None), ("twohot", 2500, 0, 1024, None),
            ("skewed", 3000, 96, 64, None), ("alllocal", 900, 32, 1, None), ("uniform", 3000, 64, 1, None),
            ("twohot", 3000, 160, 512, 2048), ("alllocal", 1500, 64, 64, 4096), ("hot", 4096, 224, 2048, None),
            ("hot", 3000, 64, "default", None), ("one", 513, 64, 1, None))


def fixtures_pipeline(runner, fin):
    for i, (kind, m, lo, mr, cap) in enumerate(T6_CASES):
        ok, det = pipeline_case(runner, fin, kind, m, lo, 60 + i, min_routes=mr, cap=cap)
        check(f"T6 run_regrouped with hot experts == the direct per-token formula bit for bit: {kind} M = {m} lo = {lo} "
              f"min_routes={mr}" + (f", REGROUP_MAX_ROWS {cap}" if cap else ""), ok and det["decoded"] > 0, det)


def call_log(runner, fin, ids, lo, *, v2f):
    """The calls of one run_regrouped on the stand-in, as comparable records."""
    log = []
    ext = SW.StandInExt(CONSTS, lo=lo)
    real = ext.wgs_moe_forward

    def launch(w, scratch, x, idv, tw, out, lo_, nloc, grid):
        log.append(["launch", x.shape[0], hashlib.md5(x.contiguous().view(torch.int16).numpy().tobytes()).hexdigest(),
                    hashlib.md5(idv.numpy().tobytes()).hexdigest()])
        return real(w, scratch, x, idv, tw, out, lo_, nloc, grid)

    ext.wgs_moe_forward = launch
    fast = runner.FastMoe(weights=[torch.zeros(1) for _ in range(5)], local_start=lo, defines=(), ext=ext,
                          post_expert_norm=FakeNorm, device=torch.device("cpu"))
    saved = runner.count_routes, runner.plan_routes, runner.copy_route_rows, fin.route_norm_weighted_sum
    oc, op, oy = saved[:3]

    def cr(i, lo_):
        r = oc(i, lo_)
        log.append(["count_routes", i.shape[0], r[2]])
        return r

    def pr(le, c, h, *, lo):
        p = op(le, c, h, lo=lo)
        log.append(["plan_routes", p.rows, hashlib.md5(p.pos.numpy().tobytes()).hexdigest()])
        return p

    def cp(y, ybuf, a, b):
        log.append(["copy_route_rows", a, b])
        return oy(y, ybuf, a, b)

    ref = SW.RefFinalize()

    def fz(y, pos, s, out, *, eps):
        log.append(["finalize", y.shape[0], pos.shape[0], hashlib.md5(pos.numpy().tobytes()).hexdigest()])
        return ref(y, pos, s, out, eps=eps)

    runner.count_routes, runner.plan_routes, runner.copy_route_rows, fin.route_norm_weighted_sum = cr, pr, cp, fz
    try:
        m = ids.shape[0]
        g = torch.Generator().manual_seed(5)
        x = torch.randn((m, 4096), generator=g).to(torch.bfloat16)
        tw = torch.full((m, 8), 0.125)
        out = torch.empty((m, 4096), dtype=torch.bfloat16)
        with cpu_device_facts():
            try:
                runner.run_regrouped(fast, x, ids, tw, out)
            except Exception as exc:  # noqa: BLE001 - a call that raises is recorded, so the logs differ
                log.append(["error", f"{type(exc).__name__}: {exc}"[:200]])
        log.append(["out", hashlib.md5(out.view(torch.int16).numpy().tobytes()).hexdigest()])
    finally:
        runner.count_routes, runner.plan_routes, runner.copy_route_rows, fin.route_norm_weighted_sum = saved
    return log


LOG_CASES = (("uniform", 3000, 64), ("skewed", 2500, 0), ("alllocal", 4096, 64), ("hot", 3000, 64))


def fixtures_call_log(runner, fin, tree, ref_tree):
    proc = subprocess.run([sys.executable, "-I", "-B", __file__, "--emit-log", "--tree", str(ref_tree)],
                          capture_output=True, text=True)
    try:
        v2e = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:  # noqa: BLE001
        check("T6 the v2e tree's call log was written", False, f"{type(exc).__name__}: {proc.stderr[-300:]}")
        return
    for (kind, m, lo), ref_log in zip(LOG_CASES, v2e):
        mine = call_log(runner, fin, routing(kind, m, lo, 31), lo, v2f=True)
        check(f"T6 with no hot expert (FastMoe without prmt, the default threshold), run_regrouped makes exactly v2e's "
              f"calls: {kind} M = {m} ({len(mine)} calls: count_routes, plan_routes, launches with their inputs, "
              f"copy_route_rows, finalize, the output)", mine == ref_log, {"v2f": len(mine), "v2e": len(ref_log)})


# ------------------------------------------------------------------------------------------------ S-set
def fixtures_sset_plan(runner):
    """T5's invariants (hot set, cold plan, hot rows, tiles, merged pos) on the v28 run's counts, at the default
    threshold, for every set, item (at its rank's first expert) and size; the routing reproduces the counts exactly."""
    data = sset.load()
    thr = runner.DECODE_ONCE_MIN_ROUTES
    for kind in ("S", "R", "U"):
        for t in data["shapes"]:
            fails, hot = [], []
            for i, item in enumerate(data["items"]):
                counts = data[kind][str(t)][item]
                lo = sset.rank_lo(item)
                ids = sset.ids_from_counts(counts, t, lo, 300 + i)
                v = ids.to(torch.int64) - lo
                got = torch.bincount(v[(v >= 0) & (v < 32)], minlength=32).tolist()
                ok, det = hot_invariants(runner, ids, lo, thr)
                want = sum(1 for c in counts if c >= thr)
                hot.append(det.get("hot", 0))
                if got != counts or not ok or det.get("hot", 0) != want:
                    fails.append({"item": item, "counts_reproduced": got == counts, "want_hot": want, **det})
            check(f"T5 S-set {kind} T = {t} ({len(data['items'])} items, the v28 run's counts reproduced): plan_hot_rows, "
                  f"mask_experts and the merged pos; hot experts per item {sorted(set(hot))}", not fails, fails[:2])


SSET_PIPELINE = ((8192, "L59.r0"), (8704, "L59.r2"), (12288, "L6.r3"), (16384, "L38.r1"))
SPEC_MIN_ROUTES = 2048  # DECISION_fable.md 3.2: DECODE_ONCE_MIN_ROUTES = 32 x JOB_TOKENS


def fixtures_sset_pipeline(runner, fin):
    """T6 on S's counts through the production entry (forward_regrouped, the default thresholds) at the sizes that
    regroup; the experts decoded once must be exactly the ones with the spec's 2,048 routes or more (one pass)."""
    data = sset.load()
    thr = SPEC_MIN_ROUTES
    for t, item in SSET_PIPELINE:
        counts = data["S"][str(t)][item]
        lo = sset.rank_lo(item)
        ids = sset.ids_from_counts(counts, t, lo, 700 + t)
        want_hot = [e for e, c in enumerate(counts) if c >= thr]
        regroups = t >= runner.regroup_min_tokens(8, 256)
        t0 = time.time()
        ok, det = pipeline_case(runner, fin, "S", t, lo, 800 + t, min_routes="default", ids=ids)
        det["seconds"] = round(time.time() - t0, 1)
        check(f"T6 S-set S T = {t} ({item}, lo = {lo}; {len(want_hot)} experts with {thr} routes or more: "
              f"{sorted(counts, reverse=True)[:len(want_hot)]}) through forward_regrouped == the direct per-token formula "
              f"bit for bit, one pass, decoded once: exactly those experts",
              regroups and ok and det.get("passes") == 1 and det.get("hot_decoded") == want_hot,
              {"want_hot": want_hot, **det})


# ------------------------------------------------------------------------------------------------ T8
def shift_pos_hot(orig):
    def wrapped(*a, **k):
        hp = orig(*a, **k)
        return hp._replace(pos=torch.where(hp.pos >= 0, hp.pos + 1, hp.pos))
    return wrapped


def swap_tiles(orig):
    def wrapped(*a, **k):
        hp = orig(*a, **k)
        if len(hp.experts) > 1:
            i, j = hp.first_row[0] // 128, hp.first_row[1] // 128
            ts, te = hp.tile_slot.clone(), hp.tile_expert.clone()
            ts[i], ts[j], te[i], te[j] = hp.tile_slot[j], hp.tile_slot[i], hp.tile_expert[j], hp.tile_expert[i]
            hp = hp._replace(tile_slot=ts, tile_expert=te)
        return hp
    return wrapped


def skip_group(orig):
    calls = [0]

    def wrapped(*a, **k):
        calls[0] += 1
        if calls[0] != 1:
            orig(*a, **k)
    return wrapped


def fixtures_planted(runner, fin):
    for name, hooks in (("a shifted pos_hot (plan_hot_rows wrapped)", {"plan_hot_rows": shift_pos_hot}),
                        ("a swapped tile expert (plan_hot_rows wrapped)", {"plan_hot_rows": swap_tiles}),
                        ("a skipped group (_hot_group wrapped)", {"_hot_group": skip_group})):
        res = [pipeline_case(runner, fin, kind, m, lo, 950, min_routes=mr, hooks=hooks)[0]
               for kind, m, lo, mr in (("twohot", 2500, 0, 1024), ("skewed", 3000, 96, 64))]
        check(f"T8 T6 fails with {name}, on twohot M = 2500 and skewed M = 3000", not any(res), res)


# ------------------------------------------------------------------------------------------------ T9
def defs(path: Path) -> dict:
    return {getattr(n, "name", None): ast.dump(n) for n in ast.parse(path.read_text()).body if getattr(n, "name", None)}


def loop_and_finalize(path: Path) -> list:
    fn = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "_regroup_pass")
    keep = []
    for s in fn.body:
        text = ast.unparse(s)
        if isinstance(s, ast.For) and "range(0, plan.rows, CHUNK_TOKENS)" in text:
            keep.append(ast.dump(s))
        if text.startswith("finalize.route_norm_weighted_sum(") or text.startswith("ybuf = ") or text.startswith("xbuf, obuf = "):
            keep.append(ast.dump(s))
        if isinstance(s, ast.If) and text.startswith("if sum(host_counts) == 0"):
            keep.append(ast.dump(s))
    return keep


def fixtures_identity(tree: Path, ref: Path):
    md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()  # noqa: E731
    files = [f"{PKG}/csrc/{n}" for n in ("wgs_api.h", "wgs_common.cuh", "wgs_kernel.cuh", "wgs_launch.cu", "wgs_pipeline.cuh")]
    files += [f"{PKG}/finalize.py", f"{PKG}/build.py", f"{PKG}/packing.py", *BASE_FILES]
    same = {f.rsplit("/", 1)[1]: md5(tree / f) == md5(ref / f) for f in files}
    check("T9 byte-identical to v2e's tree: the five csrc files, finalize.py, build.py, packing.py and the five base files",
          all(same.values()) and len(same) == 13, same)
    a, b = defs(tree / PKG / "runner.py"), defs(ref / PKG / "runner.py")
    names = ("count_routes", "plan_routes", "copy_route_rows", "RoutePlan", "regroup_min_tokens", "regroup_rows_cap", "run",
             "shared_state", "_make_scratch")
    same = {n: a.get(n) == b.get(n) and a.get(n) is not None for n in names}
    check("T9 runner.py: count_routes, plan_routes, copy_route_rows, RoutePlan, regroup_min_tokens, regroup_rows_cap, run "
          "(the chunk loop), shared_state and _make_scratch AST-identical to v2e's", all(same.values()), same)
    la, lb = loop_and_finalize(tree / PKG / "runner.py"), loop_and_finalize(ref / PKG / "runner.py")
    check("T9 _regroup_pass: the launch loop, the ybuf / xbuf / obuf views, the empty-call branch and the finalize call "
          "are v2e's statements (AST-identical)", la == lb and len(la) == 5, {"v2f": len(la), "v2e": len(lb)})


CONSTS = None


def main() -> int:
    global CONSTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--ref-tree")  # v2e's tree
    ap.add_argument("--out", default=str(HERE / "out/hot_cpu.json"))
    ap.add_argument("--emit-log", action="store_true")
    a = ap.parse_args()
    tree = Path(a.tree)
    CONSTS = SW.csrc_constants(tree)
    runner, fin = load(tree)
    torch.manual_seed(0)
    if a.emit_log:
        print(json.dumps([call_log(runner, fin, routing(k, m, lo, 31), lo, v2f=False) for k, m, lo in LOG_CASES]))
        return 0
    t0 = time.time()
    ref = Path(a.ref_tree)
    for fn, args in ((fixtures_identity, (tree, ref)), (fixtures_plan, (runner,)), (fixtures_split, (runner, fin)),
                     (fixtures_pipeline, (runner, fin)), (fixtures_call_log, (runner, fin, tree, ref)),
                     (fixtures_planted, (runner, fin)), (fixtures_sset_plan, (runner,)),
                     (fixtures_sset_pipeline, (runner, fin))):
        try:
            fn(*args)
        except Exception as exc:  # noqa: BLE001 - a group that raises is a failed check; the other groups still run
            import traceback

            traceback.print_exc()
            check(f"{fn.__name__} ran to its end", False, f"{type(exc).__name__}: {exc}")
    n_ok = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"HOT_CPU {n_ok}/{len(RESULTS)} OK in {time.time() - t0:.0f}s")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"results": RESULTS}, indent=1) + "\n")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
