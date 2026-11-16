#!/usr/bin/env python3
"""v2f edits, applied in place to a tree of v2e (eaeb7407; tests/make_tree.sh of the v2e packet).

  python3 -I -B serving/m0e_v2f_20261115/tools/v2f_edits.py <tree>

Decode once (serving/m0e_v2f_20261115/DECISION_fable.md section 3, md5 ffdc8178...): inside v2e's large-call node, a local
expert with at least DECODE_ONCE_MIN_ROUTES routes in a pass is decoded once from the bank to a BF16 scratch
(decode.py, new) and multiplied by a BF16 GEMM with the WGS kernel's epilogue (gemm.py, new); every other expert stays on
v2e's regrouped launches. With no such expert, a pass is v2e's.
  runner.py     DECODE_ONCE_MIN_ROUTES, DECODE_GROUP, GEMM_ROWS, DECODE_ONCE_FAILED; FastMoe.prmt / .sc6;
                run_regrouped's min_routes; decode_once_experts, mask_experts, HotPlan, plan_hot_rows, _decode_once,
                _hot_group; the hot part of _regroup_pass (plan_routes, count_routes, copy_route_rows, the launch
                loop and the finalize call unchanged)
  decode.py     new: _decode_block_kernel and decode_experts (tools/decode_py.txt)
  gemm.py       new: _expert_gemm_kernel and gate_up_silu / down_gain (tools/gemm_py.txt)
  selftest.py   DECODE_ONCE_BOUND = MIXED_BOUND, check_decode, decode_once_statistic, check_decode_once
  admission.py  FastMoe(prmt=, sc6=); the decode-once checks once per build and process (_check_decode_once); the
                summary line's decode-once state
  __init__.py   the module list names decode and gemm
Every edit replaces one exact old text that must occur exactly once; any miss aborts before a write. csrc/, build.py,
packing.py, finalize.py and the five base files are checked byte-unchanged.
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = "python/sglang/srt/layers/moe/muse_spark_wgs"
UNTOUCHED = [f"{PKG}/build.py", f"{PKG}/packing.py", f"{PKG}/finalize.py", f"{PKG}/csrc/wgs_api.h",
             f"{PKG}/csrc/wgs_common.cuh", f"{PKG}/csrc/wgs_kernel.cuh", f"{PKG}/csrc/wgs_launch.cu",
             f"{PKG}/csrc/wgs_pipeline.cuh", "python/sglang/srt/environ.py",
             "python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py",
             "python/sglang/srt/layers/muse_spark/muse_spark_nvfp4_moe.py",
             "python/sglang/srt/managers/scheduler.py", "python/sglang/srt/models/muse_spark.py"]

EDITS = [
    # ------------------------------------------------------------------ runner.py
    (f"{PKG}/runner.py", '''\
"""The prepared fast MoE state of one layer and its forward: chunked launches of the WGS kernel, and for large
calls the same kernel on routes regrouped by local expert (run_regrouped)."""

from __future__ import annotations

from typing import NamedTuple

import torch

from sglang.srt.layers.moe.muse_spark_wgs import finalize
''', '''\
"""The prepared fast MoE state of one layer and its forward: chunked launches of the WGS kernel, and for large
calls the same kernel on routes regrouped by local expert (run_regrouped), with the busiest experts decoded once
to BF16 instead (decode_once_experts)."""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch

from sglang.srt.layers.moe.muse_spark_wgs import decode, finalize, gemm, packing
'''),
    (f"{PKG}/runner.py", '''\
REGROUP_FAILED: list = []
''', '''\
REGROUP_FAILED: list = []
# Decode once (_decode_once): in a regrouped pass, an expert with at least DECODE_ONCE_MIN_ROUTES routes leaves the
# kernel's launches. Its weights are decoded once from the bank to a BF16 scratch (decode.py), DECODE_GROUP experts per
# fill, and multiplied by a BF16 GEMM with the kernel's epilogue (gemm.py) on rows padded to GEMM_ROWS per expert. The
# threshold is 32 full jobs: four times the route count at which one decode and its BF16 round trip move as many bytes
# as the kernel's re-reads of the packed expert, once per job.
DECODE_ONCE_MIN_ROUTES = 32 * JOB_TOKENS
DECODE_GROUP = 2
GEMM_ROWS = 128
# Why the load-time decode-once checks failed in this process (admission); if they did, hot experts stay regrouped.
DECODE_ONCE_FAILED: list = []
'''),
    (f"{PKG}/runner.py", '''\
        post_expert_norm,
        device,
    ):
        self.weights = weights
''', '''\
        post_expert_norm,
        device,
        prmt: bool = False,
        sc6: bool = False,
    ):
        self.weights = weights
        # The banks' block-scale format (admission): decode once needs prmt, the decoder's exact range.
        self.prmt, self.sc6 = prmt, sc6
'''),
    (f"{PKG}/runner.py", '''\
def run_regrouped(
    fast: FastMoe,
    x: torch.Tensor,
    ids: torch.Tensor,
    tw: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Global expert ids in, this rank's normalized top-k sum written to out (bf16): run's result, from the kernel
    run on regrouped routes (plan_routes), the per-route rows kept (copy_route_rows) and summed per token in slot
    order (finalize.route_norm_weighted_sum, stock's finalize arithmetic). The jobs differ from run's chunks, so
    stream-K partial sums can group differently in FP32."""
    x = x.contiguous()
    tw = tw.to(torch.float32).contiguous()
    if x.shape[0] == 0:
        return
    _regroup_pass(fast, shared_state(x.device), x=x, ids=ids, tw=tw, out=out)


def _regroup_pass(fast: FastMoe, sh: dict, *, x, ids, tw, out) -> None:
    le, counts, host_counts = count_routes(ids, fast.local_start)
    if sum(host_counts) == 0:
        # no local route: exactly +0, as the kernel and stock give
        out.zero_()
        return
    if sum(JOB_TOKENS * -(-c // JOB_TOKENS) for c in host_counts) > REGROUP_MAX_ROWS:
        # Split the tokens in half: a token has at most TOP_K routes, so small enough halves always fit.
        h = x.shape[0] // 2
        for s in (slice(0, h), slice(h, None)):
            _regroup_pass(fast, sh, x=x[s], ids=ids[s], tw=tw[s], out=out[s])
        return
    plan = plan_routes(le, counts, host_counts, lo=fast.local_start)
    y = torch.empty(
        (regroup_rows_cap(x.shape[0]), HIDDEN), dtype=torch.float32, device=x.device
    )
''', '''\
def run_regrouped(
    fast: FastMoe,
    x: torch.Tensor,
    ids: torch.Tensor,
    tw: torch.Tensor,
    out: torch.Tensor,
    min_routes: Optional[int] = DECODE_ONCE_MIN_ROUTES,
) -> None:
    """Global expert ids in, this rank's normalized top-k sum written to out (bf16): run's result, from the kernel
    run on regrouped routes (plan_routes), the per-route rows kept (copy_route_rows) and summed per token in slot
    order (finalize.route_norm_weighted_sum, stock's finalize arithmetic). The jobs differ from run's chunks, so
    stream-K partial sums can group differently in FP32. Experts with at least min_routes routes in a pass are
    decoded once instead (decode_once_experts; None: never)."""
    x = x.contiguous()
    tw = tw.to(torch.float32).contiguous()
    if x.shape[0] == 0:
        return
    _regroup_pass(
        fast,
        shared_state(x.device),
        x=x,
        ids=ids,
        tw=tw,
        out=out,
        min_routes=min_routes,
    )


def _regroup_pass(
    fast: FastMoe, sh: dict, *, x, ids, tw, out, min_routes: Optional[int]
) -> None:
    le, counts, host_counts = count_routes(ids, fast.local_start)
    if sum(host_counts) == 0:
        # no local route: exactly +0, as the kernel and stock give
        out.zero_()
        return
    hot = decode_once_experts(fast, host_counts, min_routes)
    hot_rows = sum(GEMM_ROWS * -(-host_counts[e] // GEMM_ROWS) for e in hot)
    if hot:
        # The hot experts' routes leave the regrouped launches: the cold plan sees them as not this rank's.
        routed = le, counts, host_counts
        le, counts, host_counts = mask_experts(*routed, hot)
    cold_rows = sum(JOB_TOKENS * -(-c // JOB_TOKENS) for c in host_counts)
    if cold_rows + hot_rows > REGROUP_MAX_ROWS:
        # Split the tokens in half: a token has at most TOP_K routes, so small enough halves always fit.
        h = x.shape[0] // 2
        for s in (slice(0, h), slice(h, None)):
            _regroup_pass(
                fast,
                sh,
                x=x[s],
                ids=ids[s],
                tw=tw[s],
                out=out[s],
                min_routes=min_routes,
            )
        return
    plan = plan_routes(le, counts, host_counts, lo=fast.local_start)
    if hot:
        hot_plan = plan_hot_rows(*routed, hot, base=plan.rows)
    # Hot experts pad to GEMM_ROWS, not JOB_TOKENS: a small pass can need more rows than regroup_rows_cap.
    y = torch.empty(
        (max(regroup_rows_cap(x.shape[0]), plan.rows + hot_rows), HIDDEN),
        dtype=torch.float32,
        device=x.device,
    )
'''),
    (f"{PKG}/runner.py", '''\
        copy_route_rows(y, ybuf, a, b)
    finalize.route_norm_weighted_sum(y, plan.pos, tw, out, eps=POST_NORM_EPS)
''', '''\
        copy_route_rows(y, ybuf, a, b)
    if hot:
        _decode_once(fast, x, hot_plan, y)
        plan = plan._replace(pos=torch.where(plan.pos >= 0, plan.pos, hot_plan.pos))
    finalize.route_norm_weighted_sum(y, plan.pos, tw, out, eps=POST_NORM_EPS)


def decode_once_experts(
    fast: FastMoe, host_counts: list, min_routes: Optional[int]
) -> list:
    """The local experts a pass decodes once, ascending: at least min_routes routes (and at least one). None when
    min_routes is None, when the layer's block scales are not prmt (the decoder's exact range) or when the
    load-time decode-once checks failed in this process."""
    if min_routes is None or DECODE_ONCE_FAILED or not fast.prmt:
        return []
    return [e for e, c in enumerate(host_counts) if c > 0 and c >= min_routes]


def _hot_mask(counts: torch.Tensor, host_counts: list, hot: list) -> torch.Tensor:
    """[LOCAL_EXPERTS + 1] bool on the device: True for the hot experts (the last entry, not this rank's, False).
    Built from the device counts and the hot set's smallest count, so it needs no copy from the host."""
    least = min(host_counts[e] for e in hot)
    assert [e for e, c in enumerate(host_counts) if c >= least] == hot
    return torch.cat(
        (counts >= least, torch.zeros(1, dtype=torch.bool, device=counts.device))
    )


def mask_experts(
    le: torch.Tensor, counts: torch.Tensor, host_counts: list, hot: list
) -> tuple:
    """count_routes's results without the hot experts' routes (they count as not this rank's): plan_routes's input
    for the regrouped launches of a pass that decodes experts once."""
    is_hot = _hot_mask(counts, host_counts, hot)
    return (
        torch.where(is_hot[le], LOCAL_EXPERTS, le),
        torch.where(is_hot[:LOCAL_EXPERTS], 0, counts),
        [0 if e in hot else c for e, c in enumerate(host_counts)],
    )


class HotPlan(NamedTuple):
    """The decode-once rows of a pass (plan_hot_rows): each hot expert's routes in (token, slot) order, padded to whole
    tiles of GEMM_ROWS rows; they sit in the pass's route rows from base on, after the regrouped ones.

    experts: the hot local experts, ascending. first_row [len(experts) + 1]: host ints, each expert's first row and
    the total. rows: that total. base: the first route row. token [rows] int64: each row's token (padding rows: token
    0). tile_slot [rows / GEMM_ROWS] int32: the tile's expert as an index into experts. tile_expert: the same as a
    local expert. pos [M, TOP_K] int32: the route row (base included) of each hot (token, slot), -1 for the others.
    """

    experts: list
    first_row: list
    rows: int
    base: int
    token: torch.Tensor
    tile_slot: torch.Tensor
    tile_expert: torch.Tensor
    pos: torch.Tensor


def plan_hot_rows(
    le: torch.Tensor, counts: torch.Tensor, host_counts: list, hot: list, *, base: int
) -> HotPlan:
    """The decode-once rows of a pass, from count_routes's results and the hot experts (decode_once_experts)."""
    m = le.shape[0]
    n = m * TOP_K
    dev = le.device
    is_hot = _hot_mask(counts, host_counts, hot)
    padded = [GEMM_ROWS * -(-host_counts[e] // GEMM_ROWS) for e in hot]
    first_row = [sum(padded[:i]) for i in range(len(hot) + 1)]
    rows = first_row[-1]
    routes = sum(host_counts[e] for e in hot)
    flat = le.view(-1)
    # One sort of unique keys: the hot routes come first, by (expert, token, slot).
    hot_flat = torch.where(is_hot[flat], flat, LOCAL_EXPERTS)
    key = hot_flat * n + torch.arange(n, device=dev)
    entry = torch.sort(key).indices[:routes]
    expert = flat[entry]
    hot_counts = torch.where(is_hot[:LOCAL_EXPERTS], counts, 0)
    tile_rows = (hot_counts + GEMM_ROWS - 1) // GEMM_ROWS * GEMM_ROWS
    # each hot expert's first row, and its first sorted route
    start = torch.cumsum(tile_rows, 0) - tile_rows
    first = torch.cumsum(hot_counts, 0) - hot_counts
    row = start[expert] + torch.arange(routes, device=dev) - first[expert]
    token = torch.zeros(rows, dtype=torch.int64, device=dev)
    token[row] = entry // TOP_K
    tile_expert = torch.repeat_interleave(
        torch.arange(LOCAL_EXPERTS, device=dev),
        tile_rows // GEMM_ROWS,
        output_size=rows // GEMM_ROWS,
    )
    hot_index = torch.cumsum(is_hot[:LOCAL_EXPERTS].to(torch.int32), 0) - 1
    tile_slot = hot_index[tile_expert]
    pos = torch.full((n,), -1, dtype=torch.int32, device=dev)
    pos[entry] = (row + base).to(torch.int32)
    return HotPlan(
        list(hot),
        first_row,
        rows,
        base,
        token,
        tile_slot.to(torch.int32),
        tile_expert.to(torch.int32),
        pos.view(m, TOP_K),
    )


def _decode_once(fast: FastMoe, x: torch.Tensor, hp: HotPlan, y: torch.Tensor) -> None:
    """The decode-once rows of a pass into y[hp.base:]: per group of DECODE_GROUP experts, one decode of their banks
    to a BF16 scratch, then their rows' gate/up and down GEMMs (_hot_group). The scratch is freed with the pass."""
    slots = min(DECODE_GROUP, len(hp.experts))
    dev = x.device
    wbuf13 = torch.empty(
        (slots, 2 * packing._INTER, HIDDEN), dtype=torch.bfloat16, device=dev
    )
    wbuf2 = torch.empty(
        (slots, HIDDEN, packing._INTER), dtype=torch.bfloat16, device=dev
    )
    abuf = torch.empty((hp.rows, packing._INTER), dtype=torch.bfloat16, device=dev)
    for g0 in range(0, len(hp.experts), DECODE_GROUP):
        _hot_group(fast, x, hp, g0, wbuf13, wbuf2, abuf, y)


def _hot_group(fast: FastMoe, x, hp: HotPlan, g0: int, wbuf13, wbuf2, abuf, y) -> None:
    """Experts hp.experts[g0 : g0 + DECODE_GROUP]: decoded into the scratch, then their rows' two GEMMs."""
    group = hp.experts[g0 : g0 + DECODE_GROUP]
    r0, r1 = hp.first_row[g0], hp.first_row[g0 + len(group)]
    t0, t1 = r0 // GEMM_ROWS, r1 // GEMM_ROWS
    decode.decode_experts(fast.weights[0], group, wbuf13, gated=True, sc6=fast.sc6)
    decode.decode_experts(fast.weights[2], group, wbuf2, gated=False, sc6=fast.sc6)
    gemm.gate_up_silu(
        x,
        hp.token[r0:r1],
        wbuf13,
        hp.tile_slot[t0:t1],
        hp.tile_expert[t0:t1],
        fast.w13_global_scale,
        out=abuf[r0:r1],
        slot_base=g0,
        block_m=GEMM_ROWS,
    )
    gemm.down_gain(
        abuf[r0:r1],
        wbuf2,
        hp.tile_slot[t0:t1],
        hp.tile_expert[t0:t1],
        fast.w2_global_scale,
        fast.norm_weight,
        out=y[hp.base + r0 : hp.base + r1],
        slot_base=g0,
        block_m=GEMM_ROWS,
    )
'''),
    # ------------------------------------------------------------------ selftest.py
    (f"{PKG}/selftest.py", '''\
from sglang.srt.layers.moe.muse_spark_wgs import runner
''', '''\
from sglang.srt.layers.moe.muse_spark_wgs import decode, runner
'''),
    (f"{PKG}/selftest.py", '''\
_REGROUP_SEED = 6161
''', '''\
_REGROUP_SEED = 6161
# The decode-once checks (admission runs them once per process and build, after the regroup check): the decoder against
# the checkpoint dequant bit for bit (check_decode: local experts 0 and 31, in pieces of _DECODE_CHECK_ROWS rows, an
# FP64 piece of 16 MiB), and the regroup check's tokens with every routed expert decoded once against the chunk loop,
# on the same statistic and bound (check_decode_once: a plumbing check, not an agreement bound).
DECODE_ONCE_BOUND = MIXED_BOUND
_DECODE_CHECK_ROWS = 512
_DECODE_SEED = 7272
'''),
    (f"{PKG}/selftest.py", '''\
    return f"regroup:{worst:.2g}"
''', '''\
    return f"regroup:{worst:.2g}"


def check_decode(fast, layer, *, check_time: Callable[[str], None]) -> str:
    """The bank decoder (decode.decode_experts) against the checkpoint dequant, bit for bit: local experts 0 and 31,
    gate/up and down. Runs where the checkpoint tensors still exist (admission); it compiles the decoder."""
    for name, bank, codes, sf, gated in (
        (
            "gate/up",
            fast.weights[0],
            layer.gate_up_proj,
            layer.gate_up_proj_weight_scale,
            True,
        ),
        ("down", fast.weights[2], layer.down_proj, layer.down_proj_weight_scale, False),
    ):
        got = torch.empty(
            (1, codes.shape[1], 2 * codes.shape[2]),
            dtype=torch.bfloat16,
            device=fast.device,
        )
        for e in (0, runner.LOCAL_EXPERTS - 1):
            check_time("decode check")
            decode.decode_experts(bank, [e], got, gated=gated, sc6=fast.sc6)
            for r0 in range(0, codes.shape[1], _DECODE_CHECK_ROWS):
                r1 = r0 + _DECODE_CHECK_ROWS
                want = _dequant(codes[e, r0:r1], sf[e, r0:r1]).to(torch.bfloat16)
                if not torch.equal(
                    got[0, r0:r1].view(torch.int16), want.view(torch.int16)
                ):
                    raise AdmissionRejected(
                        f"decoder: local expert {e}, {name} rows {r0}..{r1 - 1} differ from the checkpoint dequant",
                        kind="decode check",
                    )
    return "decode:exact"


def decode_once_statistic(fast, layer) -> float:
    """The decode-once check's statistic: mixed_statistic of runner.run_regrouped with every routed expert decoded
    once (min_routes=1) against runner.run, on 1,536 tokens with 0 to 3 local routes each."""
    lo, dev = fast.local_start, fast.device
    x, ids, tw, n_local = mixed_batch(
        _REGROUP_TOKENS, layer.global_num_experts, lo, _DECODE_SEED, dev
    )
    loop = runner.run(fast, x=x, ids=ids, tw=tw)
    got = torch.empty_like(loop)
    runner.run_regrouped(fast, x, ids, tw, got, min_routes=1)
    return mixed_statistic(out=got, ref=loop, ids=ids, tw=tw, lo=lo, n_local=n_local)


def check_decode_once(fast, layer, *, check_time: Callable[[str], None]) -> str:
    """The decode-once path against the chunk loop; it also compiles both GEMM variants, inside the layer deadline."""
    check_time("decode-once check")
    worst = decode_once_statistic(fast, layer)
    if not worst < DECODE_ONCE_BOUND:
        raise AdmissionRejected(
            f"decoded-once experts vs the chunk loop: worst row error {worst:.3g} of its route weight (bound {DECODE_ONCE_BOUND})",
            kind="decode-once check",
        )
    return f"decode:{worst:.2g}"
'''),
    # ------------------------------------------------------------------ admission.py
    (f"{PKG}/admission.py", '''\
  regrouping off for the process: large calls then run the chunk loop.
''', '''\
  regrouping off for the process: large calls then run the chunk loop.
- On a layer whose block scales are prmt, the decode-once path (runner._decode_once) is checked once
  per build and process, after the regroup check: the decoder against the checkpoint, then the path
  against the chunk loop. A failure or error keeps the layer fast and regrouped and turns decode
  once off for the process: hot experts then stay on the regrouped launches.
'''),
    (f"{PKG}/admission.py", '''\
_REGROUP: dict = {}
''', '''\
_REGROUP: dict = {}
# (device index, defines) -> "passed" or "failed" (the decode-once checks).
_DECODE: dict = {}
'''),
    (f"{PKG}/admission.py", '''\
        device=layer.gate_up_proj.device,
    )
    t_repack = time.monotonic() - t0 - t_build
''', '''\
        device=layer.gate_up_proj.device,
        prmt=prmt,
        sc6=sc6,
    )
    t_repack = time.monotonic() - t0 - t_build
'''),
    (f"{PKG}/admission.py", '''\
            summary += " " + _check_regroup(
                fast, layer, key=key, where=where, check=check
            )
''', '''\
            summary += " " + _check_regroup(
                fast, layer, key=key, where=where, check=check
            )
        if prmt and key not in _DECODE:
            summary += " " + _check_decode_once(
                fast, layer, key=key, where=where, check=check
            )
'''),
    (f"{PKG}/admission.py", '''\
def _weight_slots(layer, *, banks: tuple, norm_w: torch.Tensor) -> list:
''', '''\
def _check_decode_once(fast, layer, *, key: tuple, where: str, check) -> str:
    """The decode-once path's checks, once per build and process: the decoder against the checkpoint, then the path
    against the chunk loop. A failure (or any error) keeps the layer fast and regrouped: decode once is off for the
    process. The damage check after the layer's checks (_prepare) still covers their launches."""
    try:
        text = selftest.check_decode(fast, layer, check_time=check)
        text += " " + selftest.check_decode_once(fast, layer, check_time=check)
    except Exception as exc:  # noqa: BLE001 - see above
        _DECODE[key] = "failed"
        runner.DECODE_ONCE_FAILED.append(f"{type(exc).__name__}: {exc}")
        logger.warning(
            "%s: hot experts keep the regrouped launches (decode-once check: %s: %s)",
            where,
            type(exc).__name__,
            exc,
        )
        return "decode:off"
    _DECODE[key] = "passed"
    return text


def _weight_slots(layer, *, banks: tuple, norm_w: torch.Tensor) -> list:
'''),
    (f"{PKG}/admission.py", '''\
# The line log_summary writes (no rank in the text: the log prefix has it). The last field is "on", "off (no fast
# layer)" or "off (the load-time regroup check failed)".
SUMMARY_FORMAT = (
    "[fast-moe] %d experts layers: %d fast, %d stock Marlin (reasons: %s); "
    "calls of %d tokens or more regroup routes by expert: %s"
)
''', '''\
# The line log_summary writes (no rank in the text: the log prefix has it). The regroup state is "on", "off (no fast
# layer)" or "off (the load-time regroup check failed)"; the decode-once state "on", "off (no fast layer)" or "off (the
# load-time check failed)".
SUMMARY_FORMAT = (
    "[fast-moe] %d experts layers: %d fast, %d stock Marlin (reasons: %s); "
    "calls of %d tokens or more regroup routes by expert: %s; "
    "experts with %d routes or more in such a call decode once to bf16: %s"
)
'''),
    (f"{PKG}/admission.py", '''\
    else:
        regroup = "on"
    logger.info(
        SUMMARY_FORMAT,
        _LEDGER["fast"] + stock,
        _LEDGER["fast"],
        stock,
        ", ".join(f"{k}: {v}" for k, v in _LEDGER["stock"].most_common()) or "none",
        min_tokens,
        regroup,
    )
''', '''\
    else:
        regroup = "on"
    if _LEDGER["fast"] == 0:
        decode_once = "off (no fast layer)"
    elif runner.DECODE_ONCE_FAILED:
        decode_once = "off (the load-time check failed)"
    else:
        decode_once = "on"
    logger.info(
        SUMMARY_FORMAT,
        _LEDGER["fast"] + stock,
        _LEDGER["fast"],
        stock,
        ", ".join(f"{k}: {v}" for k, v in _LEDGER["stock"].most_common()) or "none",
        min_tokens,
        regroup,
        runner.DECODE_ONCE_MIN_ROUTES,
        decode_once,
    )
'''),
    # ------------------------------------------------------------------ __init__.py
    (f"{PKG}/__init__.py", '''\
Modules: build (kernel source and build), packing (bank layout and its inverse), runner (forward; large
calls regroup routes by expert), finalize (the per-token sum of a regrouped call), selftest (load-time
arithmetic checks), admission (preconditions, fault policy, orchestration).
''', '''\
Modules: build (kernel source and build), packing (bank layout and its inverse), runner (forward; large
calls regroup routes by expert), finalize (the per-token sum of a regrouped call), decode and gemm (the
busiest experts of a large call, decoded once to BF16 and multiplied with the kernel's epilogue), selftest
(load-time arithmetic checks), admission (preconditions, fault policy, orchestration).
'''),
]
NEW_FILES = {f"{PKG}/decode.py": HERE / "decode_py.txt", f"{PKG}/gemm.py": HERE / "gemm_py.txt"}


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def main() -> int:
    tree = Path(sys.argv[1])
    before = {f: md5(tree / f) for f in UNTOUCHED}
    texts = {}
    for f, old, new in EDITS:
        t = texts.setdefault(f, (tree / f).read_text(encoding="utf-8"))
        n = t.count(old)
        if n != 1:
            print(f"EDIT MISS {f}: old text occurs {n} times:\n{old}", file=sys.stderr)
            return 2
        texts[f] = t.replace(old, new, 1)
    for f in NEW_FILES:
        if (tree / f).exists():
            print(f"NEW FILE EXISTS {f}", file=sys.stderr)
            return 2
    for f, t in texts.items():
        (tree / f).write_text(t, encoding="utf-8")
    for f, src in NEW_FILES.items():
        (tree / f).write_bytes(src.read_bytes())
    if before != {f: md5(tree / f) for f in UNTOUCHED}:
        print("UNTOUCHED FILES CHANGED", file=sys.stderr)
        return 3
    print(f"V2F_EDITS OK: {len(EDITS)} replacements in {len(texts)} files, {len(NEW_FILES)} new files; "
          f"{len(UNTOUCHED)} files byte-unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
