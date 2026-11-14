#!/usr/bin/env python3
"""v2e edits, applied in place to a tree of v2d (11cb23e8; tests/make_tree.sh of the v2d packet).

  python3 -I -B serving/m0e_v2e_20261114/tools/v2e_edits.py <tree>

The large-call path of serving/m0e_v2e_20261114/DECISION_fable.md section 3 (md5 5c73b1e5...): routes regrouped by
local expert in front of the unchanged WGS kernel, a per-token sum in Triton (finalize.py, new), an eager node of
SGLang's breakable prefill graph for calls of regroup_min_tokens tokens or more, and the fast-MoE summary line logged
again after graph capture and KV sizing.
  runner.py     JOB_TOKENS, REGROUP_JOBS_PER_EXPERT, REGROUP_MAX_ROWS, regroup_min_tokens, regroup_rows_cap,
                count_routes, plan_routes, copy_route_rows, run_regrouped; two launch buffers in shared_state;
                FastMoe.forward_regrouped (FastMoe.forward's checks move into FastMoe._check_call, unchanged)
  finalize.py   new: _route_norm_weighted_sum_kernel and route_norm_weighted_sum (tools/finalize_py.txt)
  selftest.py   regroup_statistic, check_regroup (REGROUP_BOUND = MIXED_BOUND)
  admission.py  the regroup check once per process and build (_check_regroup); SUMMARY_FORMAT, log_summary
  __init__.py   the module list names finalize
  srt/layers/muse_spark/muse_spark_fp4_moe.py   _fast_moe_eligible, _takes_large_call_node, _large_call_node (an
                eager node with a capture stub), _marlin_finalized (stock's tail, moved unchanged), the dispatch
  srt/layers/muse_spark/muse_spark_nvfp4_moe.py layer._fast_moe_eligible = eligible
  srt/models/muse_spark.py      MuseSparkTextForCausalLM.log_startup_summary
  srt/managers/scheduler.py     the optional model hook after the post-capture KV sizing block
Every edit replaces one exact old text that must occur exactly once; any miss aborts before a write. csrc/, build.py,
packing.py and environ.py are checked byte-unchanged.
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = "python/sglang/srt/layers/moe/muse_spark_wgs"
FP4 = "python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py"
HOOK = "python/sglang/srt/layers/muse_spark/muse_spark_nvfp4_moe.py"
MODEL = "python/sglang/srt/models/muse_spark.py"
SCHED = "python/sglang/srt/managers/scheduler.py"
UNTOUCHED = [f"{PKG}/build.py", f"{PKG}/packing.py", f"{PKG}/csrc/wgs_api.h", f"{PKG}/csrc/wgs_common.cuh",
             f"{PKG}/csrc/wgs_kernel.cuh", f"{PKG}/csrc/wgs_launch.cu", f"{PKG}/csrc/wgs_pipeline.cuh",
             "python/sglang/srt/environ.py"]

EDITS = [
    # ------------------------------------------------------------------ runner.py
    (f"{PKG}/runner.py", '''\
"""The prepared fast MoE state of one layer and its forward (chunked launches of the WGS kernel)."""

from __future__ import annotations

import torch

HIDDEN = 4096
''', '''\
"""The prepared fast MoE state of one layer and its forward: chunked launches of the WGS kernel, and for large
calls the same kernel on routes regrouped by local expert (run_regrouped)."""

from __future__ import annotations

from typing import NamedTuple

import torch

from sglang.srt.layers.moe.muse_spark_wgs import finalize

HIDDEN = 4096
'''),
    (f"{PKG}/runner.py", '''\
_WGS_XROWS = _EMAX + 8 * (32 + _EMAX // 32 + 8)
''', '''\
_WGS_XROWS = _EMAX + 8 * (32 + _EMAX // 32 + 8)

# Large calls (run_regrouped): this rank's routes sorted by local expert into slots of JOB_TOKENS rows of one expert,
# CHUNK_TOKENS rows per launch, so every job of a launch carries JOB_TOKENS tokens (the kernel's largest job, FT_T in
# csrc/wgs_common.cuh) and an expert's weights stream once per JOB_TOKENS routes instead of once per chunk. A call
# regroups when it gives each expert REGROUP_JOBS_PER_EXPERT full jobs on average (regroup_min_tokens). One pass holds
# at most REGROUP_MAX_ROWS rows (16 KB of FP32 route output each); a larger call is split.
JOB_TOKENS = 64
REGROUP_JOBS_PER_EXPERT = 4
REGROUP_MAX_ROWS = 24576
# The post-expert norm's eps: admission requires it, and the kernel compiles it in.
POST_NORM_EPS = 1e-8
# Why the load-time regroup check failed in this process (admission); if it did, large calls run the chunk loop.
REGROUP_FAILED: list = []
'''),
    (f"{PKG}/runner.py", '''\
        _SHARED[idx] = {
            "scratch": _make_scratch(dev),
            "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
        }
''', '''\
        _SHARED[idx] = {
            "scratch": _make_scratch(dev),
            "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
            # a regrouped launch's gathered rows, and the kernel's own sum of them (not used; see run_regrouped)
            "xbuf": torch.zeros(
                (CHUNK_TOKENS, HIDDEN), dtype=torch.bfloat16, device=dev
            ),
            "obuf": torch.zeros(
                (CHUNK_TOKENS, HIDDEN), dtype=torch.bfloat16, device=dev
            ),
        }
'''),
    (f"{PKG}/runner.py", '''\
    def forward(
        self,
        *,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        post_expert_norm,
    ):
        # Host-side metadata checks only (graph-safe). The checkpoint weights are gone, so a mismatch cannot
''', '''\
    def forward(
        self,
        *,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        post_expert_norm,
    ):
        self._check_call(hidden_states, topk_ids, topk_weights, post_expert_norm)
        return run(self, x=hidden_states, ids=topk_ids, tw=topk_weights)

    def forward_regrouped(
        self,
        *,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        post_expert_norm,
        out: torch.Tensor,
    ) -> None:
        """A large call (the experts layer's eager graph node): forward's result, written to out, from the kernel
        run on routes regrouped by expert; the chunk loop if the load-time regroup check failed in this process."""
        self._check_call(hidden_states, topk_ids, topk_weights, post_expert_norm)
        if (
            out.shape != hidden_states.shape
            or out.dtype != torch.bfloat16
            or out.device != self.device
            or not out.is_contiguous()
        ):
            raise RuntimeError(
                f"fast MoE: want a contiguous bf16 output shaped like the input, got {out.dtype} {tuple(out.shape)}"
            )
        if REGROUP_FAILED:
            out.copy_(run(self, x=hidden_states, ids=topk_ids, tw=topk_weights))
            return
        run_regrouped(self, x=hidden_states, ids=topk_ids, tw=topk_weights, out=out)

    def _check_call(self, hidden_states, topk_ids, topk_weights, post_expert_norm):
        # Host-side metadata checks only (graph-safe). The checkpoint weights are gone, so a mismatch cannot
'''),
    (f"{PKG}/runner.py", '''\
            raise RuntimeError(
                f"fast MoE: want top-{TOP_K} ids/weights, got {tuple(topk_ids.shape)} / {tuple(topk_weights.shape)}"
            )
        return run(self, x=hidden_states, ids=topk_ids, tw=topk_weights)
''', '''\
            raise RuntimeError(
                f"fast MoE: want top-{TOP_K} ids/weights, got {tuple(topk_ids.shape)} / {tuple(topk_weights.shape)}"
            )
'''),
    (f"{PKG}/runner.py", '''\
            fast.local_start,
            LOCAL_EXPERTS,
            sh["grid"],
        )
    return out
''', '''\
            fast.local_start,
            LOCAL_EXPERTS,
            sh["grid"],
        )
    return out


class RoutePlan(NamedTuple):
    """One regrouped pass (plan_routes): rows in expert order, in slots of JOB_TOKENS rows of one expert.

    rows: a multiple of JOB_TOKENS. row_token [rows] int64: each row's token (padding rows: token 0).
    row_ids [rows, TOP_K] int32: column 0 the global id of the row's expert (padding rows too), then -1.
    row_tw [rows, TOP_K] FP32 zeros: the kernel's own sum of the rows is not used.
    pos [M, TOP_K] int32: the row of each local (token, slot), -1 for the other slots.
    """

    rows: int
    row_token: torch.Tensor
    row_ids: torch.Tensor
    row_tw: torch.Tensor
    pos: torch.Tensor


def regroup_min_tokens(top_k: int, global_experts: int) -> int:
    """The smallest call that regroups: tokens x top_k >= REGROUP_JOBS_PER_EXPERT x JOB_TOKENS x global experts."""
    routes = REGROUP_JOBS_PER_EXPERT * JOB_TOKENS * global_experts
    return -(-routes // top_k)


def regroup_rows_cap(m: int) -> int:
    """Rows of a pass's route output for m tokens: a bound for any routing (TOP_K routes per token plus at most
    JOB_TOKENS - 1 padding rows per expert) in whole launches, at most REGROUP_MAX_ROWS. It depends on m only, so
    the allocator sees one size per token count."""
    bound = TOP_K * m + LOCAL_EXPERTS * (JOB_TOKENS - 1)
    return min(REGROUP_MAX_ROWS, CHUNK_TOKENS * -(-bound // CHUNK_TOKENS))


def count_routes(ids: torch.Tensor, lo: int) -> tuple:
    """(the local expert of each (token, slot), LOCAL_EXPERTS where it is not this rank's; the routes per local
    expert on the device; the same counts as host ints). The host copy is a regrouped pass's one sync."""
    local = ids.to(torch.int64) - lo
    le = torch.where((local >= 0) & (local < LOCAL_EXPERTS), local, LOCAL_EXPERTS)
    counts = torch.bincount(le.view(-1), minlength=LOCAL_EXPERTS + 1)[:LOCAL_EXPERTS]
    return le, counts, counts.tolist()


def plan_routes(
    le: torch.Tensor, counts: torch.Tensor, host_counts: list, *, lo: int
) -> RoutePlan:
    """The rows of a regrouped pass, from count_routes: this rank's routes in (expert, token, slot) order, each
    expert's padded to whole slots of JOB_TOKENS rows. A launch of CHUNK_TOKENS rows then holds whole slots of one
    route per row, and the kernel's own expert sort (route() in csrc/wgs_common.cuh, stable in entry order) keeps
    them in row order, so a launch's ybuf rows are its rows. Padding rows run token 0 through their slot's expert
    (finite work that pos never points to)."""
    m = le.shape[0]
    n = m * TOP_K
    dev = le.device
    routes = sum(host_counts)
    rows = sum(JOB_TOKENS * -(-c // JOB_TOKENS) for c in host_counts)
    flat = le.view(-1)
    # One sort of unique keys: the local routes come first, by (expert, token, slot).
    entry = torch.sort(flat * n + torch.arange(n, device=dev)).indices[:routes]
    expert = flat[entry]
    slot_rows = (counts + JOB_TOKENS - 1) // JOB_TOKENS * JOB_TOKENS
    start = torch.cumsum(slot_rows, 0) - slot_rows  # each expert's first row
    first = torch.cumsum(counts, 0) - counts  # each expert's first sorted route
    row = start[expert] + torch.arange(routes, device=dev) - first[expert]
    row_token = torch.zeros(rows, dtype=torch.int64, device=dev)
    row_token[row] = entry // TOP_K
    row_ids = torch.full((rows, TOP_K), -1, dtype=torch.int32, device=dev)
    row_ids[:, 0] = lo + torch.repeat_interleave(
        torch.arange(LOCAL_EXPERTS, device=dev), slot_rows, output_size=rows
    )
    pos = torch.full((n,), -1, dtype=torch.int32, device=dev)
    pos[entry] = row.to(torch.int32)
    row_tw = torch.zeros((rows, TOP_K), dtype=torch.float32, device=dev)
    return RoutePlan(rows, row_token, row_ids, row_tw, pos.view(m, TOP_K))


def copy_route_rows(y: torch.Tensor, ybuf: torch.Tensor, a: int, b: int) -> None:
    """Rows a..b of a pass: one launch's per-route FP32 output, which the kernel leaves in ybuf in the launch's
    row order (see plan_routes)."""
    y[a:b].copy_(ybuf[: b - a])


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
    ybuf = sh["scratch"][1][_EMAX : _EMAX + CHUNK_TOKENS * HIDDEN].view(
        CHUNK_TOKENS, HIDDEN
    )
    xbuf, obuf = sh["xbuf"], sh["obuf"]
    for a in range(0, plan.rows, CHUNK_TOKENS):
        b = min(plan.rows, a + CHUNK_TOKENS)
        torch.index_select(x, 0, plan.row_token[a:b], out=xbuf[: b - a])
        fast.ext.wgs_moe_forward(
            fast.weights,
            sh["scratch"],
            xbuf[: b - a],
            plan.row_ids[a:b],
            plan.row_tw[a:b],
            obuf[: b - a],
            fast.local_start,
            LOCAL_EXPERTS,
            sh["grid"],
        )
        copy_route_rows(y, ybuf, a, b)
    finalize.route_norm_weighted_sum(y, plan.pos, tw, out, eps=POST_NORM_EPS)
'''),
    # ------------------------------------------------------------------ selftest.py
    (f"{PKG}/selftest.py", '''\
_EMPTY_TOKENS = (8, 40)  # a decode-width launch and a wider one
''', '''\
_EMPTY_TOKENS = (8, 40)  # a decode-width launch and a wider one
# The large-call path's check (admission runs it once per process and build): mixed-route tokens through
# runner.run_regrouped against the chunk loop, on mixed_statistic with the mixed check's bound. A plumbing check (a
# wrong row map or expert, a lost launch), not an agreement bound.
REGROUP_BOUND = MIXED_BOUND
_REGROUP_TOKENS = 1536
_REGROUP_SEED = 6161
'''),
    (f"{PKG}/selftest.py", '''\
    if not worst < MIXED_BOUND:
        raise AdmissionRejected(
            f"mixed routes: worst row error {worst:.3g} of its route weight (bound {MIXED_BOUND})"
        )
    return f"mixed:{worst:.2g}"
''', '''\
    if not worst < MIXED_BOUND:
        raise AdmissionRejected(
            f"mixed routes: worst row error {worst:.3g} of its route weight (bound {MIXED_BOUND})"
        )
    return f"mixed:{worst:.2g}"


def regroup_statistic(fast, layer) -> float:
    """The regroup check's statistic: mixed_statistic of runner.run_regrouped against runner.run on 1,536 tokens
    with 0 to 3 local routes each (AdmissionRejected on a nonfinite value or a nonzero row without a local route)."""
    lo, dev = fast.local_start, fast.device
    x, ids, tw, n_local = mixed_batch(
        _REGROUP_TOKENS, layer.global_num_experts, lo, _REGROUP_SEED, dev
    )
    loop = runner.run(fast, x=x, ids=ids, tw=tw)
    got = torch.empty_like(loop)
    runner.run_regrouped(fast, x=x, ids=ids, tw=tw, out=got)
    return mixed_statistic(out=got, ref=loop, ids=ids, tw=tw, lo=lo, n_local=n_local)


def check_regroup(fast, layer, *, check_time: Callable[[str], None]) -> str:
    """The large-call path against the chunk loop; it also compiles finalize's kernel, inside the layer deadline."""
    check_time("regroup check")
    worst = regroup_statistic(fast, layer)
    if not worst < REGROUP_BOUND:
        raise AdmissionRejected(
            f"regrouped routes vs the chunk loop: worst row error {worst:.3g} of its route weight (bound {REGROUP_BOUND})",
            kind="regroup check",
        )
    return f"regroup:{worst:.2g}"
'''),
    # ------------------------------------------------------------------ admission.py
    (f"{PKG}/admission.py", '''\
- The loose mixed-route check runs exactly once per build (device and scale format) and process, on
  the first layer of that build that passed its own checks. If it fails, that layer and every later
  layer of the build keep stock; no layer of the build has been admitted before it ran.
''', '''\
- The loose mixed-route check runs exactly once per build (device and scale format) and process, on
  the first layer of that build that passed its own checks. If it fails, that layer and every later
  layer of the build keep stock; no layer of the build has been admitted before it ran.
- The large-call path (runner.run_regrouped) is checked against the chunk loop once per build and
  process, after the mixed-route check. Its failure or error keeps the layer fast and turns
  regrouping off for the process: large calls then run the chunk loop.
'''),
    (f"{PKG}/admission.py", '''\
_MIXED: dict = {}
''', '''\
_MIXED: dict = {}
# (device index, defines) -> "passed" or "failed" (the regroup check).
_REGROUP: dict = {}
'''),
    (f"{PKG}/admission.py", '''\
            summary += " " + selftest.check_mixed(fast, layer, check_time=check)
            _MIXED[key] = "passed"
''', '''\
            summary += " " + selftest.check_mixed(fast, layer, check_time=check)
            _MIXED[key] = "passed"
        if key not in _REGROUP:
            summary += " " + _check_regroup(
                fast, layer, key=key, where=where, check=check
            )
'''),
    (f"{PKG}/admission.py", '''\
def _weight_slots(layer, *, banks: tuple, norm_w: torch.Tensor) -> list:
''', '''\
def _check_regroup(fast, layer, *, key: tuple, where: str, check) -> str:
    """The large-call path's check, once per build and process. A failure (or any error) does not reject the
    layer: regrouping is off for the process, and large calls run the chunk loop inside their graph node. The
    damage check after the layer's checks (_prepare) still covers its launches."""
    try:
        text = selftest.check_regroup(fast, layer, check_time=check)
    except Exception as exc:  # noqa: BLE001 - see above
        _REGROUP[key] = "failed"
        runner.REGROUP_FAILED.append(f"{type(exc).__name__}: {exc}")
        logger.warning(
            "%s: large calls keep the chunk loop (regroup check: %s: %s)",
            where,
            type(exc).__name__,
            exc,
        )
        return "regroup:off"
    _REGROUP[key] = "passed"
    return text


def _weight_slots(layer, *, banks: tuple, norm_w: torch.Tensor) -> list:
'''),
    (f"{PKG}/admission.py", '''\
def _rank_label() -> str:
''', '''\
# The line log_summary writes (no rank in the text: the log prefix has it). The last field is "on", "off (no fast
# layer)" or "off (the load-time regroup check failed)".
SUMMARY_FORMAT = (
    "[fast-moe] %d experts layers: %d fast, %d stock Marlin (reasons: %s); "
    "calls of %d tokens or more regroup routes by expert: %s"
)


def log_summary(*, min_tokens: int) -> None:
    """Log this process's layer outcomes once more, with the large-call path's state. The model calls it after
    graph capture and KV sizing, near the end of startup. Nothing if no experts layer was prepared here."""
    stock = sum(_LEDGER["stock"].values())
    if _LEDGER["fast"] + stock == 0:
        return
    if runner.REGROUP_FAILED:
        regroup = "off (the load-time regroup check failed)"
    elif _LEDGER["fast"] == 0:
        regroup = "off (no fast layer)"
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


def _rank_label() -> str:
'''),
    # ------------------------------------------------------------------ __init__.py
    (f"{PKG}/__init__.py", '''\
Modules: build (kernel source and build), packing (bank layout and its inverse), runner (forward),
selftest (load-time arithmetic checks), admission (preconditions, fault policy, orchestration).
''', '''\
Modules: build (kernel source and build), packing (bank layout and its inverse), runner (forward; large
calls regroup routes by expert), finalize (the per-token sum of a regrouped call), selftest (load-time
arithmetic checks), admission (preconditions, fault policy, orchestration).
'''),
    # ------------------------------------------------------------------ muse_spark_fp4_moe.py
    (FP4, '''\
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
''', '''\
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.muse_spark_wgs.runner import regroup_min_tokens
'''),
    (FP4, '''\
from sglang.srt.layers.quantization.base_config import QuantizationConfig
''', '''\
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
'''),
    (FP4, '''\
    # Experts layers built with the Marlin backend in this process.
    num_marlin_layers = 0
''', '''\
    # Experts layers built with the Marlin backend in this process.
    num_marlin_layers = 0
    # Set at load by MuseSparkNvFp4FusedMoEMethod: the fast MoE's eligibility (its switch and the model
    # configuration, the same on every rank). Large calls of an eligible layer run as one graph node.
    _fast_moe_eligible = False
'''),
    (FP4, '''\
        if pre_expert_norm is not None:
            hidden_states = pre_expert_norm(hidden_states)
        if self.fast_moe is not None:
''', '''\
        if pre_expert_norm is not None:
            hidden_states = pre_expert_norm(hidden_states)
        if self._takes_large_call_node(hidden_states.shape[0]):
            output = torch.empty(
                (hidden_states.shape[0], self.hidden_size),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            self._large_call_node(
                hidden_states, topk_scores, topk_ids, post_expert_norm, output
            )
            return output
        if self.fast_moe is not None:
'''),
    (FP4, '''\
                post_expert_norm=post_expert_norm,
            )
        expert_outputs, local_topk_ids = self._marlin_expert_outputs(
            hidden_states, topk_scores, topk_ids
        )
''', '''\
                post_expert_norm=post_expert_norm,
            )
        return self._marlin_finalized(
            hidden_states, topk_scores, topk_ids, post_expert_norm
        )

    def _marlin_finalized(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        post_expert_norm: nn.Module,
    ) -> torch.Tensor:
        """Stock Marlin's experts and finalize (for _forward_marlin and the large-call node)."""
        expert_outputs, local_topk_ids = self._marlin_expert_outputs(
            hidden_states, topk_scores, topk_ids
        )
'''),
    (FP4, '''\
            out_dtype=hidden_states.dtype,
            slot_expert_ids=local_topk_ids,
        )

    def prepare_input(
''', '''\
            out_dtype=hidden_states.dtype,
            slot_expert_ids=local_topk_ids,
        )

    def _takes_large_call_node(self, num_tokens: int) -> bool:
        """Whether this call runs as one eager node of a breakable prefill graph (or eagerly), where the fast MoE
        regroups its routes by expert. During capture every node is a break that synchronizes all ranks, so this
        reads only what every rank shares: the fast MoE's eligibility, the token count and the capture mode, never
        whether this rank's layer took the fast path. Under any other capture the call is not a node."""
        return (
            self._fast_moe_eligible
            and num_tokens >= regroup_min_tokens(self.top_k, self.global_num_experts)
            and (
                is_in_breakable_cuda_graph()
                or not (get_is_capture_mode() or is_in_tc_piecewise_cuda_graph())
            )
        )

    def _large_call_capture_stub(
        self, hidden_states, topk_scores, topk_ids, post_expert_norm, output
    ) -> None:
        # Capture pass only: record the output address. Warm-up and replay run the real body.
        output.zero_()

    def _large_call_impl(
        self, hidden_states, topk_scores, topk_ids, post_expert_norm, output
    ) -> None:
        if self.fast_moe is not None:
            self.fast_moe.forward_regrouped(
                hidden_states=hidden_states,
                topk_ids=topk_ids,
                topk_weights=topk_scores,
                post_expert_norm=post_expert_norm,
                out=output,
            )
        else:  # this rank keeps stock Marlin for this layer: the stock body, run eagerly
            output.copy_(
                self._marlin_finalized(
                    hidden_states, topk_scores, topk_ids, post_expert_norm
                )
            )

    # An eager node of the breakable prefill graph, as the EP MoE's all-to-all (ep_moe/layer.py).
    _large_call_node = eager_on_graph(capture_stub=_large_call_capture_stub)(
        _large_call_impl
    )

    def prepare_input(
'''),
    # ------------------------------------------------------------------ muse_spark_nvfp4_moe.py (the hook)
    (HOOK, '''\
        eligible = _fast_moe_eligible(layer, group_size=group_size)
        if eligible:
''', '''\
        eligible = _fast_moe_eligible(layer, group_size=group_size)
        # Large calls of an eligible layer run as one graph node on every rank, fast or not.
        layer._fast_moe_eligible = eligible
        if eligible:
'''),
    # ------------------------------------------------------------------ models/muse_spark.py
    (MODEL, '''\
    def get_layers(self):
        return self.model.language_model.layers
''', '''\
    def get_layers(self):
        return self.model.language_model.layers

    def log_startup_summary(self) -> None:
        """The scheduler calls this after graph capture and KV sizing: repeat the fast MoE's per-rank layer
        summary near the end of startup (its first line comes at weight loading). Nothing without the fast MoE."""
        experts = next(
            (m for m in self.modules() if getattr(m, "_fast_moe_eligible", False)),
            None,
        )
        if experts is None:
            return
        try:
            from sglang.srt.layers.moe.muse_spark_wgs import admission, runner
        except Exception:  # noqa: BLE001 - a log line only; the quantization hook logged the failure at load
            return
        top_k, n_experts = experts.top_k, experts.global_num_experts
        admission.log_summary(min_tokens=runner.regroup_min_tokens(top_k, n_experts))
'''),
    # ------------------------------------------------------------------ managers/scheduler.py
    (SCHED, '''\
            self.kv_cache_allocation_time += time.perf_counter() - tic

        if get_model().is_startup_weight_load_overlap:
''', '''\
            self.kv_cache_allocation_time += time.perf_counter() - tic
        log_startup_summary = getattr(model_runner.model, "log_startup_summary", None)
        if log_startup_summary is not None:  # an optional model hook
            log_startup_summary()

        if get_model().is_startup_weight_load_overlap:
'''),
]
NEW_FILES = {f"{PKG}/finalize.py": HERE / "finalize_py.txt"}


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
    print(f"V2E_EDITS OK: {len(EDITS)} replacements in {len(texts)} files, {len(NEW_FILES)} new file; "
          f"{len(UNTOUCHED)} files byte-unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
