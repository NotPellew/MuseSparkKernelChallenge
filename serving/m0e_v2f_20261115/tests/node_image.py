#!/usr/bin/env python3
"""V2E T4b and T5 (DECISION_fable.md 3.8), in the release image (SGLang's own eager_on_graph, BreakableCUDAGraphCapture,
weak_ref_tensor and import chain), on the tree mounted as PYTHONPATH. Run by tools/node_image.sh.

  --mode cpu (CUDA hidden), T4b and the summary line:
    - the model module imports (sglang.srt.models.muse_spark_omni, the architecture's entry class);
    - break counts: MuseSpark1xFp4Experts._forward_marlin of an admitted layer (fast_moe set) and of a fallen-back
      layer (fast_moe None) under a breakable capture (a recording capture object in SGLang's capture context
      variable): the same breaks and barriers, the capture stub in the capture pass, the real body in the replay
      function; no node below regroup_min_tokens, when ineligible, under a non-breakable or tc_piecewise capture;
      the body inline in plain eager and warm-up forwards;
    - admission.log_summary's line (SUMMARY_FORMAT), MuseSparkTextForCausalLM.log_startup_summary and the scheduler's
      call after the post-capture KV sizing block.
  --mode gpu (one local GPU, through dev/gpurun), T5:
    - [captured op -> fast layer's node -> stock layer's node -> captured op] in a real BreakableCUDAGraphCapture on
      a private pool and stream: 3 segments, 2 breaks, 2 barriers, no launch during the capture pass; replays with
      fresh inputs (3 alternating sets, 6 replays) bit-identical to the eager forward on the same inputs. The fast
      layer is a real runner.FastMoe (real run_regrouped, shared_state and the Triton finalize) whose extension is
      tests/standin_wgs.py's StandInExt (this GPU cannot run the sm_90a kernel);
    - a non-breakable capture (torch.cuda.graph with capture_mode.is_capture_mode set) takes the chunk-loop path;
    - selftest.regroup_statistic returns a float and check_regroup passes on this stand-in.
Prints NODE_IMAGE_<MODE> <ok>/<n> OK; writes --out; exit 0 only if all pass.
"""
import argparse
import json
import logging
import sys
import types
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), str(detail)[:500]))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{str(detail)[:300]}]" if detail != "" else ""), flush=True)


class Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


class FakeFast:
    """A FastMoe stand-in that records which path ran (T4b)."""

    def __init__(self):
        self.calls = []

    def forward(self, *, hidden_states, topk_ids, topk_weights, post_expert_norm):
        self.calls.append("loop")
        return hidden_states * 1

    def forward_regrouped(self, *, hidden_states, topk_ids, topk_weights, post_expert_norm, out):
        self.calls.append(("regroup", out.data_ptr()))
        out.copy_(hidden_states)


class RecordingCapture:
    """Stands in for BreakableCUDAGraphCapture in SGLang's capture context variable (CPU: no CUDA graph)."""

    def __init__(self):
        self.cuda_graph = types.SimpleNamespace(_break_fns=[])
        self.ends = self.begins = self.barriers = 0
        self._barrier_fn = self._barrier

    def _barrier(self):
        self.barriers += 1

    def _end_current_segment(self):
        self.ends += 1

    def _begin_new_segment(self):
        self.begins += 1


def make_layer(cls, fast, *, eligible=True):
    m = cls.__new__(cls)
    nn.Module.__init__(m)
    m._fast_moe_eligible = eligible
    m.top_k, m.global_num_experts, m.hidden_size = 8, 256, 4096
    m.fast_moe = fast
    m.stock_calls = []

    def stock(hs, s, i, n):
        m.stock_calls.append("stock")
        return (hs.float() * 0.5).to(torch.bfloat16)

    m._marlin_finalized = stock
    return m


def run_cpu() -> None:
    import sglang.srt.models.muse_spark_omni as omni
    from sglang.srt.layers.moe.muse_spark_wgs import admission, runner
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import breakable_cuda_graph as bcg
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import enable_breakable_cuda_graph
    from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import context_manager as tcm
    from sglang.srt.model_executor.runner_utils import capture_mode as cm
    from sglang.srt.models.muse_spark import MuseSparkTextForCausalLM

    check("T4b the model's entry class imports with the patch (no import cycle)",
          omni.EntryClass[0].__name__ == "MuseSparkForConditionalGeneration"
          and issubclass(omni.EntryClass[0], MuseSparkTextForCausalLM))
    norm = nn.Identity()

    def call(layer, m, mode):
        hs = torch.randn((m, 4096)).to(torch.bfloat16)
        s, ids = torch.full((m, 8), 0.125), torch.zeros((m, 8), dtype=torch.int32)
        cap, tok = None, None
        try:
            if mode in ("bcg_capture", "bcg_warmup"):
                ctx = enable_breakable_cuda_graph()
                ctx.__enter__()
                if mode == "bcg_capture":
                    cap = RecordingCapture()
                    tok = bcg._current_capture_var.set(cap)
            elif mode == "plain_capture":
                cm.is_capture_mode = True
            elif mode == "tc_piecewise":
                tcm._in_tc_piecewise_cuda_graph = True
            out = layer._forward_marlin(hs, s, ids, norm)
        finally:
            if tok is not None:
                bcg._current_capture_var.reset(tok)
            if mode in ("bcg_capture", "bcg_warmup"):
                ctx.__exit__(None, None, None)
            cm.is_capture_mode = False
            tcm._in_tc_piecewise_cuda_graph = False
        breaks = len(cap.cuda_graph._break_fns) if cap else 0
        return {"breaks": breaks, "barriers": cap.barriers if cap else 0, "ends": cap.ends if cap else 0,
                "begins": cap.begins if cap else 0, "cap": cap, "out": out, "hs": hs}

    thr = runner.regroup_min_tokens(8, 256)
    # an admitted and a fallen-back layer under a breakable capture at the threshold
    res = {}
    for label, fast in (("admitted", FakeFast()), ("fallen back", None)):
        layer = make_layer(MuseSpark1xFp4Experts, fast)
        r = call(layer, thr, "bcg_capture")
        res[label] = (r["breaks"], r["barriers"], r["ends"], r["begins"])
        during = (list(fast.calls) if fast else []) + list(layer.stock_calls)
        zero = int(r["out"].view(torch.int16).abs().max()) == 0
        replay_ok = False
        if r["breaks"] == 1:  # a defect without a break is reported by the check below, not raised here
            r["cap"].cuda_graph._break_fns[0]()  # the replay function: the real body, on the captured arguments
            if fast:
                replay_ok = fast.calls == [("regroup", r["out"].data_ptr())] and torch.equal(r["out"], r["hs"])
            else:
                replay_ok = layer.stock_calls == ["stock"] and torch.equal(r["out"], (r["hs"].float() * 0.5).to(torch.bfloat16))
        check(f"T4b breakable capture, {label} layer, {thr} tokens: one break with one barrier; the capture pass runs "
              f"the stub (output zeroed, no body); the replay function runs the {'regrouped' if fast else 'stock'} body "
              f"into the captured output", res[label] == (1, 1, 1, 1) and not during and zero and replay_ok,
              {"counts": res[label], "during": during})
    check("T4b break counts equal for an admitted and a fallen-back layer", res["admitted"] == res["fallen back"], res)
    # four layers, all fast on one rank and all stock on another: equal break and barrier counts
    per_rank = {}
    for rank, fasts in (("all fast", [True] * 4), ("all stock", [False] * 4), ("mixed", [True, False, False, True])):
        layers = [make_layer(MuseSpark1xFp4Experts, FakeFast() if f else None) for f in fasts]
        ctx = enable_breakable_cuda_graph()
        ctx.__enter__()
        cap = RecordingCapture()
        tok = bcg._current_capture_var.set(cap)
        try:
            hs = torch.zeros((thr * 2, 4096), dtype=torch.bfloat16)
            for layer in layers:
                hs = layer._forward_marlin(hs, torch.full((thr * 2, 8), 0.125), torch.zeros((thr * 2, 8), dtype=torch.int32), norm)
        finally:
            bcg._current_capture_var.reset(tok)
            ctx.__exit__(None, None, None)
        per_rank[rank] = (len(cap.cuda_graph._break_fns), cap.barriers)
    check("T4b four experts layers at 16,384 tokens: the same 4 breaks and 4 barriers on a rank with all layers fast, "
          "all stock and mixed", len(set(per_rank.values())) == 1 and per_rank["all fast"] == (4, 4), per_rank)
    # no node: below the threshold, ineligible, other captures; inline body in eager and warm-up forwards
    cases = []
    for label, m, mode, eligible, want in (
        ("below the threshold, breakable capture", thr - 1, "bcg_capture", True, "loop"),
        ("ineligible layer, breakable capture", 2 * thr, "bcg_capture", False, "loop"),
        ("non-breakable capture (is_capture_mode)", 2 * thr, "plain_capture", True, "loop"),
        ("tc_piecewise capture", 2 * thr, "tc_piecewise", True, "loop"),
        ("plain eager forward", thr, "eager", True, "regroup"),
        ("breakable warm-up forward (flag set, no capture)", thr, "bcg_warmup", True, "regroup"),
    ):
        fast = FakeFast()
        layer = make_layer(MuseSpark1xFp4Experts, fast, eligible=eligible)
        r = call(layer, m, mode)
        got = fast.calls[0] if fast.calls and fast.calls[0] == "loop" else ("regroup" if fast.calls else None)
        stock = make_layer(MuseSpark1xFp4Experts, None, eligible=eligible)
        rs = call(stock, m, mode)
        ok = r["breaks"] == 0 and len(fast.calls) == 1 and got == want and rs["breaks"] == 0 and stock.stock_calls == ["stock"]
        cases.append(ok)
        check(f"T4b {label}: no break; the fast layer runs {'the chunk loop' if want == 'loop' else 'the regrouped body inline'}, "
              f"the stock layer stock", ok, {"calls": fast.calls[:1], "breaks": (r["breaks"], rs["breaks"])})
    # the summary line
    h = Capture()
    lg = logging.getLogger(admission.__name__)
    lg.addHandler(h)
    lg.setLevel(logging.INFO)
    saved = (admission._LEDGER["fast"], admission._LEDGER["stock"].copy())
    try:
        admission._LEDGER["fast"] = 0
        admission._LEDGER["stock"].clear()
        admission.log_summary(min_tokens=8192)
        none_logged = list(h.lines)
        admission._LEDGER["fast"] = 60
        admission.log_summary(min_tokens=8192)
        admission._LEDGER["fast"], admission._LEDGER["stock"]["repack"] = 58, 2
        runner.REGROUP_FAILED.append("planted")
        admission.log_summary(min_tokens=8192)
        runner.REGROUP_FAILED.clear()
        runner.DECODE_ONCE_FAILED.append("planted")  # V2F: the decode-once state
        admission.log_summary(min_tokens=8192)
        runner.DECODE_ONCE_FAILED.clear()
        admission._LEDGER["fast"] = 0
        admission.log_summary(min_tokens=8192)
        model = MuseSparkTextForCausalLM.__new__(MuseSparkTextForCausalLM)
        nn.Module.__init__(model)
        model.experts0 = make_layer(MuseSpark1xFp4Experts, None)
        admission._LEDGER["fast"] = 60
        admission._LEDGER["stock"].clear()
        model.log_startup_summary()
        bare = MuseSparkTextForCausalLM.__new__(MuseSparkTextForCausalLM)
        nn.Module.__init__(bare)
        bare.experts0 = make_layer(MuseSpark1xFp4Experts, None, eligible=False)
        n_before = len(h.lines)
        bare.log_startup_summary()
        bare_logged = h.lines[n_before:]
    finally:
        admission._LEDGER["fast"] = saved[0]
        admission._LEDGER["stock"].clear()
        admission._LEDGER["stock"].update(saved[1])
        runner.REGROUP_FAILED.clear()
        runner.DECODE_ONCE_FAILED.clear()
        lg.removeHandler(h)
    # V2F: the line gains the decode-once clause (DECISION_fable.md 3.7 of v2f) and its three states
    d = "; experts with 2048 routes or more in such a call decode once to bf16: "
    want = ["[fast-moe] 60 experts layers: 60 fast, 0 stock Marlin (reasons: none); calls of 8192 tokens or more regroup routes by expert: on" + d + "on",
            "[fast-moe] 60 experts layers: 58 fast, 2 stock Marlin (reasons: repack: 2); calls of 8192 tokens or more regroup routes by expert: off (the load-time regroup check failed)" + d + "on",
            "[fast-moe] 60 experts layers: 58 fast, 2 stock Marlin (reasons: repack: 2); calls of 8192 tokens or more regroup routes by expert: on" + d + "off (the load-time check failed)",
            "[fast-moe] 2 experts layers: 0 fast, 2 stock Marlin (reasons: repack: 2); calls of 8192 tokens or more regroup routes by expert: off (no fast layer)" + d + "off (no fast layer)",
            "[fast-moe] 60 experts layers: 60 fast, 0 stock Marlin (reasons: none); calls of 8192 tokens or more regroup routes by expert: on" + d + "on"]
    check("T4b admission.log_summary writes exactly SUMMARY_FORMAT's line (DECISION 3.7's example text), its two off "
          "states, nothing without a prepared layer; the model's log_startup_summary passes regroup_min_tokens(8, 256) "
          "and logs nothing without an eligible experts layer",
          not none_logged and h.lines == want and not bare_logged
          and admission.SUMMARY_FORMAT == "[fast-moe] %d experts layers: %d fast, %d stock Marlin (reasons: %s); "
                                          "calls of %d tokens or more regroup routes by expert: %s; "
                                          "experts with %d routes or more in such a call decode once to bf16: %s", h.lines)
    import inspect

    import sglang.srt.managers.scheduler as sched
    src = inspect.getsource(sched)
    block = ("            self.kv_cache_allocation_time += time.perf_counter() - tic\n"
             "        log_startup_summary = getattr(model_runner.model, \"log_startup_summary\", None)\n"
             "        if log_startup_summary is not None:  # an optional model hook\n"
             "            log_startup_summary()\n")
    i = src.find(block)
    check("T4b the scheduler calls the model's optional log_startup_summary right after the post-capture KV sizing "
          "block (after init_all_cuda_graphs and post_capture_resize_kv_pool, once)",
          src.count("log_startup_summary()") == 1 and i > src.find("model_runner.post_capture_resize_kv_pool(")
          > src.find("self.init_all_cuda_graphs()") > 0)


def run_gpu() -> None:
    import standin_wgs as SW

    from sglang.srt.layers.moe.muse_spark_wgs import runner, selftest
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
        BreakableCUDAGraph,
        BreakableCUDAGraphCapture,
        enable_breakable_cuda_graph,
    )
    from sglang.srt.model_executor.runner_utils import capture_mode as cm

    dev = torch.device("cuda", 0)
    lo, m = 64, runner.regroup_min_tokens(8, 256)
    consts = SW.csrc_constants(Path(runner.__file__).resolve().parents[6])  # the tree root
    ext = SW.StandInExt(consts, lo=lo)
    norm = nn.Identity()
    fast = runner.FastMoe(weights=[torch.zeros(1, device=dev) for _ in range(5)], local_start=lo, defines=(), ext=ext,
                          post_expert_norm=norm, device=dev)
    fast_layer = make_layer(MuseSpark1xFp4Experts, fast)
    stock_layer = make_layer(MuseSpark1xFp4Experts, None)

    def inputs(seed):
        g = torch.Generator(device=dev).manual_seed(seed)
        x = torch.randn((m, 4096), generator=g, device=dev).to(torch.bfloat16)
        ids = torch.rand((m, 256), generator=g, device=dev).argsort(1)[:, :8].to(torch.int32)
        s = torch.rand((m, 8), generator=g, device=dev)
        return x, ids, (s / s.sum(1, keepdim=True)).contiguous()

    sets = [inputs(k) for k in (11, 12, 13)]
    x_in, ids_in, s_in = (t.clone() for t in sets[0])

    def forward():
        h = x_in * 1.0
        o1 = fast_layer._forward_marlin(h, s_in, ids_in, norm)
        o2 = stock_layer._forward_marlin(h, s_in, ids_in, norm)
        return o1.float() * 2.0 + o2.float()

    def load(k):
        for dst, src in zip((x_in, ids_in, s_in), sets[k]):
            dst.copy_(src)

    eager = []
    with enable_breakable_cuda_graph():
        for k in range(3):
            load(k)
            eager.append(forward().clone())
        torch.cuda.synchronize()
        n_launch, n_stock = len(ext.launches), len(stock_layer.stock_calls)
        barriers = []
        g = BreakableCUDAGraph()
        pool, stream = torch.cuda.graph_pool_handle(), torch.cuda.Stream()
        load(0)
        with BreakableCUDAGraphCapture(cuda_graph=g, pool=pool, stream=stream, barrier_fn=lambda: barriers.append(1)):
            out = forward()
        torch.cuda.synchronize()
        captured_quiet = len(ext.launches) == n_launch and len(stock_layer.stock_calls) == n_stock
        same = []
        for k in (0, 1, 2, 0, 1, 2):
            load(k)
            g.replay()
            torch.cuda.synchronize()
            same.append(torch.equal(out, eager[k]))
    check(f"T5 a real BreakableCUDAGraphCapture of [op -> fast layer's node -> stock layer's node -> op] at {m} tokens: "
          "3 segments, 2 breaks, 2 barriers, no launch in the capture pass",
          len(g._segments) == 3 and len(g._break_fns) == 2 and len(barriers) == 2 and captured_quiet,
          {"segments": len(g._segments), "breaks": len(g._break_fns), "barriers": len(barriers)})
    check("T5 replays with fresh inputs (3 alternating sets, 6 replays) are bit-identical to the eager forward on the "
          "same inputs; the regrouped node launched whole 64-token jobs only",
          all(same) and all(set(L["jobs"]) == {64} and L["local_slot0"] for L in ext.launches), same)
    check("T5 the three input sets give different outputs (the replays read the fresh inputs)",
          not torch.equal(eager[0], eager[1]) and not torch.equal(eager[1], eager[2]))
    # a non-breakable capture takes the chunk loop
    calls = []
    orig = fast.forward
    fast.forward = lambda **kw: (calls.append("loop"), kw["hidden_states"] * 1)[1]
    try:
        cm.is_capture_mode = True
        g2 = torch.cuda.CUDAGraph()
        n0 = len(ext.launches)
        with torch.cuda.graph(g2):
            fast_layer._forward_marlin(x_in, s_in, ids_in, norm)
        torch.cuda.synchronize()
    finally:
        cm.is_capture_mode = False
        fast.forward = orig
    check("T5 a non-breakable capture (torch.cuda.graph, is_capture_mode) at the threshold takes the chunk-loop path, "
          "not the node", calls == ["loop"] and len(ext.launches) == n0, calls)
    # the load-time regroup check with the real finalize
    layer_cfg = types.SimpleNamespace(global_num_experts=256)
    stat = selftest.regroup_statistic(fast, layer_cfg)
    text = selftest.check_regroup(fast, layer_cfg, check_time=lambda step: None)
    check("T5 selftest.regroup_statistic returns a float (the real Triton finalize against the stand-in's chunk loop), "
          "below half of REGROUP_BOUND; check_regroup passes", isinstance(stat, float) and stat < selftest.REGROUP_BOUND / 2
          and text.startswith("regroup:"), {"statistic": stat, "bound": selftest.REGROUP_BOUND, "text": text})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("cpu", "gpu"), required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    try:
        (run_cpu if a.mode == "cpu" else run_gpu)()
    except Exception as exc:  # noqa: BLE001 - an exception is a failed check, and the summary line is still printed
        import traceback

        traceback.print_exc()
        check(f"node_image --mode {a.mode} ran to its end", False, f"{type(exc).__name__}: {exc}")
    n_ok = sum(1 for _, ok, _ in RESULTS if ok)
    extra = ""
    if a.mode == "gpu":
        extra = f"  {torch.cuda.get_device_name(0)} torch {torch.__version__}"
    print(f"NODE_IMAGE_{a.mode.upper()} {n_ok}/{len(RESULTS)} OK{extra}")
    Path(a.out).write_text(json.dumps({"results": RESULTS}, indent=1) + "\n")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
