#!/usr/bin/env python3
"""V2E: the peak transient GPU memory of one regrouped call, analytic and MEASURED, on this PC's GPU (through
dev/gpurun). Not a stage 1 suite: a measurement for REPORT.md and the H200 rule M1.

  OKC_MEM=8G dev/gpurun .venv-judge/bin/python -I -B serving/m0e_v2e_20261114/tools/peak_transient_gpu.py --tree <v2e tree> --out FILE

The call is FastMoe.forward_regrouped at T tokens with x, ids, tw and out allocated by the caller (as _forward_marlin
allocates out before the node), on the tree's real runner (shared_state, count_routes, plan_routes, the split, Y,
copy_route_rows) and the real Triton finalize; the launch is tests/standin_wgs.py's StandInExt in record-only mode
(the real kernel allocates nothing: its scratch is shared_state's). One warm-up call allocates shared_state and
compiles the finalize; then torch.cuda.reset_peak_memory_stats and the measured call: growth = max_memory_allocated -
memory_allocated before the call. The analytic peak per pass (the launch loop, where Y is live) is
  Y(m) + 72 x rows + 32 x m + 64 x (m of this pass and of every pass above it in the split) + 512 B per small tensor,
Y(m) = 16,384 B x regroup_rows_cap(m) (4,096 FP32 per row), 72 B per row = row_token int64 8 + row_ids int32 32 +
row_tw FP32 32, 32 B per token = pos int32 [m, 8], 64 B per token = count_routes's local experts int64 [m, 8].
The passes' m and rows are recorded by wrapping runner._regroup_pass and runner.plan_routes.
"""
import argparse
import json
import sys
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tests"))
import standin_wgs as SW  # noqa: E402


def load(tree: Path):
    root = tree / "python/sglang"
    for name, path in (("sglang", root), ("sglang.srt", root / "srt"), ("sglang.srt.layers", root / "srt/layers"),
                       ("sglang.srt.layers.moe", root / "srt/layers/moe")):
        m = types.ModuleType(name)
        m.__path__ = [str(path)]
        sys.modules[name] = m
    import sglang.srt.layers.moe.muse_spark_wgs.runner as runner  # noqa: E402
    return runner


class FakeNorm:
    eps = 1e-8


def routing(kind, t, lo, dev, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    if kind == "U":
        return torch.rand((t, 256), generator=g, device=dev).argsort(1)[:, :8].to(torch.int32)
    return (lo + torch.rand((t, 32), generator=g, device=dev).argsort(1)[:, :8]).to(torch.int32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=16384)
    a = ap.parse_args()
    tree = Path(a.tree)
    runner = load(tree)
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    lo, t = 64, a.tokens
    ext = SW.StandInExt(SW.csrc_constants(tree), lo=lo)
    ext.record_only = True
    fast = runner.FastMoe(weights=[torch.zeros(1, device=dev) for _ in range(5)], local_start=lo, defines=(), ext=ext,
                          post_expert_norm=FakeNorm, device=dev)
    passes, stack = [], []
    orig_pass, orig_plan = runner._regroup_pass, runner.plan_routes

    def rec_pass(f, sh, *, x, ids, tw, out):
        stack.append(x.shape[0])
        try:
            return orig_pass(f, sh, x=x, ids=ids, tw=tw, out=out)
        finally:
            stack.pop()

    def rec_plan(le, counts, host_counts, *, lo):
        p = orig_plan(le, counts, host_counts, lo=lo)
        passes.append({"m": le.shape[0], "rows": p.rows, "stack": list(stack)})
        return p

    runner._regroup_pass, runner.plan_routes = rec_pass, rec_plan
    rec = {"device": torch.cuda.get_device_name(dev), "torch": torch.__version__, "tokens": t, "cases": {}}
    try:
        for kind in ("U", "alllocal"):
            x = torch.randn((t, 4096), device=dev).to(torch.bfloat16)
            ids = routing(kind, t, lo, dev, 7)
            tw = torch.full((t, 8), 0.125, device=dev)
            out = torch.empty((t, 4096), dtype=torch.bfloat16, device=dev)
            fast.forward_regrouped(hidden_states=x, topk_ids=ids, topk_weights=tw, post_expert_norm=FakeNorm, out=out)  # warm-up
            torch.cuda.synchronize(dev)
            passes.clear()
            base = torch.cuda.memory_allocated(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            fast.forward_regrouped(hidden_states=x, topk_ids=ids, topk_weights=tw, post_expert_norm=FakeNorm, out=out)
            torch.cuda.synchronize(dev)
            growth = torch.cuda.max_memory_allocated(dev) - base
            per_pass = []
            for p in passes:
                y = 16384 * runner.regroup_rows_cap(p["m"])
                analytic = y + 72 * p["rows"] + 32 * p["m"] + 64 * sum(p["stack"])
                per_pass.append({**p, "Y": y, "plan_72_rows": 72 * p["rows"], "pos": 32 * p["m"],
                                 "le_stack": 64 * sum(p["stack"]), "analytic": analytic})
            peak = max(q["analytic"] for q in per_pass)
            rec["cases"][kind] = {"measured_growth": growth, "analytic_peak": peak, "passes": len(per_pass),
                                  "per_pass_max": max(per_pass, key=lambda q: q["analytic"]),
                                  "measured_minus_analytic": growth - peak,
                                  "out_bytes_caller": out.numel() * 2}
            print(f"PEAK {kind} T={t}: measured growth {growth:,} B, analytic {peak:,} B "
                  f"(difference {growth - peak:+,} B), {len(per_pass)} passes", flush=True)
            del x, ids, tw, out
            torch.cuda.empty_cache()
    finally:
        runner._regroup_pass, runner.plan_routes = orig_pass, orig_plan
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
