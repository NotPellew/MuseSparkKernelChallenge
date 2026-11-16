#!/usr/bin/env python3
"""V2F: the peak transient GPU memory of one regrouped call with decode once, analytic and MEASURED on this PC's GPU
(through dev/gpurun). Not a stage 1 suite: a measurement for REPORT.md and the H200 rule M1 (port of v2e's
tools/peak_transient_gpu.py).

  OKC_MEM=8G dev/gpurun .venv-judge/bin/python -I -B serving/m0e_v2f_20261115/tools/peak_transient_gpu.py --tree <v2f tree> --out FILE

The call is runner.run_regrouped at T tokens (default threshold) with x, ids, tw and out allocated by the caller, on the
tree's real runner and its real decode / GEMM / finalize Triton kernels (gemm.py's tiles set to the local configuration:
this GPU cannot hold the H200 ones; the tile shape does not change any buffer). The kernel is tests/standin_wgs.py's
StandInExt in record-only mode (the real kernel allocates nothing). The banks are random bytes of the real size (the
memory does not depend on their values). Routings at 16,384 tokens: U uniform; S the prefill board's judge-like counts
(11,059 / 3,799 / 3,496 / 1,748 / ... local routes: three experts at 2,048 or more); Z uniform plus one expert with
exactly 2,048 routes; A all-local (8 local routes per token). Analytic peak of a pass, at its decode-once phase:
  Y = 16,384 B x max(regroup_rows_cap(m), cold + hot rows)
  + 72 B x cold rows (row_token, row_ids, row_tw) + 32 B x m (the cold pos) + 64 B x (m of the pass and of every pass
    above it: count_routes's local experts)
  + 64 B x (m of every pass on that stack, this one included, that masked its hot experts: mask_experts's copy of the
    local experts; a pass can mask and then split, its halves deciding their own hot sets)
  and, with hot experts, + 8 B x hot rows (the hot tokens) + 32 B x m (pos_hot)
  + 2 B x slots x (8,192 + 4,096) x 4,096 (the gate/up and down scratch, slots = min(2, hot experts))
  + 8,192 B x hot rows (abuf)
Prints one line per routing; writes --out.
"""
import argparse
import json
import sys
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tests"))
import decode_gemm_gpu as DG  # noqa: E402
import standin_wgs as SW  # noqa: E402

S_COUNTS = [11059, 3799, 3496, 1748, 1004, 727, 268, 216, 83, 50, 25, 24, 19, 12, 2, 1]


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
    g = torch.Generator().manual_seed(seed)
    others = torch.cat((torch.arange(0, lo), torch.arange(lo + 32, 256)))
    if kind == "A":
        return (lo + torch.rand((t, 32), generator=g).argsort(1)[:, :8]).to(torch.int32).to(dev)
    if kind in ("U", "Z"):
        ids = torch.rand((t, 256), generator=g).argsort(1)[:, :8]
        if kind == "Z":  # one local expert with exactly 2,048 routes: it replaces another slot's id on 2,048 tokens
            e = lo + 5
            ids = torch.where(ids == e, others[torch.randint(0, others.numel(), ids.shape, generator=g)], ids)
            tok = torch.randperm(t, generator=g)[:2048]
            ids[tok, 0] = e
        return ids.to(torch.int32).to(dev)
    ids = others[torch.rand((t, others.numel()), generator=g).argsort(1)[:, :8]]  # S: counts per local expert
    used = torch.zeros((t, 8), dtype=torch.bool)
    for rank, c in enumerate(S_COUNTS):
        tok = torch.randperm(t, generator=g)[:c]
        slot = (~used[tok]).to(torch.int64).argmax(1)  # the first free slot of each chosen token
        ids[tok, slot] = lo + rank
        used[tok, slot] = True
    return ids.to(torch.int32).to(dev)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=16384)
    a = ap.parse_args()
    tree = Path(a.tree)
    runner = load(tree)
    runner.gemm.GATE_UP_CONFIG = dict(DG.LOCAL_CONFIG)
    runner.gemm.DOWN_CONFIG = dict(DG.LOCAL_CONFIG)
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    lo, t = 64, a.tokens
    ext = SW.StandInExt(SW.csrc_constants(tree), lo=lo)
    ext.record_only = True
    bank13 = torch.randint(0, 256, (32 * 18350080,), dtype=torch.uint8, device=dev)
    bank2 = torch.randint(0, 256, (32 * 9175040,), dtype=torch.uint8, device=dev)
    gs = torch.full((32,), 2.0**-15, device=dev)
    fast = runner.FastMoe(weights=[bank13, gs, bank2, gs, torch.zeros(4096, dtype=torch.bfloat16, device=dev)],
                          local_start=lo, defines=(), ext=ext, post_expert_norm=FakeNorm, device=dev, prmt=True, sc6=True)
    passes, stack, masked = [], [], []
    orig_pass, orig_plan, orig_hot = runner._regroup_pass, runner.plan_routes, runner.plan_hot_rows
    orig_mask = runner.mask_experts

    def rec_pass(f, sh, *, x, ids, tw, out, min_routes):
        stack.append(x.shape[0])
        masked.append(0)
        try:
            return orig_pass(f, sh, x=x, ids=ids, tw=tw, out=out, min_routes=min_routes)
        finally:
            stack.pop()
            masked.pop()

    def rec_mask(le, counts, host_counts, hot):
        masked[-1] = le.shape[0]
        return orig_mask(le, counts, host_counts, hot)

    def rec_plan(le, counts, host_counts, *, lo):
        p = orig_plan(le, counts, host_counts, lo=lo)
        passes.append({"m": le.shape[0], "cold": p.rows, "hot": 0, "hot_experts": 0, "stack": list(stack),
                       "masked": list(masked)})
        return p

    def rec_hot(le, counts, host_counts, hot, *, base):
        hp = orig_hot(le, counts, host_counts, hot, base=base)
        passes[-1].update(hot=hp.rows, hot_experts=len(hot))
        return hp

    runner._regroup_pass, runner.plan_routes, runner.plan_hot_rows = rec_pass, rec_plan, rec_hot
    runner.mask_experts = rec_mask
    rec = {"device": torch.cuda.get_device_name(dev), "torch": torch.__version__, "tokens": t, "cases": {}}
    try:
        for kind in ("U", "S", "Z", "A"):
            x = torch.randn((t, 4096), device=dev).to(torch.bfloat16)
            ids = routing(kind, t, lo, dev, 7)
            tw = torch.full((t, 8), 0.125, device=dev)
            out = torch.empty((t, 4096), dtype=torch.bfloat16, device=dev)
            runner.run_regrouped(fast, x, ids, tw, out)  # warm-up: shared_state, the Triton compiles
            torch.cuda.synchronize(dev)
            passes.clear()
            base = torch.cuda.memory_allocated(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            runner.run_regrouped(fast, x, ids, tw, out)
            torch.cuda.synchronize(dev)
            growth = torch.cuda.max_memory_allocated(dev) - base
            per = []
            for p in passes:
                m, cold, hot = p["m"], p["cold"], p["hot"]
                y = 16384 * max(runner.regroup_rows_cap(m), cold + hot)
                total = y + 72 * cold + 32 * m + 64 * sum(p["stack"]) + 64 * sum(p["masked"])
                extra = 0
                if p["hot_experts"]:
                    slots = min(runner.DECODE_GROUP, p["hot_experts"])
                    extra = 8 * hot + 32 * m + 2 * slots * (8192 + 4096) * 4096 + 8192 * hot
                per.append({**p, "Y": y, "analytic": total + extra, "decode_once_buffers": extra})
            peak = max(q["analytic"] for q in per)
            rec["cases"][kind] = {"measured_growth": growth, "analytic_peak": peak, "passes": len(per),
                                  "peak_pass": max(per, key=lambda q: q["analytic"]),
                                  "measured_minus_analytic": growth - peak}
            print(f"PEAK {kind} T={t}: measured growth {growth:,} B, analytic {peak:,} B (difference {growth - peak:+,} B), "
                  f"{len(per)} passes, hot experts per pass {[q['hot_experts'] for q in per]}", flush=True)
            del x, ids, tw, out
            torch.cuda.empty_cache()
    finally:
        runner._regroup_pass, runner.plan_routes, runner.plan_hot_rows = orig_pass, orig_plan, orig_hot
        runner.mask_experts = orig_mask
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
