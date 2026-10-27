"""Standalone H200 battery for muse_moe_w4a16 (for a rented H200 inside the judge image; never imported by submissions).

usage (from this directory, inside lmsysorg/sglang:dev-muse-spark-open):
  python h200_battery.py --cand cand_tune1.py [--sections correct,sweep,paired,dequant,pdl] [--reps 30]

Sections
  correct : reference.check_implementation on tests + scored + nearby shapes (3 seeds), full 256-expert weights.
  sweep   : the candidate's own in-prepare sweep (_tune) on synthetic routings, printing the same tables as a check.
  paired  : judge-like paired timing of candidate vs baseline.py per scored shape: one CUDA graph each, cold L2 (512 MB
            read before every replay), alternating order, median of per-pair ratios; also prints both medians.
  (dequant exactness, incl. the bf16-subnormal HMUL2, is covered by the candidate's in-prepare self-test: dropping
   the +-0.5 codes would cost ~6% relative error, far above its 1e-2 gate.)
  pdl     : per-kernel timeline (CUPTI) of one replay at bs 1/16/256 with PDL on and off, to see K1->K2->K3 overlap.

ncu suggestions (run by hand; the candidate prints its kernel names):
  ncu --set full -k regex:moe_gemm -c 4 python h200_battery.py --cand X --sections pdl --only-bs 1
  metrics of interest: dram__throughput.avg.pct_of_peak_sustained_elapsed, sm__inst_executed_pipe_alu.avg.pct...,
  smsp__average_warp_latency_issue_stalled_long_scoreboard, l1tex__throughput.avg.pct_of_peak_sustained_active.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reference  # noqa: E402

TESTS = [(4, "normal"), (33, "normal"), (257, "normal"), (128, "skewed"), (1, "normal")]
SCORED = [(1, "normal"), (16, "normal"), (32, "normal"), (8, "normal"), (128, "normal"), (256, "normal")]
NEARBY = [(2, "normal"), (3, "normal"), (12, "normal"), (24, "normal"), (64, "normal"), (96, "normal"),
          (192, "normal"), (300, "normal"), (512, "normal"), (16, "skewed"), (256, "skewed"), (1, "skewed")]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cold_graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g


def section_correct(mod, state, weights):
    bad = 0
    for bs, dist in TESTS + SCORED + NEARBY:
        for seed in range(3):
            data = reference.generate_input(bs, "ep8", seed=777 + 31 * seed + bs, dist=dist)
            out = mod.kernel_fn(data, state)
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(data, out, weights)
            bad += not ok
            if not ok or seed == 0:
                print(f"[correct] bs={bs:<4} {dist:<6} seed={seed} {'PASS' if ok else 'FAIL'} {msg}", flush=True)
    print(f"[correct] {'ALL PASS' if bad == 0 else f'{bad} FAILURES'}", flush=True)


def section_paired(mod, state, base, bstate, reps):
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device="cuda")
    print("[paired] bs  cand_us  sglang_us  speedup(median of paired ratios)  [graph fixed cost not subtracted]")
    ratios_all = []
    for bs, dist in SCORED:
        data = reference.generate_input(bs, "ep8", seed=4242 + bs, dist=dist)
        gc = cold_graph(lambda: mod.kernel_fn(data, state))
        gb = cold_graph(lambda: base.kernel_fn(data, bstate))
        tc, tb, rat = [], [], []
        for r in range(reps):
            order = (gc, gb) if r % 2 == 0 else (gb, gc)
            ts = {}
            for g in order:
                flush.add_(1.0)
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                g.replay()
                b.record()
                torch.cuda.synchronize()
                ts[id(g)] = a.elapsed_time(b) * 1e3
            tc.append(ts[id(gc)])
            tb.append(ts[id(gb)])
            rat.append(ts[id(gb)] / ts[id(gc)])
        ratios_all.append(statistics.median(rat))
        print(f"[paired] {bs:<4} {statistics.median(tc):8.1f} {statistics.median(tb):9.1f}  {statistics.median(rat):.3f}",
              flush=True)
    geo = 1.0
    for r in ratios_all:
        geo *= r
    print(f"[paired] geo-mean speedup (no fixed-cost subtraction) {geo ** (1 / len(ratios_all)):.3f}")


def section_pdl(mod, state):
    from torch.profiler import ProfilerActivity, profile
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device="cuda")
    for bs in (1, 16, 256):
        data = reference.generate_input(bs, "ep8", seed=4242 + bs, dist="normal")
        for pdl in (1, 0):
            ch = list(mod._pick(state, bs))
            ch[4] = pdl
            fn = lambda: mod._fused(data["hidden_states"], data["topk_ids"], data["topk_weights"], state, tuple(ch), 0, 32)
            g = cold_graph(fn)
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for _ in range(5):
                    flush.add_(1.0)
                    g.replay()
                torch.cuda.synchronize()
            evs = sorted((ev for ev in prof.profiler.kineto_results.events()
                          if ev.device_type() == torch.autograd.DeviceType.CUDA and ev.duration_ns() > 0),
                         key=lambda ev: ev.start_ns())
            last = [ev for ev in evs if "moe_" in ev.name()][-3:]
            t0 = last[0].start_ns()
            desc = " ".join(f"{ev.name().split('<')[0].split('::')[-1]}[{(ev.start_ns() - t0) / 1e3:.1f},"
                            f"{(ev.start_ns() + ev.duration_ns() - t0) / 1e3:.1f}]" for ev in last)
            print(f"[pdl] bs={bs} pdl={pdl} {desc}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", default=os.path.join(HERE, "cand_tune1.py"))
    ap.add_argument("--sections", default="correct,sweep,paired,pdl")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--local", action="store_true", help="32-expert weights (smoke test on a small GPU)")
    args = ap.parse_args()
    secs = set(args.sections.split(","))
    t0 = time.time()
    if args.local:
        import harness_local
        weights = harness_local.local_weights()
    else:
        weights = reference.generate_weights(reference.WEIGHTS_SEED)
    torch.cuda.synchronize()
    print(f"[battery] weights {time.time() - t0:.1f}s on {torch.cuda.get_device_name()}", flush=True)
    mod = load(args.cand, "cand")
    mod.TUNE = "sweep" in secs
    t0 = time.time()
    state = mod.prepare(weights)
    torch.cuda.synchronize()
    print(f"[battery] prepare {time.time() - t0:.1f}s mode={state['mode']}", flush=True)
    if "correct" in secs:
        section_correct(mod, state, weights)
    if "paired" in secs:
        base = load(os.path.join(HERE, "baseline.py"), "baseline")
        bstate = base.prepare(weights)
        section_paired(mod, state, base, bstate, args.reps)
    if "pdl" in secs and state["mode"] == "fused":
        section_pdl(mod, state)


if __name__ == "__main__":
    main()
