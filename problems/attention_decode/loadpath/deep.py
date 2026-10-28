#!/usr/bin/env python3
"""Full-kernel load-path research: ablations, grid/assignment arms, and per-CTA timestamps."""
import argparse
import importlib.util
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT / "h200")]
LAB = HERE / "deep_lab.py"
VARIANTS = {
    "base": (),
    "base2": (),
    "nocomp": ("-DFQ_NOCOMP=1",),
    "noload": ("-DFQ_NOLOAD=1",),
    "noload2": ("-DFQ_NOLOAD=2",),
    "nored": ("-DLP_NORED=1",),
    "nofin": ("-DLP_NORED=1", "-DLP_NOFIN=1"),
    "swaphalf": ("-DOKC_SWAPHALF=1",),
    "seg0": ("-DOKC_SEGK8=0",),
    "seg300": ("-DOKC_SEGK8=300",),
    "seg900": ("-DOKC_SEGK8=900",),
    "seg1200": ("-DOKC_SEGK8=1200",),
    "yield32": ("-DOKC_YIELD=32",),
    "yield64": ("-DOKC_YIELD=64",),
    "yield128": ("-DOKC_YIELD=128",),
    "yield256": ("-DOKC_YIELD=256",),
    "profile": ("-DFQ_STAMP=1", "-DLP_PROF=1", "-DOKC_DBGON=1", "-DOKC_SEGDBG=1", "-DOKC_MRGDBG=1", "-DOKC_FPRO=1"),
    "profile900": ("-DFQ_STAMP=1", "-DLP_PROF=1", "-DOKC_DBGON=1", "-DOKC_SEGDBG=1", "-DOKC_MRGDBG=1", "-DOKC_FPRO=1", "-DOKC_SEGK8=900"),
    "profile128": ("-DFQ_STAMP=1", "-DLP_PROF=1", "-DOKC_DBGON=1", "-DOKC_SEGDBG=1", "-DOKC_MRGDBG=1", "-DOKC_FPRO=1", "-DOKC_YIELD=128"),
}
SHAPES = [(16, 8), (32, 8), (16, 1), (32, 1)]
PHASES = ["wait_full", "qk_tr_wait", "exp_pack", "vt_bar", "pv_tail"]


def load(name):
    spec = importlib.util.spec_from_file_location(f"lp_deep_{name}", LAB)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    tag = {"profile": "_profile2", "profile900": "_profile900v2"}.get(name, "_" + name)
    m._MOD = m._build(tag=tag, flags=VARIANTS[name])
    return m


def build(args):
    for name in args.only or VARIANTS:
        load(name)
        print("BUILD_OK", name, flush=True)


def data_for(B, L, block, reference):
    return reference.generate_input(batch=B, ctx=80000, heads="tp8", layer="full", seed=7100 + (B == 32) + 100 * block,
                                    q_len=L, spread="agentic", dist="coherent", page=1)


def run(args):
    import torch
    import reference
    import replica_core as rc
    names = ["base", "base2", "nocomp", "noload", "noload2", "nored", "nofin", "swaphalf"]
    mods = {n: load(n) for n in names}
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    timer = rc.Timer(flush_mb=512, gate_us=300)
    overhead = timer.overhead(reps=20)["overhead_ns"]
    out = {"block": args.block, "overhead_ns": overhead, "shapes": {}}
    for B, L in SHAPES:
        data = data_for(B, L, args.block, reference)
        graphs, outs = {}, {}
        for n in names:
            graphs[n], outs[n] = rc.capture(lambda n=n: mods[n].kernel_fn(data))
        for mult in (4, 6):
            n = f"grid{mult}"
            graphs[n], outs[n] = rc.capture(lambda mult=mult: mods["base"]._launch(
                data, n_splits=mult * sms, flat=1, nc=1, coop=1))
        graphs["grid4swap"], outs["grid4swap"] = rc.capture(lambda: mods["swaphalf"]._launch(
            data, n_splits=4 * sms, flat=1, nc=1, coop=1))
        for n, g in graphs.items():
            g.replay()
            torch.cuda.synchronize()
            if n in ("base", "base2", "swaphalf", "grid4", "grid6", "grid4swap"):
                ok, msg = reference.check_implementation(data, reference.collect(data, outs[n]))
                print(f"REF {n} b{B}q{L} ok={ok} {msg[:100]}", flush=True)
                if not ok:
                    raise SystemExit(f"reference failed: {n}")
        order_names = list(graphs)
        times = {n: [] for n in order_names}
        for rep in range(args.reps):
            order = order_names[rep % len(order_names):] + order_names[:rep % len(order_names)]
            if (rep + args.block) % 2:
                order = order[::-1]
            for n in order:
                times[n].append((timer.time_graph(graphs[n]) - overhead) / 1000)
        med = {n: st.median(t) for n, t in times.items()}
        print(f"=== b{B}q{L} " + " ".join(f"{n}={med[n]:.2f}" for n in order_names), flush=True)
        out["shapes"][f"b{B}q{L}"] = {"times_us": times, "median_us": med}
        del graphs, outs, data
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    dst = HERE / "results" / f"deep_block{args.block}.json"
    dst.write_text(json.dumps(out, indent=1))
    print("DEEP_RUN_OK", dst, flush=True)


def stats(x):
    if not x:
        return {}
    y = sorted(x)
    return {"mean": st.fmean(y), "median": st.median(y), "p95": y[min(len(y) - 1, int(0.95 * len(y)))],
            "min": y[0], "max": y[-1]}


def profile(args):
    import torch
    import reference
    m = load(args.profile_name)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    ctas, warps = 2 * sms, 12
    out = {}
    for B, L in SHAPES[:2]:
        data = data_for(B, L, args.block, reference)
        dbg = torch.zeros(131072 + ctas * 8 + 64, dtype=torch.int64, device="cuda")
        m._launch(data, dbg=dbg)
        torch.cuda.synchronize()
        dbg.zero_()
        for _ in range(args.profile_reps):
            result = m._launch(data, dbg=dbg)
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(data, reference.collect(data, result))
        if not ok:
            raise SystemExit(f"profile reference failed: {msg}")
        a = dbg[65536:65536 + ctas * warps * 8].view(ctas, warps, 8).double().cpu() / args.profile_reps
        cons = a[:, :8, :]
        tiles = cons[:, :, 5].sum().item()
        total = cons[:, :, :5].sum().item()
        cycles = {PHASES[k]: cons[:, :, k].sum().item() / tiles for k in range(5)}
        raw = dbg[:ctas * 64].view(ctas, 64).cpu()
        lp = dbg[131072:131072 + ctas * 8].view(ctas, 8).cpu()
        nseg = 1 + (raw[:, 20] != 0).long()
        one = torch.nonzero(nseg == 1).flatten()
        us = lambda z: z.double() / 1000.0
        intervals = {
            "entry_spread": us(raw[:, 0] - raw[:, 0].min()),
            "partition": us(raw[one, 40] - raw[one, 0]),
            "segment_list": us(raw[one, 41] - raw[one, 40]),
            "q_stage": us(raw[one, 1] - raw[one, 0]),
            "q_stage_actual": us(raw[one, 1] - raw[one, 44]),
            "q_pass": us(raw[one, 10] - raw[one, 9]),
            "newkv": us(raw[one, 11] - raw[one, 10]),
            "first_tile_wait": us(raw[one, 12] - raw[one, 2]),
            "mainloop": us(raw[one, 3] - raw[one, 12]),
            "red_issue": us(raw[one, 7] - raw[one, 3]),
            "segment_barrier": us(raw[one, 6] - raw[one, 7]),
            "mainloop_end_spread": us(raw[:, 3] - raw[:, 3].min()),
            "finalize_entry_spread": us(lp[:, 0] - lp[:, 0].min()),
            "grid_wait": us(lp[:, 1] - lp[:, 0]),
            "final_work": us(lp[:, 2] - lp[:, 1]),
            "final_exit": us(lp[:, 3] - lp[:, 2]),
        }
        low, high = slice(0, sms), slice(sms, 2 * sms)
        groups = {}
        for name, sl in (("low_cta", low), ("high_cta", high), ("all", slice(0, ctas))):
            groups[name] = {
                "grid_wait": stats(us(lp[sl, 1] - lp[sl, 0]).tolist()),
                "finalize_entry": stats(us(lp[sl, 0] - lp[:, 0].min()).tolist()),
                "mainloop_end": stats(us(raw[sl, 3] - raw[:, 3].min()).tolist()),
            }
        key = f"b{B}q{L}"
        out[key] = {
            "reference_ok": ok,
            "segments_per_cta": {str(int(v)): int((nseg == v).sum()) for v in torch.unique(nseg)},
            "one_segment_ctas": int(one.numel()),
            "cycles_per_tile": cycles,
            "cycle_share": {k: v / sum(cycles.values()) for k, v in cycles.items()},
            "consumer_loop_cycles_per_cta_max": total / warps,
            "intervals_us": {k: stats(v.tolist()) for k, v in intervals.items()},
            "groups": groups,
            "critical_span_us": us(lp[:, 3].max() - raw[:, 0].min()).item(),
            "slowest_finalize_minus_median_us": us(lp[:, 0].max() - lp[:, 0].median()).item(),
        }
        print(f"PROFILE {key} cycles=" + ",".join(f"{k}:{v:.0f}" for k, v in cycles.items()) +
              f" grid_wait={out[key]['intervals_us']['grid_wait']} final_work={out[key]['intervals_us']['final_work']}" +
              f" tail={out[key]['slowest_finalize_minus_median_us']:.3f}us", flush=True)
        del dbg, data
        torch.cuda.empty_cache()
    dst = HERE / "results" / f"deep_profile{args.block}_{args.profile_name}.json"
    dst.write_text(json.dumps(out, indent=1))
    print("DEEP_PROFILE_OK", dst, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["build", "run", "profile"])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--profile-reps", type=int, default=5)
    ap.add_argument("--profile-name", default="profile", choices=["profile", "profile900", "profile128"])
    args = ap.parse_args()
    {"build": build, "run": run, "profile": profile}[args.command](args)
