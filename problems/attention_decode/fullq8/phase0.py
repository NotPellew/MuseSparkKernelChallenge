#!/usr/bin/env python3
"""Phase 0 for the flat q_len 8 kernel (full layer, batch > 1): ablation timing + per-phase clock stamps.

  build  (CPU lane)   compile every variant of lab_fq8.py into the shared torch-extension cache
  run    (exclusive)  per shape: one graph per variant on the same inputs, cold-L2 + spin-gated replays,
                      variants interleaved and rotated every rep; reference check of base / base2 / pvd2;
                      then the FQ_STAMP build eagerly with a debug buffer -> per-phase cycles per tile.
Variants that remove work (nocomp / noload* / noexp / notr) give WRONG results by design: timing only.
Each variant is its own module instance (own workspace), so a broken ablation cannot poison the others.
Output: results/phase0.json (+ stdout summary).
"""
import argparse
import importlib.util
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "h200"), str(HERE.parent)]
LAB = HERE / "lab_fq8.py"

VARIANTS = {
    "base": (),
    "base2": (),                              # separately built copy: the A/A noise reference
    "nocomp": ("-DFQ_NOCOMP=1",),            # load-only
    "noload": ("-DFQ_NOLOAD=1",),            # consumer-only (page indices still loaded)
    "noload2": ("-DFQ_NOLOAD=2",),           # consumer-only, no page-index loads
    "noexp": ("-DFQ_NOEXP=1",),              # no MUFU exponentials
    "notr": ("-DOKC_XP_NOTR=1",),            # no V transpose
    "noexptr": ("-DFQ_NOEXP=1", "-DOKC_XP_NOTR=1"),
    "pvd2": ("-DFQ_PVDEFER=2",),             # candidate: PV wgmma in flight across the tile edge
    "stamp": ("-DFQ_STAMP=1",),              # clock() phase sums (4 B spill: its own time is reported)
    "pf2": ("-DFQ_PFD=2",),                  # producer page indices 2 tiles ahead (hard3: 1)
    "pf3": ("-DFQ_PFD=3",),                  # ... 3 tiles ahead
    "nocomp_pf3": ("-DFQ_NOCOMP=1", "-DFQ_PFD=3"),   # load-only time with the deeper prefetch
    "w0": ("-DOKC_W0ENABLE=1",),             # upstream (vjeux, disabled): uneven key shares of the 2 CTAs per SM
    "pf3w0": ("-DFQ_PFD=3", "-DOKC_W0ENABLE=1"),
}
CHECKED = ("base", "base2", "pvd2")
SHAPES = [
    "batch 16, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent",
    "batch 32, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent",
]
PHASES = ["wait_full", "qk_tr_wait", "exp_pack", "vt_bar", "pv_tail"]


def load(name):
    spec = importlib.util.spec_from_file_location(f"fq8_{name}", LAB)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m._MOD = m._build(tag="_" + name, flags=VARIANTS[name])
    return m


def build(args):
    for name in args.only or VARIANTS:
        load(name)
        print("BUILD_OK", name, flush=True)


def stamps(m, data, reps, torch):
    nsm = torch.cuda.get_device_properties(0).multi_processor_count
    ctas, warps = 2 * nsm, 12
    dbg = torch.zeros(65536 + ctas * warps * 8 + 4096, dtype=torch.int64, device="cuda")
    m._launch(data, dbg=dbg)
    torch.cuda.synchronize()
    dbg.zero_()
    for _ in range(reps):
        m._launch(data, dbg=dbg)
    torch.cuda.synchronize()
    a = dbg[65536:65536 + ctas * warps * 8].view(ctas, warps, 8).double().cpu() / reps
    cons = a[:, :8, :]   # warps 0..7 = the two consumer warpgroups
    res = {}
    for half, sl in (("lowcta", slice(0, nsm)), ("highcta", slice(nsm, ctas)), ("all", slice(0, ctas))):
        c = cons[sl]
        tiles = c[:, :, 5].sum().item()
        tot = c[:, :, :5].sum().item()
        res[half] = {
            "tiles_per_cta": c[:, 0, 5].mean().item(),
            "segments_per_cta": c[:, 0, 7].mean().item(),
            "cycles_per_tile": {PHASES[k]: c[:, :, k].sum().item() / tiles for k in range(5)},
            "share": {PHASES[k]: c[:, :, k].sum().item() / tot for k in range(5)},
            "loop_cycles_per_cta_max": c[:, :, :5].sum(-1).max(-1).values.max().item(),
            "loop_cycles_per_cta_mean": c[:, :, :5].sum(-1).mean().item(),
        }
    return res


def run(args):
    import torch
    import harness_ad as H
    import reference
    import replica_core as rc
    names = list(VARIANTS)
    mods = {n: load(n) for n in names}
    timer = rc.Timer(flush_mb=512, gate_us=300)
    ov = timer.overhead(reps=20)["overhead_ns"]
    out = {"overhead_ns": ov, "shapes": {}}
    for si, shape in enumerate(SHAPES):
        data = reference.generate_input(seed=5100 + si, **H.parse(shape))
        graphs, outs = {}, {}
        for n in names:
            graphs[n], outs[n] = rc.capture(lambda n=n: mods[n].kernel_fn(data))
            graphs[n].replay()
            torch.cuda.synchronize()
            if n in CHECKED:
                ok, msg = reference.check_implementation(data, reference.collect(data, outs[n]))
                print(f"REF {n} {shape} ok={ok} {msg[:100]}", flush=True)
                if not ok:
                    raise SystemExit(f"reference failed: {n}")
        times = {n: [] for n in names}
        for rep in range(args.reps):
            order = names[rep % len(names):] + names[:rep % len(names)]
            if rep % 2:
                order = order[::-1]
            for n in order:
                times[n].append((timer.time_graph(graphs[n]) - ov) / 1000)
        med = {n: st.median(t) for n, t in times.items()}
        b = med["base"]
        print(f"=== {shape}", flush=True)
        for n in names:
            ratios = [x / y for x, y in zip(times[n], times["base"])]
            print(f"  {n:8s} {med[n]:8.2f} us  ratio-to-base median {st.median(ratios):.4f}", flush=True)
        st_res = stamps(mods["stamp"], data, args.stamp_reps, torch)
        for half, r in st_res.items():
            cp = r["cycles_per_tile"]
            print(f"  STAMP {half:7s} tiles/cta {r['tiles_per_cta']:.1f} segs/cta {r['segments_per_cta']:.2f} cycles/tile/warp " +
                  " ".join(f"{k}={v:.0f}" for k, v in cp.items()) + f" sum={sum(cp.values()):.0f}", flush=True)
        out["shapes"][shape] = {"times_us": times, "median_us": med, "stamps": st_res}
        del graphs, outs, data
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    dst = HERE / "results" / "phase0.json"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print("PHASE0_OK", dst, flush=True)


def ncu_drv(args):
    """Driver for ncu --profile-from-start off: warm up, then exactly one profiled launch of the variant."""
    import torch
    import harness_ad as H
    import reference
    m = load(args.variant)
    data = reference.generate_input(seed=5100 + args.shape, **H.parse(SHAPES[args.shape]))
    for _ in range(3):
        m.kernel_fn(data)
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    m.kernel_fn(data)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()
    print("NCU_DRV_OK", args.variant, args.shape, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["build", "run", "ncu"])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--stamp-reps", type=int, default=5)
    ap.add_argument("--variant", default="base")
    ap.add_argument("--shape", type=int, default=1)
    a = ap.parse_args()
    {"build": build, "run": run, "ncu": ncu_drv}[a.command](a)
