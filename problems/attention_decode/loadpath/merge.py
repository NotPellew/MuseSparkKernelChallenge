#!/usr/bin/env python3
"""Full-q8 merge/finalize strategy sweep at the production grid; every arm is checked."""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT / "h200")]
import deep

ARMS = {
    "base": (1, 1),
    "base2": (1, 1),
    "nc2": (1, 2),
    "nc4": (1, 4),
    "lastcta": (0, 1),
    "lastcta2": (0, 2),
    "lastcta4": (0, 4),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--reps", type=int, default=30)
    a = ap.parse_args()
    import torch
    import reference
    import replica_core as rc
    names = list(ARMS)
    mods = {n: deep.load(n) for n in ("base", "base2")}
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    timer = rc.Timer(flush_mb=512, gate_us=300)
    overhead = timer.overhead(reps=20)["overhead_ns"]
    out = {"block": a.block, "overhead_ns": overhead, "shapes": {}}
    for B, L in deep.SHAPES[:2]:
        data = deep.data_for(B, L, a.block, reference)
        graphs, outs = {}, {}
        for n in names:
            coop, nc = ARMS[n]
            graphs[n], outs[n] = rc.capture(lambda n=n, coop=coop, nc=nc: mods["base2" if n == "base2" else "base"]._launch(
                data, n_splits=2 * sms, flat=1, nc=nc, coop=coop))
        for n in names:
            graphs[n].replay()
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(data, reference.collect(data, outs[n]))
            print(f"REF {n} b{B}q{L} ok={ok} {msg[:100]}", flush=True)
            if not ok:
                raise SystemExit(f"reference failed: {n}")
        times = {n: [] for n in names}
        for rep in range(a.reps):
            order = names[rep % len(names):] + names[:rep % len(names)]
            if (rep + a.block) % 2:
                order = order[::-1]
            for n in order:
                times[n].append((timer.time_graph(graphs[n]) - overhead) / 1000)
        med = {n: st.median(t) for n, t in times.items()}
        print(f"MERGE b{B}q{L} " + " ".join(f"{n}={med[n]:.3f}" for n in names), flush=True)
        out["shapes"][f"b{B}q{L}"] = {"times_us": times, "median_us": med}
        del graphs, outs, data
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    dst = HERE / "results" / f"merge_block{a.block}.json"
    dst.write_text(json.dumps(out, indent=1))
    print("MERGE_OK", dst, flush=True)


if __name__ == "__main__":
    main()
