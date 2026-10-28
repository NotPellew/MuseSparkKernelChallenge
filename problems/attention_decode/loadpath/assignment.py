#!/usr/bin/env python3
"""Full-q8 CTA-to-key assignment sweep; every arm is reference checked."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--reps", type=int, default=30)
    a = ap.parse_args()
    import torch
    import reference
    import replica_core as rc
    names = ["base", "base2", "seg0", "seg300", "seg900", "seg1200"]
    mods = {n: deep.load(n) for n in names}
    timer = rc.Timer(flush_mb=512, gate_us=300)
    overhead = timer.overhead(reps=20)["overhead_ns"]
    out = {"block": a.block, "overhead_ns": overhead, "shapes": {}}
    for B, L in deep.SHAPES[:2]:
        data = deep.data_for(B, L, a.block, reference)
        graphs, outs = {}, {}
        for n in names:
            graphs[n], outs[n] = rc.capture(lambda n=n: mods[n].kernel_fn(data))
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
        print(f"ASSIGN b{B}q{L} " + " ".join(f"{n}={med[n]:.3f}" for n in names), flush=True)
        out["shapes"][f"b{B}q{L}"] = {"times_us": times, "median_us": med}
        del graphs, outs, data
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    dst = HERE / "results" / f"assignment_block{a.block}.json"
    dst.write_text(json.dumps(out, indent=1))
    print("ASSIGNMENT_OK", dst, flush=True)


if __name__ == "__main__":
    main()
