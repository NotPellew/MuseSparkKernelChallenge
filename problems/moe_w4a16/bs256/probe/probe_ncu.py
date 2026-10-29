#!/usr/bin/env python3
"""ncu driver for the bs256 probe: one profiled eager launch (plain launch, okc_set_coop(0): grid = SMs, 1 CTA / SM, all
resident) per (arm, N) in PRB_NCU (default base:8 base:64 alu:64 mma:64 stream:64), inside cudaProfilerStart / Stop.
Run under ncu --profile-from-start off (probe_jobs.sh ncu)."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_common import arm_ext, load_probe, reference, run_args, synthetic  # noqa: E402


def main():
    pairs = [(p.split(":")[0], int(p.split(":")[1])) for p in os.environ.get("PRB_NCU", "base:8 base:64 alu:64 mma:64 stream:64").split()]
    mod = load_probe()
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    G = state["grid"]
    for arm, n in pairs:
        ext = arm_ext(mod, state, arm)
        ext.okc_set_coop(0)
        data = synthetic(n)
        x, ids, tw, out = run_args(mod, state, data)
        for _ in range(2):
            ext.okc_run(state["w"], state["scratch"], x, ids, tw, out, 0, 32, G)
        torch.cuda.synchronize()
        print(f"PRB_NCU profile {arm} N{n}", flush=True)
        torch.cuda.profiler.start()
        ext.okc_run(state["w"], state["scratch"], x, ids, tw, out, 0, 32, G)
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
    print("PRB_NCU_DONE", flush=True)


if __name__ == "__main__":
    main()
