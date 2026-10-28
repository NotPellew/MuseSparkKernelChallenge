#!/usr/bin/env python3
"""What the prepare-time nearby guards cost: time the torch-only piece.

_nearby_guards body = for 17 shapes: one kernel_fn run (judge-path) + one
_eager_ref (fp32 dequantize + fp32 GEMM) + two reductions.  The kernel runs
are cheap at these M.  This script times the eager reference alone, which is
shape-independent of the kernel and can run on any GPU, then scales to the
H200 by fp32 GEMM throughput.

usage: guard_cost.py [--shapes all|scored]
"""
from __future__ import annotations

import importlib.util
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MOE = os.path.join(ROOT, "problems/moe_w4a16")
HARD = os.path.join(MOE, "rebase/cand_vj_hard2.py")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    import torch
    sys.path.insert(0, MOE)
    import reference
    mod = _load(HARD, "guardlab")
    w = reference.generate_weights(reference.WEIGHTS_SEED)
    w = {k: v.clone() for k, v in w.items()}
    torch.cuda.synchronize()
    print("tf32", torch.backends.cuda.matmul.allow_tf32,
          "prec", torch.get_float32_matmul_precision(), flush=True)
    cache = {}
    cases = [(m, "normal", 20261028 + m) for m in mod._GUARD_M]
    cases.append((128, "skewed", 20261028 + 1000))
    tot = 0.0
    first = True
    for bs, dist, seed in cases:
        data = mod._guard_input(bs, dist, seed, torch.device("cuda"))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ref = mod._eager_ref(data, w, cache)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if first:  # the first case also pays the 6.4 GB fp32 dequant cache
            print(f"GUARD bs={bs:3d} {dist:6s} {dt:7.2f}s (incl. dequant cache)", flush=True)
            first = False
        else:
            print(f"GUARD bs={bs:3d} {dist:6s} {dt:7.2f}s", flush=True)
        tot += dt
    print(f"GUARD_TOTAL_eager_s={tot:.2f}", flush=True)
    print("GUARD_MEM_GB", round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True)


if __name__ == "__main__":
    main()
