"""Local CUDA-graph replay correctness check (sm_120 box; correctness only).

usage: flock /tmp/okc_gpu.lock python dev_graphcheck.py <cand.py> [--shapes tests|scored|nearby|all|bs:dist,...] [--seeds N]

Per shape: capture kernel_fn once on static input buffers (as the judge does), then for N fresh inputs copy them
into the static buffers, replay, and check the replayed output with reference.check_implementation.
"""
from __future__ import annotations

import argparse
import sys
import time

import torch

import harness_local as H
import reference


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cand")
    ap.add_argument("--shapes", default="all")
    ap.add_argument("--seeds", type=int, default=2)
    args = ap.parse_args()
    weights = H.local_weights()
    mod = H.load_module(args.cand)
    t0 = time.time()
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    print(f"prepare {time.time() - t0:.1f}s mode={state.get('mode')}", flush=True)
    ok_all = True
    for bs, dist in H.parse_shapes(args.shapes):
        d0 = reference.generate_input(bs, "ep8", seed=9000 + bs, dist=dist)
        static = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d0.items()}
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                mod.kernel_fn(static, state)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = mod.kernel_fn(static, state)
        for seed in range(args.seeds):
            d = reference.generate_input(bs, "ep8", seed=5151 + 31 * seed + bs, dist=dist)
            for k in ("hidden_states", "topk_ids", "topk_weights"):
                static[k].copy_(d[k])
            g.replay()
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(d, out, weights)
            ok_all &= ok
            print(f"graph bs={bs:<4} {dist:<7} seed={seed} {'PASS' if ok else 'FAIL'}  {msg}", flush=True)
        del g, out
    print("ALL OK" if ok_all else "SOME FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
