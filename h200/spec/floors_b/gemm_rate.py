#!/usr/bin/env python3
"""cuBLAS BF16 GEMM rate at a few prefill-like sizes (the FLOP-side achievable rate for the timing table; T3 2026-10-31).
One CUDA graph per size, replayed 30 times after 5 eager warm-ups, event-timed, median. Operands are random BF16 (the
CUTLASS guide and arXiv 2409.18324 say data changes power; at the dev box's flat clock this changes watts, not time).
Writes {"format": "gemm-rate-v1", "source", "gpu", "points": [{"m","n","k","us","tflops"}]}. Measurement only.

  python3 h200/spec/floors_b/gemm_rate.py --out h200/results/floors_b/gemm_rate.json [--reps 30]
"""
import argparse
import json

import torch

SHAPES = [(16384, 8192, 8192), (16384, 4096, 8192), (8192, 8192, 8192), (3012, 8192, 8192), (753, 8192, 8192),
          (4096, 4096, 4096)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=30)
    a = ap.parse_args()
    torch.manual_seed(0)
    pts = []
    for m, n, k in SHAPES:
        A = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        B = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
        for _ in range(5):
            C = A @ B
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            C = A @ B
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ts = []
        for _ in range(a.reps):
            s.record()
            g.replay()
            e.record()
            e.synchronize()
            ts.append(s.elapsed_time(e) * 1e3)
        ts.sort()
        us = ts[len(ts) // 2]
        pts.append({"m": m, "n": n, "k": k, "us": round(us, 3), "us_min": round(ts[0], 3),
                    "tflops": round(2.0 * m * n * k / us / 1e6, 1)})
        print(f"GEMM_RATE m={m} n={n} k={k}: {us:.1f} us  {pts[-1]['tflops']} TFLOP/s", flush=True)
        del A, B, C, g
        torch.cuda.empty_cache()
    doc = {"format": "gemm-rate-v1", "source": f"cuBLAS torch.matmul bf16, one GEMM per CUDA graph, time per graph replay INCL. the graph launch (a few us: ~1-3 % at m=753), warm L2, median of {a.reps}",
           "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "points": pts}
    with open(a.out, "w") as f:
        json.dump(doc, f, indent=1)


if __name__ == "__main__":
    main()
