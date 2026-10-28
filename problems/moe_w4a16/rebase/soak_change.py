#!/usr/bin/env python3
"""Consecutive calls with changing M, seed, and routing. Not identical replays.

Includes the Astra M=385 tail after a different job count, then more shapes
on the same prepare state. Usage:

  python3 problems/moe_w4a16/rebase/soak_change.py CAND.py
"""
from __future__ import annotations

import importlib.util
import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "problems/moe_w4a16"))
import reference  # noqa: E402

# Imported after sys.path is set. The gate builds the M=385 contract input.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate_m385  # noqa: E402


CASES = [
    (1, "normal", 4242),
    (8, "skewed", 17),
    (16, "normal", 99),
    (32, "normal", 4242),
    (33, "skewed", 3),
    (64, "normal", 11),
    (128, "skewed", 128),
    (256, "normal", 256),
    (384, "normal", 7),
    (7, "skewed", 70),
    (48, "normal", 48),
    (192, "skewed", 192),
]


def load(path):
    spec = importlib.util.spec_from_file_location("soak_cand", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: soak_change.py CAND.py")
    mod = load(sys.argv[1])
    dev = "cuda"
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device=dev)
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    if any(k in state for k in ("fb_w13", "fb_w2", "fb_norm")):
        raise SystemExit("prepare stored dequantized FP32 weights")

    def one(data, label):
        out = mod.kernel_fn(data, state)
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(data, out, weights)
        print(f"SOAK_CHECK {label} ok={ok} {str(msg).split(chr(10))[0][:160]}", flush=True)
        if not ok:
            raise SystemExit(1)
        return out

    for i, (bs, dist, seed) in enumerate(CASES):
        data = reference.generate_input(bs, "ep8", seed=seed, dist=dist, device=dev)
        one(data, f"{i}_m{bs}_{dist}")
        if i == 2:
            data385 = gate_m385.m385(dev)
            out = one(data385, "m385_after_m16")
            if not torch.equal(out[384], torch.zeros_like(out[384])):
                raise SystemExit("m385 last row is not zero")
            print("SOAK_M385_LAST_ROW_ZERO", flush=True)
    data385 = gate_m385.m385(dev)
    out = one(data385, "m385_after_tail")
    if not torch.equal(out[384], torch.zeros_like(out[384])):
        raise SystemExit("m385 last row is not zero on the second pass")
    one(reference.generate_input(32, "ep8", seed=5151, dist="normal", device=dev), "after_second_m385")
    print("SOAK_ALL_OK", flush=True)


if __name__ == "__main__":
    main()
