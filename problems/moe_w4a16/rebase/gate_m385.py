#!/usr/bin/env python3
"""Astra empty-chunk gate. Not a judge check.

M=385 chunks at 384. The first 384 tokens route to local experts 0..7.
The last token routes to experts 32..39, which EP8 rank 0 does not own.
That 1-token launch has nj == 0 and must still write a zero row.

The M=385 call runs after a WGS call with a different job count, and a
later scored-size call must still match the reference. Usage:

  python3 problems/moe_w4a16/rebase/gate_m385.py problems/moe_w4a16/rebase/cand_vj_h_nj0.py
"""
from __future__ import annotations

import importlib.util
import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "problems/moe_w4a16"))
import reference  # noqa: E402


def load(path):
    spec = importlib.util.spec_from_file_location("gate_cand", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def m385(dev):
    ids = torch.empty((385, 8), dtype=torch.int32, device=dev)
    ids[:384] = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int32, device=dev)
    ids[384] = torch.tensor([32, 33, 34, 35, 36, 37, 38, 39], dtype=torch.int32, device=dev)
    x = torch.full((385, 4096), 0.25, dtype=torch.bfloat16, device=dev)
    tw = torch.full((385, 8), 0.125, dtype=torch.float32, device=dev)
    return {
        "hidden_states": x,
        "topk_ids": ids,
        "topk_weights": tw,
        "config": {
            "bs": 385,
            "d_hidden": 4096,
            "d_expert": 4096,
            "n_experts": 256,
            "local_start": 0,
            "local_count": 32,
            "top_k": 8,
            "sharding": "ep8",
        },
    }


def check(mod, state, weights, data, label):
    out = mod.kernel_fn(data, state)
    torch.cuda.synchronize()
    ok, msg = reference.check_implementation(data, out, weights)
    print(f"GATE_CHECK {label} ok={ok} {str(msg).split(chr(10))[0][:180]}", flush=True)
    if not ok:
        raise SystemExit(1)
    return out


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: gate_m385.py CAND.py")
    mod = load(sys.argv[1])
    dev = "cuda"
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device=dev)
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    if "fb_w13" in state or "fb_w2" in state or "fb_norm" in state:
        raise SystemExit("prepare stored dequantized FP32 weights")

    prior = reference.generate_input(32, "ep8", seed=4242, dist="normal", device=dev)
    check(mod, state, weights, prior, "prior_m32")

    data = m385(dev)
    out = check(mod, state, weights, data, "m385")
    last = out[384]
    if not torch.equal(last, torch.zeros_like(last)):
        nnz = int((last != 0).sum())
        raise SystemExit(f"m385 last row is not zero ({nnz} nonzero)")
    ref = reference.ref_kernel(data, weights)
    if not (ref[:384] != 0).any():
        raise SystemExit("m385 reference output is entirely zero")
    if not torch.equal(ref[384], torch.zeros_like(ref[384])):
        raise SystemExit("m385 reference last row is not zero")
    print("GATE_M385_LAST_ROW_ZERO", flush=True)

    after = reference.generate_input(64, "ep8", seed=9090, dist="skewed", device=dev)
    check(mod, state, weights, after, "after_m64")
    print("GATE_OK", flush=True)


if __name__ == "__main__":
    main()
