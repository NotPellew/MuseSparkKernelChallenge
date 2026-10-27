"""Crash-check cand_r12_lab3.py. R12_LAB3_SMOKE=1 keeps the probe to router m=32, one cluster size.

usage: dev/gpurun bash -c 'CUDA_HOME=/usr/local/cuda-13.4 .venv-judge/bin/python dev/r12/smoke_lab3.py'
"""
import importlib.util
import os
import sys

os.environ["R12_LAB3_SMOKE"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
path = os.path.join(HERE, "cand_r12_lab3.py")
spec = importlib.util.spec_from_file_location("cand_r12_lab3", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

import reference
import torch

weights = reference.generate_weights(1234)
state = mod.prepare({k: v.clone() for k, v in weights.items()})
x = torch.randn(32, weights["router"].shape[1], device="cuda", dtype=torch.bfloat16)
y = mod.kernel_fn({"x": x, "config": {"m": 32, "n": int(weights["router"].shape[0]),
                                       "k": int(weights["router"].shape[1]), "layer": "router"}}, state)
torch.cuda.synchronize()
assert tuple(y.shape) == (32, int(weights["router"].shape[0])), y.shape
assert y.dtype == torch.float32 and bool(torch.isfinite(y).all())
print("SMOKE CALL OK", flush=True)
