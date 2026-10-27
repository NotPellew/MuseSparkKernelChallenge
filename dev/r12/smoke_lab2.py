"""Crash-check cand_r12_lab2.py on this GPU. The scored route must survive prepare.

R12_LAB2_SMOKE=1 is set here so the lab runs one shape. The judge does not set that variable.
usage: dev/gpurun bash -c 'CUDA_HOME=/usr/local/cuda-13.4 .venv-judge/bin/python dev/r12/smoke_lab2.py'
"""
import importlib.util
import os
import sys

os.environ["R12_LAB2_SMOKE"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
path = os.path.join(HERE, "cand_r12_lab2.py")
spec = importlib.util.spec_from_file_location("cand_r12_lab2", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

import reference
import torch

weights = reference.generate_weights(1234)
state = mod.prepare({k: v.clone() for k, v in weights.items()})
x = torch.randn(256, weights["o"].shape[1], device="cuda", dtype=torch.bfloat16)
y = mod.kernel_fn({"x": x, "config": {"m": 256, "n": int(weights["o"].shape[0]),
                                       "k": int(weights["o"].shape[1]), "layer": "o"}}, state)
torch.cuda.synchronize()
assert tuple(y.shape) == (256, int(weights["o"].shape[0])), y.shape
assert y.dtype == torch.bfloat16 and bool(torch.isfinite(y).all())
print("SMOKE CALL OK", flush=True)
