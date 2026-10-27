"""Crash-check cand_r12_lab4.py. R12_LAB4_SMOKE=1 shrinks the split so the grid fits on 70 SMs.

usage: dev/gpurun bash -c 'CUDA_HOME=/usr/local/cuda-13.4 .venv-judge/bin/python dev/r12/smoke_lab4.py'
"""
import importlib.util
import os
import sys

os.environ["R12_LAB4_SMOKE"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
path = os.path.join(HERE, "cand_r12_lab4.py")
spec = importlib.util.spec_from_file_location("cand_r12_lab4", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

import reference

weights = reference.generate_weights(1234)
mod.prepare({k: v.clone() for k, v in weights.items()})
print("SMOKE CALL OK", flush=True)
