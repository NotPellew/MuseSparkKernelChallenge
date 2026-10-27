"""Correctness of the lab3 router kernels at m=128 and m=256. Does not time for a decision.

The checked file's smoke env only runs m=32. This script swaps the plan after import.
usage: dev/gpurun bash -c 'CUDA_HOME=/usr/local/cuda-13.4 .venv-judge/bin/python dev/r12/smoke_lab3_wide.py'
"""
import importlib.util
import os
import sys

os.environ.pop("R12_LAB3_SMOKE", None)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
path = os.path.join(HERE, "cand_r12_lab3.py")
spec = importlib.util.spec_from_file_location("cand_r12_lab3_wide", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod._r12_rk_lim = lambda: {"plan": ((128, 1), (256, 1)), "sc": (8, 16), "reps": 2}

import reference

weights = reference.generate_weights(1234)
state = mod.prepare({k: v.clone() for k, v in weights.items()})
print("WIDE PREPARE DONE", flush=True)
