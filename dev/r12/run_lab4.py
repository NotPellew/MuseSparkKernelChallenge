"""Run the lab4 first-writer probe at the scored router split.

Does not set R12_LAB4_SMOKE. On an H200 the scored grids (64 / 132 / 128 CTAs) are
resident, so the probe times them. On this 70-SM GPU those grids are skipped, and the
m=32 tile is caught when shared memory does not fit.

usage (local): OKC_MEM=10G dev/gpurun bash -c 'CUDA_HOME=/usr/local/cuda-13.4 .venv-judge/bin/python dev/r12/run_lab4.py'
usage (H200):  bash h200/remote_dev.sh run --timeout 15m -- python3 dev/r12/run_lab4.py
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
os.environ.pop("R12_LAB4_SMOKE", None)

path = os.path.join(HERE, "cand_r12_lab4.py")
spec = importlib.util.spec_from_file_location("cand_r12_lab4", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

import reference

weights = reference.generate_weights(1234)
mod.prepare({k: v.clone() for k, v in weights.items()})
print("LAB4 RUN OK", flush=True)
