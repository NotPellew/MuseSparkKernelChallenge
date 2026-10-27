"""Local smoke: load a candidate (with the r5 mocks), run prepare() on the reference weights, print the time.
usage: dev/gpurun .venv-judge/bin/python dev/r11/run_prepare.py <cand.py>"""
import importlib.util
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "dev", "r5"))
import mock_libs  # noqa: E402
import reference  # noqa: E402

mock_libs.install()
spec = importlib.util.spec_from_file_location("cand", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
t0 = time.time()
state = mod.prepare(reference.generate_weights(1234))
print(f"[run_prepare] prepare {time.time() - t0:.1f}s")
