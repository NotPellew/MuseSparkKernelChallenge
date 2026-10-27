"""Local dry run (sm_120: SL native, WV9 emulation) of a r12 lab file's _lab12 loop, few reps, every shape.
usage: python r12/test_lab_local.py <lab.py> [tags...]"""
import importlib.util
import sys
import time

import torch

t0 = time.time()
spec = importlib.util.spec_from_file_location("lab12", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
print(f"import {time.time() - t0:.1f}s", flush=True)
m._lab12(only=sys.argv[2:] or None, deadline=1e9, reps_scale=0.05)
