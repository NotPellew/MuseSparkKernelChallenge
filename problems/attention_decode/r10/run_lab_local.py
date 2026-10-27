"""Local dry run of the r10 lab (sm_120 emulation): import the lab file (its lab only auto-runs on sm_90), then run
_lab10 with few reps. usage: python r10/run_lab_local.py <lab.py> [reps] [tags...]"""
import importlib.util
import sys
import time

p = sys.argv[1]
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
tags = sys.argv[3:]
t0 = time.time()
s = importlib.util.spec_from_file_location("lab10", p)
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)
print(f"import {time.time() - t0:.1f}s", flush=True)
m._LAB10_SHAPES = [tuple(t[:7]) + (reps,) + tuple(t[8:]) for t in m._LAB10_SHAPES if not tags or t[0] in tags]
m._lab10(10000.0)
