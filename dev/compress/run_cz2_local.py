"""LOCAL driver for lab_cz2.py (5070 Ti). Measurement only.
  dev/gpurun .venv-judge/bin/python dev/compress/run_cz2_local.py [--only a,b] [--budget 200] [--shapes pooler:1,o:16]
"""
import argparse
import importlib.util
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "h200_lab"))
import lab  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--only", default=None)
ap.add_argument("--budget", type=float, default=200)
ap.add_argument("--stages", type=int, default=2)
ap.add_argument("--shapes", default=None)
ap.add_argument("--max-cands", type=int, default=None)
ap.add_argument("--max-chars", type=int, default=40000)
a = ap.parse_args()
spec = importlib.util.spec_from_file_location("lab_cz2", os.path.join(HERE, "lab_cz2.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m.OPT["max_stages"] = a.stages
if a.shapes:
    m.OPT["shapes"] = [(s.split(":")[0], int(s.split(":")[1])) for s in a.shapes.split(",")]
if a.max_cands:
    m.OPT["max_cands"] = a.max_cands
t0 = time.time()
lab.run([m], a.budget, a.max_chars, a.only, allow_risky=True)
print(f"wall {time.time() - t0:.1f}s")
