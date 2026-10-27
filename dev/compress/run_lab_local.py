"""LOCAL driver for lab_exp.py (5070 Ti: clamps pipeline stages to fit 101 KB smem). Measurement only.

  flock /tmp/okc_gpu.lock .venv-judge/bin/python dev/compress/run_lab_local.py [--only a,b] [--budget 200]
      [--stages 2] [--module dev/compress/lab_exp.py]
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
ap.add_argument("--module", default=os.path.join(HERE, "lab_exp.py"))
ap.add_argument("--max-chars", type=int, default=20000)
a = ap.parse_args()
spec = importlib.util.spec_from_file_location("lab_exp", a.module)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m.OPT["max_stages"] = a.stages
t0 = time.time()
lab.run([m], a.budget, a.max_chars, a.only, allow_risky=True)
print(f"wall {time.time() - t0:.1f}s")
