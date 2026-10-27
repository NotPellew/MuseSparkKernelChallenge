"""Local CLI for the lab: python run_local.py exp_a.py exp_b.py --budget 100 [--only n1,n2] [--no-risky]"""
import argparse
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lab  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("modules", nargs="+")
ap.add_argument("--budget", type=float, default=200)
ap.add_argument("--max-chars", type=int, default=12000)
ap.add_argument("--only", default=None)
ap.add_argument("--no-risky", action="store_true")
a = ap.parse_args()
mods = []
for p in a.modules:
    p = os.path.abspath(p)
    spec = importlib.util.spec_from_file_location(os.path.basename(p)[:-3], p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    mods.append(m)
lab.run(mods, a.budget, a.max_chars, a.only, allow_risky=not a.no_risky)
