import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import h200_routes as routes

real_load = routes.lc.load_module


def load_for_sanitizer(path):
    mod = real_load(path)
    mod.PREP_DEADLINE_S = 10000.0
    mod.PREP_FAILSAFE_S = 10000.0
    print("[o11s-local] test-only prepare budget raised under sanitizer; kernels and frozen plans unchanged", flush=True)
    return mod


routes.lc.load_module = load_for_sanitizer
routes.main()
