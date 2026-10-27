"""Local sm_120 correctness of the W2 lab (WV emulation). Timings are not a decision.
usage: python r13/run_w2_local.py <lab.py> [reps]
"""
import sys
import time

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "r12"))
from labload import load_lab  # noqa: E402

m = load_lab(sys.argv[1])
# load_lab only strips `_lab12` auto-runs. This lab's auto-run is `_lab_w2` and is already sm_90-only.
m._IMPORT_T0 = time.time()
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 2
m._lab_w2(deadline=1e9, reps_override=reps)
