import sys, time
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from labload import load_lab
m = load_lab(sys.argv[1]); m._IMPORT_T0 = time.time()
m._lab12f(deadline=1e9, reps_scale=0.05)
