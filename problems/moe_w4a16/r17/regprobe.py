"""sm_90 register/spill probe of selected variants of a candidate (CPU only).
usage: MOE_ARCH=9.0 python r17/regprobe.py <cand.py> <dss>[,<dss>...]   (K1 k2r2n2 m2 shape, gated)"""
import importlib.util, sys, os, glob, subprocess
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("cand", sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
dsss = [int(x) for x in sys.argv[2].split(",")]
gated = int(sys.argv[3]) if len(sys.argv) > 3 else 1
shape = tuple(int(x) for x in sys.argv[4].split(",")) if len(sys.argv) > 4 else (8, 2, 2, 2)
mod.VARIANTS[:] = [shape + (d, gated, 2, 0, 0) for d in dsss] + [(8, 2, 1, 2, 2, 1, 2, 1, 0), (8, 2, 1, 2, 514, 0, 2, 1, 0)]
mod._build_ext()
d = max(glob.glob("/tmp/moe_w4a16_*"), key=os.path.getmtime)
print(subprocess.run([sys.executable, "/tmp/r17_sass_stats.py", glob.glob(d + "/*.so")[0]], capture_output=True, text=True).stdout)
