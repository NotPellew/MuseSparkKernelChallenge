import importlib.util, sys, os, glob, subprocess
sys.path.insert(0, "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16")
os.environ["MOE_ARCH"] = "9.0"
spec = importlib.util.spec_from_file_location("cand", sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
mod._build_ext()
d = max(glob.glob("/tmp/moe_w4a16_*"), key=os.path.getmtime)
so = glob.glob(d + "/*.so")[0]
print(so)
print(subprocess.run([sys.executable, "/tmp/r18/sass_stats.py", so], capture_output=True, text=True).stdout)
