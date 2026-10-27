"""CPU-only sm_90a build of a file's wsk module + per-kernel REG / STACK / spill from cuobjdump.
usage: OKC_NOLOCK=1 dev/gpurun .venv-judge/bin/python r20/build_wsk90.py <file.py> [variants as python list]"""
import glob, importlib.util, os, re, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["MOE_ARCH"] = "9.0"
spec = importlib.util.spec_from_file_location("cand", sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
if len(sys.argv) > 2:
    mod.WSK_VARIANTS = eval(sys.argv[2])
t0 = time.time()
try:
    mod._wsk_build()
except Exception as e:
    print("build/import:", type(e).__name__, str(e)[:6000])
print(f"build {time.time() - t0:.1f}s")
d = max(glob.glob("/tmp/moe_wsk_*"), key=os.path.getmtime)
so = [f for f in glob.glob(d + "/*.so")] or [f for f in glob.glob(d + "/*.o") if "cuda" in f]
print(d, so)
cuo = os.environ.get("CUDA_HOME", "/usr/local/cuda-13.4") + "/bin/cuobjdump"
r = subprocess.run([cuo, "-res-usage", so[0]], capture_output=True, text=True).stdout
cur = ""
for line in r.splitlines():
    if "Function" in line:
        cur = line.split("Function")[1].strip().rstrip(":")
    elif "REG" in line and "wsk" in cur:
        print(cur[:100], "|", line.strip())
