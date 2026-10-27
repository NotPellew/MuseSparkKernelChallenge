"""CPU-only sm_90a build of a file's mkw module + per-kernel REG / STACK / spill from cuobjdump.
usage: OKC_NOLOCK=1 dev/gpurun python r19/build_mkw90.py <file.py>"""
import glob, importlib.util, os, re, subprocess, sys, time
sys.path.insert(0, "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16")
os.environ["MOE_ARCH"] = "9.0"
spec = importlib.util.spec_from_file_location("cand", sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
t0 = time.time()
try:
    mod._mkw_build()
except Exception as e:
    print("build/import:", type(e).__name__, str(e)[:3000])
print(f"build {time.time() - t0:.1f}s")
d = max(glob.glob("/tmp/moe_mkw_*"), key=os.path.getmtime)
so = [f for f in glob.glob(d + "/*.so")] or [f for f in glob.glob(d + "/*.o") if "cuda" in f]
print(d, so)
cuo = os.environ.get("CUDA_HOME", "/usr/local/cuda-13.4") + "/bin/cuobjdump"
r = subprocess.run([cuo, "-res-usage", so[0]], capture_output=True, text=True).stdout
for line in r.splitlines():
    if "Function" in line:
        name = line.split("Function")[1].strip().rstrip(":")
        m = re.search(r"mkw_gemm[^\s]*", name)
        cur = name
    elif "REG" in line and "mkw" in cur:
        print(cur[:90], "|", line.strip())
