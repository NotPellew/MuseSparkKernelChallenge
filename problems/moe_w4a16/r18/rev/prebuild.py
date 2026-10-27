"""CPU-only prebuild of a hooked copy for sm_120 (so the GPU-locked gate only loads cached builds).
usage: MOE_ARCH=12.0 [MOE_REV*=1] python prebuild.py <hooked.py>"""
import sys, time
sys.path.insert(0, "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16")
import importlib.util
spec = importlib.util.spec_from_file_location("cand", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
t0 = time.time()
m._build_ext()
print("built", {k: v for k, v in m.FEATURES.items() if k.startswith("REV")}, f"{time.time()-t0:.0f}s", flush=True)
