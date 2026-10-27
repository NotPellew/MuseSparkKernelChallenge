import sys
import time

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
PROB = ROOT + "/problems/moe_w4a16"
sys.path.insert(0, PROB)
import harness_local as H

m = H.load_module(PROB + "/cand_r19_fc.py")
m.VERBOSE = False
calls = []

def late_board():
    time.sleep(45)
    raise RuntimeError("injected late board build failure")

def fake_sgl(weights):
    calls.append("sgl_prepare")
    return {"sentinel": True}

def no_gemm(*args):
    raise AssertionError("SGLang kernel/JIT entry reached during prepare")

def no_mkw(*args):
    raise AssertionError("mkw prepare reached after board failure")

m._build_ext = late_board
m._sgl_prepare = fake_sgl
m._sgl_kernel = no_gemm
m._mkw_prepare = no_mkw
weights = H.local_weights()
t0 = time.time()
state = m.prepare(weights)
elapsed = time.time() - t0
assert state["mode"] == "sgl" and state["sgl"]["sentinel"]
assert calls == ["sgl_prepare"] and not state.get("kw")
print(f"late board failure: prepare {elapsed:.1f}s, mode=sgl, sgl_prepare=1, mkw_prepare=0, marlin_gemm=0", flush=True)
