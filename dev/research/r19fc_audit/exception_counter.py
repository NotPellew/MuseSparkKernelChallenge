import sys
import torch

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
PROB = ROOT + "/problems/moe_w4a16"
sys.path.insert(0, PROB)
import harness_local as H
import reference

m = H.load_module(PROB + "/r19/rev/fc_twin.py")
m.VERBOSE = False
weights = H.local_weights()
state = m.prepare(weights)
original = m._mkw_gemm
seen = []

def fail_after_cold_pair(st, vi, ids, x, out, lstart, lcount, gated, pdl, grid=None, hthr=0):
    if gated and int(pdl) == 3:
        torch.cuda.synchronize()
        seen.append(int(st["rdy"].abs().sum()))
        raise RuntimeError("injected failure after DFL cold pair")
    return original(st, vi, ids, x, out, lstart, lcount, gated, pdl, grid=grid, hthr=hthr)

m._mkw_gemm = fail_after_cold_pair
m._mkw_prepare(state, weights, table={256: m.KW_TABLE[256]})
m._mkw_gemm = original
assert seen and seen[0] > 0, seen
assert not state["kw"] and int(state["rdy"].abs().sum()) == 0
for bs in (257, 1100):
    d = reference.generate_input(bs, "ep8", seed=6100 + bs)
    ok, msg = reference.check_implementation(d, m.kernel_fn(d, state), weights)
    assert ok, msg
    assert int(state["rdy"].abs().sum()) == 0
print(f"post-cold-pair exception: rdy before={seen[0]}, after=0, kw empty; board fallbacks at bs257/1100 PASS", flush=True)
