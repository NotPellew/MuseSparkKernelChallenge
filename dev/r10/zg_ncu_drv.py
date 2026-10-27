"""ncu driver: a few launches of one zg config on a real layer (m 128). usage: ncu ... python zg_ncu_drv.py var S st layer [nopatch]"""
import math, os, sys, time, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, ROOT)
import reference
ns = {"torch": torch, "time": time, "os": os, "math": math}
exec(compile(open(os.path.join(HERE, "zg.py")).read(), "zg.py", "exec"), ns)
assert ns["_zg_build"]() is not None, ns["_ZG_ERR"]
var, S, st, layer = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
W = reference.generate_weights(reference.WEIGHTS_SEED)
w = W[layer]; n, k = w.shape
enc, why = ns["_zg_encode"](w)
nt, rw, ncw, d, cn = ns["ZG_VARS"][var]
key = (64 * rw * ncw, S)
geo = ns["_zg_geo"](enc, *key)
if len(sys.argv) > 5:
    enc["geo"][key] = (torch.zeros_like(geo[0]),) + geo[1:]
state = {"zg_err": torch.zeros(4, dtype=torch.int32, device="cuda")}
x = torch.randn((128, k), device="cuda").bfloat16()
for _ in range(3):
    ns["_zg_run"]((var, S, st, 0), x, enc, n, state)
torch.cuda.synchronize()
print("done", int(state["zg_err"].max()))
