"""compute-sanitizer driver: prepare (no tune), then one eager call per bs with the DEFAULTS entry of its bucket.
usage: python r17/san_drv.py <cand.py> bs,..."""
import os, sys, math
import torch
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import harness_local as H
import reference
mod = H.load_module(sys.argv[1])
w = H.local_weights()
st = mod.prepare(w)
print("mode", st["mode"], flush=True)
for bs in [int(b) for b in sys.argv[2].split(",")]:
    d = reference.generate_input(bs, "ep8", 99 + bs)
    out = mod.kernel_fn(d, st)
    torch.cuda.synchronize()
    b = min(mod.BUCKETS, key=lambda c: (abs(math.log(c) - math.log(max(bs, 1))), c))
    print(f"bs{bs} bucket {b} pdl={st['table'][b][4]} out finite={bool(torch.isfinite(out.float()).all())} rdy={int(st['rdy'].abs().sum())}", flush=True)
