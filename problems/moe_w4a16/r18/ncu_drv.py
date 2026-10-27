"""ncu driver: prepare (no tune), warm up, then one kernel_fn call at the given bs inside cudaProfilerStart/Stop.
usage: ncu --profile-from-start off ... python r18/ncu_drv.py <cand.py> <bs>"""
import os, sys
import torch
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import harness_local as H
import reference
mod = H.load_module(sys.argv[1])
mod.VERBOSE = False
st = mod.prepare(H.local_weights())
bs = int(sys.argv[2])
d = reference.generate_input(bs, "ep8", seed=1234 + bs)
for _ in range(3):
    mod.kernel_fn(d, st)
torch.cuda.synchronize()
torch.cuda.profiler.start()
mod.kernel_fn(d, st)
torch.cuda.synchronize()
torch.cuda.profiler.stop()
print("done", st["mode"])
