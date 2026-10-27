"""Repro: run a candidate's prepare (incl. self-test) with the SM count forced (H200 = 132) and print its log.
usage: python r8/dev_nsm.py cand.py [nsm] [bs,...]"""
import importlib.util, os, sys, time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import torch
import harness_local as H
import reference
cand = sys.argv[1]
nsm = int(sys.argv[2]) if len(sys.argv) > 2 else 132
mod = H.load_module(cand)
mod._NSM = nsm
w = H.local_weights()
st = mod.prepare({k: v.clone() for k, v in w.items()})
print("mode", st["mode"])
if len(sys.argv) > 3 and st["mode"] == "fused":
    for bs in [int(b) for b in sys.argv[3].split(",")]:
        d = reference.generate_input(bs, "ep8", seed=99 + bs)
        out = mod.kernel_fn(d, st)
        torch.cuda.synchronize()
        print(bs, reference.check_implementation(d, out, w))
