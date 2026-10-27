"""Run a candidate's kernel_fn once per bs on small local weights (for compute-sanitizer racecheck/memcheck).
usage: compute-sanitizer --tool racecheck --kernel-name regex:moe_ python r11/race_run.py <cand.py> bs[,bs...]"""
import importlib.util, os, sys
import torch
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import harness_local as H
import reference
mod = H.load_module(sys.argv[1])
mod.VERBOSE = False
w = H.local_weights()
st = mod.prepare(w)
print("mode", st["mode"], flush=True)
for bs in [int(b) for b in sys.argv[2].split(",")]:
    d = reference.generate_input(bs, "ep8", 123 + bs)
    out = mod.kernel_fn(d, st)
    torch.cuda.synchronize()
    ok, msg = reference.check_implementation(d, out, w)
    print("bs", bs, ok, msg, flush=True)
