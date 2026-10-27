"""Run an r20 lab file's prepare() (which runs its in-prepare A/B lab and prints the tables) outside the judge, e.g.
on the H200 dev box: weights = reference.generate_weights for the 32 local experts (the judge's bank), then a few
kernel_fn calls checked against the reference.
usage: python r20/run_lab.py <lab.py> [KEY=python-literal ...]     e.g. LAB_SIZES="(16,32)" WSK_VARIANTS="[...]"
(KEY=VALUE pairs override module globals before prepare; values are python literals)"""
import os, sys, time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import torch
import harness_local as hl
import reference
mod = hl.load_module(sys.argv[1])
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    setattr(mod, k, eval(v))
    print(f"[run_lab] {k} = {getattr(mod, k)!r}", flush=True)
W = hl.local_weights()
torch.cuda.synchronize()
t0 = time.time()
st = mod.prepare(W)
print(f"[run_lab] prepare {time.time() - t0:.1f}s", flush=True)
for bs in (1, 8, 16, 32, 128, 256):
    d = reference.generate_input(bs, "ep8", 4242 + bs)
    out = mod.kernel_fn(d, st)
    torch.cuda.synchronize()
    print(f"[run_lab] bs{bs}", reference.check_implementation(d, out, W), flush=True)
