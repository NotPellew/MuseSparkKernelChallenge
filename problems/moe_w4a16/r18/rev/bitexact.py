"""FA (L11) vs FB (L13): eager outputs must be bit-identical (same bf16 fragments -> same MMA results).
usage: python bitexact.py <fa.py> <fb.py> bs:dist,..."""
import os, sys
import torch
PROB = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16"
sys.path.insert(0, PROB)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness_local as H
from routings import make_input
w = H.local_weights()
ma, mb = H.load_module(sys.argv[1]), H.load_module(sys.argv[2])
ma.VERBOSE = mb.VERBOSE = False
sa = ma.prepare({k: v.clone() for k, v in w.items()})
sb = mb.prepare({k: v.clone() for k, v in w.items()})
print("modes", sa["mode"], sb["mode"], "codes differ:", not torch.equal(sa["w13_q"], sb["w13_q"]), "scales equal:", torch.equal(sa["w13_s"], sb["w13_s"]), flush=True)
bad = 0
for item in sys.argv[3].split(","):
    bs, dist = item.split(":")
    for seed in range(3):
        d = make_input(int(bs), dist, 500 + seed + 1000 * int(bs))
        oa = ma.kernel_fn(d, sa); ob = mb.kernel_fn(d, sb)
        torch.cuda.synchronize()
        eq = torch.equal(oa, ob)
        bad += not eq
        if not eq or seed == 0:
            print(f"bs{bs} {dist} seed{seed}: identical={eq} maxdiff={float((oa.float() - ob.float()).abs().max()):.3e}", flush=True)
print("BITEXACT", "ALL IDENTICAL" if bad == 0 else f"{bad} MISMATCHES", flush=True)
