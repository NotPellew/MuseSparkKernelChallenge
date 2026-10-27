"""Correctness of EVERY compiled gemm variant (K1 variants with the fallback K2 and vice versa), eager, vs the fp32 torch
path, at a few bs.  usage: python r8/allvariants.py cand.py [bs,...]"""
import os, sys
sys.path.insert(0, os.getcwd())   # run with cwd = problems/moe_w4a16 (nvfp4.py, harness_local.py)
import torch
import harness_local as H
mod = H.load_module(sys.argv[1])
mod.TUNE = False
bss = [int(b) for b in (sys.argv[2] if len(sys.argv) > 2 else "1,8,33,130").split(",")]
w = H.local_weights()
st = mod.prepare({k: v.clone() for k, v in w.items()})
assert st["mode"] == "fused", st["mode"]
fb = st["fallback3"]
bad = 0
datas = [(bs, mod._synth(bs, 4321 + bs, "normal", "cuda")) for bs in bss]
refs = [mod._ref_out(d, w) for _, d in datas]
for vi, v in enumerate(mod.VARIANTS):
    if v[7]:   # generic-scale variants need sf_fast False
        continue
    gated = v[5]
    for (bs, d), ref in zip(datas, refs):
        if not mod._smem_ok(vi, bs):
            continue
        ch = (vi, 2, fb[2], fb[3], 1) if gated else (fb[0], fb[1], vi, 2, 1)
        out = mod._fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], st, ch + mod.KNOBS0, 0, 32)
        torch.cuda.synchronize()
        e = mod._rel(out, ref)
        if not e < 1e-2:
            bad += 1
            print("FAIL", "K1" if gated else "K2", mod._fmt_v(vi), "bs", bs, e)
print("variants", len(mod.VARIANTS), "failures", bad)
