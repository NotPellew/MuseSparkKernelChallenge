"""Correctness of chosen A/B entries at arbitrary bs (entry forced for every bucket): graph replays + reference check.
usage: python r15/ab_forcebs.py <lab.py> <bucket> <name[,name]> <bs[,bs]> [reps]"""
import os, sys
import torch
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import harness_local as H
import reference
mod = H.load_module(sys.argv[1])
mod.TUNE = False
mod.VERBOSE = False
bucket, names, bss = int(sys.argv[2]), sys.argv[3].split(","), [int(b) for b in sys.argv[4].split(",")]
reps = int(sys.argv[5]) if len(sys.argv) > 5 else 4
w = H.local_weights()
st = mod.prepare(w)
bad = 0
for name, e, pf2 in mod.AB[bucket]:
    if name not in names:
        continue
    k1, c1, k2, c2, pdl = e
    v1 = mod._vid(*k1[:5], 1, 0, k1[5], k1[6]); v2 = mod._vid(*k2[:5], 0, 0, k2[5], k2[6])
    ch = (v1, c1, v2, c2, pdl) + tuple(mod.KNOBS0)
    for b in list(st["table"]):
        st["table"][b] = ch
    for bs in bss:
        if not (mod._smem_ok(v1, bs) and mod._smem_ok(v2, bs)):
            print("smem skip", name, bs); continue
        d0 = reference.generate_input(bs, "ep8", 4000 + bs)
        static = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d0.items()}
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            mod.kernel_fn(static, st)
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = mod.kernel_fn(static, st)
        nb = 0
        for r in range(reps):
            d = reference.generate_input(bs, "ep8", 9000 + 17 * r + bs, dist="skewed" if r % 2 else "normal")
            for k in ("hidden_states", "topk_ids", "topk_weights"):
                static[k].copy_(d[k])
            g.replay(); torch.cuda.synchronize()
            ok, msg = reference.check_implementation(d, out, w)
            nb += 0 if ok else 1
        bad += nb
        print(f"{name:10s} bs{bs}: {reps - nb}/{reps}", flush=True)
print("ALL OK" if bad == 0 else f"FAILURES {bad}")
