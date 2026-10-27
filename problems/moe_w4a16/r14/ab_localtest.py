"""Correctness of every A/B entry of an r14 lab file: for each bucket and entry, set the bucket's choice and run
graph-captured replays with fresh inputs + reference check (bs = bucket and two nearby sizes).
usage: python r14/ab_localtest.py <lab.py> [reps]"""
import os, sys
import torch
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import harness_local as H
import reference
mod = H.load_module(sys.argv[1])
mod.TUNE = False
mod.VERBOSE = False
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 6
w = H.local_weights()
st = mod.prepare(w)
print("mode", st["mode"], flush=True)
near = {1: (1, 2), 8: (5, 8, 11), 16: (12, 16, 20), 32: (24, 33, 47), 128: (100, 128), 256: (200, 257)}
bad = 0
for b, ents in mod.AB.items():
    for name, e, pf2 in ents:
        k1, c1, k2, c2, pdl = e
        try:
            v1 = mod._vid(*k1[:5], 1, 0, k1[5], k1[6]); v2 = mod._vid(*k2[:5], 0, 0, k2[5], k2[6])
        except KeyError:
            print("skip", b, name); continue
        kn = list(mod.KNOBS0); kn[3] = pf2
        ch = (v1, c1, v2, c2, pdl) + tuple(kn)
        st["table"][b] = ch
        for bs in near[b]:
            if mod._pick(st, bs) is not ch:
                continue
            if not (mod._smem_ok(v1, bs) and mod._smem_ok(v2, bs)):
                print("smem skip", b, name, bs); continue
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
                d = reference.generate_input(bs, "ep8", 9000 + 17 * r + bs, dist="skewed" if r % 3 == 2 else "normal")
                for k in ("hidden_states", "topk_ids", "topk_weights"):
                    static[k].copy_(d[k])
                g.replay(); torch.cuda.synchronize()
                ok, msg = reference.check_implementation(d, out, w)
                nb += 0 if ok else 1
            bad += nb
            print(f"b{b} {name:10s} bs{bs}: {reps - nb}/{reps}", flush=True)
            del g
print("ALL OK" if bad == 0 else f"FAILURES {bad}")
