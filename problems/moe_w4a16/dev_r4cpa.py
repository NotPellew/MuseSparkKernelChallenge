"""Local correctness of the cp.async-ring (CPA, dss >= 16) variants: each CPA shape as K1 and K2 (paired with the
bucket default for the other kernel), eager + graph replay, reference.check_implementation. usage: dev/gpurun python dev_r4cpa.py <cand>"""
import sys, time
import torch
import harness_local as H
import reference

mod = H.load_module(sys.argv[1])
mod.TUNE = False
weights = H.local_weights()
t0 = time.time()
state = mod.prepare({k: v.clone() for k, v in weights.items()})
torch.cuda.synchronize()
print(f"prepare {time.time()-t0:.1f}s mode={state['mode']}", flush=True)
assert state["mode"] == "fused"
ok_all = True
table0 = dict(state["table"])
cpa = [(i, v) for i, v in enumerate(mod.VARIANTS) if v[4] >= 16]
for i, v in cpa:
    info = mod._EXT.variant_info(i)
    print(f"variant {i} {v} regs={info[9]} spill={info[10]} occ1={mod._occ(i, 1)} occ256={mod._occ(i, 256)} occ1024={mod._occ(i, 1024)}", flush=True)
shapes = [(1, "normal"), (5, "normal"), (33, "normal"), (128, "skewed"), (257, "normal"), (1100, "normal")]
for bs, dist in shapes:
    data = reference.generate_input(bs, "ep8", seed=555 + bs, dist=dist)
    for i, v in cpa:
        gated = v[5]
        base = table0[min(mod.BUCKETS, key=lambda c: abs(c - bs))]
        ch = list(base)
        if gated:
            ch[0], ch[1] = i, 3
        else:
            ch[2], ch[3] = i, 3
        state["table"] = {k: tuple(ch) for k in table0}
        out = mod.kernel_fn(data, state)
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(data, out, weights)
        static = {k: (x.clone() if torch.is_tensor(x) else x) for k, x in data.items()}
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            mod.kernel_fn(static, state)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            og = mod.kernel_fn(static, state)
        g.replay(); g.replay(); torch.cuda.synchronize()
        okg = bool((og == out).all())
        ok_all &= ok and okg
        if not (ok and okg) or bs in (1, 257):
            print(f"bs={bs:<5}{dist:<7} {'K1' if gated else 'K2'} {v} {'PASS' if ok else 'FAIL'} graph={'same' if okg else 'DIFF'} {msg}", flush=True)
        del g
state["table"] = table0
print("ALL OK" if ok_all else "SOME FAILED", f"{time.time()-t0:.0f}s")
sys.exit(0 if ok_all else 1)
