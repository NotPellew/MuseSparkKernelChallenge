"""Every compiled K1/K2 variant against reference.check_implementation on a few shapes (local correctness)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import harness_local as H
import reference
mod = H.load_module(sys.argv[1])
W = H.local_weights()
state = mod.prepare({k: v.clone() for k, v in W.items()})
assert state["mode"] == "fused"
V = mod.VARIANTS
k1s = [i for i, v in enumerate(V) if v[5] == 1 and v[7] == 0]
k2s = [i for i, v in enumerate(V) if v[5] == 0 and v[7] == 0]
shapes = [(1, "normal"), (13, "normal"), (128, "skewed"), (300, "normal")]
bad = 0
for bs, dist in shapes:
    data = reference.generate_input(bs, "ep8", seed=99 + bs, dist=dist)
    x, ids, w = data["hidden_states"], data["topk_ids"], data["topk_weights"]
    for j, (a, b) in enumerate([(i, k2s[0]) for i in k1s] + [(k1s[0], i) for i in k2s]):
        for pdl, cps, xpf in ((0, 1, 0), (1, 3, 1), (1, 2, 2), (0, 3, 2)):
                out = mod._fused(x, ids, w, state, (a, cps, b, cps, pdl, xpf, xpf), 0, 32)
                torch.cuda.synchronize()
                ok, msg = reference.check_implementation(data, out, W)
                if not ok:
                    bad += 1
                    print("FAIL", bs, dist, V[a], V[b], pdl, cps, msg, flush=True)
    print("done", bs, dist, flush=True)
# sfgen variants
state["sf_fast"] = False
for bs, dist in shapes:
    data = reference.generate_input(bs, "ep8", seed=7 + bs, dist=dist)
    out = mod._fused(data["hidden_states"], data["topk_ids"], data["topk_weights"], state, mod._pick(state, bs), 0, 32)
    ok, msg = reference.check_implementation(data, out, W)
    print("sfgen", bs, dist, ok, msg)
    bad += not ok
# chunked path (bs > 1024) through kernel_fn
state["sf_fast"] = True
data = reference.generate_input(1100, "ep8", seed=5, dist="normal")
ok, msg = reference.check_implementation(data, mod.kernel_fn(data, state), W)
print("bs1100", ok, msg); bad += not ok
print("ALL VARIANTS OK" if bad == 0 else f"{bad} FAILURES")
