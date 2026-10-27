"""Local correctness of the single-kernel path for every mega variant (coop on/off), plus graph capture."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import harness_local as H
import reference
mod = H.load_module(sys.argv[1])
W = H.local_weights()
state = mod.prepare({k: v.clone() for k, v in W.items()})
print("mega_ok", state.get("mega_ok"), "MOCC", mod._MOCC)
bad = 0
for bs, dist in [(1, "normal"), (2, "normal"), (5, "normal"), (8, "normal"), (16, "normal"), (16, "skewed"), (33, "normal"), (64, "normal")]:
    data = reference.generate_input(bs, "ep8", seed=50 + bs, dist=dist)
    for mi in range(len(mod.MVARIANTS)):
        for coop in (1, 0):
            for cps in (1, 2):
                out = mod._fused(data["hidden_states"], data["topk_ids"], data["topk_weights"], state, (-1 - mi, cps, -1, 0, coop), 0, 32)
                torch.cuda.synchronize()
                ok, msg = reference.check_implementation(data, out, W)
                if not ok:
                    bad += 1
                    print("FAIL", bs, dist, mod.MVARIANTS[mi], coop, cps, msg, flush=True)
    # graph capture + replays
    ch = (-1, 2, -1, 0, 1)
    fn = lambda: mod._fused(data["hidden_states"], data["topk_ids"], data["topk_weights"], state, ch, 0, 32)
    ref_out = fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        o = fn()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    print("bs", bs, dist, "graph diff", float((o.float() - ref_out.float()).abs().max()), flush=True)
print("ALL MEGA OK" if bad == 0 else f"{bad} FAILURES")
