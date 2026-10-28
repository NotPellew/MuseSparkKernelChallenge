"""Is v18 bitwise deterministic on the np2 paths? Same input, many runs (eager and graph replays, with a cold-L2 flush
in between), count runs whose output differs from the first. Lab, dev box.
usage: python3 problems/decode_layer/rebase/lab/v18_determinism.py"""
import os, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, os.path.join(REPO, "problems", "decode_layer"))
import local_check as lc  # noqa: E402
import reference  # noqa: E402
hyb = lc.load_module(os.path.join(REPO, "dev/r13_hybrid/cand_r13_hybrid_frozen.py"))
ns = hyb._hyb_load()
W = reference.generate_weights(reference.WEIGHTS_SEED)
st = ns["prepare"]({k: W[k].detach().clone().contiguous() for k in ("qkv_gate", "o", "pooler", "unpooler", "router")})
torch.cuda.synchronize()
flush = torch.ones(64 * 1024, 1024, device="cuda"); sink = torch.empty(1024, device="cuda")
g0 = torch.Generator(device="cuda").manual_seed(9)
for layer in ("qkv_gate", "o", "unpooler"):
    w = W[layer]
    for m in (65, 100, 128, 200, 256):
        x = (torch.randn(m, w.shape[1], generator=g0, device="cuda") * 0.5).to(torch.bfloat16)
        fn = lambda: ns["kernel_fn"]({"x": x, "config": {"layer": layer, "m": m, "n": w.shape[0], "k": w.shape[1]}}, st)
        ref = fn().clone(); torch.cuda.synchronize()
        bad_e = 0; maxd = 0.0
        for _ in range(100):
            torch.sum(flush, dim=0, out=sink)
            o = fn()
            torch.cuda.synchronize()
            if not torch.equal(o, ref):
                bad_e += 1; maxd = max(maxd, float((o.float() - ref.float()).abs().max()))
        g = torch.cuda.CUDAGraph()
        fn(); torch.cuda.synchronize()
        with torch.cuda.graph(g):
            go = fn()
        bad_g = 0
        for _ in range(200):
            torch.sum(flush, dim=0, out=sink)
            g.replay()
            torch.cuda.synchronize()
            if not torch.equal(go, ref):
                bad_g += 1; maxd = max(maxd, float((go.float() - ref.float()).abs().max()))
        print(f"{layer:9s} m={m:3d}: eager differing {bad_e}/100, graph differing {bad_g}/200, max |diff| {maxd:.3e}", flush=True)
# torch.mm (cuBLAS, the np1 path) for comparison
for layer in ("qkv_gate", "o", "unpooler"):
    w = W[layer]
    for m in (128, 256):
        x = (torch.randn(m, w.shape[1], generator=g0, device="cuda") * 0.5).to(torch.bfloat16)
        ref = torch.mm(x, w.t(), out_dtype=torch.float32); bad = 0
        for _ in range(100):
            torch.sum(flush, dim=0, out=sink)
            if not torch.equal(torch.mm(x, w.t(), out_dtype=torch.float32), ref): bad += 1
        print(f"torch.mm {layer:9s} m={m}: differing {bad}/100", flush=True)
print("V18 DETERMINISM DONE", flush=True)
