"""v18's T > 32 kernels (qkv / o / unpooler at m 100..256) under compute-sanitizer, one process. Lab only.
usage: compute-sanitizer --tool synccheck --kernel-name regex='qb_kernel|ol_projection|rl_early_projection|nvjet' \
         python3 problems/decode_layer/rebase/lab/san_v18.py"""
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
g = torch.Generator(device="cuda").manual_seed(3)
for m in (65, 100, 128, 129, 200, 256):
    for layer in ("qkv_gate", "o", "unpooler"):
        w = W[layer]
        x = (torch.randn(m, w.shape[1], generator=g, device="cuda") * 0.5).to(torch.bfloat16)
        for _ in range(2):
            out = ns["kernel_fn"]({"x": x, "config": {"layer": layer, "m": m, "n": w.shape[0], "k": w.shape[1]}}, st)
        torch.cuda.synchronize()
        ref = x.double() @ w.double().T
        print(f"m={m} {layer} rel {float((out.double() - ref).norm() / ref.norm()):.2e}", flush=True)
print("SAN V18 DONE", flush=True)
