"""Builds ONLY v18's three custom kernels (qb_kernel via tt_v14_qkv_prepare_qkvbig, ol_projection via prepare_olayer,
rl_early_projection via prepare_v10_tune), then runs them at the token counts np2 uses, twice each, and checks them
against an FP64 product. For compute-sanitizer (memcheck / synccheck / racecheck). Lab, dev box.
usage: compute-sanitizer --tool <tool> python3 problems/decode_layer/rebase/lab/san_v18_kernels.py"""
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
w5 = {k: W[k].detach().clone().contiguous() for k in ("qkv_gate", "o", "pooler", "unpooler", "router")}
sq = ns["tt_v14_qkv_prepare_qkvbig"](w5)
so = ns["prepare_olayer"](w5)
sr = ns["prepare_v10_tune"](w5)
torch.cuda.synchronize()
print("built: qkvbig routes", sq.get("routes"), "olayer", so.get("enabled"), "v10_tune", bool(sr), flush=True)
g = torch.Generator(device="cuda").manual_seed(5)
def check(name, out, x, w):
    ref = x.double() @ w.double().T
    print(f"{name}: rel {float((out.double() - ref).norm() / ref.norm()):.2e}", flush=True)
x = (torch.randn(128, 8192, generator=g, device="cuda") * 0.5).to(torch.bfloat16)
for _ in range(2):
    out = ns["tt_v14_qkv_run_qkvbig"](x, "qkv_gate", 2304, sq)
torch.cuda.synchronize(); check("qb_kernel m=128", out, x, W["qkv_gate"])
for m in (65, 96, 128, 129, 200, 224):
    x = (torch.randn(m, 1024, generator=g, device="cuda") * 0.5).to(torch.bfloat16)
    for _ in range(2):
        out = ns["run_olayer"](x, "o", 8192, so)
    torch.cuda.synchronize(); check(f"ol_projection m={m}", out, x, W["o"])
x = (torch.randn(256, 1024, generator=g, device="cuda") * 0.5).to(torch.bfloat16)
for _ in range(2):
    out = ns["run_v10_tune"](x, "o", 8192, sr)
torch.cuda.synchronize(); check("rl_early_projection m=256", out, x, W["o"])
print("SAN V18 KERNELS DONE", flush=True)
