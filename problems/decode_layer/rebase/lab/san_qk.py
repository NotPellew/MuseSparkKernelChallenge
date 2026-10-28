"""compute-sanitizer driver for np2qk's qkv sk2 configs (cluster K-split, DSMEM reduction): bf16_proj prepared as in
san_f2.py, then the qkv projection at T 1, 3, 8, 12, 16, 24, 32 (twice each) against x @ W^T in FP32
(rel < 1e-2 on the bf16 output).
usage: compute-sanitizer --tool racecheck --kernel-name regex=sk2_kernel python3 .../lab/san_qk.py <cand>"""
import os, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, LAYER)
import local_check as lc  # noqa: E402
import reference  # noqa: E402

mod = lc.load_module(sys.argv[1])
W = reference.generate_weights(reference.WEIGHTS_SEED)
dev = torch.device("cuda")
mod.bfp_AUTOTUNE = False
st = {"qkv": W["qkv_gate"]}
st["bfp"] = mod.bfp_prepare({k: W[k].contiguous() for k in ("qkv_gate", "o", "pooler", "unpooler", "router")})
st["bfp"]["choice"] = dict(mod.NP_BFP_CHOICE)
g = torch.Generator(device=dev).manual_seed(11)
bad = 0
Wf = W["qkv_gate"].float()
for T in (1, 3, 8, 12, 16, 24, 32):
    x = (torch.randn((T, 8192), generator=g, device=dev) * 0.5).to(torch.bfloat16)
    ref = x.float() @ Wf.T
    for rep in range(2):
        y = mod._bfp_gemm(st, "qkv", x, T, Wf.shape[0], 8192)
        torch.cuda.synchronize()
        e = float((y.float() - ref).norm() / ref.norm())
        ok = e < 1e-2
        bad += not ok
        print(f"QK T={T} rep {rep} cfg {mod.bfp__sk2_name('qkv_gate', T)}: rel {e:.2e} {'ok' if ok else 'BAD'}", flush=True)
print("SAN QK DONE", "ALL OK" if bad == 0 else f"{bad} BAD", flush=True)
