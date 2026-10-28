"""compute-sanitizer / correctness driver for np2f's F1 kernel alone (fused o projection + boundary1, sk2b on the o
configs): bf16_proj prepared as in san_vj.py, then F1 at T 1, 3, 8, 12, 16, 24, 32 (cooperative launch, 256 CTAs, one
grid barrier), each against the dense o projection + _boundary1 (rel s1 < 1e-3, h < 2e-2), twice per T.
usage: [compute-sanitizer --tool synccheck --kernel-name regex=sk2_kernel] python3 .../lab/san_f1.py <cand_vj_np2f.py>"""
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
st = {"qkv": W["qkv_gate"], "gate1": W["attn_residual_gate"].contiguous() if "attn_residual_gate" in W else None,
      "g_preffn": W["pre_ffn_norm"].contiguous() if "pre_ffn_norm" in W else None}
for k in ("gate1", "g_preffn"):
    if st[k] is None:
        sys.exit(f"weights key for {k} not found: {sorted(W)}")
st["bfp"] = mod.bfp_prepare({k: W[k].contiguous() for k in ("qkv_gate", "o", "pooler", "unpooler", "router")})
st["bfp"]["choice"] = dict(mod.NP_BFP_CHOICE)
g = torch.Generator(device=dev).manual_seed(9)
bad = 0
for T in (1, 3, 8, 12, 16, 24, 32):
    o_in = (torch.randn((T, 1024), generator=g, device=dev) * 0.1).to(torch.bfloat16)
    stream = torch.randn((T, 8192), generator=g, device=dev) * 2.0
    P = mod._bfp_gemm(st, "o", o_in, T, 8192, 1024).view(1, T, 8192)
    s1r = torch.empty((T, 8192), device=dev); hr = torch.empty((T, 8192), device=dev, dtype=torch.bfloat16)
    mod._boundary1[(T,)](P, 1, T, stream, st["gate1"], st["gate1"], st["g_preffn"], s1r, hr, num_warps=16)
    for rep in range(2):
        zb = torch.zeros((4 * T + 1,), device=dev)
        s1f, hf = mod.bfp_fused_o_b1(o_in, st["bfp"], stream, st["gate1"], st["g_preffn"], zb[:4 * T].view(T, 4),
                                     zb[4 * T:].view(torch.int32))
        torch.cuda.synchronize()
        e1 = float((s1f - s1r).norm() / s1r.norm()); e2 = float((hf.float() - hr.float()).norm() / hr.float().norm())
        ok = e1 < 1e-3 and e2 < 2e-2
        bad += not ok
        print(f"F1 T={T} rep {rep}: rel s1 {e1:.2e} h {e2:.2e} {'ok' if ok else 'BAD'}", flush=True)
print("SAN F1 DONE", "ALL OK" if bad == 0 else f"{bad} BAD", flush=True)
