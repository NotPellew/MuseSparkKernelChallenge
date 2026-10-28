"""compute-sanitizer driver for np2d's F2 kernel alone (fused unpooler + boundary2, sk2b): bf16_proj prepared as in
san_vj.py's sk2 route, then the fused kernel at T 1, 3, 8, 12, 16, 24, 32 (cooperative launch, one grid barrier),
each checked against the separate unpooler + _boundary2 (rel s2 < 1e-3, out < 2e-2).
usage: compute-sanitizer --tool synccheck --kernel-name regex=sk2_kernel python3 .../lab/san_f2.py <cand_vj_np2d.py>"""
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
st = {"qkv": W["qkv_gate"], "gate2": W["ffn_residual_gate"].contiguous(), "g_postffn": W["post_ffn_norm"].contiguous(),
      "g_next": W["next_pre_attn_norm"].contiguous(), "unpool_slice": W["unpooler"][:1024].contiguous(),
      "unpool": W["unpooler"].contiguous()}
st["bfp"] = mod.bfp_prepare({k: W[k].contiguous() for k in ("qkv_gate", "o", "pooler", "unpooler", "router")})
st["bfp"]["choice"] = dict(mod.NP_BFP_CHOICE)
g = torch.Generator(device=dev).manual_seed(7)
bad = 0
for T in (1, 3, 8, 12, 16, 24, 32):
    m = (torch.randn((T, 4096), generator=g, device=dev) * 0.05).to(torch.bfloat16)
    s1 = torch.randn((T, 8192), generator=g, device=dev) * 3.0
    mod._bfp_pdl(T)
    wu = st["unpool_slice"] if T <= 8 else st["unpool"]
    P = mod._bfp_gemm(st, "un", m, T, wu.shape[0], 4096).view(1, T, wu.shape[0])
    s2r = torch.empty((T, 8192), device=dev); outr = torch.empty((T, 8192), device=dev, dtype=torch.bfloat16)
    mod._boundary2[(T,)](P, 1, T, wu.shape[0], s1, st["gate2"], st["gate2"], st["g_postffn"], st["g_next"], s2r, outr, num_warps=16)
    for rep in range(2):   # twice: the counter and sums must be per-call (zeroed here as _boundary1 does in the layer)
        sums = torch.zeros((T, 4), device=dev); cnt = torch.zeros((1,), device=dev, dtype=torch.int32)
        s2f, outf = mod.bfp_fused_unpooler_b2(m, st["bfp"], s1, st["gate2"], st["g_postffn"], st["g_next"], sums, cnt)
        torch.cuda.synchronize()
        e1 = float((s2f - s2r).norm() / s2r.norm()); e2 = float((outf.float() - outr.float()).norm() / outr.float().norm())
        ok = e1 < 1e-3 and e2 < 2e-2
        bad += not ok
        print(f"F2 T={T} rep {rep}: rel s2 {e1:.2e} out {e2:.2e} {'ok' if ok else 'BAD'}", flush=True)
print("SAN F2 DONE", "ALL OK" if bad == 0 else f"{bad} BAD", flush=True)
