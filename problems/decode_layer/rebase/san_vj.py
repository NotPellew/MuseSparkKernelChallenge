"""One route per process, for compute-sanitizer (memcheck / synccheck / racecheck) on the H200 dev box.

  moe <M,M,...>          the candidate's MoE build(s) for those token counts (each M picks its build as kernel_fn
                         does), PDL as kernel_fn sets it, cooperative mode NP_MOE_COOP; synthetic routing
  att <case;case;...>    the fused attention kernel (_decode_attention7) on reference inputs (local_check case text)
  sk2 <m,m,...>          bf16_proj sk2 for qkv / o / unpooler / router and the fused pooler+router at those m
                         (autotune off; the selftest still runs every kernel once, uninstrumented unless matched)

usage: compute-sanitizer --tool synccheck --kernel-name regex=moe_fused \
         python3 problems/decode_layer/rebase/san_vj.py <cand.py> moe 1,8,16,32,64,256
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(HERE)
sys.path.insert(0, LAYER)
import local_check as lc  # noqa: E402
import reference  # noqa: E402


def main():
    cand, route, arg = sys.argv[1], sys.argv[2], sys.argv[3]
    mod = lc.load_module(cand)
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    dev = torch.device("cuda")
    st = {"qkv": weights["qkv_gate"], "nsm": torch.cuda.get_device_properties(dev).multi_processor_count}
    g = torch.Generator(device=dev).manual_seed(99)
    if route == "moe":
        mod._MA_SFX = mod._MA_SFX_IF_PRMT if mod._ma_scales_prmt_exact(weights["w13_sf"], weights["w2_sf"]) else ()
        Ms = [int(x) for x in arg.split(",")]
        for M in Ms:
            mod._moe(M)
        mod._ma_prepare(weights, st)
        for M in Ms:
            ext = mod._moe(M)
            x = (torch.randn(M, mod.D_EXPERT, generator=g, device=dev) * 0.5).to(torch.bfloat16)
            raw = torch.rand(M, 80, generator=g, device=dev).argsort(dim=1)[:, :8].to(torch.int32)
            ids = torch.where(raw < mod.LOCAL_EXPERTS, raw, torch.full_like(raw, -1)).contiguous()
            if M >= 2:
                ids[0] = torch.arange(8, device=dev, dtype=torch.int32)
            w = torch.rand(M, 8, generator=g, device=dev) * 0.25
            out = torch.empty((M, mod.D_EXPERT), device=dev, dtype=torch.bfloat16)
            if mod.MOE_HAS_PDL:
                ext.okc_set_pdl(1 if mod._pdl(M) else 0)
            for rep in range(2):   # twice: the second launch runs on the first one's generation / zeroed buffers
                for m0 in range(0, M, mod._MA_MMAX):
                    m1 = min(M, m0 + mod._MA_MMAX)
                    ext.okc_run(st["ma_w"], st["ma_scratch"], x[m0:m1], ids[m0:m1], w[m0:m1], out[m0:m1], 0, 32,
                                st["nsm"])
            torch.cuda.synchronize()
            print(f"moe M={M} ok, out norm {float(out.float().norm()):.3e}", flush=True)
    elif route == "att":
        mod._att7()
        for i, text in enumerate(arg.split(";")):
            case = lc.parse_case(text, 1234 + i)
            data = lc.make_data(case, weights)
            cfg = data["config"]
            T = cfg["batch"] * cfg["q_len"]
            qkv = (torch.randn(T, weights["qkv_gate"].shape[0], generator=g, device=dev) * 0.5).to(torch.bfloat16)
            if not (mod._supported7(cfg) and mod._att_fits7(data, cfg)):
                print(f"att {text}: not supported by the fused kernel (FA3 path), skipped", flush=True)
                continue
            for rep in range(2):
                o = mod._decode_attention7(data, {}, qkv)
            torch.cuda.synchronize()
            print(f"att {text}: ok, out norm {float(o.float().norm()):.3e}", flush=True)
    elif route == "sk2":
        mod.bfp_AUTOTUNE = False
        w5 = {k: weights[k].contiguous() for k in ("qkv_gate", "o", "pooler", "unpooler", "router")}
        st["bfp"] = mod.bfp_prepare(w5)
        st["bfp"]["choice"] = dict(mod.NP_BFP_CHOICE) if hasattr(mod, "NP_BFP_CHOICE") else {}
        st["pr"] = torch.cat([weights["pooler"], weights["router"].to(torch.bfloat16),
                              (weights["router"] - weights["router"].to(torch.bfloat16).float()).to(torch.bfloat16)])
        for m in [int(x) for x in arg.split(",")]:
            for name, n, k in (("qkv", 2304, 8192), ("o", 8192, 1024), ("un", 1024 if m <= 8 else 8192, 4096),
                               ("pool", 4096, 8192), ("router", 256, 8192)):
                x = (torch.randn(m, k, generator=g, device=dev) * 0.5).to(torch.bfloat16)
                mod._bfp_gemm(st, name, x, m, n, k)
            h = (torch.randn(m, 8192, generator=g, device=dev) * 0.5).to(torch.bfloat16)
            mod._bfp_pdl(m)
            mod.bfp_fused_pooler_router(h, st["bfp"])
            torch.cuda.synchronize()
            print(f"sk2 m={m} ok", flush=True)
    print("SAN DRIVER DONE", flush=True)


if __name__ == "__main__":
    main()
