"""Finding-2 regression (Astra MoE review): a WGS launch whose 384-token chunk has NO local route. Lab, dev box.
The decode file's own expert path (_moe(T) build, PDL as kernel_fn, 384-token chunks) on M = 385: tokens 0..383 route
to local experts, token 384 only to other GPUs' experts (ids -1), so the second launch is a WGS launch with zero jobs.
Run after differently routed calls (so shared memory holds other job tables), several times; compared with SGLang's
Marlin path on the same routing; the last row must be exactly 0.
usage: python3 problems/decode_layer/rebase/lab/moe_empty_chunk.py <cand.py>"""
import os, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, os.path.join(REPO, "problems", "decode_layer"))
import local_check as lc  # noqa: E402
import reference  # noqa: E402
mod = lc.load_module(sys.argv[1])
W = reference.generate_weights(reference.WEIGHTS_SEED)
dev = torch.device("cuda")
st = {"qkv": W["qkv_gate"], "nsm": torch.cuda.get_device_properties(dev).multi_processor_count,
      "g_postexp": W["post_expert_norm"].contiguous(), "marlin_cfg": {}}
mod._MA_SFX = mod._MA_SFX_IF_PRMT if mod._ma_scales_prmt_exact(W["w13_sf"], W["w2_sf"]) else ()
mod._moe(385)
mod._ma_prepare(W, st)
st["bank"] = mod._marlin_bank(W)
g = torch.Generator(device=dev).manual_seed(11)

def run(x, ids, w):
    T = x.shape[0]
    out = torch.empty((T, mod.D_EXPERT), device=dev, dtype=torch.bfloat16)
    ext = mod._moe(T)
    ext.okc_set_pdl(1 if mod._pdl(T) else 0)
    for m0 in range(0, T, mod._MA_MMAX):
        m1 = min(T, m0 + mod._MA_MMAX)
        ext.okc_run(st["ma_w"], st["ma_scratch"], x[m0:m1], ids[m0:m1], w[m0:m1], out[m0:m1], 0, 32, st["nsm"])
    ext.okc_set_pdl(0)
    return out

bad = 0
for it in range(6):
    for M in (300, 64, 200):   # differently routed calls first
        x = (torch.randn(M, 4096, generator=g, device=dev) * 0.5).to(torch.bfloat16)
        raw = torch.rand(M, 80, generator=g, device=dev).argsort(dim=1)[:, :8].to(torch.int32)
        ids = torch.where(raw < 32, raw, torch.full_like(raw, -1)).contiguous()
        run(x, ids, torch.rand(M, 8, generator=g, device=dev) * 0.25)
    M = 385
    x = (torch.randn(M, 4096, generator=g, device=dev) * 0.5).to(torch.bfloat16)
    ids = torch.arange(8, device=dev, dtype=torch.int32).repeat(M, 1).contiguous()
    ids[:384] = (ids[:384] + torch.randint(0, 24, (384, 1), generator=g, device=dev, dtype=torch.int32))
    ids[384] = -1                                  # the last chunk (one token) has no local route
    w = torch.full((M, 8), 0.125, device=dev)
    out = run(x, ids, w)
    ref = mod._marlin_experts(x, w, ids, st)
    torch.cuda.synchronize()
    rel = float((out[:384].float() - ref[:384].float()).norm() / ref[:384].float().norm())
    last = float(out[384].float().abs().max())
    ok = rel < 2e-2 and last == 0.0 and bool(torch.isfinite(out).all())
    bad += not ok
    print(f"iter {it}: rows 0..383 rel vs Marlin {rel:.2e}, |last row| max {last:.3e}, finite {bool(torch.isfinite(out).all())} "
          f"{'OK' if ok else 'BAD'}", flush=True)
print("EMPTY CHUNK ALL OK" if bad == 0 else f"EMPTY CHUNK FAILURES {bad}", flush=True)
