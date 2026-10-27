"""Every swept MoE GEMM config (stages capped to fit this GPU's smem) vs a torch reference."""
import importlib.util, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import torch, triton
from nvfp4 import random_weights, dequantize
spec = importlib.util.spec_from_file_location("cand", os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else "cand_sweep1.py"))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
dev = "cuda"
gen = torch.Generator(device=dev).manual_seed(1)
E, K, NI = 32, 4096, 4096
T = 300
w13, sf13, gs13 = random_weights(2 * NI, K, generator=gen, device=dev, leading=(E,))
gs13 = gs13 * torch.exp(torch.randn((E,), generator=gen, device=dev))
w2, sf2, gs2 = random_weights(K, NI, generator=gen, device=dev, leading=(E,))
gs2 = gs2 * torch.exp(torch.randn((E,), generator=gen, device=dev))
state = {"w13r": w13, "w13s": sf13, "w2r": w2, "w2s": sf2, "gs13": (gs13 * M.GS_SHIFT).contiguous(),
         "gs2": (gs2 * M.GS_SHIFT).contiguous(), "cnt": torch.zeros(64, dtype=torch.int32, device=dev), "cur": torch.zeros(32, dtype=torch.int32, device=dev),
         "post_expert_w": torch.ones(K, device=dev)}
# exactness of the decode
chk = M._torch_decode(w13[5], sf13[5]).float() * gs13[5] * 2 ** 8
ref5 = dequantize(w13[5], sf13[5], gs13[5])
assert torch.allclose(chk, ref5, rtol=1e-6, atol=0), "torch decode"
sc13 = torch.empty((E, 2 * NI, K), dtype=torch.bfloat16, device=dev)
M._dequant(w13, sf13, sc13)
assert torch.equal(sc13[5], M._torch_decode(w13[5], sf13[5])), "dequant kernel"
sc2 = torch.empty((E, K, NI), dtype=torch.bfloat16, device=dev)
M._dequant(w2, sf2, sc2)
print("decode exact")
x = torch.randn(T, K, device=dev).to(torch.bfloat16)
ids, w, lid, logits, zb, ls = M._synth_routing(T, state, gen, dev)
cnt0 = state["cnt"].clone()
ref = M._moe_reference(x, w, lid, state)
print("local routes/token", float((lid >= 0).sum()) / T)
cfgs = set()
for tb in (753, 16384):
    for c in M._gemm1_cfgs(tb):
        cfgs.add((1, False, c))
    for c in M._gemm2_cfgs(tb):
        cfgs.add((2, False, c))
for c in M._deq_cfgs(1):
    cfgs.add((1, True, c))
for c in M._deq_cfgs(2):
    cfgs.add((2, True, c))
by_bm = {}
for which, wb, c in sorted(cfgs):
    by_bm.setdefault(c[0], []).append((which, wb, c))
fails = 0
for bm, lst in sorted(by_bm.items()):
    state["cnt"].copy_(cnt0)
    sorted_ids, bexp, total, posmap, mb = M._align(lid, T, bm, state)
    assert int(state["cnt"].abs().sum()) == 0, "cnt not reset"
    # reference GEMM1 output with the first config (validated through the chain below)
    base1 = None
    for which, wb, c in lst:
        c = c[:5] + (min(c[5], 2),) + c[6:]
        for nprog in (0, 264):
            if which == 1:
                inter = torch.zeros((mb * bm, NI), dtype=torch.bfloat16, device=dev)
                M.moe_gemm(x, sc13 if wb else w13, None if wb else sf13, state["gs13"], inter, sorted_ids, bexp, total,
                           T * 8, NI, K, c, True, True, False, wbf16=wb, max_blocks=mb, nprog=nprog)
                y = torch.empty((T * 8, K), dtype=torch.bfloat16, device=dev)
                c2 = (bm, 128, 64, 1, 4, 2, 1)
                M.moe_gemm(inter, w2, sf2, state["gs2"], y, sorted_ids, bexp, total, T * 8, K, NI, c2, False, False, True,
                           max_blocks=mb)
            else:
                inter = torch.zeros((mb * bm, NI), dtype=torch.bfloat16, device=dev)
                M.moe_gemm(x, w13, sf13, state["gs13"], inter, sorted_ids, bexp, total, T * 8, NI, K,
                           (bm, 128, 64, 1, 4, 2, 1), True, True, False, max_blocks=mb)
                y = torch.empty((T * 8, K), dtype=torch.bfloat16, device=dev)
                M.moe_gemm(inter, sc2 if wb else w2, None if wb else sf2, state["gs2"], y, sorted_ids, bexp, total, T * 8,
                           K, NI, c, False, False, True, wbf16=wb, max_blocks=mb, nprog=nprog)
            out = torch.empty((T, K), dtype=torch.bfloat16, device=dev)
            M._wsum_kernel[(T,)](y, w, lid, posmap, state["gs2"], state["post_expert_w"], out, 1e-8, H=K, TOPK_=8,
                                 POSMAP=False, GS=False, num_warps=8)
            torch.cuda.synchronize()
            err = M._rel(out, ref)
            ok = err < 1e-2
            fails += not ok
            print(f"{'ok ' if ok else 'BAD'} g{which}{'d' if wb else 't'} {M._fmt_cfg(c)} nprog={nprog} err={err:.2e}", flush=True)
print("ALL OK" if not fails else f"{fails} FAILED")
