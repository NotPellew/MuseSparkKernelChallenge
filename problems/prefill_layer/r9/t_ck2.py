"""per-kernel eager timing (events) of ck K1/K2 vs fx K1/K2 on a cold list; local indicative"""
import importlib.util, os, sys, time
HERE = '/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer'
sys.path.insert(0, HERE)
import torch, reference
spec = importlib.util.spec_from_file_location("cand", sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
M.CK_SMEM_LOCAL = 99 * 1024
dev = "cuda"
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = {"w13r": weights["w13"], "w2r": weights["w2"], "w13s": weights["w13_sf"], "w2s": weights["w2_sf"],
         "gs13": (weights["w13_gs"].float() * M.GS_SHIFT).contiguous(), "gs2": (weights["w2_gs"].float() * M.GS_SHIFT).contiguous(),
         "cnt": torch.zeros(64, dtype=torch.int32, device=dev), "post_expert_w": weights["post_expert_norm"].to(torch.bfloat16)}
FX = "--fx" in sys.argv
if FX:
    M._fx_prepare(state, weights)
else:
    rp = M._fx_repack(weights, 0, M.N_LOCAL)
    for k in ("w13_q", "w13_s", "w13_gs", "w2_q", "w2_s", "w2_gs", "w13_nrb", "w2_nrb"):
        state["fx_" + k] = rp[k]
    state["fx_zrow"] = torch.zeros(M.FX_HD, dtype=torch.bfloat16, device=dev)
M._ck_build()
gen = torch.Generator(device=dev).manual_seed(5)
for T, counts in ((753, (666, 381, 143, 127, 40, 25, 20, 11, 5, 4, 2, 1)), (40, (30, 12, 5, 1))):
    lid, w, cnt = M._lab_routing(T, counts, gen, dev)
    state["cnt"].zero_(); state["cnt"][:32].copy_(cnt)
    n = T * 8
    lidc = torch.empty(n, dtype=torch.int32, device=dev); lidh = torch.empty_like(lidc)
    M._hsplit_kernel[(M.triton.cdiv(n, 1024),)](lid, state["cnt"], lidc, lidh, n, 128, BLOCK=1024, num_warps=4)
    x = (torch.randn((T, 4096), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
    ext = M._CK["ext"]
    for vi in (2, 10):
        P = min(n, 32 * 128)
        plan = torch.empty(97, dtype=torch.int32, device=dev); pe = torch.empty(64, dtype=torch.int32, device=dev)
        cur = torch.empty(32, dtype=torch.int32, device=dev); ctr = torch.empty(2, dtype=torch.int32, device=dev)
        xrow = torch.empty(P, dtype=torch.int32, device=dev); posc = torch.empty(n, dtype=torch.int32, device=dev)
        inter = torch.empty((P, 4096), dtype=torch.bfloat16, device=dev); y = torch.empty((P, 4096), dtype=torch.float32, device=dev)
        nsm = torch.cuda.get_device_properties(0).multi_processor_count
        ts = []
        for rep in range(4):
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            ev[0].record()
            ext.setup(state["cnt"], 128, plan, pe, cur, ctr)
            ext.scatter(lidc, pe, cur, xrow, posc)
            ev[1].record()
            ext.gemm(vi, nsm, plan, xrow, state["fx_w13_q"], state["fx_w13_s"], state["fx_w13_gs"], x, inter, state["fx_zrow"], ctr[0:1], state["fx_w13_nrb"])
            ev[2].record()
            ext.gemm(vi + 1, nsm, plan, xrow, state["fx_w2_q"], state["fx_w2_s"], state["fx_w2_gs"], inter, y, state["fx_zrow"], ctr[1:2], state["fx_w2_nrb"])
            ev[3].record()
            torch.cuda.synchronize()
            ts.append((ev[0].elapsed_time(ev[1]) * 1e3, ev[1].elapsed_time(ev[2]) * 1e3, ev[2].elapsed_time(ev[3]) * 1e3))
        print(f"T={T} ck v{vi}: setup+scatter/K1/K2 us", [f"{a:.0f}/{b:.0f}/{c:.0f}" for a, b, c in ts], "plan", plan[:1 + 3 * int(plan[0])].tolist(), flush=True)
    if FX:
        pick = M._fx_pick(state, "b256", T)
        for rep in range(3):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); M._fx_y(x, lidc.view(T, 8), state, pick); e1.record(); torch.cuda.synchronize()
            print(f"T={T} fx b256 K1+K2 {e0.elapsed_time(e1)*1e3:.0f} us", flush=True)
