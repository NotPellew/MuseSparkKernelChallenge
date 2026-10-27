"""K1-only probe timings (events) for a list of ck variants; local indicative"""
import importlib.util, os, sys, time
HERE = '/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer'
sys.path.insert(0, HERE)
import torch, reference
spec = importlib.util.spec_from_file_location("cand", sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
M.CK_SMEM_LOCAL = 99 * 1024
M.CK_VARIANTS = eval(os.environ["CKV"])
dev = "cuda"
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = {"cnt": torch.zeros(64, dtype=torch.int32, device=dev)}
rp = M._fx_repack(weights, 0, M.N_LOCAL)
for k in ("w13_q", "w13_s", "w13_gs", "w2_q", "w2_s", "w2_gs", "w13_nrb", "w2_nrb"):
    state["fx_" + k] = rp[k]
state["fx_zrow"] = torch.zeros(M.FX_HD, dtype=torch.bfloat16, device=dev)
M._ck_build()
ext = M._CK["ext"]
gen = torch.Generator(device=dev).manual_seed(5)
nsm = torch.cuda.get_device_properties(0).multi_processor_count
for T, counts in ((40, (30, 12, 5, 1)), (753, (666, 381, 143, 127, 40, 25, 20, 11, 5, 4, 2, 1))):
    lid, w, cnt = M._lab_routing(T, counts, gen, dev)
    state["cnt"].zero_(); state["cnt"][:32].copy_(cnt)
    n = T * 8
    lidc = torch.empty(n, dtype=torch.int32, device=dev); lidh = torch.empty_like(lidc)
    M._hsplit_kernel[(M.triton.cdiv(n, 1024),)](lid, state["cnt"], lidc, lidh, n, 128, BLOCK=1024, num_warps=4)
    x = (torch.randn((T, 4096), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
    P = min(n, 32 * 128)
    plan = torch.empty(97, dtype=torch.int32, device=dev); pe = torch.empty(64, dtype=torch.int32, device=dev)
    cur = torch.empty(32, dtype=torch.int32, device=dev); ctr = torch.empty(2, dtype=torch.int32, device=dev)
    xrow = torch.empty(P, dtype=torch.int32, device=dev); posc = torch.empty(n, dtype=torch.int32, device=dev)
    inter = torch.empty((P, 4096), dtype=torch.bfloat16, device=dev)
    for vi, v in enumerate(M.CK_VARIANTS):
        if M._CK["occ"][vi] <= 0 or not v[4]:
            continue
        ts = []
        for rep in range(4):
            ext.setup(state["cnt"], 128, plan, pe, cur, ctr)
            ext.scatter(lidc, pe, cur, xrow, posc)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            ext.gemm(vi, nsm * (1 if os.environ.get("GRID1") else M._CK["occ"][vi]), plan, xrow, state["fx_w13_q"], state["fx_w13_s"], state["fx_w13_gs"], x, inter, state["fx_zrow"], ctr[0:1], state["fx_w13_nrb"])
            e1.record(); torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1) * 1e3)
        print(f"T={T} K1 {v} occ {M._CK['occ'][vi]}: {min(ts):.0f} us", flush=True)
