"""compute-sanitizer target: the prefill port's fused MoE kernels (all named configs) on a small skewed routing.
usage: compute-sanitizer --tool racecheck --kernel-name regex:moe_ python r6/race_fx.py CAND.py T [cfg,cfg...]"""
import importlib.util, sys, torch
spec = importlib.util.spec_from_file_location("cand", sys.argv[1])
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
T = int(sys.argv[2])
names = sys.argv[3].split(",") if len(sys.argv) > 3 else list(M.FX_CFGS)
dev = "cuda"
g = torch.Generator(device=dev).manual_seed(1)
E = M.N_LOCAL
w = {"w13": torch.randint(0, 256, (E, 8192, 2048), dtype=torch.uint8, device=dev, generator=g),
     "w2": torch.randint(0, 256, (E, 4096, 2048), dtype=torch.uint8, device=dev, generator=g)}
for n, r in (("w13", 8192), ("w2", 4096)):
    sf = torch.randint(0x30, 0x48, (E, r, 256), dtype=torch.uint8, device=dev, generator=g)
    w[n + "_sf"] = sf.view(torch.float8_e4m3fn)
    w[n + "_gs"] = torch.rand(E, device=dev, generator=g) * 1e-2 + 1e-3
state = {"post_expert_w": (0.1 * torch.randn(4096, device=dev, generator=g)).to(torch.bfloat16)}
ext = M._fx_build()
M._FX["nsm"] = torch.cuda.get_device_properties(0).multi_processor_count
M._FX["smem_max"] = int(torch.cuda.get_device_properties(0).shared_memory_per_block_optin)
for i in range(len(M.FX_VARIANTS)):
    sm = ext.variant_smem(i, M.FX_MAX_T)
    if sm > 48 * 1024:
        ext.set_max_smem(i, min(sm, M._FX["smem_max"]))
rp = M._fx_repack(w, 0, E)
for k in ("w13_q", "w13_s", "w13_gs", "w2_q", "w2_s", "w2_gs", "w13_nrb", "w2_nrb"):
    state["fx_" + k] = rp[k]
state["fx_sf_fast"] = rp["sf_fast"]
state["fx_zrow"] = torch.zeros(4096, dtype=torch.bfloat16, device=dev)
state["fx_cfg"] = {n: (M._fx_vid(k1, 1), c1, M._fx_vid(k2, 0), c2) for n, (k1, c1, k2, c2) in M.FX_CFGS.items()}
state["fx_sfgen"] = (M.FX_VARIANTS.index((8, 2, 1, 2, 2, 1, 2, 1, 0)), M.FX_VARIANTS.index((8, 2, 1, 2, 2 + 512, 0, 2, 1, 0)))
state["fx_ok"] = True
counts = tuple(c for c in (T // 2, T // 4, T // 8, 9, 3, 1) if c > 0)
lid, tw, cnt = M._lab_routing(T, counts, torch.Generator(device=dev).manual_seed(2), dev)
x = torch.randn((T, 4096), device=dev, generator=g).to(torch.bfloat16)
print("sf_fast", state["fx_sf_fast"], "counts", counts, flush=True)
for nm in names:
    out = M._fx_run(x, lid.view(T, M.TOPK), tw, state, nm)
    torch.cuda.synchronize()
    print(nm, "finite", bool(torch.isfinite(out).all()), float(out.float().abs().mean()), flush=True)
print("DONE")
