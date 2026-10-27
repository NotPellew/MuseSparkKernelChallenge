
# ------------------------------------------------------------------ fused route-in-CTA NVFP4 MoE (MoE track, r14)
# The muse_moe_w4a16 track's kernels (cand_r14_fm.py, judge 1.694x there): K1 = per-CTA routing of the local routes +
# W13 GEMM (mma.sync m16n8k16, weights as the A operand decoded in registers from a lossless fragment-ordered repack
# of the same NVFP4 bytes, tokens as B) + SwiGLU -> inter BF16 per route; K2 = W2 GEMM -> y FP32 per route (expert
# global scale applied); K3 = per token (1 + w) * y, RMSNorm per route, weighted sum -> BF16 (PDL chain K1->K2->K3).
# Here they run (a) for all local routes ("fu") or (b) for the cold experts of the hybrid ("hf": experts with more
# than thr routes this call go through dequant + quack as in "hy", the others through K1/K2 instead of SGLang Marlin).
FX_HD = 4096
FX_MAX_T = 4096   # shape guard: the kernels keep every route id of the call in shared memory (uint16 pair ids)
FX_XLD2 = 2       # K2 reads inter only after griddepcontrol.wait, never via ld.global.nc
# (nw, ks, rb, nt8, dss, minb, adapt) -- the r14_fm compiled set (bs 1..1024 buckets) + one K2 with 32-token tiles
_FX_K1 = (
    (8, 1, 2, 4, 1, 1, 1),
    (8, 2, 1, 1, 65, 3, 0),
    (8, 2, 1, 1, 10242, 2, 0),
    (8, 2, 2, 2, 146, 2, 0),
    (8, 2, 2, 2, 2049, 2, 0),
    (8, 4, 1, 1, 1, 3, 0),
    (8, 4, 1, 1, 2049, 3, 0),
    (8, 4, 1, 1, 2050, 2, 0),
)
_FX_K2 = (
    (8, 1, 1, 1, 17025, 2, 0),
    (8, 1, 1, 1, 25218, 2, 0),
    (8, 2, 2, 2, 513, 2, 0),
    (8, 2, 2, 2, 658, 2, 0),
    (8, 2, 2, 2, 18945, 2, 0),
    (8, 4, 1, 1, 513, 3, 0),
    (8, 4, 1, 1, 18945, 3, 0),
    (8, 1, 2, 4, 513, 1, 1),
)
FX_FEATURES = {'PF': 0, 'EVF': 0, 'W2PF': 0, 'XPF': 0, 'FUSE': 0}
FX_VARIANTS = []
for _gated, _shapes in ((1, _FX_K1), (0, _FX_K2)):
    for _nw, _ks, _rb, _nt8, _dss, _minb, _ad in _shapes:
        FX_VARIANTS.append((_nw, _ks, _rb, _nt8, _dss, _gated, _minb, 0, _ad))
    FX_VARIANTS.append((8, 2, 1, 2, 2 + (0 if _gated else 256 * FX_XLD2), _gated, 2, 1, 0))  # generic-scale variant
# named configs: (K1 (nw,ks,rb,nt8,dss,minb,adapt), CTAs/SM, K2 (...), CTAs/SM) -- r14_fm's per-bs table (H200-tuned)
FX_CFGS = {
    "b1": ((8, 4, 1, 1, 2050, 2, 0), 2, (8, 4, 1, 1, 18945, 3, 0), 3),
    "b8": ((8, 4, 1, 1, 2049, 3, 0), 3, (8, 4, 1, 1, 18945, 3, 0), 3),
    "b16": ((8, 2, 1, 1, 10242, 2, 0), 2, (8, 1, 1, 1, 17025, 2, 0), 2),
    "b32": ((8, 2, 1, 1, 65, 3, 0), 3, (8, 1, 1, 1, 25218, 2, 0), 2),
    "b256": ((8, 2, 2, 2, 2049, 2, 0), 2, (8, 2, 2, 2, 18945, 2, 0), 2),
    "b512": ((8, 2, 2, 2, 146, 2, 0), 2, (8, 2, 2, 2, 658, 2, 0), 2),
    "b1024": ((8, 1, 2, 4, 1, 1, 1), 1, (8, 2, 2, 2, 513, 2, 0), 2),
    "b1024n4": ((8, 1, 2, 4, 1, 1, 1), 1, (8, 1, 2, 4, 513, 1, 1), 1),
    "f3": ((8, 4, 1, 1, 1, 3, 0), 3, (8, 4, 1, 1, 513, 3, 0), 3),
}
# "auto": r14_fm's bucket per token count (nearest in log, ties to the smaller); 128 shares the 256 entry there
FX_AUTO = {1: "b1", 8: "b8", 16: "b16", 32: "b32", 128: "b256", 256: "b256", 512: "b512", 1024: "b1024"}
_FX = {}


def _fx_vid(k, gated, sfgen=0):
    nw, ks, rb, nt8, dss, minb, ad = k
    return FX_VARIANTS.index((nw, ks, rb, nt8, dss, gated, minb, sfgen, ad))


def _fx_build():
    if "ext" in _FX:
        return _FX["ext"]
    import hashlib
    import os
    import tempfile
    from torch.utils.cpp_extension import load_inline

    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}"
    src = _fx_build_source(FX_VARIANTS, (), FX_FEATURES)
    h = hashlib.sha1((src + arch).encode()).hexdigest()[:12]
    saved_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    bdir = os.path.join(tempfile.gettempdir(), f"pf_fxmoe_{h}")
    os.makedirs(bdir, exist_ok=True)
    t0 = time.time()
    try:
        ext = load_inline(
            name=f"pf_fxmoe_{h}", build_directory=bdir, cpp_sources="",
            cuda_sources=src + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n" + _FX_PYBIND + "\n}\n",
            extra_cuda_cflags=["-O3", "-std=c++20", f"-gencode=arch=compute_{arch},code=sm_{arch}",
                               "--expt-relaxed-constexpr", "-lineinfo"],
            extra_cflags=["-O3"], verbose=False)
    finally:
        if saved_arch is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = saved_arch
    print(f"[fx] build {time.time() - t0:.1f}s sm_{arch} variants={len(FX_VARIANTS)}", flush=True)
    _FX["ext"] = ext
    return ext


def _fx_prepare(state, weights):
    """Build the kernels, repack the 32 local experts (lossless, NVFP4 bytes permuted), resolve the named configs.
    Sets state['fx_ok'] only after a self-test against the torch reference."""
    ext = _fx_build()
    _FX["nsm"] = torch.cuda.get_device_properties(0).multi_processor_count
    _FX["smem_max"] = int(getattr(torch.cuda.get_device_properties(0), "shared_memory_per_block_optin", 227 * 1024))
    for i in range(len(FX_VARIANTS)):
        sm = ext.variant_smem(i, FX_MAX_T)
        if sm > 48 * 1024:
            ext.set_max_smem(i, min(sm, _FX["smem_max"]))
    rp = _fx_repack(weights, 0, N_LOCAL)
    for k in ("w13_q", "w13_s", "w13_gs", "w2_q", "w2_s", "w2_gs", "w13_nrb", "w2_nrb"):
        state["fx_" + k] = rp[k]
    state["fx_sf_fast"] = rp["sf_fast"]
    state["fx_zrow"] = torch.zeros(FX_HD, dtype=torch.bfloat16, device=weights["w13"].device)
    state["fx_stream"] = torch.cuda.Stream(weights["w13"].device)
    state["fx_cfg"] = {n: (_fx_vid(k1, 1), c1, _fx_vid(k2, 0), c2) for n, (k1, c1, k2, c2) in FX_CFGS.items()}
    state["fx_sfgen"] = (FX_VARIANTS.index((8, 2, 1, 2, 2, 1, 2, 1, 0)),
                         FX_VARIANTS.index((8, 2, 1, 2, 2 + 256 * FX_XLD2, 0, 2, 1, 0)))
    regs = []
    for i in range(len(FX_VARIANTS)):
        info = ext.variant_info(i)
        regs.append(f"{'K1' if FX_VARIANTS[i][5] else 'K2'}#{i}:{info[9]}r{info[10]}L")
    print("[fx] regs " + " ".join(regs), flush=True)
    # self-test: every named config on a judge-like routing (T=300) and a large one (T=1100) vs the torch reference
    state["fx_ok"] = True  # (the caller resets it if anything below raises)
    dev = weights["w13"].device
    gen = torch.Generator(device=dev).manual_seed(23)
    worst = 0.0
    for T, counts in ((300, (150, 80, 40, 20, 9, 3, 1)), (1100, (470, 206, 198, 84, 57, 36, 11, 8, 7, 6, 5, 5, 3, 2))):
        lid, w, _ = _lab_routing(T, counts, gen, dev)
        x = torch.randn((T, D_EXPERT), generator=gen, device=dev).to(torch.bfloat16)
        ref = _moe_reference(x, w, lid, state)
        for name in list(FX_CFGS) + ["auto"]:
            out = _fx_run(x, lid.view(T, TOPK), w, state, name)
            torch.cuda.synchronize()
            err = _rel(out, ref)
            worst = max(worst, err)
            if not (err < 2e-2) or not bool(torch.isfinite(out).all()):
                raise RuntimeError(f"fx self-test T={T} cfg {name}: rel err {err:.3e}")
        del x, ref, lid, w
    print(f"[fx] self-test ok, worst rel err {worst:.2e}, sf_fast={state['fx_sf_fast']}", flush=True)
    # occupancy (grid size) of every compiled variant at every token count the fused path accepts: no host occupancy
    # query is left for kernel_fn (as the MoE track's prepare)
    t_occ = time.time()
    for vi in range(len(FX_VARIANTS)):
        for T in range(1, FX_MAX_T + 1):
            if ext.variant_smem(vi, T) <= _FX["smem_max"]:
                _fx_occ(vi, T)
    print(f"[fx] occupancy table {time.time() - t_occ:.1f}s", flush=True)


def _fx_occ(vi, bs):
    k = (vi, bs)
    if k not in _FX:
        _FX[k] = max(1, _FX["ext"].max_blocks_per_sm(vi, bs))
    return _FX[k]


def _fx_pick(state, name, bs):
    """-> (v1, c1, v2, c2) for a named config at bs tokens, or None if no compiled config fits (shape-only)."""
    if not state.get("fx_ok") or bs > FX_MAX_T:
        return None
    if name == "auto":
        b = min(FX_AUTO, key=lambda c: (abs(math.log(c) - math.log(max(bs, 1))), c))
        name = FX_AUTO[b]
    ext = _FX["ext"]
    for nm in (name, "f3"):
        v1, c1, v2, c2 = state["fx_cfg"][nm]
        if not state["fx_sf_fast"]:
            v1, v2 = state["fx_sfgen"]
        if ext.variant_smem(v1, bs) <= _FX["smem_max"] and ext.variant_smem(v2, bs) <= _FX["smem_max"]:
            return v1, c1, v2, c2
    return None


def _fx_y(x, ids, state, pick, nsm=0):
    """K1 + K2 on the routes whose id in ids [T, 8] is a local expert 0..31 (others: -1) -> y FP32 [T * 8, 4096]
    (rows of other routes are not written). pick = _fx_pick(...); nsm: SMs' worth of CTAs (0 = all)."""
    ext = _FX["ext"]
    T = x.shape[0]
    v1, c1, v2, c2 = pick
    inter = torch.empty((T * TOPK, FX_HD), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((T * TOPK, FX_HD), dtype=torch.float32, device=x.device)
    z = state["fx_zrow"]
    nsm = min(nsm, _FX["nsm"]) if nsm else _FX["nsm"]
    ext.gemm(v1, nsm * max(1, min(c1, _fx_occ(v1, T))), ids, state["fx_w13_q"], state["fx_w13_s"],
             state["fx_w13_gs"], x, inter, z, 0, N_LOCAL, state["fx_w13_nrb"], False, 0, 0, 0, 0,
             state["fx_w2_q"], state["fx_w2_s"], state["fx_w2_nrb"], 0, 0, 0, z, z, z, z)
    ext.gemm(v2, nsm * max(1, min(c2, _fx_occ(v2, T))), ids, state["fx_w2_q"], state["fx_w2_s"],
             state["fx_w2_gs"], inter, y, z, 0, N_LOCAL, state["fx_w2_nrb"], True, 0, 0, 0, 0,
             state["fx_w2_q"], state["fx_w2_s"], state["fx_w2_nrb"], 0, 0, 0, z, z, z, z)
    return y


def _fx_run(x, ids, topw, state, name):
    """All local routes through K1/K2/K3 -> BF16 [T, 4096] (the post-expert-norm weighted sum)."""
    T = x.shape[0]
    pick = _fx_pick(state, name, T)
    if pick is None:
        raise RuntimeError(f"fused MoE: no config fits T={T}")
    y = _fx_y(x, ids, state, pick)
    out = torch.empty((T, FX_HD), dtype=torch.bfloat16, device=x.device)
    _FX["ext"].combine(ids, topw, y, state["post_expert_w"], out, 0, N_LOCAL, True)
    return out


def _moe_fused(x, topk_w, lid, state, choice):
    """choice ("fu", cfg name): every local route through the fused kernels (T <= FX_MAX_T, else SGLang Marlin)."""
    T = x.shape[0]
    if _fx_pick(state, choice[1], T) is None:  # shape-only
        return _moe_marlin(x, topk_w, lid, state)
    return _fx_run(x, lid.view(T, TOPK), topk_w, state, choice[1])


@triton.jit
def _wsum_hf_kernel(yq_ptr, yf_ptr, w_ptr, lid_ptr, posmap_ptr, lidc_ptr, gs_ptr, nw_ptr, out_ptr, cmap_ptr, eps,
                    H: tl.constexpr, TOPK_: tl.constexpr, CMAP: tl.constexpr):
    """_wsum_h_kernel with the cold experts' rows from the fused K2 (FP32 per route, global scale applied); CMAP: the
    cold rows are per compacted token (cmap[token] * TOPK + slot) instead of per route."""
    tok = tl.program_id(0)
    offs = tl.arange(0, H)
    if CMAP:
        crow = tl.load(cmap_ptr + tok).to(tl.int64) * TOPK_
    else:
        crow = tok.to(tl.int64) * TOPK_
    nw = 1.0 + tl.load(nw_ptr + offs).to(tl.float32)  # BF16 weight as given; 1 + w in FP32
    acc = tl.zeros((H,), dtype=tl.float32)
    for k in tl.static_range(TOPK_):
        r = tok * TOPK_ + k
        e = tl.load(lid_ptr + r)
        pos = tl.load(posmap_ptr + r).to(tl.int64)
        ec = tl.load(lidc_ptr + r)
        if (e >= 0) & ((pos >= 0) | (ec >= 0)):
            if pos >= 0:
                x = tl.load(yq_ptr + pos * H + offs).to(tl.float32) * tl.load(gs_ptr + e)
            else:
                x = tl.load(yf_ptr + (crow + k) * H + offs)
            x = x * nw
            rs = tl.rsqrt(tl.sum(x * x, 0) / H + eps)
            acc += x * (rs * tl.load(w_ptr + r))
    tl.store(out_ptr + tok.to(tl.int64) * H + offs, acc.to(tl.bfloat16))


def _moe_hybrid_fx(x, topk_w, lid, state, choice):
    """choice ("hf", thr, quack cfg1, quack cfg2, fx cfg name[, fu_max_t[, ov]]): experts with > thr routes this call via dequant +
    quack (as "hy"), the others via the fused K1/K2; one weighted sum. Shape-only fallbacks: T <= thr -> all fused
    with the MoE track's per-bs config, also for T <= fu_max_t;
    T > FX_MAX_T: the cold routes' tokens are compacted to min(T, 32 * thr) rows for K1/K2 (if no config fits:
    "hy", SGLang Marlin for the cold experts)."""
    T = x.shape[0]
    # T > FX_MAX_T: the cold routes' tokens are compacted into C = min(T, 32 * thr) rows first (a cold expert has
    # at most thr routes, so at most 32 * thr tokens have a cold route)
    C = min(T, N_LOCAL * choice[1]) if T > FX_MAX_T else T
    pick = _fx_pick(state, choice[4], C)
    if pick is None:  # shape-only
        return _moe_hybrid(x, topk_w, lid, state, ("hy",) + tuple(choice[1:4]))
    if T <= choice[1] or (len(choice) > 5 and T <= choice[5]):
        # no expert can be hot (at most one route per token and expert), or few tokens (H200: T=300 all-fused 257 us
        # vs hybrid 422): every route through the fused kernels with the MoE track's per-bs config
        return _fx_run(x, lid.view(T, TOPK), topk_w, state, "auto")
    n_routes = T * TOPK
    dev = x.device
    lidc = torch.empty(n_routes, dtype=torch.int32, device=dev)
    lidh = torch.empty(n_routes, dtype=torch.int32, device=dev)
    cnth = torch.empty(N_LOCAL, dtype=torch.int32, device=dev)
    _hsplit_kernel[(triton.cdiv(n_routes, 1024),)](lid, state["cnt"], lidc, lidh, n_routes, choice[1], BLOCK=1024,
                                                   num_warps=4)
    _hcnt_kernel[(1,)](state["cnt"], cnth, choice[1], E=N_LOCAL, num_warps=1)
    if C < T:  # graph-safe compaction (fixed shapes): token -> compact row (cmap), compact row -> token (tok_of)
        lv = lidc.view(T, TOPK)
        has = (lv >= 0).any(1)
        csum = torch.cumsum(has.to(torch.int32), 0, dtype=torch.int32)
        cmap = torch.where(has, csum - 1, -1)
        tok_of = torch.zeros(C + 1, dtype=torch.int64, device=dev)
        tok_of.scatter_(0, torch.where(has, csum - 1, C).long(), torch.arange(T, device=dev))
        tok_of = tok_of[:C]
        used = torch.arange(C, device=dev, dtype=torch.int32) < csum[-1]
        ids_f = torch.where(used[:, None], lv.index_select(0, tok_of), -1).to(torch.int32).contiguous()
        x_f = x.index_select(0, tok_of)
    else:
        cmap = lidc
        ids_f = lidc.view(T, TOPK)
        x_f = x
    ov = choice[6] if len(choice) > 6 else 0
    if ov:  # cold experts' K1/K2 on a second stream (ov SMs' worth of CTAs) beside the hot dequant + quack path
        main = torch.cuda.current_stream()
        ss = state["fx_stream"]
        ss.wait_stream(main)
        with torch.cuda.stream(ss):
            yf = _fx_y(x_f, ids_f, state, pick, nsm=ov)
        yq, posmap = _quack_y(x, lidh, cnth, state, ("qk",) + tuple(choice[2:4]))
        main.wait_stream(ss)
        if not torch.cuda.is_current_stream_capturing():
            yf.record_stream(main)
            x_f.record_stream(ss)
            ids_f.record_stream(ss)
    else:
        yq, posmap = _quack_y(x, lidh, cnth, state, ("qk",) + tuple(choice[2:4]))
        yf = _fx_y(x_f, ids_f, state, pick)
    out = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
    _wsum_hf_kernel[(T,)](yq, yf, topk_w, lid, posmap, lidc, state["gs2"], state["post_expert_w"], out, cmap,
                          POST_NORM_EPS, H=D_EXPERT, TOPK_=TOPK, CMAP=C < T, num_warps=8)
    return out


def _lab_routing(T, counts, gen, dev):
    """lid [T * TOPK] with exactly counts[i] routes on local expert perm[i] (one route per token and expert at most,
    at most TOPK local routes per token), slots shuffled; topk_w random, normalized per token."""
    g = torch.Generator().manual_seed(int(T) * 7 + len(counts))
    perm = torch.randperm(N_LOCAL, generator=g)[: len(counts)]
    lid = torch.full((T, TOPK), -1, dtype=torch.int32)
    used = torch.zeros(T, dtype=torch.int64)
    for c, e in zip(counts, perm.tolist()):
        free = torch.nonzero(used < TOPK).squeeze(1)
        pick = free[torch.randperm(free.numel(), generator=g)[: min(c, free.numel())]]
        lid[pick, used[pick]] = e
        used[pick] += 1
    sl = torch.argsort(torch.rand((T, TOPK), generator=g), dim=1)
    lid = torch.gather(lid, 1, sl)
    w = torch.rand((T, TOPK), generator=g) + 0.05
    w = w / w.sum(1, keepdim=True)
    cnt = torch.bincount(lid[lid >= 0].long(), minlength=N_LOCAL).int()
    return lid.reshape(-1).contiguous().to(dev), w.contiguous().to(dev), cnt.to(dev)

