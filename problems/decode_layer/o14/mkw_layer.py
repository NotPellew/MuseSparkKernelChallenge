# ============================================================================ o11a: mkw hybrid (MoE r19_fc append, layer driver)
# Second lossless NVFP4 copy ("mkw") plus a hot/cold split at MS bucket 256. The cold side is this layer's
# bucket-128 a2 DFL3 pair (already built). The hot side is W128. This driver does not call _ms_fused2 and does
# not read or write fz: DF is the cold entry's pdl field, passed as dflow/dfl, and combine's nrdy is 32 when
# that df is nonzero else 0. CUDA source is problems/moe_w4a16/r19/mkw_post.py's _MKW_CUDA (verbatim).
O11_LAB = False  # o11-mode
O11_ADOPT = frozenset()  # o11-adopt
O11_LAB_END_S = 248.0
O11_LAB_ROUNDS = 4
O11_LAB_REPS = 21
_MKW_CUDA = r"""@@MKW_CUDA@@"""
_MKW_PYBIND = r"""
m.def("mkw_num_variants", &mkw_num_variants);
m.def("mkw_variant_info", &mkw_variant_info);
m.def("mkw_smem", &mkw_smem);
m.def("mkw_set_max_smem", &mkw_set_max_smem);
m.def("mkw_occupancy", &mkw_occupancy);
m.def("mkw_gemm", &mkw_gemm);
m.def("mkw_split", &mkw_split);
"""
_MKW = {}
_MKW_VARIANTS = []


def _mkw_gen_rs():
    """RS wgmma wrappers. Same text as r19/mkw_post.py."""
    src = []
    for n in (16, 32, 64, 128):
        nr = n // 2
        regs = ", ".join("%" + str(i) for i in range(nr))
        cons = ", ".join('"+f"(d[' + str(i) + '])' for i in range(nr))
        src.append(
            "KDEV void wgrs_n" + str(n) + "(float* d, const uint32_t* a, uint64_t db) {\n"
            '  asm volatile("wgmma.mma_async.sync.aligned.m64n' + str(n) + 'k16.f32.bf16.bf16 {' + regs + '}, {%'
            + str(nr) + ", %" + str(nr + 1) + ", %" + str(nr + 2) + ", %" + str(nr + 3) + "}, %" + str(nr + 4)
            + ', 1, 1, 1, 0;\\n"\n'
            "               : " + cons + '\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));\n}\n')
    return "\n".join(src)


def _mkw_cap():
    """Major compute capability. MOE_ARCH forces the SASS arch without reading the device."""
    env = _ms_os.environ.get("MOE_ARCH")
    if env:
        return int(env.split(".")[0])
    if torch.cuda.is_available():
        return torch.cuda.get_device_capability()[0]
    return 9


def _mkw_s(s):
    """S=8 on Hopper. sm_120's 99 KB cannot hold W128 S=8; the local twin uses 4 stages over the same tile."""
    return s if _mkw_cap() == 9 else min(s, 4)


def _mkw_fill_variants():
    global _MKW_VARIANTS
    s = _mkw_s(8)
    _MKW_VARIANTS = [(2, 1, 128, s, 1, 1), (2, 1, 128, s, 0, 1)]


def _mkw_source():
    lines = []
    for ncw, rw, nt, s, gated, minb in _MKW_VARIANTS:
        lines.append(f"  {{(MkwFn)mkw::mkw_gemm<{ncw},{rw},{nt},{s},{'true' if gated else 'false'},{minb}>, "
                     f"{ncw}, {rw}, {nt}, {s}, {gated}, {minb}}},")
    return _MKW_CUDA.replace("@@WGRS@@", _mkw_gen_rs()).replace("@@MKW_VARIANTS@@", "\n".join(lines))


def _mkw_vid(key, gated):
    ncw, rw, nt, s, minb = key
    return _MKW_VARIANTS.index((ncw, rw, nt, _mkw_s(s), int(gated), minb))


def _mkw_build():
    if "ext" in _MKW:
        return _MKW["ext"]
    from torch.utils.cpp_extension import load_inline

    _mkw_fill_variants()
    if _ms_os.environ.get("MOE_ARCH"):
        major, minor = (int(c) for c in _ms_os.environ["MOE_ARCH"].split("."))
    else:
        major, minor = torch.cuda.get_device_capability()
    garch = f"{major}{minor}" + ("a" if major == 9 else "")
    src = _mkw_source()
    h = _ms_hashlib.sha1((src + garch).encode()).hexdigest()[:12]
    saved_arch = _ms_os.environ.get("TORCH_CUDA_ARCH_LIST")
    _ms_os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    import tempfile
    bdir = _ms_os.path.join(tempfile.gettempdir(), f"dl_mkw_{h}")
    _ms_os.makedirs(bdir, exist_ok=True)
    t0 = time.time()
    try:
        ext = load_inline(
            name=f"dl_mkw_{h}", build_directory=bdir, cpp_sources="",
            cuda_sources=src + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n" + _MKW_PYBIND + "\n}\n",
            extra_cuda_cflags=["-O3", "-std=c++20", f"-gencode=arch=compute_{garch},code=sm_{garch}",
                               "--expt-relaxed-constexpr", "-lineinfo"],
            extra_cflags=["-O3"], verbose=False)
    finally:
        if saved_arch is None:
            _ms_os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            _ms_os.environ["TORCH_CUDA_ARCH_LIST"] = saved_arch
    _MKW["ext"] = ext
    _MKW["arch"] = garch
    _MKW["bdir"] = bdir
    print(f"[mkw] build {time.time() - t0:.1f}s sm_{garch} variants={len(_MKW_VARIANTS)}", flush=True)
    return ext


def _mkw_repack_one(w, sf, gated):
    """Natural-k layout (not the board permute). Same L13 POS, same byte count. Zero-scale groups stored as 0."""
    R, K2 = w.shape
    K = K2 * 2
    assert K == _ms_HD
    dev = w.device
    order = _ms_row_order(R, gated, dev)
    w = w[order]
    sfb = sf.view(torch.uint8)[order]
    codes = torch.stack((w & 0xF, w >> 4), dim=-1).reshape(R, K)
    codes = codes * (sfb != 0).repeat_interleave(16, dim=1).to(torch.uint8)
    nrb = R // 16
    c = codes.view(nrb, 2, 8, 64, 4, 2, 4, 2)                 # rb, mh, g, q, s, hk, tig, e
    c = c.permute(0, 3, 2, 6, 4, 1, 5, 7).reshape(nrb, 64, 32, 4, 8)  # rb, q, lane, s, (mh, hk, e)
    word = torch.zeros((nrb, 64, 32, 4), dtype=torch.int64, device=dev)
    for mh in range(2):
        for hk in range(2):
            for half in range(2):
                o = 2 * hk + mh
                code = c[..., mh * 4 + hk * 2 + half].to(torch.int64)
                for b in range(4):
                    word |= ((code >> b) & 1) << _ms_POS[o][half][b]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32).contiguous()
    scales = sfb.view(nrb, 2, 8, 64, 4).permute(0, 3, 2, 4, 1).reshape(nrb, 64, 64).contiguous()
    return word, scales


def _mkw_repack(weights):
    out = {}
    for name, gated in (("w13", True), ("w2", False)):
        q = None
        scales = None
        for i in range(LOCAL_EXPERTS):
            qe, se = _mkw_repack_one(weights[name][i], weights[name + "_sf"][i], gated)
            if q is None:
                q = torch.empty((LOCAL_EXPERTS,) + tuple(qe.shape), dtype=qe.dtype, device=qe.device)
                scales = torch.empty((LOCAL_EXPERTS,) + tuple(se.shape), dtype=se.dtype, device=se.device)
            q[i].copy_(qe)
            scales[i].copy_(se)
            del qe, se
        out["kw_" + name + "_q"] = q
        out["kw_" + name + "_s"] = scales
        out["kw_" + name + "_nrb"] = q.shape[1]
    return out


def _mkw_grid(state, vi, bs):
    return _ms_num_sms() * max(1, state["kw_occ"][vi].get(bs, 1))


def _mkw_gemm(state, vi, ids, x, out, lstart, lcount, gated, pdl, hthr=0):
    n = "w13" if gated else "w2"
    _MKW["ext"].mkw_gemm(vi, _mkw_grid(state, vi, ids.shape[0]), ids, state["kw_" + n + "_q"],
                         state["kw_" + n + "_s"], state[n + "_gs"], x, out, lstart, lcount,
                         state["kw_" + n + "_nrb"], int(pdl), int(hthr))


def _mkw_hd(cold_b):
    """Hybrid: cold = that MS bucket's board kernels, hot = W128, thr 32, cold pdl field kept (DF bits)."""
    c = _ms_DEFAULTS[cold_b]
    return ("H", 32, ("b", c[0], c[1]), ("b", c[2], c[3]), (2, 1, 128, 8, 1), (2, 1, 128, 8, 1), c[4])


def _mkw_table():
    """Bucket 256 always. Bucket 128 only for the lab measurement, or when the freeze adopted it."""
    table = {256: _mkw_hd(128)}
    if O11_LAB or "mkw128" in O11_ADOPT:
        table[128] = _mkw_hd(128)
    return table


_MKW_MINBS = {256: 182, 128: 65}
_MKW_MAXBS = {256: 256, 128: 128}


def _ms_kw_fused(x, ids, topw, state, kw, lstart, lcount, after_k1=None, k1pdl=False):
    """Hot/cold split. Cold K1 honours k1pdl (the row-norm producer). after_k1 runs between cold K1 and cold K2.
    Hot K1 is PDL mode 3 (exit wait only); hot K2 is PDL mode 1 (weight cp.async before the wait, inter after).
    combine nrdy is 32 when the cold df is nonzero, else 0. fz is not read and not passed.
    An exception zeroes rdy and is re-raised. The success path does not synchronize."""
    bs = x.shape[0]
    inter = torch.empty((bs * 8, _ms_HD), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((bs * 8, _ms_HD), dtype=torch.float32, device=x.device)
    out = torch.empty((bs, _ms_HD), dtype=torch.bfloat16, device=x.device)
    try:
        thr = int(kw[1])
        ids_cold = torch.empty_like(ids)
        _MKW["ext"].mkw_split(ids, lstart, lcount, thr, ids_cold)
        dfp = int(kw[6]) if len(kw) > 6 else 0
        k1, c1 = kw[2][1], kw[2][2]
        v1 = _ms_vid(*k1[:5], 1, 0, *k1[5:])
        k2, c2 = kw[3][1], kw[3][2]
        v2 = _ms_vid(*k2[:5], 0, 0, *k2[5:])
        df, fl = _ms_dfl(dfp), _ms_dff(dfp)
        if not (_ms_is_dfl(v1) and _ms_is_dfl(v2)):
            df = 0
        _ms_gemm1(state, v1, _ms_grid(v1, bs, c1), ids_cold, x, inter, lstart, lcount, bool(k1pdl),
                  0, 0, 0, 0, 0, 0, dflow=df, dfl=fl)
        if after_k1 is not None:
            after_k1()
        _ms_gemm2(state, v2, _ms_grid(v2, bs, c2), ids_cold, inter, y, lstart, lcount, True,
                  0, 0, 0, 0, dflow=df, v1=v1)
        _mkw_gemm(state, _mkw_vid(kw[4], True), ids, x, inter, lstart, lcount, True, 3, hthr=thr)
        _mkw_gemm(state, _mkw_vid(kw[5], False), ids, inter, y, lstart, lcount, False, 1, hthr=thr)
        _ms_EXT.combine(ids, topw, y, state["norm_w"], out, lstart, lcount, True, state["rdy"], 32 if df else 0)
        return out
    except Exception:
        if not torch.cuda.is_current_stream_capturing():
            try:
                state["rdy"].zero_()
            except Exception:
                pass
        raise


def _ms_ms_bucket(bs):
    return min(_ms_BUCKETS, key=lambda c: (abs(math.log(c) - math.log(max(bs, 1))), c))


def _ms_moe_dispatch(xm, lids, tw, st, after_k1, choice, k1pdl, plan):
    """Hybrid only when the plan asks and this token count's MS bucket has a kw entry that accepted the bs."""
    kw = st.get("kw")
    if kw and plan.get("mkw"):
        b = _ms_ms_bucket(xm.shape[0])
        e = kw.get(b)
        if e is not None and st["kw_min"].get(b, 0) <= xm.shape[0] <= st["kw_mx"].get(b, 0):
            return _ms_kw_fused(xm, lids, tw, st, e, 0, LOCAL_EXPERTS, after_k1, k1pdl)
    return _ms_moe(xm, lids, tw, st, after_k1, choice, k1pdl)


def _mkw_synth(bs, seed, dev):
    g = torch.Generator(device=dev).manual_seed(seed)
    x = (torch.randn((bs, _ms_HD), generator=g, device=dev) * 0.5).to(torch.bfloat16)
    perm = torch.argsort(torch.rand((bs, N_EXPERTS), generator=g, device=dev), dim=1)[:, :TOP_K]
    lids = torch.where(perm < LOCAL_EXPERTS, perm, torch.full_like(perm, -1)).to(torch.int32).contiguous()
    tw = torch.rand((bs, TOP_K), generator=g, device=dev).float().contiguous()
    return x, lids, tw


def _mkw_selftest_bucket(state, b, kw, occ):
    """Eager vs the board fused path, then graph replay vs eager. Failure leaves the bucket on the board path."""
    dev = state["norm_w"].device
    lo, hi = _MKW_MINBS[b], _MKW_MAXBS[b]

    def runnable(spec, bs, gated):
        if spec[0] != "w":
            k = spec[1]
            vi = _ms_vid(*k[:5], 1 if gated else 0, 0, *k[5:])
            return _ms_smem_ok(vi, bs)
        return occ[_mkw_vid(spec[1], gated)].get(bs, 0) > 0

    specs = [(kw[2], True), (kw[3], False), (("w", kw[4]), True), (("w", kw[5]), False)]
    for bs in (lo, hi):
        if not all(runnable(sp, bs, g) for sp, g in specs):
            raise RuntimeError(f"not runnable at bs {bs}")
    worst = 0.0
    sizes = (lo, (lo + hi) // 2, hi)
    for bs in sizes:
        x, lids, tw = _mkw_synth(bs, 4242 + bs, dev)
        state["rdy"].zero_()
        ref = _ms_fused2(x, lids, tw, state, _ms_pick(state, bs), 0, LOCAL_EXPERTS)
        torch.cuda.synchronize()
        if int(state["rdy"].sum()) != 0:
            raise RuntimeError(f"board path left rdy nonzero at bs {bs}")
        got = _ms_kw_fused(x, lids, tw, state, kw, 0, LOCAL_EXPERTS)
        torch.cuda.synchronize()
        err = _rel(got, ref)
        if int(state["rdy"].sum()) != 0 or not (err < 1e-2) or not bool(torch.isfinite(got).all()):
            raise RuntimeError(f"self-test bs {bs}: rel {err:.3e} rdy {int(state['rdy'].sum())}")
        worst = max(worst, err)
    x, lids, tw = _mkw_synth(hi, 777 + hi, dev)
    state["rdy"].zero_()
    eager = _ms_kw_fused(x, lids, tw, state, kw, 0, LOCAL_EXPERTS).float()
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _ms_kw_fused(x, lids, tw, state, kw, 0, LOCAL_EXPERTS)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = _ms_kw_fused(x, lids, tw, state, kw, 0, LOCAL_EXPERTS)
    graph.replay()
    graph.replay()
    torch.cuda.synchronize()
    err = _rel(replay, eager)
    if not err < 1e-3 or int(state["rdy"].sum()) != 0:
        raise RuntimeError(f"graph replay bs {hi}: rel {err:.3e} rdy {int(state['rdy'].sum())}")
    del graph
    return worst


def _mkw_prepare(state, weights):
    """Build, repack, self-test. A failed bucket is absent from state['kw'] (the dispatch keeps the board path).
    Returns True when the build finished, None when mkw is off."""
    t0 = time.time()
    state["kw"] = {}
    state["kw_min"] = {}
    state["kw_mx"] = {}
    try:
        ext = _mkw_build()
        dev = weights["w13"].device
        smax = int(getattr(torch.cuda.get_device_properties(dev), "shared_memory_per_block_optin", 227 * 1024))
        occ = {}
        info = []
        for vi in range(ext.mkw_num_variants()):
            need = ext.mkw_smem(vi, 256)
            ok = ext.mkw_set_max_smem(vi, min(need, smax))
            occ[vi] = {}
            if ok:
                for bs in range(1, 257):
                    if ext.mkw_smem(vi, bs) <= smax:
                        o = int(ext.mkw_occupancy(vi, bs))
                        if o > 0:
                            occ[vi][bs] = o
            vi_info = ext.mkw_variant_info(vi)
            info.append(f"#{vi}{tuple(_MKW_VARIANTS[vi])}:{int(vi_info[6])}r{int(vi_info[7])}L")
        state["kw_occ"] = occ
        print("[mkw] " + " ".join(info), flush=True)
        state.update(_mkw_repack(weights))
        torch.cuda.synchronize()
        print(f"[mkw] repack {time.time() - t0:.1f}s", flush=True)
        worst = 0.0
        table = _mkw_table()
        for b in (256, 128):
            kw = table.get(b)
            if kw is None:
                continue
            if b == 128 and O11_LAB and not ("mkw128" in O11_ADOPT) and _bt() > O11_LAB_END_S - 30:
                print(f"[mkw] bucket 128 self-test skipped (prepare at {_bt():.0f}s)", flush=True)
                continue
            try:
                err = _mkw_selftest_bucket(state, b, kw, occ)
                worst = max(worst, err)
                state["kw"][b] = kw
                state["kw_min"][b] = _MKW_MINBS[b]
                state["kw_mx"][b] = _MKW_MAXBS[b]
            except Exception as e:
                torch.cuda.synchronize()
                state["rdy"].zero_()
                print(f"[mkw] bucket {b} keeps the board path ({type(e).__name__}: {str(e)[:200]})", flush=True)
        print(f"[mkw] prepare {time.time() - t0:.1f}s buckets {sorted(state['kw'])} worst rel {worst:.2e}", flush=True)
        return True
    except Exception as e:
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        if state.get("rdy") is not None:
            try:
                state["rdy"].zero_()
            except Exception:
                pass
        state["kw"] = {}
        print(f"[mkw] unavailable ({type(e).__name__}): {str(e)[:400]}", flush=True)
        return None


def _mkw_maybe(state, weights):
    st = state.get("ms")
    if st is None or not st.get("sf_fast") or "rdy" not in st or "w13_gs" not in st:
        print("[mkw] off (MS setup did not produce a fused path)", flush=True)
        return
    if not _admit("mkw"):
        print("[mkw] skipped (prepare budget); board MoE path kept", flush=True)
        return
    _timed("mkw", _mkw_prepare, st, weights)


def _o11_set_var(plan, key, var):
    a9 = plan.get(key)
    if not a9 or a9[0] != "wv9":
        return
    wc = a9[1]
    cfg = tuple(wc[1])
    nwc = (wc[0], cfg[:4] + (int(var),)) + tuple(wc[2:])
    plan[key] = (a9[0], nwc) + tuple(a9[2:])


def _o11_apply_adopt():
    """Freeze mode: bake the lab's adopted routes into DEFAULT_PLANS. Lab mode adopts at prepare time."""
    if "mkw256" in O11_ADOPT:
        DEFAULT_PLANS[256]["mkw"] = 1
    if "mkw128" in O11_ADOPT:
        DEFAULT_PLANS[128]["mkw"] = 1
    if "wv9t128f" in O11_ADOPT:
        _o11_set_var(DEFAULT_PLANS[128], "a9_f", 15136)
    if "wv9t256f" in O11_ADOPT:
        _o11_set_var(DEFAULT_PLANS[256], "a9_f", 15136)
    if "wv9t8f" in O11_ADOPT:
        _o11_set_var(DEFAULT_PLANS[8], "a9_f", 14848)
    if "wv9t256s" in O11_ADOPT:
        _o11_set_var(DEFAULT_PLANS[256], "a9_s", 14848)
