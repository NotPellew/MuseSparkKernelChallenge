# ============================================================================ o12 MoE: wsk Fh (MoE r20 cand_r20_fa.py, layer driver)
# One persistent plain-launch kernel (gated 2) at MS buckets 128 and 256. CUDA is cand_r20_fa.py's
# _WSK_CUDA / _WSK_PYBIND, verbatim, so sm_90a builds module moe_wsk_04d59db9224f. This replaces mkw256.
# _wsk_maybe calls _mkw_maybe only when wsk is skipped or bucket 256 does not install.
# ws_min 91 / 182: T 65-90 stay on the layer path. k1pdl / pfw2 / pfu are forced off on an installed plan.
# An exception zeroes rdy when not capturing and is re-raised. after_k1 runs after the fused core.
O12_LAB = True  # o12-mode: T128 paired A/B. Do not bake a local ratio into O12_ADOPT.
O12_ADOPT = frozenset()  # o12-adopt
O12_BAR = 0.97
O12_ROUNDS = 4
O12_REPS = 21
O12_AB_EST = 8.0  # slow-node seconds for one bucket, both scored layers; room check keeps cz inside 265
# (nc, ks, kps, s, nt, minb, pr, gated, rw, ep). Fh: NC4 KS1 KPS4 S4 NT32, fused, RW 1, EP 0.
WSK_VARIANTS = [(4, 1, 4, 4, 32, 1, 0, 2, 1, 0)]
WS_TABLE = {128: ("F", (4, 1, 4, 4, 32, 1, 0, 2)), 256: ("F", (4, 1, 4, 4, 32, 1, 0, 2))}
WS_MIN = {128: 91, 256: 182}
WSK_LOCAL_S = None      # sm_120 twin: 3 stages (99 KB). Stays None on sm_90 so the module hash is unchanged.
WSK_LOCAL_KPS = None    # sm_120 twin: 1 k64 step per stage
WSK_SLOW = 0
_WSK = {}
_WSK_TEST = {}
WSK_DEFINES = ""
_WSK_HI_CAP = 1024
_WSK_CUDA = r"""@@WSK_CUDA@@"""
_WSK_PYBIND = r"""@@WSK_PYBIND@@"""


def _wsk_gen_rs():
    src = []
    for n in (8, 16, 32, 64):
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


def _wsk_s(s):
    return s if WSK_LOCAL_S is None else min(s, WSK_LOCAL_S)


def _wsk_norm(v):
    """(nc, ks, kps, s, nt, minb, pr[, gated = 1[, rw = 1[, ep = 0]]]) -> the 10-tuple (gated 1 = K1 W13 + SwiGLU,
    0 = K2 W2 -> y fp32, 2 = fused K1 + K2 persistent launch; rw = adjacent 64-row tiles per consumer warpgroup;
    ep 1 = WG0 warp 3 does the reduction / epilogue / DFL release, the consumers only hand over their accumulators)."""
    v = tuple(v)
    return v + (1, 1, 0)[len(v) - 7:] if len(v) < 10 else v


def _wsk_key(v):
    nc, ks, kps, s, nt, minb, pr, gt, rw, ep = _wsk_norm(v)
    if WSK_LOCAL_KPS is not None:
        kps = min(kps, WSK_LOCAL_KPS)
    return (nc, ks, kps, _wsk_s(s), nt, minb, pr, gt, rw, ep)


def _wsk_source():
    lines = []
    for v in WSK_VARIANTS:
        nc, ks, kps, s, nt, minb, pr, gt, rw, ep = _wsk_key(v)
        lines.append(f"  {{(WskFn)wsk::wsk_gemm<{nc},{ks},{kps},{s},{nt},{rw},{ep},{minb},{pr},{gt}>, {nc}, {ks}, {kps}, "
                     f"{s}, {nt}, {minb}, {pr}, {gt}, {rw}, {ep}, wsk::WCfg<{nc},{ks},{kps},{s},{nt},{rw},{ep}>::FIXED}},")
    return WSK_DEFINES + _WSK_CUDA.replace("@@WGRS@@", _wsk_gen_rs()).replace("@@WSK_VARIANTS@@", "\n".join(lines))


def _wsk_vid(key):
    return [_wsk_norm(v) for v in WSK_VARIANTS].index(_wsk_norm(key))


def _wsk_arm_local():
    """Shrink S and KPS only off Hopper, and only before _wsk_source hashes the CUDA."""
    global WSK_LOCAL_S, WSK_LOCAL_KPS
    if _mkw_cap() != 9:
        WSK_LOCAL_S = 3
        WSK_LOCAL_KPS = 1


def _wsk_build():
    if "ext" in _WSK:
        return _WSK["ext"]
    from torch.utils.cpp_extension import load_inline

    _wsk_arm_local()
    if _ms_os.environ.get("MOE_ARCH"):  # compile-only checks without touching the GPU
        major, minor = (int(c) for c in _ms_os.environ["MOE_ARCH"].split("."))
    else:
        major, minor = torch.cuda.get_device_capability()
    garch = f"{major}{minor}" + ("a" if major == 9 else "")   # wgmma needs sm_90a
    src = _wsk_source()
    h = _ms_hashlib.sha1((src + garch).encode()).hexdigest()[:12]
    saved_arch = _ms_os.environ.get("TORCH_CUDA_ARCH_LIST")
    _ms_os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    import tempfile
    bdir = _ms_os.path.join(tempfile.gettempdir(), f"moe_wsk_{h}")
    _ms_os.makedirs(bdir, exist_ok=True)
    t0 = time.time()
    try:
        ext = load_inline(
            name=f"moe_wsk_{h}", build_directory=bdir, cpp_sources="",
            cuda_sources=src + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n" + _WSK_PYBIND + "\n}\n",
            extra_cuda_cflags=["-O3", "-std=c++20", f"-gencode=arch=compute_{garch},code=sm_{garch}",
                               "--expt-relaxed-constexpr", "-lineinfo"],
            extra_cflags=["-O3"], verbose=False)
    finally:
        if saved_arch is None:
            _ms_os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            _ms_os.environ["TORCH_CUDA_ARCH_LIST"] = saved_arch
    _WSK["ext"] = ext
    _WSK["arch"] = garch
    print(f"[wsk] build {time.time() - t0:.1f}s sm_{garch} variants={len(WSK_VARIANTS)}", flush=True)
    return ext


def _wsk_repack(state, weights, names=("w13", "w2")):
    """Lossless permutation of mkw's copies (themselves permutations of the given NVFP4 bytes): codes
    [e][nrb][k64][512 B] and scales [e][nrb][k64][64 B] -> [e][tile = nrb / 4][k64][4 rb x 512 B codes | 4 rb x 64 B]
    (one 2304-B block per (64-row tile, k64), one bulk copy per consumer per stage)."""
    for name in names:
        q, s = state.get("kw_" + name + "_q"), state.get("kw_" + name + "_s")
        if q is None:   # mkw prepare did not run (or failed): build the mkw copy here
            qs, ss = [], []
            for e in range(0, LOCAL_EXPERTS):
                qe, se = _mkw_repack_one(weights[name][e], weights[name + "_sf"][e], name == "w13")
                qs.append(qe)
                ss.append(se)
            q, s = torch.stack(qs), torch.stack(ss)
            del qs, ss
        ne, nrb = q.shape[0], q.shape[1]
        assert nrb % 4 == 0
        qb = q.contiguous().view(torch.uint8).view(ne, nrb // 4, 4, 64, 512).permute(0, 1, 3, 2, 4)
        sb = s.contiguous().view(torch.uint8).view(ne, nrb // 4, 4, 64, 64).permute(0, 1, 3, 2, 4)
        state["ws_" + name] = torch.cat((qb.reshape(ne, nrb // 4, 64, 2048), sb.reshape(ne, nrb // 4, 64, 256)),
                                        dim=3).contiguous()
        state["ws_" + name + "_ntile"] = nrb // 4
    state["ws_ntile"] = state["ws_w13_ntile"]


def _wsk_grid(state, vi, bs):
    return _ms_num_sms() * max(1, state["ws_occ"][vi].get(bs, 1))


def _ws_fused1_core(x, ids, state, key, inter, y, lstart, lcount):
    vi = _wsk_vid(key)
    _WSK["ext"].wsk_fused(vi, _wsk_grid(state, vi, x.shape[0]), ids, state["ws_w13"], state["w13_gs"], x, inter,
                          state["ws_w2"], state["w2_gs"], y, lstart, lcount, state["ws_w13_ntile"],
                          state["ws_w2_ntile"], state["rdy"], int(WSK_SLOW), int(_WSK_TEST.get("k2nrbg", 0)))


def _ws_fused1(x, ids, topw, state, key, lstart, lcount):
    """One persistent wsk launch (gated 2) then the board combine (PDL, nrdy 32, lstart 0)."""
    bs = x.shape[0]
    inter = torch.empty((bs * 8, _ms_HD), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((bs * 8, _ms_HD), dtype=torch.float32, device=x.device)
    out = torch.empty((bs, _ms_HD), dtype=torch.bfloat16, device=x.device)
    _ws_fused1_core(x, ids, state, key, inter, y, lstart, lcount)
    _ms_EXT.combine(ids, topw, y, state["norm_w"], out, 0, LOCAL_EXPERTS, True, state["rdy"], 32)
    return out


def _wsk_run(xm, lids, tw, st, ent, after_k1):
    """Plain fused launch. after_k1, if a plan set one, runs after the core and before combine.
    An exception zeroes rdy when not capturing and is re-raised."""
    key = ent[1]
    try:
        if after_k1 is None:
            return _ws_fused1(xm, lids, tw, st, key, 0, LOCAL_EXPERTS)
        bs = xm.shape[0]
        inter = torch.empty((bs * 8, _ms_HD), dtype=torch.bfloat16, device=xm.device)
        y = torch.empty((bs * 8, _ms_HD), dtype=torch.float32, device=xm.device)
        out = torch.empty((bs, _ms_HD), dtype=torch.bfloat16, device=xm.device)
        _ws_fused1_core(xm, lids, st, key, inter, y, 0, LOCAL_EXPERTS)
        after_k1()
        _ms_EXT.combine(lids, tw, y, st["norm_w"], out, 0, LOCAL_EXPERTS, True, st["rdy"], 32)
        return out
    except Exception:
        if not torch.cuda.is_current_stream_capturing():
            try:
                st["rdy"].zero_()
            except Exception:
                pass
        raise


def _wsk_synth(bs, seed, dev, dist):
    """MoE _synth scores, then remote expert ids become -1. One -1 is forced when the draw has none."""
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((bs, _ms_HD), generator=g, device=dev).to(torch.bfloat16)
    scores = torch.rand((bs, N_EXPERTS), generator=g, device=dev)
    if dist == "normal":
        z = torch.randn((N_EXPERTS,), generator=g, device=dev)
        u = torch.rand((N_EXPERTS,), generator=g, device=dev).clamp(min=1e-12)
        scores = scores + 0.03 * z / (-u.log()).sqrt()
    else:
        scores = scores + torch.rand((N_EXPERTS,), generator=g, device=dev).pow(6) * 4
    r = scores.topk(TOP_K, dim=-1)
    ids = r.indices
    pairs = torch.bincount((ids // LOCAL_EXPERTS).flatten(), minlength=N_EXPERTS // LOCAL_EXPERTS)
    ids = (ids - LOCAL_EXPERTS * int(pairs.argmax())) % N_EXPERTS
    lids = torch.where(ids < LOCAL_EXPERTS, ids, torch.full_like(ids, -1)).to(torch.int32).contiguous()
    if int((lids < 0).sum()) == 0:
        lids = lids.clone()
        lids[0, 0] = -1
    tw = (r.values / r.values.sum(-1, keepdim=True)).float().contiguous()
    return x, lids, tw


def _wsk_selftest_bucket(state, b, ent, occ):
    """Eager vs the layer board path at lo / b / hi, then a graph replay at b. Failure leaves b off."""
    dev = state["norm_w"].device
    key = ent[1]
    vi = _wsk_vid(key)
    if _wsk_norm(key)[7] != 2:
        raise RuntimeError("F key must be a fused variant (gated 2)")
    lo = max(1, int(b / 1.42) + 1) if b > 1 else 1
    hi = min(int(b * 1.41), _WSK_HI_CAP)
    mx = max((bb for bb in occ[vi] if bb <= _WSK_HI_CAP), default=0)
    if mx < hi:
        raise RuntimeError(f"not runnable above bs {mx} (need {hi})")
    worst = 0.0
    sizes = sorted({lo, min(max(lo, b), hi), hi})
    cases = [(sizes[0], "normal"), (sizes[len(sizes) // 2], "skewed"), (sizes[-1], "normal")]
    for bs, dist in cases:
        x, lids, tw = _wsk_synth(bs, 4343 + bs, dev, dist)
        if int((lids < 0).sum()) == 0:
            raise RuntimeError(f"self-test bs {bs} has no remote id")
        state["rdy"].zero_()
        ref = _ms_fused2(x, lids, tw, state, _ms_pick(state, bs), 0, LOCAL_EXPERTS)
        torch.cuda.synchronize()
        if int(state["rdy"].abs().sum()) != 0:
            raise RuntimeError(f"board path left rdy nonzero at bs {bs}")
        got = _ws_fused1(x, lids, tw, state, key, 0, LOCAL_EXPERTS)
        torch.cuda.synchronize()
        err = _rel(got, ref)
        if int(state["rdy"].abs().sum()) != 0 or not (err < 1e-2) or not bool(torch.isfinite(got).all()):
            raise RuntimeError(f"self-test bs {bs} {dist}: rel {err:.3e} rdy {int(state['rdy'].abs().sum())}")
        worst = max(worst, err)
    x, lids, tw = _wsk_synth(b, 778 + b, dev, "normal")
    state["rdy"].zero_()

    def run():
        return _ws_fused1(x, lids, tw, state, key, 0, LOCAL_EXPERTS)

    eager = run().float()
    torch.cuda.synchronize()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        run()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = run()
    graph.replay()
    graph.replay()
    torch.cuda.synchronize()
    err = _rel(replay, eager)
    if not err < 1e-3 or int(state["rdy"].abs().sum()) != 0:
        raise RuntimeError(f"graph replay bs {b}: rel {err:.3e} rdy {int(state['rdy'].abs().sum())}")
    del graph
    return worst, mx


def _wsk_install_plan(state, b):
    plan = state["plans"][b]
    plan["wsk"] = 1
    plan["mkw"] = 0
    plan["k1pdl"] = 0
    plan["pfw2"] = 0
    plan["pfu"] = 0


def _wsk_drop_bucket(state, b):
    st = state["ms"]
    for key in ("ws", "ws_min", "ws_mx"):
        bucket = st.get(key)
        if isinstance(bucket, dict):
            bucket.pop(b, None)
    plan = state["plans"].get(b)
    if plan is not None:
        plan["wsk"] = 0


def _wsk_prepare(state, weights):
    """Build, repack, self-test. A failed bucket stays off. Returns True when the build finished, else None.
    T256 is installed on a passing self-test (judge e197b550 already measured F against FC). T128 waits for the A/B."""
    st = state["ms"]
    t0 = time.time()
    st["ws"] = {}
    st["ws_min"] = {}
    st["ws_mx"] = {}
    try:
        ext = _wsk_build()
        dev = weights["w13"].device
        smax = int(getattr(torch.cuda.get_device_properties(dev), "shared_memory_per_block_optin", 227 * 1024))
        occ = {}
        info = []
        for vi in range(ext.wsk_num_variants()):
            need = ext.wsk_smem(vi, _WSK_HI_CAP)
            ok = ext.wsk_set_max_smem(vi, min(need, smax))
            occ[vi] = {}
            if ok:
                for bs in range(1, _WSK_HI_CAP + 1):
                    if ext.wsk_smem(vi, bs) <= smax:
                        o = int(ext.wsk_occupancy(vi, bs))
                        if o <= 0:
                            break
                        occ[vi][bs] = o
                    else:
                        break
            vi_info = ext.wsk_variant_info(vi)
            info.append(f"#{vi}{tuple(WSK_VARIANTS[vi])}:{vi_info[6]}r{vi_info[7]}L/"
                        f"{ext.wsk_smem(vi, 32) // 1024}KB@32/occ{occ[vi].get(32, 0)}")
        st["ws_occ"] = occ
        print("[wsk] " + " ".join(info), flush=True)
        _wsk_repack(st, weights)
        torch.cuda.synchronize()
        print(f"[wsk] repack {time.time() - t0:.1f}s", flush=True)
        worst = 0.0
        for b, ent in sorted(WS_TABLE.items()):
            try:
                err, mx = _wsk_selftest_bucket(st, b, ent, occ)
                worst = max(worst, err)
                st["ws"][b] = ent
                st["ws_min"][b] = WS_MIN[b]
                st["ws_mx"][b] = mx
                if b == 256:
                    _wsk_install_plan(state, 256)
                    print("[wsk] T256 installed on self-test; judge e197b550 bs256 268.1 us vs FC 300.4 "
                          "(no second mkw compile)", flush=True)
            except Exception as e:  # noqa: BLE001
                torch.cuda.synchronize()
                st["rdy"].zero_()
                print(f"[wsk] bucket {b} keeps the layer path ({type(e).__name__}: {str(e)[:200]})", flush=True)
        print(f"[wsk] prepare {time.time() - t0:.1f}s buckets {sorted(st['ws'])} worst rel {worst:.2e}", flush=True)
        return True
    except Exception as e:  # noqa: BLE001
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        if st.get("rdy") is not None:
            try:
                st["rdy"].zero_()
            except Exception:
                pass
        st["ws"] = {}
        st["ws_min"] = {}
        st["ws_mx"] = {}
        print(f"[wsk] unavailable ({type(e).__name__}): {str(e)[:400]}", flush=True)
        return None


def _o12_room():
    """True when the T128 A/B plus the still-reserved a9 / warm work plus cz still ends by the deadline."""
    f = _bfactor()
    ab = f * O12_AB_EST
    res, mand = _breserve()
    cz = f * (PREP_EST_S["cz"] + len(BUCKETS) * _best("warm"))
    end = _bt() + ab + res + cz
    ok = end <= PREP_DEADLINE_S
    print(f"[o12] T128 A/B room at {_bt():.1f}s: +{ab:.1f} +{res:.1f} reserve ({'+'.join(mand) or '-'}) "
          f"+ cz {cz:.1f} -> {end:.1f} <= {PREP_DEADLINE_S:.0f}: {'RUN' if ok else 'SKIP'}", flush=True)
    return ok


def _o12_pair(state, data, base_plan, cand_plan, tag):
    """(ratio cand/base, out rel, stream rel) or None when the layer numerics fail. Prints [o12]."""
    ms = state.get("ms") or {}
    rdy = ms.get("rdy")
    if rdy is not None:
        rdy.zero_()
        torch.cuda.synchronize()
    ref = _snapshot(data, state, base_plan)
    if rdy is not None and int(rdy.abs().sum()) != 0:
        print(f"[o12] {tag}: base left rdy {int(rdy.abs().sum())}", flush=True)
        return None
    try:
        snap = _snapshot(data, state, cand_plan)
    except Exception as e:  # noqa: BLE001
        print(f"[o12] {tag}: ERR {type(e).__name__}: {str(e)[:140]}", flush=True)
        torch.cuda.synchronize()
        if rdy is not None:
            rdy.zero_()
        return None
    if rdy is not None and int(rdy.abs().sum()) != 0:
        print(f"[o12] {tag}: cand left rdy {int(rdy.abs().sum())}", flush=True)
        rdy.zero_()
        return None
    ok, _conclusive, msg = _agree(snap, ref)
    same = (snap[2].sort(-1).values == ref[2].sort(-1).values).all(-1)
    e_o = _rel(snap[0][same], ref[0][same]) if bool(same.any()) else 1.0
    e_s = _rel(snap[1][same], ref[1][same]) if bool(same.any()) else 1.0
    if not (ok and e_o < 1e-2 and e_s < 1e-2 and bool(same.any())):
        print(f"[o12] {tag}: BAD {msg} out {e_o:.2e} st {e_s:.2e}", flush=True)
        return None
    try:
        graphs = _o11b_graphs(state, data, (("base", base_plan), ("cand", cand_plan)))
    except Exception as e:  # noqa: BLE001
        print(f"[o12] {tag}: GRAPH {type(e).__name__}: {str(e)[:140]}", flush=True)
        torch.cuda.synchronize()
        if rdy is not None:
            rdy.zero_()
        return None
    dev = data["stream"].device
    flush = torch.empty(256 * 2**20 // 4, dtype=torch.float32, device=dev)
    ts = {"base": [], "cand": []}
    for r in range(O12_ROUNDS):
        order = ("base", "cand") if r % 2 == 0 else ("cand", "base")
        for name in order:
            ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(O12_REPS)]
            for a, b in ev:
                flush.sum()
                a.record()
                graphs[name].replay()
                b.record()
            torch.cuda.synchronize()
            v = sorted(a.elapsed_time(b) * 1e3 for a, b in ev)
            ts[name].append(v[len(v) // 2])
    graphs["cand"].replay()
    torch.cuda.synchronize()
    if rdy is not None and int(rdy.abs().sum()) != 0:
        print(f"[o12] {tag}: replay left rdy {int(rdy.abs().sum())}", flush=True)
        rdy.zero_()
        del graphs
        return None
    ratios = [c / b for b, c in zip(ts["base"], ts["cand"])]
    ratio = statistics.median(ratios)
    print(f"[o12] RATIO {tag} {ratio:.4f} base {statistics.median(ts['base']):.1f} "
          f"cand {statistics.median(ts['cand']):.1f} out {e_o:.2e} st {e_s:.2e}", flush=True)
    del graphs
    return ratio


def _o12_lab(state):
    """T128 only. Adopt when both scored layers replay at cand/base <= O12_BAR. The base plan is the board path."""
    st = state["ms"]
    if 128 not in st.get("ws", {}):
        return
    dev = state["qkv_gate"].device
    base = dict(state["plans"][128])
    base["wsk"] = 0
    cand = dict(base)
    cand["wsk"] = 1
    cand["mkw"] = 0
    cand["k1pdl"] = 0
    cand["pfw2"] = 0
    cand["pfu"] = 0
    batch, q_len = SWEEP_SHAPES[128]
    ratios = {}
    for layer, bit in (("sliding", "s"), ("full", "f")):
        ltag = f"T128{bit}"
        try:
            data = _synthetic_input(batch, q_len, 80000, layer, dev, seed=2200 + (bit == "f"))
            print(f"[o12] {ltag}: B{batch} L{q_len} {layer}", flush=True)
            ratios[bit] = _o12_pair(state, data, dict(base), dict(cand), ltag)
        except Exception as e:  # noqa: BLE001
            print(f"[o12] {ltag}: ERR {type(e).__name__}: {str(e)[:160]}", flush=True)
            torch.cuda.synchronize()
            if st.get("rdy") is not None:
                st["rdy"].zero_()
            ratios[bit] = None
        torch.cuda.empty_cache()
    take = (ratios.get("s") is not None and ratios.get("f") is not None
            and ratios["s"] <= O12_BAR and ratios["f"] <= O12_BAR)
    if take:
        _wsk_install_plan(state, 128)
        print(f"[o12] ADOPT T128 s {ratios['s']:.4f} f {ratios['f']:.4f}", flush=True)
    else:
        _wsk_drop_bucket(state, 128)
        print(f"[o12] REJECT T128 s {ratios.get('s')} f {ratios.get('f')}", flush=True)


def _wsk_maybe(state, weights):
    """Admit wsk in place of mkw. Bucket 256 failing, or a skipped admit, falls through to _mkw_maybe."""
    st = state.get("ms")
    if st is None or not st.get("sf_fast") or "rdy" not in st or "w13_gs" not in st:
        print("[wsk] off (MS setup did not produce a fused path)", flush=True)
        _mkw_maybe(state, weights)
        return
    if not _admit("wsk"):
        print("[wsk] skipped (prepare budget); mkw admission next", flush=True)
        _mkw_maybe(state, weights)
        return
    _timed("wsk", _wsk_prepare, state, weights)
    installed256 = 256 in (st.get("ws") or {}) and state["plans"].get(256, {}).get("wsk")
    if not installed256:
        _mkw_maybe(state, weights)
    if 128 not in (st.get("ws") or {}):
        return
    if "wsk128" in O12_ADOPT:
        _wsk_install_plan(state, 128)
        print("[o12] T128 installed from O12_ADOPT", flush=True)
        return
    if not O12_LAB or _ms_os.environ.get("O12_SKIP_LAB") == "1":
        _wsk_drop_bucket(state, 128)
        print("[o12] T128 A/B skipped; bucket 128 stays on the layer path", flush=True)
        return
    if not _o12_room():
        _wsk_drop_bucket(state, 128)
        print("[o12] T128 left off so cz still fits the prepare deadline", flush=True)
        return
    try:
        _o12_lab(state)
    except Exception as e:  # noqa: BLE001
        print(f"[o12] lab failed: {type(e).__name__}: {e}", flush=True)
        torch.cuda.synchronize()
        if st.get("rdy") is not None:
            st["rdy"].zero_()
        _wsk_drop_bucket(state, 128)
