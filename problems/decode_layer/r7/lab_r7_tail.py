

# ============================================================================ LAB r7 (prepare only; information only)
# kernel_fn and every table/plan stay exactly the board file's (cand_r4c_frozen.py). After the board prepare() returns,
# prepare() additionally runs two measurements and prints compact tables, then restores everything it touched:
#  (1) LAB-CT: the chain-tax microbenchmark (h200/candidates/decode_layer/lab/chain_tax.py, unchanged kernels): the
#      d1-sliding weight chain (qkv -> attn -> o -> pooler -> 2 experts W13 -> W2 -> unpooler slice, 187 MB) as
#      plain kernels / PDL / PDL + 32 / 64 KB weight pre-staging before griddepcontrol.wait / one persistent kernel,
#      plus every stage alone (sum_iso). Graph replay, 512 MB flush before every replay, tiny-graph time subtracted.
#  (2) LAB-MOE: the MoE track's r14_fm kernels (problems/moe_w4a16/cand_r14_fm.py, names prefixed _mt_, built only
#      for the buckets' table variants) vs the layer's r8 MoE (_ms_), at T 1/8/16/32/128/256:
#      moe-only: the MoE stage on the layer's own (xm, local ids, weights) captured from a synthetic layer call;
#      layer:    the whole layer (sliding, ctx LAB_CTX) with _ms_moe swapped for the r14 adapter during the lab only
#                (k1pdl as the plan says, and with K1's PDL launch off), checked against the r8 layer (_agree).
LAB_R7 = True
LAB_R7_GUARD_S = 245.0  # lab work stops this many seconds into prepare (prepare limit 300 s)
LAB_CTX = 80000
LAB_REPS = 21
LAB_ROUNDS = 3
LAB_BUCKETS = (1, 8, 16, 32, 128, 256)
LAB_MT_GENERIC = True  # also build r14's generic-scale variants (only used when the scales are not "fast")
LAB_PARTS = ("chain-tax", "moe")  # check 78cb3f9e ran both (moe skipped by the guard); cand_r7_lab_moe.py: ("moe",)


def _lab_left():
    return LAB_R7_GUARD_S - (time.time() - _PREP_T0[0])


def _lab_ct_build():
    from torch.utils.cpp_extension import load_inline
    maj, mnr = torch.cuda.get_device_capability()
    arch = f"{maj}{mnr}" + ("a" if maj >= 9 else "")
    t0 = time.time()
    tag = _ms_hashlib.md5((_CT_CUDA_SRC + _CT_CPP_SRC).encode()).hexdigest()[:10]
    import tempfile
    bdir = _ms_os.path.join(tempfile.gettempdir(), f"okc_lab_ct_{arch}_{tag}")
    _ms_os.makedirs(bdir, exist_ok=True)
    mod = load_inline(name=f"okc_lab_ct_{arch}", cpp_sources=_CT_CPP_SRC, cuda_sources=_CT_CUDA_SRC,
                      functions=["chain", "mega_ctas_per_sm"], build_directory=bdir,
                      extra_cuda_cflags=["-O3", "--use_fast_math", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
                      verbose=False)
    print(f"[lab-ct] build {time.time() - t0:.1f}s (sm_{arch})", flush=True)
    return mod


def _lab_graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def _lab_time_graphs(graphs, flush, reps):
    """Median event time (us) per graph; graphs interleaved per repetition, order alternating; cold L2 each replay."""
    keys = list(graphs)
    times = {k: [] for k in keys}
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for r in range(reps + 2):
        for k in (keys if r % 2 == 0 else keys[::-1]):
            flush.sum()
            ev0.record()
            graphs[k].replay()
            ev1.record()
            ev1.synchronize()
            if r >= 2:
                times[k].append(ev0.elapsed_time(ev1) * 1e3)
    return {k: statistics.median(v) for k, v in times.items()}


def _lab_chain_tax(flush):
    mod = _lab_ct_build()
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(1234)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    pres, mega_pre = [32 * 1024, 64 * 1024], 64 * 1024
    per_sm = int(mod.mega_ctas_per_sm(mega_pre))
    G = min(2, per_sm) * sms
    W, Y, grids, nbytes = [], [], [], 0
    for name, n, k, gk in _CT_STAGES:
        W.append(torch.randn((n, k), generator=gen, device=dev).to(torch.bfloat16))
        Y.append(torch.empty(n, dtype=torch.bfloat16, device=dev))
        grids.append(G if gk == "G" else int(gk))
        nbytes += n * k * 2
    x0 = torch.randn(8192, generator=gen, device=dev).to(torch.bfloat16)
    bar = torch.zeros(1, dtype=torch.int32, device=dev)
    tiny = torch.zeros(1, device=dev)

    def run(mode, pre=0, idx=None):
        ws = W if idx is None else [W[idx]]
        ys = Y if idx is None else [Y[idx]]
        gs = grids if idx is None else [grids[idx]]
        xin = x0 if idx is None or idx == 0 else Y[idx - 1]
        mod.chain(ws, ys, xin, gs, mode, pre, bar, G)

    variants = {"plain": lambda: run(0), "pdl": lambda: run(1)}
    for p in pres:
        variants[f"pre{p // 1024}"] = (lambda p=p: run(2, p))
    variants["mega"] = lambda: run(3, mega_pre)
    # correctness: every variant's seven stage outputs bitwise equal to plain's; last stage vs a torch FP32 chain
    ref, xin = [], x0.float()
    for w in W:
        k = w.shape[1]
        xx = xin.repeat((k + xin.numel() - 1) // xin.numel())[:k]
        y = ((w.float() @ xx) * (1.0 / k ** 0.5)).to(torch.bfloat16)
        ref.append(y)
        xin = y.float()
    outs, ok = {}, True
    for vname, fn in variants.items():
        for y in Y:
            y.fill_(float("nan"))
        fn()
        torch.cuda.synchronize()
        outs[vname] = [y.clone() for y in Y]
    chk = []
    for vname, ys in outs.items():
        same = all(torch.equal(u.view(torch.int16), v.view(torch.int16)) for u, v in zip(ys, outs["plain"]))
        err = float((ys[-1].float() - ref[-1].float()).norm() / ref[-1].float().norm().clamp_min(1e-30))
        good = same and bool(torch.isfinite(ys[-1]).all()) and err < 1e-2
        ok = ok and good
        chk.append(f"{vname}:{'ok' if good else 'BAD'}({err:.0e})")
    graphs = {v: _lab_graph(fn) for v, fn in variants.items()}
    for i in range(len(_CT_STAGES)):
        graphs[f"iso_{_CT_STAGES[i][0]}"] = _lab_graph(lambda i=i: run(0, 0, i))
    graphs["_tiny"] = _lab_graph(lambda: tiny.add_(1.0))
    med = _lab_time_graphs(graphs, flush, 30)
    base = med.pop("_tiny")
    net = {k: max(0.0, v - base) for k, v in med.items()}
    sum_iso = sum(v for k, v in net.items() if k.startswith("iso_"))
    best_pre = min(net[f"pre{p // 1024}"] for p in pres)
    d = best_pre - net["pdl"]
    h3 = "CONFIRM" if d <= -6 else ("REFUTE" if d > -2 else "UNCLEAR")
    mega = net["mega"]
    h7 = ("BUILD" if mega <= 60 and best_pre - mega >= 10 else
          "REFUTE" if mega >= 70 or abs(best_pre - mega) < 5 else "UNCLEAR")
    print(f"LAB-CT check {' '.join(chk)} | G={G} ({per_sm}/SM at 64 KB) | {nbytes / 1e6:.1f} MB, ideal@4.3TB/s "
          f"{nbytes / 4.3e12 * 1e6:.1f} us, tiny graph {base:.2f} us subtracted", flush=True)
    print("LAB-CT us  " + " ".join(f"{k}={net[k]:.2f}" for k in variants) + f" | sum_iso={sum_iso:.2f} "
          f"tax(plain-iso)={net['plain'] - sum_iso:.2f} pdl_saving={net['plain'] - net['pdl']:.2f} "
          f"pre_gain={net['pdl'] - best_pre:.2f} mega_gain(best_pre-mega)={best_pre - mega:.2f} | H3 {h3} H7 {h7}",
          flush=True)
    print("LAB-CT iso " + " ".join(f"{k[4:]}={v:.2f}" for k, v in net.items() if k.startswith("iso_")), flush=True)
    del graphs, W, Y


def _mt_setup(weights):
    """r14_fm kernels for the lab buckets' table variants, this GPU's 32 experts repacked (r14 _repack)."""
    dev = weights["w13"].device
    t0 = time.time()
    need = set()
    for b, ent in _mt_DEFAULTS.items():
        if b not in LAB_BUCKETS:
            continue
        k1, c1, k2, c2 = ent[:4]
        for k, g in ((k1, 1), (k2, 0)):
            need.add((k[0], k[1], k[2], k[3], k[4], g, k[6], 0, k[5]))
    need.add((8, 4, 1, 1, 1, 1, 3, 0, 0))                    # fallback3 K1
    need.add((8, 4, 1, 1, 1 + 256 * _mt_XLD2, 0, 3, 0, 0))   # fallback3 K2
    if LAB_MT_GENERIC:
        need.add((8, 2, 1, 2, 2, 1, 2, 1, 0))                    # generic-scale K1
        need.add((8, 2, 1, 2, 2 + 256 * _mt_XLD2, 0, 2, 1, 0))   # generic-scale K2
    missing = need - set(_mt_VARIANTS)
    _mt_VARIANTS[:] = [v for v in _mt_VARIANTS if v in need] + sorted(missing)
    _mt_MVARIANTS[:] = []
    _mt_build_ext()
    _mt_num_sms()
    _mt_init_occupancy()
    wd = {k: weights[k] for k in ("w13", "w13_sf", "w13_gs", "w2", "w2_sf", "w2_gs")}
    st = {"norm_w": weights["post_expert_norm"].to(torch.bfloat16).contiguous(),
          "zrow": torch.zeros(D_EXPERT, dtype=torch.bfloat16, device=dev)}
    st.update(_mt_repack(wd, 0, LOCAL_EXPERTS))
    if not st["sf_fast"] and not LAB_MT_GENERIC:
        raise RuntimeError("scales need the generic-scale variants (LAB_MT_GENERIC off)")
    st["sfgen_ids"] = ((_mt_vid(8, 2, 1, 2, 2, 1, 1, 0), _mt_vid(8, 2, 1, 2, 2 + 256 * _mt_XLD2, 0, 1, 0))
                       if LAB_MT_GENERIC else None)
    st["fallback3"] = (_mt_vid(8, 4, 1, 1, 1, 1, 0, 0, 3), 3, _mt_vid(8, 4, 1, 1, 1 + 256 * _mt_XLD2, 0, 0, 0, 3), 3,
                       1) + _mt_KNOBS0

    def _entry(k1, c1, k2, c2, pdl, *kn):
        kn = tuple(kn) + _mt_KNOBS0[len(kn):]
        return (_mt_vid(*k1[:5], 1, 0, *k1[5:]), c1, _mt_vid(*k2[:5], 0, 0, *k2[5:]), c2, pdl) + kn[:_mt_NKN]

    st["table"] = {b: _entry(*v) for b, v in _mt_DEFAULTS.items() if b in LAB_BUCKETS}
    torch.cuda.synchronize()
    print(f"[lab-mt] r14 ready in {time.time() - t0:.1f}s, {len(_mt_VARIANTS)} variants, sf_fast={st['sf_fast']}",
          flush=True)
    return st


def _mt_moe_fn(st14, pdl_k1):
    """An _ms_moe stand-in running the r14 kernels (pdl_k1: None = as the plan says, False = K1 not PDL-launched)."""
    def moe(xm, lids, tw, st, after_k1=None, choice=None, k1pdl=False):
        bs = xm.shape[0]
        b = min(LAB_BUCKETS, key=lambda c: (abs(math.log(c) - math.log(max(bs, 1))), c))
        v1, c1, v2, c2, pdl = st14["table"][b][:5]
        x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, fz = _mt_knobs(st14["table"][b])
        if not st14["sf_fast"]:
            v1, v2 = st14["sfgen_ids"]
        if not (_mt_smem_ok(v1, bs) and _mt_smem_ok(v2, bs)):
            v1, c1, v2, c2 = st14["fallback3"][:4]
        inter = torch.empty((bs * 8, _mt_HD), dtype=torch.bfloat16, device=xm.device)
        y = torch.empty((bs * 8, _mt_HD), dtype=torch.float32, device=xm.device)
        out = torch.empty((bs, _mt_HD), dtype=torch.bfloat16, device=xm.device)
        kp = bool(k1pdl) if pdl_k1 is None else bool(pdl_k1)
        _mt_gemm1(st14, v1, _mt_grid(v1, bs, c1), lids, xm, inter, 0, LOCAL_EXPERTS, kp, x1, pf1, pm, ev1, w2kb, w2when)
        if after_k1 is not None:
            after_k1()
        _mt_gemm2(st14, v2, _mt_grid(v2, bs, c2), lids, inter, y, 0, LOCAL_EXPERTS, bool(pdl), x2, pf2, pm, ev2)
        _mt_EXT.combine(lids, tw, y, st14["norm_w"], out, 0, LOCAL_EXPERTS, bool(pdl))
        return out
    return moe


def _lab_moe(state, weights, flush):
    global _ms_moe
    st14 = _mt_setup(weights)
    dev = state["qkv_gate"].device
    ms_orig = _ms_moe
    try:
        for b in LAB_BUCKETS:
            if _lab_left() < 12:
                print(f"LAB-MOE budget hit before T{b}", flush=True)
                break
            batch, q_len = SWEEP_SHAPES[b]
            plan = state["plans"][b]
            if plan.get("moe", "ms") != "ms" or state.get("ms") is None:
                print(f"LAB-MOE T{b}: plan does not use the MS MoE ({plan.get('moe')}); skipped", flush=True)
                continue
            data = _synthetic_input(batch, q_len, LAB_CTX, "sliding", dev, seed=700 + b)
            # the layer's own MoE inputs at this T (captured from one r8 layer call)
            cap = {}

            def grab(xm, lids, tw, st, after_k1=None, choice=None, k1pdl=False):
                cap.update(xm=xm.clone(), lids=lids.clone(), tw=tw.clone(), choice=choice, k1pdl=k1pdl)
                return ms_orig(xm, lids, tw, st, after_k1, choice, k1pdl)

            _ms_moe = grab
            try:
                _layer(data, state, plan)
                torch.cuda.synchronize()
            finally:
                _ms_moe = ms_orig
            xm, lids, tw = cap["xm"], cap["lids"], cap["tw"]
            m14 = _mt_moe_fn(st14, False)
            o8 = ms_orig(xm, lids, tw, state["ms"], None, cap["choice"], False)
            o14 = m14(xm, lids, tw, None)
            torch.cuda.synchronize()
            e_moe = float((o14.float() - o8.float()).norm() / o8.float().norm().clamp_min(1e-30))
            nloc = int((lids >= 0).sum())
            g = {"r8": _lab_graph(lambda: ms_orig(xm, lids, tw, state["ms"], None, cap["choice"], False)),
                 "r14": _lab_graph(lambda: m14(xm, lids, tw, None))}
            tm = _lab_time_graphs(g, flush, LAB_REPS * 2)
            del g
            # whole layer: r8 (board) vs r14 (k1pdl as planned) vs r14 with K1 not PDL-launched
            ref = _snapshot(data, state, plan)
            lay, chk = {}, []
            for name, fn in (("r8", None), ("r14", _mt_moe_fn(st14, None)), ("r14np", _mt_moe_fn(st14, False))):
                if fn is not None:
                    _ms_moe = fn
                try:
                    if fn is not None:
                        snap = _snapshot(data, state, plan)
                        ok, concl, msg = _agree(snap, ref)
                        chk.append(f"{name}:{'ok' if ok else 'BAD'}{'' if concl else '?'}({msg})")
                        if not ok:
                            continue
                    lay[name] = _lab_graph(lambda: _layer(data, state, plan))
                finally:
                    _ms_moe = ms_orig
            rounds = {k: [] for k in lay}
            for _ in range(LAB_ROUNDS):
                t = _lab_time_graphs(lay, flush, LAB_REPS)
                for k, v in t.items():
                    rounds[k].append(v)
            med = {k: statistics.median(v) for k, v in rounds.items()}
            del lay, ref, data
            torch.cuda.empty_cache()
            print(f"LAB-MOE T{b} (k1pdl={int(bool(cap['k1pdl']))}, {nloc} local slots): moe-only r8 {tm['r8']:.1f} "
                  f"r14 {tm['r14']:.1f} d {tm['r14'] - tm['r8']:+.1f} us (rel {e_moe:.1e}) | layer-s "
                  + " ".join(f"{k} {v:.1f}({min(rounds[k]):.1f}-{max(rounds[k]):.1f})" for k, v in med.items())
                  + (f" d14 {med['r14'] - med['r8']:+.1f}" if "r14" in med and "r8" in med else "")
                  + (f" d14np {med['r14np'] - med['r8']:+.1f}" if "r14np" in med and "r8" in med else "")
                  + " | " + " ".join(chk), flush=True)
    finally:
        _ms_moe = ms_orig
        del st14


_prepare_board = prepare


def prepare(weights):
    state = _prepare_board(weights)
    if not LAB_R7 or torch.cuda.get_device_capability()[0] < 9:
        return state
    plans0 = {b: dict(p) for b, p in state["plans"].items()}
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=state["qkv_gate"].device)
    print(f"[lab] start at {time.time() - _PREP_T0[0]:.1f}s of prepare", flush=True)
    for name, need, fn in (("chain-tax", 35, lambda: _lab_chain_tax(flush)),
                           ("moe", 75, lambda: _lab_moe(state, weights, flush))):
        if name not in LAB_PARTS:
            continue
        if _lab_left() < need:  # each part needs its build + measurements inside the guard
            print(f"[lab] {name} skipped: prepare budget ({time.time() - _PREP_T0[0]:.1f}s used)", flush=True)
            continue
        t0 = time.time()
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            print(f"[lab] {name} FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
        torch.cuda.synchronize()
        print(f"[lab] {name} {time.time() - t0:.1f}s", flush=True)
    del flush
    state.pop("dbg", None)
    state["plans"] = plans0
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    print(f"[lab] done at {time.time() - _PREP_T0[0]:.1f}s of prepare", flush=True)
    return state
