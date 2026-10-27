

# ============================================================================ LAB o8-cz (prepare only; information only)
# kernel_fn and every table/plan stay exactly the frozen file's. After the board prepare() returns, prepare() measures
# the bf16_proj track's lossless 12-bit compressed projections (dev/cz7/cand_cz7_f3.py "lskc": BF16 weights split into
# an exact low-byte plane + a 4-bit sign/exponent-window code, decoded exactly in registers; out-of-window weights
# listed per (row tile, K split) with their own BF16 bits and patched exactly in the epilogue) IN-LAYER at T 1/8/16/32,
# sliding + full layer, graph replay with cold L2, against the frozen plans:
#   base | cz_pool (pooler compressed) | cz_pu (pooler + unpooler where cz7 has an entry) | cz_all (+ qkv; lskc has
#   no PDL, so this also loses qkv's PDL mode 2)
# using cz7's frozen F3 table configs. Every compressed config is checked on device first (vs an FP32 matmul, probe
# rows exact, single-nonzero rows on exception columns bit-exact) and every variant's layer output against the base
# (_agree). Then every plan / state change is undone (the packed planes are freed). MEASURE ONLY: not a submit path.
LAB_CZ = True
LAB_CZ_GUARD_S = 262.0
LAB_CZ_BUCKETS = (1, 16, 8, 32)
LAB_CZ_LAYERS = ("sliding", "full")
LAB_CZ_REPS = 21
LAB_CZ_ROUNDS = 3
_CZ = {"mod": None}


def _cz_left():
    return LAB_CZ_GUARD_S - (time.time() - _PREP_T0[0])


def _cz_build():
    if _CZ["mod"] is not None:
        return _CZ["mod"]
    import tempfile
    from torch.utils.cpp_extension import load_inline
    t0 = time.time()
    cc = torch.cuda.get_device_capability()
    arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] >= 9 else "")
    tag = _ms_hashlib.md5((_CZ_SRC + _CZ_CPP).encode()).hexdigest()[:10]
    bdir = _ms_os.path.join(tempfile.gettempdir(), f"okc_lab_cz_{arch}_{tag}")
    _ms_os.makedirs(bdir, exist_ok=True)
    _CZ["mod"] = load_inline(f"okc_lab_cz_{arch}", _CZ_CPP, cuda_sources=_CZ_SRC,
                             functions=["lskc_launch", "lskc_occupancy"],
                             extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
                             build_directory=bdir, verbose=False)
    print(f"[lab-cz] build {time.time() - t0:.1f}s (sm_{arch}, {len(CZ_LSKC_VARS)} variants)", flush=True)
    return _CZ["mod"]


def _cz_geom_ok(lc, m, n, cfg):
    var, s, ev, mins = cfg
    nb, rbw, d = CZ_LSKC_VARS[var]
    if not (m <= LSK_MAX_ROWS * nb * 8 and n % (rbw * 16) == 0 and lc["k"] % 64 == 0 and 1 <= s <= min(8, lc["k"] // 64)):
        return "shape"
    ex = _cz_exc(lc, rbw * 16, s)
    if ex is None:
        return "cap"
    mod = _cz_build()
    rows = -(-m // (nb * 8))
    if s > 1:
        if LAB_CZ_CORES and mod.lskc_occupancy(var, s, mins, ex[2]) < rows * n // (rbw * 16):
            return "clusters not co-resident"
    elif mod.lskc_occupancy(var, 1, mins, ex[2]) < 1:
        return "occupancy"
    return ""


def _cz_run(cfg, x, lc, n):
    var, s, ev, mins = cfg
    m, k = x.shape
    nb, rbw, d = CZ_LSKC_VARS[var]
    ent, off, cap = lc["exc"][(rbw * 16, s)]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    err = _CZ["mod"].lskc_launch(var, lc["planes"].data_ptr(), x.data_ptr(), out.data_ptr(), m, n, k, s, ev, mins,
                                 ent.data_ptr(), off.data_ptr(), cap, lc["q4"], lc["neg_wa"],
                                 torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"lskc_launch {cfg} m={m} n={n}: cuda error {err}")
    return out


def _cz_check(lc, w, m, n, cfg, gen):
    """'' if cfg computes x @ w[:n].T right here (cz7's _lskc_check, against an FP32 matmul)."""
    k = w.shape[1]
    dev = w.device
    x = (torch.randn((m, k), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
    out = _cz_run(cfg, x, lc, n)
    ref = x.double() @ w[:n].double().T
    err = float((out.double() - ref).norm() / ref.norm())
    if not err < 5e-3 or not bool(torch.isfinite(out).all()):
        return f"err {err:.1e}"
    rows, cols = lc["rows"], lc["cols"]
    sel = cols[rows < n]
    if sel.numel():
        pick = sel[torch.randperm(sel.numel(), generator=torch.Generator(device="cpu").manual_seed(m),
                                  device="cpu").to(dev)[:m]]
        xp = torch.zeros((m, k), device=dev, dtype=torch.bfloat16)
        rr = torch.arange(m, device=dev) % pick.numel()
        xp[torch.arange(m, device=dev), pick[rr]] = 8.0
        o2 = _cz_run(cfg, xp, lc, n)
        want = (8.0 * w[:n, pick[rr]].float().T).to(torch.bfloat16)
        if not torch.equal(o2, want):
            return "exception probes not exact"
    torch.cuda.synchronize()
    return f"ok({err:.1e})"


_gemm_board = _gemm


def _gemm_lab(x, w, choice, state, pdl, pf=0, bnd=None, mom=None):
    """The layer's _gemm plus "lskc" choices (swapped in as the module's _gemm during the lab only)."""
    if choice[0] == "lskc":
        lc = state.get("cz_lc", {}).get(w.data_ptr())
        if lc is not None and bnd is None and mom is None and _lsk_x_ok(x) and w.shape[1] == lc["k"]:
            return _cz_run(choice[1], x, lc, w.shape[0])
        choice = choice[2]
    return _gemm_board(x, w, choice, state, pdl, pf, bnd, mom)


def _lab_cz(state, weights, flush):
    global _gemm
    _gemm = _gemm_lab
    try:
        _lab_cz_body(state, weights, flush)
    finally:
        _gemm = _gemm_board


def _lab_cz_body(state, weights, flush):
    t0 = time.time()
    _cz_build()
    names = {"qkv_gate": state["qkv_gate"], "pooler": state["pooler"], "unpooler": state["unpooler"]}
    lcs, msg = {}, []
    for l, w in names.items():
        lc, why = _cz_pack(w)
        if lc is None:
            msg.append(f"{l}: plain ({why})")
            continue
        lcs[l] = lc
        msg.append(f"{l}: Q={lc['q']} exc {lc['nexc']} ({lc['nexc'] / (lc['n'] * lc['k']):.4%})")
    torch.cuda.synchronize()
    print(f"[lab-cz] packed in {time.time() - t0:.1f}s: " + "; ".join(msg), flush=True)
    state["cz_lc"] = {names[l].data_ptr(): lc for l, lc in lcs.items()}
    gen = torch.Generator(device=state["qkv_gate"].device).manual_seed(4242)
    ok_cfg = {}
    chk = []
    for (l, m), c in sorted(CZ_TABLE.items()):
        if l not in lcs or m not in LAB_CZ_BUCKETS:
            continue
        # n the layer launches: qkv without the gate rows when the plan runs them on the side stream; the unpooler
        # slice (1024 rows) at T <= 8 (cz7 has no unpooler entry there)
        for layer in LAB_CZ_LAYERS:
            plan = state["plans"][m]
            gs = plan.get("gate_side_sliding" if layer == "sliding" else "gate_side_full", False)
            n = (Q_SIZE + 2 * HKV * HD) if (l == "qkv_gate" and gs) else names[l].shape[0]
            if l == "unpooler" and m <= SLICED_MAX_TOKENS:
                n = UNPOOL_SLICE
            key = (l, m, n)
            if key in ok_cfg:
                continue
            why = _cz_geom_ok(lcs[l], m, n, c[1])
            if not why:
                lo = {1: 1, 8: 2, 16: 9, 32: 17}[m]
                why = _cz_check(lcs[l], names[l], m, n, c[1], gen)
                why2 = _cz_check(lcs[l], names[l], lo, n, c[1], gen) if lo != m else why
                why = why if why2.startswith("ok") else why2
            ok_cfg[key] = why.startswith("ok")
            chk.append(f"{l[:3]}{m}n{n}:C{c[1][0]}s{c[1][1]}:{why}")
    print("[lab-cz] checks " + " ".join(chk), flush=True)
    lines = []
    for b in LAB_CZ_BUCKETS:
        if _cz_left() < 14:
            lines.append(f"[cz] budget hit before T{b}")
            break
        base = dict(state["plans"][b])
        subs = {}
        for l, pk in (("pooler", "pooler"), ("unpooler", "unpooler"), ("qkv_gate", "qkv")):
            c = CZ_TABLE.get((l, b))
            if c is None or l not in lcs:
                continue
            good = [v for (ll, mm, nn), v in ok_cfg.items() if ll == l and mm == b]
            if good and all(good):
                subs[pk] = ("lskc", c[1], base[pk])
        cands = [("base", base)]
        if "pooler" in subs:
            cands.append(("cz_pool", dict(base, pooler=subs["pooler"])))
        if "unpooler" in subs:
            cands.append(("cz_pu", dict(base, **{k: v for k, v in subs.items() if k in ("pooler", "unpooler")})))
        if "qkv" in subs:
            cands.append(("cz_all", dict(base, **subs)))
            cands.append(("cz_qkv", dict(base, qkv=subs["qkv"])))
        if len(cands) == 1:
            lines.append(f"[cz] T{b}: no compressed config runs here")
            continue
        _ab8(state, b, cands, flush, lines, "cz", LAB_CZ_LAYERS, adopt=False)
        # output agreement with the base (same inputs): compressed vs plain lsk differ only by FP32 summation order
        try:
            data, _ = _o8_data(state, b, "sliding", base)
            ref = _snapshot(data, state, base)
            for name, plan in cands[1:]:
                snap = _snapshot(data, state, plan)
                lines.append(f"[cz] T{b}s {name} vs base: hidden rel {_rel(snap[0], ref[0]):.1e} "
                             f"stream rel {_rel(snap[1], ref[1]):.1e} ids {float((snap[2] == ref[2]).float().mean()):.3f}")
            del data, ref
        except Exception as e:  # noqa: BLE001
            lines.append(f"[cz] T{b} agreement ERR {type(e).__name__}: {str(e)[:80]}")
    print(f"[lab-cz] {time.time() - t0:.1f}s")
    print("\n".join(lines), flush=True)
    state.pop("cz_lc", None)
    del lcs


_prepare_frozen = prepare


def prepare(weights):  # noqa: F811
    state = _prepare_frozen(weights)
    if not LAB_CZ or (torch.cuda.get_device_capability()[0] < 9 and not LAB_CZ_FORCE_LOCAL):
        return state
    plans0 = {b: dict(p) for b, p in state["plans"].items()}
    print(f"[lab] start at {time.time() - _PREP_T0[0]:.1f}s of prepare", flush=True)
    if _cz_left() < 40:
        print(f"[lab] cz skipped: prepare budget ({time.time() - _PREP_T0[0]:.1f}s used)", flush=True)
        return state
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=state["qkv_gate"].device)
    try:
        _lab_cz(state, weights, flush)
    except Exception as e:  # noqa: BLE001
        print(f"[lab] cz FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
    torch.cuda.synchronize()
    del flush
    state.pop("cz_lc", None)
    state.pop("dbg", None)
    state["plans"] = plans0
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    print(f"[lab] done at {time.time() - _PREP_T0[0]:.1f}s of prepare", flush=True)
    return state


LAB_CZ_FORCE_LOCAL = False
LAB_CZ_CORES = True  # cz7's single-wave filter for cluster configs (off only for local plumbing tests)
