
# ================================================================ lsk dispatch + in-prepare H200 sweep (r2)
LSK_TUNE = True  # sweep lsk configs on the m<=32 shapes in prepare (check runs); False = use LSK_TABLE only
LSK_MARGIN = 0.15  # an lsk config must beat the incumbent by this much (us, same-run graph replay)
LSK_ONE_PER_SM = 116 * 1024
LSK_SHAPES = [(l, m) for l in ("qkv_gate", "unpooler", "router", "pooler", "o") for m in (1, 8, 16, 32)]
LSK_TABLE: dict = {}  # frozen winners (filled after a check): (layer, bucket) -> ("lsk", (var, S, evict, minsmem))
ROUTER_TRI_TUNE = True  # extra Triton configs for router m64/128/256


_run_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "lsk":
        m, k = x.shape
        if not (x.is_contiguous() and x.data_ptr() % 16 == 0 and _lsk_ok(m, n, k, choice[1], layer == "router")):
            b = next((bb for bb in M_BUCKETS if m <= bb), M_BUCKETS[-1])
            return _run_base(TUNED_V2.get((layer, b), _default_choice(layer, m)), layer, x, n, state)
        return _lsk_run(choice[1], x, state["lp"][layer], n, layer == "router")
    return _run_base(choice, layer, x, n, state, slot)


def _lsk_fmt(c):
    var, s, ev, mins = c[1]
    nb, rbw, d, hl = LSK_VARS[var]
    return f"L{var}:{rbw * 16}x{s}d{d}{'e' if ev else ''}{'P' if mins else ''}"


_fmt_base = _fmt


def _fmt(c):
    return _lsk_fmt(c) if c[0] == "lsk" else _fmt_base(c)


def _lsk_cands(layer, m, n, k):
    hilo = layer == "router"
    nb = 1 if m <= 8 else 2 if m <= 16 else 4
    out = []
    for var, (vnb, rbw, d, hl) in LSK_VARS.items():
        if hl != hilo or vnb != nb:
            continue
        tiles = n // (rbw * 16)
        for s in (1, 2, 4, 8):
            ctas = tiles * s
            if ctas < 60 or ctas > 640 or s > k // 64 // 4:
                continue
            for mins in ((0, LSK_ONE_PER_SM) if ctas <= NUM_SMS else (0,)):
                occ = _LSK.lsk_occupancy(var, s, mins)
                if s > 1 and occ < tiles:
                    continue  # clusters would not all be co-resident on this die
                if s == 1 and occ < 1:
                    continue
                for ev in (1, 0):
                    out.append(("lsk", (var, s, ev, mins)))
    return out


def _lsk_sweep(state, weights, t_start, flush):
    gen = torch.Generator(device=weights["router"].device).manual_seed(2468)
    lines, table = [], state["table"]
    for layer, m in LSK_SHAPES:
        if time.time() - t_start > 200:
            lines.append(f"BUDGET at {layer} m{m}")
            break
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        x = _synthetic_x(m, k, gen, flush.device)
        ref = x.double() @ weights[layer][:n].double().T
        tol = 2e-5 if layer == "router" else 5e-3
        inc = table[(layer, m)]
        res, bad = [], 0
        for choice in [inc] + _lsk_cands(layer, m, n, k):
            try:
                out = _run(choice, layer, x, n, state)
                torch.cuda.synchronize()
                err = float((out.double() - ref).norm() / ref.norm())
                if not err < tol or not bool(torch.isfinite(out).all()):
                    bad += 1
                    continue
                res.append([_graph_time(lambda: _run(choice, layer, x, n, state), flush, 7), choice])
            except Exception as e:  # noqa: BLE001
                bad += 1
                lines.append(f"  ERR {layer} m{m} {_fmt(choice)} {type(e).__name__}: {str(e)[:60]}")
                torch.cuda.synchronize()
        res.sort(key=lambda r: r[0])
        top = res[:4] + [r for r in res[4:] if r[1] == inc]
        for r in top:
            r[0] = _graph_time(lambda: _run(r[1], layer, x, n, state), flush, 25)
        top.sort(key=lambda r: r[0])
        t_inc = next((t for t, c in top if c == inc), float("nan"))
        win = top[0][1] if top else inc
        if win != inc and not (top[0][0] < t_inc - LSK_MARGIN):
            win = inc
        table[(layer, m)] = win
        lines.append(f"LSK {layer[:3]}{m} inc={t_inc:.2f}:{_fmt(inc)} n={len(res)} bad={bad} | "
                     + " ".join(f"{t:.2f}:{_fmt(c)}" for t, c in top[:4]) + f" -> {_fmt(win)}")
    print("\n".join(lines), flush=True)


def _router_tri_sweep(state, weights, t_start, flush):
    """More Triton configs for the router at m 64/128/256 (atomic split-K, hi/lo dual dot)."""
    gen = torch.Generator(device=weights["router"].device).manual_seed(1357)
    lines, table = [], state["table"]
    k = weights["router"].shape[1]
    n = weights["router"].shape[0]
    for m in (128, 256, 64):
        if time.time() - t_start > 230:
            lines.append(f"BUDGET router m{m}")
            break
        x = _synthetic_x(m, k, gen, flush.device)
        ref = x.double() @ weights["router"].double().T
        inc = table[("router", m)]
        cands = [inc]
        for bn, bm, bk, nw, ns in ((64, 128, 64, 4, 4), (64, 128, 128, 4, 3), (64, 128, 128, 8, 3),
                                   (128, 128, 64, 8, 3), (32, 128, 128, 4, 4), (64, 256, 64, 8, 3),
                                   (128, 256, 64, 8, 2), (64, 64, 128, 4, 4), (32, 64, 128, 4, 4),
                                   (128, 64, 128, 4, 3)):
            if bm > max(64, m) or (m == 64 and bm != 64):
                continue
            tiles = (n // bn) * -(-m // bm)
            for split in sorted({max(1, round(NUM_SMS / tiles)), max(1, round(2 * NUM_SMS / tiles)), 8, 16, 32}):
                if split > k // bk or tiles * split > 4 * NUM_SMS or tiles * split < 32:
                    continue
                cands.append(("skinny", (bn, bm, bk, split, nw, ns, 1, 1)))
        res = []
        for choice in cands:
            if time.time() - t_start > 240:
                break
            try:
                out = _run(choice, "router", x, n, state)
                torch.cuda.synchronize()
                err = float((out.double() - ref).norm() / ref.norm())
                if not err < 2e-5:
                    continue
                res.append([_graph_time(lambda: _run(choice, "router", x, n, state), flush, 7), choice])
            except Exception:  # noqa: BLE001
                torch.cuda.synchronize()
        res.sort(key=lambda r: r[0])
        top = res[:3] + [r for r in res[3:] if r[1] == inc]
        for r in top:
            r[0] = _graph_time(lambda: _run(r[1], "router", x, n, state), flush, 25)
        top.sort(key=lambda r: r[0])
        t_inc = next((t for t, c in top if c == inc), float("nan"))
        win = top[0][1] if top else inc
        if win != inc and not (top[0][0] < t_inc - LSK_MARGIN):
            win = inc
        table[("router", m)] = win
        lines.append(f"RTR m{m} inc={t_inc:.2f}:{_fmt(inc)} n={len(res)}/{len(cands)} | "
                     + " ".join(f"{t:.2f}:{_fmt(c)}" for t, c in top[:4]) + f" -> {_fmt(win)}")
    print("\n".join(lines), flush=True)


def _lsk_diag(state, weights, flush):
    """Fixed cost of the chosen lsk configs vs the incumbent: 1 launch, +2nd launch on another cold weight copy."""
    dev = weights["router"].device
    tiny = torch.zeros(1, device=dev)
    emp = _graph_time(lambda: tiny.add_(1), flush, 15)
    gen = torch.Generator(device=dev).manual_seed(97)
    lines = [f"empty={emp:.2f}"]
    for layer, m in (("o", 1), ("qkv_gate", 1), ("unpooler", 1), ("router", 1)):
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        x = _synthetic_x(m, k, gen, dev)
        cands = [state["table"][(layer, m)], TUNED_V2.get((layer, m))]
        sb = dict(state)
        if layer == "router":
            sb["router_hi"] = state["router_hi"].clone()
            sb["router_lo"] = state["router_lo"].clone()
        else:
            sb[layer] = state[layer].clone()
        sb["lp"] = dict(state["lp"])
        sb["lp"][layer] = state["lp"][layer].clone()
        for c in dict.fromkeys(cands):
            if c is None:
                continue
            try:
                t1 = _graph_time(lambda: _run(c, layer, x, n, state), flush, 15)
                t2 = _graph_time(lambda: (_run(c, layer, x, n, state), _run(c, layer, x, n, sb)), flush, 15)
                lines.append(f"{layer[:3]}{m}:{_fmt(c)} 1x {t1 - emp:.2f} +coldW {t2 - t1:.2f}")
            except Exception as e:  # noqa: BLE001
                lines.append(f"{layer[:3]}{m}:{_fmt(c)} ERR {type(e).__name__}")
                torch.cuda.synchronize()
        del sb
    print("LAB lskfixed " + " | ".join(lines), flush=True)


def _post_prepare(state, weights, t_start):
    if not (LSK_TUNE or LSK_TABLE):
        return
    _set_smem_caps()
    global LSK_ONE_PER_SM
    LSK_ONE_PER_SM = WS_ONE_PER_SM
    if _lsk_build() is None:
        return
    hi, lo = state["router_hi"], state["router_lo"]
    state["lp"] = {l: _lsk_pack(weights[l]) for l in ("qkv_gate", "o", "pooler", "unpooler")}
    state["lp"]["router"] = _lsk_pack_hilo(hi, lo)
    dev = weights["router"].device
    if LSK_TUNE or ROUTER_TRI_TUNE:
        flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
        if LSK_TUNE:
            _lsk_sweep(state, weights, t_start, flush)
        if ROUTER_TRI_TUNE:
            _router_tri_sweep(state, weights, t_start, flush)
        try:
            _lsk_diag(state, weights, flush)
        except Exception as e:  # noqa: BLE001
            print(f"LAB lskfixed ERR {type(e).__name__}: {str(e)[:100]}", flush=True)
            torch.cuda.synchronize()
        del flush
    else:
        for key, c in LSK_TABLE.items():
            layer, m = key
            n = _n_for(layer, m, weights[layer].shape[0])
            x = torch.zeros((m, weights[layer].shape[1]), device=dev, dtype=torch.bfloat16)
            try:
                if not _lsk_ok(m, n, x.shape[1], c[1], layer == "router"):
                    continue
                var, s, ev, mins = c[1]
                if s > 1 and _LSK.lsk_occupancy(var, s, mins) < n // (LSK_VARS[var][1] * 16):
                    continue  # this die cannot co-schedule every cluster: keep the incumbent
                _run(c, layer, x, n, state)
                torch.cuda.synchronize()
                state["table"][key] = c
            except Exception:  # noqa: BLE001
                torch.cuda.synchronize()
    if not any(c[0] == "lsk" for c in state["table"].values()):
        state.pop("lp", None)
    else:  # drop packed copies no table entry uses
        used = {l for (l, _), c in state["table"].items() if c[0] == "lsk"}
        state["lp"] = {l: w for l, w in state["lp"].items() if l in used}
    state["slots"] = _split_slots(state)
    torch.cuda.synchronize()
    print("[table+] " + "; ".join(f"{l[:3]}{m}:{_fmt(c)}" for (l, m), c in sorted(state["table"].items())
                                   if c[0] == "lsk" or l == "router"), flush=True)
