# ================================================================ lsk dispatch, frozen table + narrow in-prepare sweep (r2 check C)
LSK_TUNE = True  # narrow sweep of LSK_SHAPES over the frozen table (check runs); False = LSK_TABLE only
LSK_MARGIN = 0.15  # an lsk config must beat the incumbent by this much (us, same-run graph replay)
LSK_ONE_PER_SM = 116 * 1024
LSK_BUDGET_S = 120.0
# frozen winners of check 126c2749871c45e4 (in-run sweep, cold L2 graph replay): (layer, bucket) -> ("lsk", (var, S, evict, minsmem))
LSK_TABLE: dict = {
    ('o', 1): ('lsk', (0, 1, 1, 0)),
    ('pooler', 1): ('lsk', (0, 2, 1, 0)),
    ('pooler', 8): ('lsk', (1, 1, 1, 0)),
    ('pooler', 16): ('lsk', (4, 2, 1, 0)),
    ('qkv_gate', 1): ('lsk', (0, 2, 0, 0)),
    ('qkv_gate', 8): ('lsk', (0, 2, 1, 0)),
    ('qkv_gate', 16): ('lsk', (4, 2, 0, 0)),
    ('router', 1): ('lsk', (10, 8, 0, 0)),
    ('router', 8): ('lsk', (10, 8, 1, 0)),
    ('router', 16): ('lsk', (12, 8, 1, 0)),
    ('router', 32): ('lsk', (13, 8, 1, 0)),
    ('unpooler', 1): ('lsk', (0, 4, 0, 0)),
    ('unpooler', 8): ('lsk', (0, 4, 1, 0)),
}
# m=32 / m=16 shapes: new variants (RBW 2/4 at NB=4: more W rows per x fragment) and 2 CTA rows of NB/2
LSK_SHAPES = [("qkv_gate", 32), ("pooler", 32), ("router", 32), ("o", 32), ("unpooler", 32),
              ("qkv_gate", 16), ("pooler", 16), ("router", 16), ("o", 16), ("o", 8), ("unpooler", 16)]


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
    nb_one = 1 if m <= 8 else 2 if m <= 16 else 4
    out = []
    for var, (vnb, rbw, d, hl) in LSK_VARS.items():
        if hl != hilo or vnb not in (nb_one, nb_one // 2):
            continue
        rows = -(-m // (vnb * 8))
        tiles = n // (rbw * 16)
        for s in (1, 2, 4, 8):
            ctas = tiles * s * rows
            if ctas < 60 or ctas > 640 or s > k // 64 // 4:
                continue
            for mins in ((0, LSK_ONE_PER_SM) if ctas <= NUM_SMS else (0,)):
                occ = _LSK.lsk_occupancy(var, s, mins)
                if s > 1 and occ < tiles * rows:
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
        if time.time() - t_start > LSK_BUDGET_S:
            lines.append(f"BUDGET at {layer} m{m}")
            break
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        x = _synthetic_x(m, k, gen, flush.device)
        ref = x.double() @ weights[layer][:n].double().T
        tol = 2e-5 if layer == "router" else 5e-3
        inc = table[(layer, m)]
        res, bad = [], 0
        cands = [inc] + [c for c in _lsk_cands(layer, m, n, k) if c != inc]
        for choice in cands:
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
        if win != inc:
            state["prec_alt"].pop((layer, m), None)  # lsk accumulates in FP32 and reduces in FP32
        lines.append(f"LSK {layer[:3]}{m} inc={t_inc:.2f}:{_fmt(inc)} n={len(res)} bad={bad} | "
                     + " ".join(f"{t:.2f}:{_fmt(c)}" for t, c in top[:4]) + f" -> {_fmt(win)}")
    print("\n".join(lines), flush=True)


def _lsk_post(state, weights, t_start):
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
    for key, c in LSK_TABLE.items():  # frozen entries first (each verified to run and co-schedule on this die)
        layer, m = key
        if c[1][3]:  # minsmem flag: pad to one CTA per SM on this GPU
            c = ("lsk", c[1][:3] + (LSK_ONE_PER_SM,))
        n = _n_for(layer, m, weights[layer].shape[0])
        x = torch.zeros((m, weights[layer].shape[1]), device=dev, dtype=torch.bfloat16)
        try:
            if not _lsk_ok(m, n, x.shape[1], c[1], layer == "router"):
                continue
            var, s, ev, mins = c[1]
            rows = -(-m // (LSK_VARS[var][0] * 8))
            if s > 1 and _LSK.lsk_occupancy(var, s, mins) < rows * n // (LSK_VARS[var][1] * 16):
                continue  # this die cannot co-schedule every cluster: keep the incumbent
            _run(c, layer, x, n, state)
            torch.cuda.synchronize()
            state["table"][key] = c
            state["prec_alt"].pop(key, None)
        except Exception:  # noqa: BLE001
            torch.cuda.synchronize()
    if LSK_TUNE:
        flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
        _lsk_sweep(state, weights, t_start, flush)
        del flush
    if not any(c[0] == "lsk" for c in state["table"].values()):
        state.pop("lp", None)
    else:  # drop packed copies no table entry uses
        used = {l for (l, _), c in state["table"].items() if c[0] == "lsk"}
        state["lp"] = {l: w for l, w in state["lp"].items() if l in used}
    torch.cuda.synchronize()
