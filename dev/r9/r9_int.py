

# ======== appended: r9_int.py (dev/r9)
# ================================================================ lzx dispatch: frozen table (+ optional in-prepare A/B)
# A (layer, bucket) uses lzx only if the frozen LZX_TABLE says so (winners of same-run cold-L2 graph-replay A/B sweeps
# on the H200, >= 0.3 us vs the incumbent) AND it is correct here (the bucket's m and a smaller m, twice, one-hot probe
# rows on exception columns bit-exact) AND its clusters are co-resident in one wave here. Same planes as lzk
# (state["lz"]); the previous entry stays the fallback (non-contiguous / misaligned x, layer not compressed).
R9_TUNE = False
R9_MARGIN = 0.3  # us
R9_BUDGET_S = 240.0  # seconds since prepare() started
LZX_TABLE: dict = {}  # frozen winners: (layer, bucket) -> ("lzx", (var, S, evict, 0))
R9_SHAPES = [("pooler", 32), ("unpooler", 32), ("qkv_gate", 32), ("o", 32), ("pooler", 16), ("unpooler", 16),
             ("qkv_gate", 16), ("o", 16), ("pooler", 8), ("qkv_gate", 8), ("o", 8), ("qkv_gate", 1),
             ("unpooler", 8), ("o", 1), ("qkv_gate", 128), ("pooler", 128), ("o", 128), ("unpooler", 128)]

_run_r9_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "lzx":
        m, k = x.shape
        enc = state.get("lz", {}).get(layer)
        if enc is None or not (x.is_contiguous() and x.data_ptr() % 16 == 0 and _lzx_ok(m, n, k, choice[1])):
            b = next((bb for bb in M_BUCKETS if m <= bb), M_BUCKETS[-1])
            inc = state.get("lz_inc", {}).get((layer, b), _default_choice(layer, m))
            return _run_r9_base(inc, layer, x, n, state, slot)
        return _lzx_run(choice[1], x, enc, n)
    return _run_r9_base(choice, layer, x, n, state, slot)


_fmt_r9_base = _fmt


def _fmt(c):
    return _lzx_fmt(c) if c[0] == "lzx" else _fmt_r9_base(c)


def _r9_enc(state, weights, layer):
    """lzk planes of one layer (state["lz"]), encoded + verified here if the lzk table did not need this layer."""
    lz = state.setdefault("lz", {})
    if layer in lz:
        return lz[layer]
    w = weights[layer]
    enc, why = _lzk_encode(w)
    if enc is not None:
        why = _lzk_verify(w, enc)
    if why is not None:
        print(f"[lzx] {layer}: PLAIN ({why})", flush=True)
        return None
    b = w.contiguous().view(torch.int16).to(torch.int32)
    hi7 = (b >> 8) & 0x7F
    nrows = 1024 if layer == "unpooler" else w.shape[0]
    ex = ~((hi7[:nrows] >= enc["q"]) & (hi7[:nrows] < enc["q"] + 8))
    enc["ecols"] = ex.nonzero(as_tuple=True)[1][:64].tolist()
    lz[layer] = {kk: enc[kk] for kk in ("wz", "rec", "q", "q4", "neg_wa", "nexc", "ecols")}
    return lz[layer]


def _lzx_waves(m, n, k, cfg):
    """waves of CTAs (S == 1) or clusters (S > 1) this config needs here; 0 = does not run here."""
    var, s, ev, _ = cfg
    if not _lzx_ok(m, n, k, cfg):
        return 0
    nb, rbw, d, wn, xs = LZX_VARS[var]
    ctas = n // (wn * rbw * 16) * s * -(-m // (nb * 8))
    occ = _LZX.lzx_occupancy(var, s, _lzx_smem(var, m, k, s))
    if occ < 1:
        return 0
    return -(-ctas // (occ * NUM_SMS)) if s == 1 else -(-(ctas // s) // occ)


def _lzx_fits(m, n, k, cfg):
    """runs here (several waves allowed: the in-prepare A/B on this GPU decides; the frozen table only holds winners)."""
    return _lzx_waves(m, n, k, cfg) >= 1


def _r9_adopt(state, key, c):
    state.setdefault("lz_inc", {}).setdefault(key, state["table"][key])  # keep the plain entry as the fallback
    state["table"][key] = c
    state["prec_alt"].pop(key, None)  # lzx accumulates and reduces in FP32


def _lzx_apply(state, weights, table):
    gen = torch.Generator(device=weights["router"].device).manual_seed(97533)
    for key, c in table.items():
        layer, m = key
        enc = _r9_enc(state, weights, layer)
        if enc is None:
            print(f"[lzx] frozen {key}: {layer} not compressed here; keeping {_fmt(state['table'][key])}", flush=True)
            continue
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        if not _lzx_fits(m, n, k, c[1]):
            print(f"[lzx] frozen {key} {_fmt(c)}: does not fit in one wave here; keeping {_fmt(state['table'][key])}",
                  flush=True)
            continue
        try:
            e = _lzk_check(c, layer, m, n, state, weights, gen)
        except Exception as ex:  # noqa: BLE001
            e = f"{type(ex).__name__}: {str(ex)[:80]}"
            torch.cuda.synchronize()
        if e:
            print(f"[lzx] frozen {key} {_fmt(c)} failed here ({e}); keeping {_fmt(state['table'][key])}", flush=True)
            continue
        _r9_adopt(state, key, c)


def _r9_cands(layer, m, n, k, state):
    nb_one = 1 if m <= 8 else 2 if m <= 16 else 4 if m <= 32 else 8
    out = []
    for var, (vnb, rbw, d, wn, xs) in LZX_VARS.items():
        if vnb != nb_one:
            continue
        for s in (1, 2, 4, 8):
            for ev in (1, 0):
                c = ("lzx", (var, s, ev, 0))
                if _lzx_fits(m, n, k, c[1]):
                    out.append(c)
    # lzk cluster sizes the r7 sweeps did not try (cz7 found S3 / S4 / S6 helpful for 3-4 CTAs per SM on qkv)
    if layer == "qkv_gate":
        for var in ((0, 17) if m <= 8 else (19, 5) if m <= 16 else ()):
            for s in (2, 3, 4, 6):
                c = ("lzk", (var, s, 0, 0))
                vnb, rbw = LZK_VARS[var][:2]
                if not _lzk_ok(m, n, k, c[1]):
                    continue
                if s > 1 and _LZK.lzk_occupancy(var, s, 0) < -(-m // (vnb * 8)) * n // (rbw * 16):
                    continue
                out.append(c)
    return out


def _r9_sweep(state, weights, t_start, flush):
    dev = flush.device
    gen = torch.Generator(device=dev).manual_seed(86421)
    table = state["table"]
    for layer, m in R9_SHAPES:
        if time.time() - t_start > R9_BUDGET_S - 15:
            print(f"R9 BUDGET at {layer} m{m}", flush=True)
            break
        enc = _r9_enc(state, weights, layer)
        if enc is None:
            continue
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        inc = table[(layer, m)]
        plain = state.get("lz_inc", {}).get((layer, m))
        x, _ = _lzk_x(m, k, gen, dev, enc["ecols"])
        res, bad = [], []
        extra = [plain] if plain is not None and plain != inc else []
        for c in [inc] + extra + [c for c in _r9_cands(layer, m, n, k, state) if c != inc]:
            if time.time() - t_start > R9_BUDGET_S - 8:
                break
            try:
                if c != inc and c != plain:
                    e = _lzk_check(c, layer, m, n, state, weights, gen)
                    if e:
                        bad.append(f"{_fmt(c)}:{e}")
                        continue
                res.append([_graph_time(lambda c=c: _run(c, layer, x, n, state), flush, 7), c])
            except Exception as ex:  # noqa: BLE001
                bad.append(f"{_fmt(c)}:{type(ex).__name__}:{str(ex)[:60]}")
                torch.cuda.synchronize()
        res.sort(key=lambda r: r[0])
        top = res[:4] + [r for r in res[4:] if r[1] in (inc, plain)]
        best_x = next((r for r in res if r[1][0] == "lzx"), None)
        if best_x is not None and best_x not in top:
            top.append(best_x)
        for r in top:
            r[0] = _graph_time(lambda c=r[1]: _run(c, layer, x, n, state), flush, 25)
        top.sort(key=lambda r: r[0])
        t_inc = next((t for t, c in top if c == inc), float("nan"))
        t_plain = next((t for t, c in top if c == plain), float("nan"))
        win = top[0][1] if top else inc
        if win != inc and not (top[0][0] < t_inc - R9_MARGIN):
            win = inc
        if win != inc:
            if win == plain:
                state["lz_inc"].pop((layer, m), None)
                table[(layer, m)] = plain
            else:
                _r9_adopt(state, (layer, m), win)
        bx = next((c for t, c in top if c[0] == "lzx"), None)
        lab = ""
        if bx is not None:  # patch cost probe: the same lzx config without the exception patch (timing only)
            np_enc = dict(enc, nexc=0)
            t_np = _graph_time(lambda: _lzx_run(bx[1], x, np_enc, n), flush, 25)
            t_b = _graph_time(lambda: _lzx_run(bx[1], x, enc, n), flush, 25)
            lab = (f" | LAB {_fmt(bx)} patch {t_b:.2f} nopatch {t_np:.2f} waves {_lzx_waves(m, n, k, bx[1])}"
                   f" smem {_lzx_smem(bx[1][0], m, k, bx[1][1])}")
        allr = sorted(res, key=lambda r: r[0])
        print(f"R9 {layer[:3]}{m} inc={t_inc:.2f}:{_fmt(inc)} plain={t_plain:.2f}:{_fmt(plain) if plain else '-'} "
              f"n={len(res)} bad={len(bad)} | " + " ".join(f"{t:.2f}:{_fmt(c)}" for t, c in top[:6])
              + f" -> {_fmt(win)}" + lab
              + (" | " + " ".join(f"{t:.1f}:{_fmt(c)}" for t, c in allr[4:14]) if len(allr) > 4 else "")
              + (f" | bad {' '.join(bad[:4])}" if bad else ""), flush=True)


def _r9_post(state, weights, t_start):
    global LZX_SMEM_MAX
    if not (R9_TUNE or LZX_TABLE):
        return
    if _LZK is None or _lzx_build() is None:
        return
    LZX_SMEM_MAX = min(LZX_SMEM_MAX, WS_SMEM_MAX)
    state.setdefault("lz_inc", {})
    _lzx_apply(state, weights, LZX_TABLE)
    if R9_TUNE:
        flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=weights["router"].device)
        try:
            _r9_sweep(state, weights, t_start, flush)
        except Exception as e:  # noqa: BLE001
            print(f"[r9] sweep FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.synchronize()
        del flush
    used = {l for (l, _), c in state["table"].items() if c[0] in ("lzk", "lzx")}
    state["lz"] = {l: e for l, e in state.get("lz", {}).items() if l in used}
    for (l, m), c in state["table"].items():  # warm the smallest m of each lzx bucket
        if c[0] == "lzx":
            i = M_BUCKETS.index(m)
            lo = M_BUCKETS[i - 1] + 1 if i else 1
            _run(c, l, torch.zeros((lo, weights[l].shape[1]), device=weights[l].device, dtype=torch.bfloat16),
                 _n_for(l, lo, weights[l].shape[0]), state)
    torch.cuda.synchronize()
    print("[r9-table] " + repr({k: c for k, c in sorted(state["table"].items()) if c[0] in ("lzk", "lzx")}),
          flush=True)
    print("[table+r9] " + "; ".join(f"{l[:3]}{m}:{_fmt(c)}" for (l, m), c in sorted(state["table"].items())),
          flush=True)


_post_prepare_r9_base = _post_prepare


def _post_prepare(state, weights, t_start):
    _post_prepare_r9_base(state, weights, t_start)
    try:
        _r9_post(state, weights, t_start)
    except Exception as e:  # noqa: BLE001
        print(f"[r9] post FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
        torch.cuda.synchronize()
