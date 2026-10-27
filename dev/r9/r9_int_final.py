

# ======== appended: r9_int.py (dev/r9)
# ================================================================ lzx dispatch: frozen table
# A (layer, bucket) uses lzx only if the frozen LZX_TABLE says so (winners of same-run cold-L2 graph-replay A/B sweeps
# on the H200, >= 0.3 us vs the incumbent) AND it is correct here (the bucket's m and a smaller m, twice, one-hot probe
# rows on exception columns bit-exact) AND its clusters are co-resident in one wave here. Same planes as lzk
# (state["lz"]); the previous entry stays the fallback (non-contiguous / misaligned x, layer not compressed).
LZX_TABLE: dict = {}  # frozen winners: (layer, bucket) -> ("lzx", (var, S, evict, 0))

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


def _r9_post(state, weights, t_start):
    global LZX_SMEM_MAX
    if not LZX_TABLE:
        return
    if _LZK is None or _lzx_build() is None:
        return
    LZX_SMEM_MAX = min(LZX_SMEM_MAX, WS_SMEM_MAX)
    state.setdefault("lz_inc", {})
    _lzx_apply(state, weights, LZX_TABLE)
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
