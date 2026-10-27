

# ======== appended: lzk_int.py (dev/r7)
# ================================================================ lzk dispatch: frozen table
# Every BF16 layer is compressed in prepare() (lossless, verified bit for bit on this GPU); a (layer, bucket) uses lzk
# only if the frozen LZK_TABLE (winners of same-run cold-L2 graph-replay A/B sweeps on the H200, >= 0.3 us vs the
# incumbent) says so AND the entry is correct here (checked at the bucket's m and a smaller m, one-hot probe rows on
# exception columns bit-exact). A layer that does not compress keeps its plain-BF16 entries; the plain entry stays the
# fallback for inputs the kernel does not take (non-contiguous / misaligned x).
LZK_ONE_PER_SM = 116 * 1024  # replaced by the device's one-CTA-per-SM smem request in prepare()
LZK_TABLE: dict = {}  # frozen winners: (layer, bucket) -> ("lzk", (var, S, evict, minsmem)); filled at the end

_run_lzk_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "lzk":
        m, k = x.shape
        enc = state.get("lz", {}).get(layer)
        if enc is None or not (x.is_contiguous() and x.data_ptr() % 16 == 0 and _lzk_ok(m, n, k, choice[1])):
            b = next((bb for bb in M_BUCKETS if m <= bb), M_BUCKETS[-1])
            inc = state.get("lz_inc", {}).get((layer, b), _default_choice(layer, m))
            return _run_lzk_base(inc, layer, x, n, state, slot)
        return _lzk_run(choice[1], x, enc, n)
    return _run_lzk_base(choice, layer, x, n, state, slot)


_fmt_lzk_base = _fmt


def _fmt(c):
    return _lzk_fmt(c) if c[0] == "lzk" else _fmt_lzk_base(c)


def _lzk_x(m, k, gen, dev, exc_cols):
    """random x with one-hot power-of-two probe rows, on exception columns where the layer has any."""
    x = torch.randn((m, k), generator=gen, device=dev)
    pr = list(range(0, m, 3))
    for j, r in enumerate(pr):
        x[r].zero_()
        c = int(exc_cols[(j * 7919) % len(exc_cols)]) if len(exc_cols) else (r * 7919) % k
        x[r, c] = (-1) ** j * 2.0 ** (3 + j % 5)
    return x.to(torch.bfloat16), pr


def _lzk_check(c, layer, m, n, state, weights, gen):
    """correct at the bucket's m and a smaller m of the bucket, twice: rel err, finite, probe rows bit-exact."""
    k = weights[layer].shape[1]
    w = weights[layer][:n]
    enc = state["lz"][layer]
    i = M_BUCKETS.index(m)
    for mm in sorted({m, M_BUCKETS[i - 1] + 1 + (m - M_BUCKETS[i - 1]) // 3 if i else 1}):
        x, pr = _lzk_x(mm, k, gen, w.device, enc["ecols"])
        ref = x.double() @ w.double().T
        for _ in range(2):
            o = _run(c, layer, x, n, state)
            torch.cuda.synchronize()
            if o.dtype != torch.bfloat16 or tuple(o.shape) != (mm, n) or not bool(torch.isfinite(o).all()):
                return f"bad m{mm}"
            err = float((o.double() - ref).norm() / ref.norm())
            if not err < 5e-3:
                return f"err m{mm} {err:.1e}"
            if not torch.equal(o[pr], ref[pr].to(torch.bfloat16)):
                return f"probe m{mm}"
    return None


def _lzk_encode_all(state, weights):
    lines = []
    state["lz"] = {}
    for layer in sorted({l for (l, _) in LZK_TABLE}):  # only the layers the frozen table uses
        w = weights[layer]
        t0 = time.time()
        enc, why = _lzk_encode(w)
        if enc is not None:
            why = _lzk_verify(w, enc)
        if why is None:
            b = w.contiguous().view(torch.int16).to(torch.int32)
            hi7 = (b >> 8) & 0x7F
            nrows = 1024 if layer == "unpooler" else w.shape[0]  # probe columns usable at every n of this layer
            ex = ~((hi7[:nrows] >= enc["q"]) & (hi7[:nrows] < enc["q"] + 8))
            enc["ecols"] = ex.nonzero(as_tuple=True)[1][:64].tolist()
            del b, hi7, ex
            state["lz"][layer] = {kk: enc[kk] for kk in ("wz", "rec", "q", "q4", "neg_wa", "nexc", "ecols")}
            lines.append(f"{layer[:3]}:q{enc['q']} exc {enc['nexc']} ({enc['nexc'] / w.numel() * 100:.4f}%) "
                         f"max/blk {enc['maxblk']} {enc['wz'].numel() * 4 / 2**20:.1f}MB {time.time() - t0:.2f}s")
        else:
            lines.append(f"{layer[:3]}: PLAIN ({why})")
    torch.cuda.synchronize()
    print("[lzk] " + "; ".join(lines), flush=True)


def _lzk_apply(state, weights, table):
    """Frozen LZK_TABLE entries: adopt each after it runs, co-schedules and is correct here (else keep the incumbent)."""
    gen = torch.Generator(device=weights["router"].device).manual_seed(97531)
    for key, c in table.items():
        layer, m = key
        if layer not in state["lz"]:
            print(f"[lzk] frozen {key}: {layer} not compressed here; keeping {_fmt(state['table'][key])}", flush=True)
            continue
        if c[1][3]:  # minsmem flag: pad to one CTA per SM on this GPU
            c = ("lzk", c[1][:3] + (LZK_ONE_PER_SM,))
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        var, s, ev, mins = c[1]
        if not _lzk_ok(m, n, k, c[1]):
            continue
        rows = -(-m // (LZK_VARS[var][0] * 8))
        if s > 1 and _LZK.lzk_occupancy(var, s, mins) < rows * n // (LZK_VARS[var][1] * 16):
            print(f"[lzk] frozen {key} {_fmt(c)}: clusters not co-resident here; keeping {_fmt(state['table'][key])}",
                  flush=True)
            continue
        try:
            e = _lzk_check(c, layer, m, n, state, weights, gen)
        except Exception as ex:  # noqa: BLE001
            e = f"{type(ex).__name__}: {str(ex)[:80]}"
            torch.cuda.synchronize()
        if e:
            print(f"[lzk] frozen {key} {_fmt(c)} failed here ({e}); keeping {_fmt(state['table'][key])}", flush=True)
            continue
        state["lz_inc"][key] = state["table"][key]
        state["table"][key] = c
        state["prec_alt"].pop(key, None)


def _lzk_post(state, weights, t_start):
    global LZK_ONE_PER_SM
    if not LZK_TABLE:
        return
    _set_smem_caps()
    LZK_ONE_PER_SM = WS_ONE_PER_SM
    if _lzk_build() is None:
        return
    state["lz_inc"] = {}
    _lzk_encode_all(state, weights)
    _lzk_apply(state, weights, LZK_TABLE)
    used = {l for (l, _), c in state["table"].items() if c[0] == "lzk"}
    state["lz"] = {l: e for l, e in state["lz"].items() if l in used}
    for (l, m), c in state["table"].items():  # warm the smallest m of each lzk bucket
        if c[0] == "lzk":
            i = M_BUCKETS.index(m)
            lo = M_BUCKETS[i - 1] + 1 if i else 1
            _run(c, l, torch.zeros((lo, weights[l].shape[1]), device=weights[l].device, dtype=torch.bfloat16),
                 _n_for(l, lo, weights[l].shape[0]), state)
    torch.cuda.synchronize()
    print("[lzk-table] " + repr({k: c for k, c in sorted(state["table"].items()) if c[0] == "lzk"}), flush=True)
    print("[table+lzk] " + "; ".join(f"{l[:3]}{m}:{_fmt(c)}" for (l, m), c in sorted(state["table"].items())),
          flush=True)


_post_prepare_lzk_base = _post_prepare


def _post_prepare(state, weights, t_start):
    _post_prepare_lzk_base(state, weights, t_start)
    try:
        _lzk_post(state, weights, t_start)
    except Exception as e:  # noqa: BLE001
        print(f"[lzk] post FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
        torch.cuda.synchronize()
