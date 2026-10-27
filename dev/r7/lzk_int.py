

# ======== appended: lzk_int.py (dev/r7)
# ================================================================ lzk dispatch: frozen table + in-prepare A/B vs the incumbent
# Every BF16 layer is compressed in prepare() (lossless, verified bit for bit on this GPU); a (layer, bucket) uses lzk
# only if the frozen table says so (or, with LZK_TUNE, if it beats the incumbent by LZK_MARGIN in a same-run cold-L2
# graph replay) AND it is correct here (all m checked at the bucket's m and a smaller m, one-hot probe rows on
# exception columns bit-exact). A layer that does not compress keeps its plain-BF16 entries.
LZK_TUNE = True
LZK_LAB = True  # sweep only: print patch-cost probes
LZK_MARGIN = 0.3  # us
LZK_BUDGET_S = 235.0  # seconds since prepare() started
LZK_ONE_PER_SM = 116 * 1024
LZK_TABLE: dict = {}  # frozen winners: (layer, bucket) -> ("lzk", (var, S, evict, minsmem))
LZK_SHAPES = [("pooler", 32), ("unpooler", 32), ("unpooler", 16), ("qkv_gate", 1), ("qkv_gate", 8), ("pooler", 1),
              ("pooler", 8), ("pooler", 16), ("qkv_gate", 16), ("o", 1), ("o", 8), ("o", 16), ("unpooler", 1),
              ("unpooler", 8), ("qkv_gate", 32), ("o", 32)]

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


def _lzk_cands(layer, m, n, k):
    nb_one = 1 if m <= 8 else 2 if m <= 16 else 4
    out = []
    for var, (vnb, rbw, d, gm) in LZK_VARS.items():
        if vnb not in (nb_one, nb_one // 2):
            continue
        rows = -(-m // (vnb * 8))
        tiles = n // (rbw * 16)
        for s in (1, 2, 4, 8):
            ctas = tiles * s * rows
            if ctas < 60 or ctas > 640 or s > k // 64 // 4:
                continue
            for mins in ((0, LZK_ONE_PER_SM) if ctas <= NUM_SMS else (0,)):
                occ = _LZK.lzk_occupancy(var, s, mins)
                if s > 1 and occ < tiles * rows:
                    continue  # clusters would not all be co-resident on this die
                if s == 1 and occ < 1:
                    continue
                for ev in (1, 0):
                    out.append(("lzk", (var, s, ev, mins)))
    return out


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
    for layer in ("qkv_gate", "o", "pooler", "unpooler"):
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
            _lzk_build_events(w, enc)
            state["lz"][layer] = {kk: enc[kk] for kk in ("wz", "rec", "q", "q4", "neg_wa", "nexc", "ecols", "ev")}
            lines.append(f"{layer[:3]}:q{enc['q']} exc {enc['nexc']} ({enc['nexc'] / w.numel() * 100:.4f}%) "
                         f"max/blk {enc['maxblk']} {enc['wz'].numel() * 4 / 2**20:.1f}MB {time.time() - t0:.2f}s")
        else:
            lines.append(f"{layer[:3]}: PLAIN ({why})")
    torch.cuda.synchronize()
    print("[lzk] " + "; ".join(lines), flush=True)


def _lzk_sweep(state, weights, t_start, flush):
    dev = flush.device
    gen = torch.Generator(device=dev).manual_seed(86420)
    table = state["table"]
    for layer, m in LZK_SHAPES:
        if time.time() - t_start > LZK_BUDGET_S - 15:
            print(f"LZK BUDGET at {layer} m{m}", flush=True)
            break
        if layer not in state["lz"]:
            continue
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        inc = table[(layer, m)]
        x, _ = _lzk_x(m, k, gen, dev, state["lz"][layer]["ecols"])
        res, bad = [], []
        for c in [inc] + [c for c in _lzk_cands(layer, m, n, k) if c != inc]:
            if time.time() - t_start > LZK_BUDGET_S - 8:
                break
            try:
                if c != inc:
                    e = _lzk_check(c, layer, m, n, state, weights, gen)
                    if e:
                        bad.append(f"{_fmt(c)}:{e}")
                        continue
                res.append([_graph_time(lambda c=c: _run(c, layer, x, n, state), flush, 7), c])
            except Exception as ex:  # noqa: BLE001
                bad.append(f"{_fmt(c)}:{type(ex).__name__}:{str(ex)[:60]}")
                torch.cuda.synchronize()
        res.sort(key=lambda r: r[0])
        top = res[:4] + [r for r in res[4:] if r[1] == inc]
        for r in top:
            r[0] = _graph_time(lambda c=r[1]: _run(c, layer, x, n, state), flush, 25)
        top.sort(key=lambda r: r[0])
        t_inc = next((t for t, c in top if c == inc), float("nan"))
        win = top[0][1] if top else inc
        if win != inc and not (top[0][0] < t_inc - LZK_MARGIN):
            win = inc
        if win != inc:
            state["lz_inc"].setdefault((layer, m), inc)  # keep the plain-BF16 entry as the fallback
            table[(layer, m)] = win
            state["prec_alt"].pop((layer, m), None)  # lzk accumulates and reduces in FP32
        allr = sorted(res, key=lambda r: r[0])
        best_z = next((c for t, c in top if c[0] == "lzk"), None)
        if LZK_LAB and best_z is not None:  # patch cost probe: the same config without the exception patch (timing only)
            enc = state["lz"][layer]
            np_enc = dict(enc, nexc=0)
            t_np = _graph_time(lambda: _lzk_run(best_z[1], x, np_enc, n), flush, 25)
            t_b = _graph_time(lambda: _run(best_z, layer, x, n, state), flush, 25)
            print(f"LZKLAB {layer[:3]}{m} {_fmt(best_z)} patch {t_b:.2f} nopatch {t_np:.2f}", flush=True)
        print(f"LZK {layer[:3]}{m} inc={t_inc:.2f}:{_fmt(inc)} n={len(res)} bad={len(bad)} | "
              + " ".join(f"{t:.2f}:{_fmt(c)}" for t, c in top[:5]) + f" -> {_fmt(win)}"
              + (" | " + " ".join(f"{t:.1f}:{_fmt(c)}" for t, c in allr[4:12]) if len(allr) > 4 else "")
              + (f" | bad {' '.join(bad[:4])}" if bad else ""), flush=True)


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
    if not (LZK_TUNE or LZK_TABLE):
        return
    _set_smem_caps()
    LZK_ONE_PER_SM = WS_ONE_PER_SM
    if _lzk_build() is None:
        return
    state["lz_inc"] = {}
    _lzk_encode_all(state, weights)
    _lzk_apply(state, weights, LZK_TABLE)
    if LZK_TUNE:
        flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=weights["router"].device)
        try:
            _lzk_sweep(state, weights, t_start, flush)
        except Exception as e:  # noqa: BLE001
            print(f"[lzk] sweep FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.synchronize()
        del flush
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
