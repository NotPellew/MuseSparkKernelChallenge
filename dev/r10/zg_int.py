

# ======== appended: zg_int.py (dev/r10)
# ================================================================ zg dispatch: frozen table (+ optional in-prepare A/B)
# A (layer, bucket) uses zg only if the frozen ZG_TABLE says so (or, ZG_TUNE, it wins a same-run cold-L2 graph-replay A/B
# on this GPU by >= ZG_MARGIN) AND it is correct here: at the bucket's m and a smaller m of the bucket, twice, rel. error
# vs FP64 within 5e-3 and not above F.linear's by more than PREC_RATIO, finite, no pipeline error flag, one-hot probe
# rows on exception columns bit-exact. The previous entry stays the fallback (non-contiguous / misaligned x, m above
# the tile, layer not compressed).
ZG_TUNE = False
ZG_MARGIN = 0.3  # us
ZG_BUDGET_S = 230.0  # seconds since prepare() started
ZG_TABLE: dict = {}  # (layer, bucket) -> ("zg", (var, S, stages, evict))
ZG_SHAPES = [("unpooler", 128), ("pooler", 128), ("qkv_gate", 128), ("o", 128)]

_run_zg_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "zg":
        m, k = x.shape
        enc = state.get("zg", {}).get(layer)
        cfg = choice[1]
        ok = enc is not None and x.is_contiguous() and x.data_ptr() % 16 == 0 and _zg_ok(m, n, k, cfg)
        if ok:
            nt, rw, ncw, d, cn = ZG_VARS[cfg[0]]
            ok = n == enc["n"] and enc["geo"].get((64 * rw * ncw, cfg[1])) is not None
        if not ok:
            b = next((bb for bb in M_BUCKETS if m <= bb), M_BUCKETS[-1])
            inc = state.get("zg_inc", {}).get((layer, b), _default_choice(layer, m))
            return _run_zg_base(inc, layer, x, n, state, slot)
        return _zg_run(cfg, x, enc, n, state)
    return _run_zg_base(choice, layer, x, n, state, slot)


_fmt_zg_base = _fmt


def _fmt(c):
    return _zg_fmt(c) if c[0] == "zg" else _fmt_zg_base(c)


def _zg_enc(state, weights, layer):
    zs = state.setdefault("zg", {})
    if layer in zs:
        return zs[layer]
    w = weights[layer]
    t0 = time.time()
    enc, why = _zg_encode(w)
    if enc is not None:
        why = _zg_verify(w, enc)
    if why is not None:
        print(f"[zg] {layer}: PLAIN ({why})", flush=True)
        zs[layer] = None
        return None
    print(f"[zg] {layer}: q{enc['q']} exc {enc['nexc']} ({enc['nexc'] / w.numel() * 100:.4f}%) {time.time() - t0:.2f}s",
          flush=True)
    zs[layer] = enc
    return enc


def _zg_check(c, layer, m, n, state, weights, gen):
    """'' if config c is correct for (layer, m) here (see the section comment), else why."""
    w = weights[layer][:n]
    k = w.shape[1]
    enc = state["zg"][layer]
    i = M_BUCKETS.index(m)
    lo = M_BUCKETS[i - 1] + 1 if i else 1
    cols = enc["cols"][:256].tolist()
    for mm in sorted({m, lo + (m - lo) // 3}):
        x = torch.randn((mm, k), generator=gen, device=w.device)
        pr = list(range(0, mm, 3))
        for j, r in enumerate(pr):
            x[r].zero_()
            cc = int(cols[(j * 7919) % len(cols)]) if cols else (r * 7919) % k
            x[r, cc] = (-1) ** j * 2.0 ** (3 + j % 5)
        x = x.to(torch.bfloat16)
        ref = x.double() @ w.double().T
        rb = ref.to(torch.bfloat16).double()
        eb = float((F.linear(x, w).double() - rb).norm() / rb.norm())
        for _ in range(2):
            state["zg_err"].zero_()
            o = _run(c, layer, x, n, state)
            torch.cuda.synchronize()
            if int(state["zg_err"].max()):
                return f"pipeline error flag m{mm}"
            if o.dtype != torch.bfloat16 or tuple(o.shape) != (mm, n) or not bool(torch.isfinite(o).all()):
                return f"bad output m{mm}"
            ec = float((o.double() - rb).norm() / rb.norm())
            if not (ec < 5e-3 and ec <= max(PREC_FLOOR, PREC_RATIO * eb)):
                return f"err m{mm} {ec:.1e} (F.linear {eb:.1e})"
            if not torch.equal(o[pr], ref[pr].to(torch.bfloat16)):
                return f"probe rows m{mm}"
    return ""


def _zg_geo_ok(layer, m, n, cfg, state):
    enc = state.get("zg", {}).get(layer)
    if enc is None or not _zg_ok(m, n, enc["k"], cfg):
        return False
    var, s, st, ev = cfg
    nt, rw, ncw, d, cn = ZG_VARS[var]
    geo = _zg_geo(enc, 64 * rw * ncw, s)
    if geo is None:
        return False
    occ = _ZG.zg_occupancy(var, s, st, geo[1], geo[3])
    ctas = n // (64 * rw * ncw) * s
    # occ >= 1: the kernel launches here. Co-residency of all clusters is not needed for correctness (every cluster is
    # self-contained) and the A/B timing penalizes multi-wave grids, so no stricter filter (L4: it hid every CN 2 variant)
    return occ >= 1


def _zg_cands(layer, m, n, k, state):
    out, rej = [], []
    for var, (nt, rw, ncw, d, cn) in ZG_VARS.items():
        bm = 64 * rw * ncw
        for s in (1, 2, 3, 4, 6, 8):
            ctas = n // bm * s
            if ctas < 60 or ctas > 270 or s > k // 64 // 2:
                continue
            for st in (4, 6, 8):
                for ev in ((1, 0, 2) if cn > 1 else (1, 0)):  # ev 2 (CN 2): x halves loaded locally, no multicast
                    c = ("zg", (var, s, st, ev))
                    if _zg_geo_ok(layer, m, n, c[1], state):
                        out.append(c)
                    elif ev == 1:  # diagnostics: why a (variant, S, stages) is not timed
                        enc = state.get("zg", {}).get(layer)
                        geo = _zg_geo(enc, bm, s) if enc is not None and _zg_ok(m, n, k, c[1]) else None
                        occ = _ZG.zg_occupancy(var, s, st, geo[1], geo[3]) if geo is not None else None
                        rej.append(f"G{var}s{s}st{st}:{'ok?' if geo is None else 'occ'}{occ}/{ctas}")
    if rej:
        print(f"ZG {layer[:3]}{m} not timed: " + " ".join(rej[:24]), flush=True)
    return out


def _zg_adopt(state, key, c):
    state.setdefault("zg_inc", {})[key] = state["table"][key]
    state["table"][key] = c
    state["prec_alt"].pop(key, None)


def _zg_apply(state, weights, table):
    gen = torch.Generator(device=weights["router"].device).manual_seed(97531)
    for key, c in table.items():
        layer, m = key
        n = _n_for(layer, m, weights[layer].shape[0])
        if _zg_enc(state, weights, layer) is None or not _zg_geo_ok(layer, m, n, c[1], state):
            print(f"[zg] frozen {key} {_fmt(c)} cannot run here; keeping {_fmt(state['table'][key])}", flush=True)
            continue
        try:
            e = _zg_check(c, layer, m, n, state, weights, gen)
        except Exception as ex:  # noqa: BLE001
            e = f"{type(ex).__name__}: {str(ex)[:80]}"
            torch.cuda.synchronize()
        if e:
            print(f"[zg] frozen {key} {_fmt(c)} wrong here ({e}); keeping {_fmt(state['table'][key])}", flush=True)
            continue
        _zg_adopt(state, key, c)


def _zg_sweep(state, weights, t_start, flush):
    gen = torch.Generator(device=flush.device).manual_seed(11235)
    table = state["table"]
    for layer, m in ZG_SHAPES:
        if time.time() - t_start > ZG_BUDGET_S - 15:
            print(f"ZG BUDGET at {layer} m{m}", flush=True)
            break
        if _zg_enc(state, weights, layer) is None:
            continue
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        inc = table[(layer, m)]
        x = _synthetic_x(m, k, gen, flush.device)
        res, bad = [], []
        try:
            res.append([_graph_time(lambda: _run(inc, layer, x, n, state), flush, 7), inc])
        except Exception as ex:  # noqa: BLE001
            print(f"ZG {layer[:3]}{m} incumbent failed {type(ex).__name__}", flush=True)
            torch.cuda.synchronize()
            continue
        slow = state.setdefault("zg_slow", {})
        for c in _zg_cands(layer, m, n, k, state):
            if time.time() - t_start > ZG_BUDGET_S - 8:
                break
            sk = (c[1][0], c[1][3] & 2)
            if slow.get(sk):
                continue
            try:
                if sk not in slow:  # one wall-clock probe per variant: a pathological pipeline (e.g. a multicast
                    _run(c, layer, x, n, state)  # path the GPU runs far below speed) must not eat the prepare budget
                    torch.cuda.synchronize()  # (first launch: lazy module load; the second one is timed)
                    t0 = time.time()
                    _run(c, layer, x, n, state)
                    torch.cuda.synchronize()
                    dt = time.time() - t0
                    slow[sk] = dt > 0.005
                    if slow[sk]:
                        bad.append(f"G{c[1][0]}:slow {dt * 1e3:.0f}ms")
                        continue
                e = _zg_check(c, layer, m, n, state, weights, gen)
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
        if win != inc and not (top[0][0] < t_inc - ZG_MARGIN):
            win = inc
        if win != inc:
            _zg_adopt(state, (layer, m), win)
        allr = sorted(res, key=lambda r: r[0])
        lab = ""
        bz = next((c for t, c in top if c[0] == "zg"), None)
        if bz is not None:  # patch cost probe: the same config with empty exception lists (timing only, output wrong)
            try:
                enc = state["zg"][layer]
                var, s_, st_, ev_ = bz[1]
                key = (64 * ZG_VARS[var][1] * ZG_VARS[var][2], s_)
                exl, cap, stride, chmax = enc["geo"][key]
                np_enc = dict(enc, geo={key: (torch.zeros_like(exl), cap, stride, chmax)})
                t_np = _graph_time(lambda: _zg_run(bz[1], x, np_enc, n, state), flush, 25)
                t_b = _graph_time(lambda: _zg_run(bz[1], x, enc, n, state), flush, 25)
                lab = f" | LAB {_fmt(bz)} patch {t_b:.2f} nopatch {t_np:.2f}"
            except Exception as ex:  # noqa: BLE001
                lab = f" | LAB failed {type(ex).__name__}"
                torch.cuda.synchronize()
        print(f"ZG {layer[:3]}{m} inc={t_inc:.2f}:{_fmt(inc)} n={len(res)} bad={len(bad)} | "
              + " ".join(f"{t:.2f}:{_fmt(c)}" for t, c in top[:5]) + f" -> {_fmt(win)}" + lab
              + (" | " + " ".join(f"{t:.1f}:{_fmt(c)}" for t, c in allr[4:14]) if len(allr) > 4 else "")
              + (f" | bad {' '.join(bad[:4])}" if bad else ""), flush=True)


def _zg_post(state, weights, t_start):
    if not (ZG_TUNE or ZG_TABLE) or _zg_build() is None:
        return
    state["zg_err"] = torch.zeros(4, dtype=torch.int32, device=weights["router"].device)
    _zg_apply(state, weights, ZG_TABLE)
    if ZG_TUNE:
        flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=weights["router"].device)
        try:
            _zg_sweep(state, weights, t_start, flush)
        except Exception as e:  # noqa: BLE001
            print(f"[zg] sweep FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.synchronize()
        del flush
    used = {(l, c[1]) for (l, _), c in state["table"].items() if c[0] == "zg"}
    zs = {}
    for l, enc in state.get("zg", {}).items():
        cf = [cfg for (ll, cfg) in used if ll == l]
        if enc is None or not cf:
            continue
        geo = {(64 * ZG_VARS[cfg[0]][1] * ZG_VARS[cfg[0]][2], cfg[1]) for cfg in cf}
        zs[l] = {kk: enc[kk] for kk in ("wz", "q", "q4", "neg_wa", "nexc", "n", "k")}
        zs[l]["geo"] = {g: v for g, v in enc["geo"].items() if g in geo}
        zs[l]["cols"] = enc["cols"][:256].clone()
    state["zg"] = zs
    for (l, m), c in state["table"].items():  # warm the smallest m of each zg bucket
        if c[0] == "zg":
            i = M_BUCKETS.index(m)
            lo = M_BUCKETS[i - 1] + 1 if i else 1
            _run(c, l, torch.zeros((lo, weights[l].shape[1]), device=weights[l].device, dtype=torch.bfloat16),
                 _n_for(l, lo, weights[l].shape[0]), state)
    torch.cuda.synchronize()
    print("[zg-table] " + repr({kk: c for kk, c in sorted(state["table"].items()) if c[0] == "zg"}), flush=True)


_post_prepare_zg_base = _post_prepare


def _post_prepare(state, weights, t_start):
    _post_prepare_zg_base(state, weights, t_start)
    try:
        _zg_post(state, weights, t_start)
    except Exception as e:  # noqa: BLE001
        print(f"[zg] post FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
        torch.cuda.synchronize()
