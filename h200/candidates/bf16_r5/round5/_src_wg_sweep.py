# h200: source module (not a submission): wg in-prepare sweep / frozen-table apply / LAB null-mode probes
# ================================================================ r5: wg in-prepare A/B per (layer, bucket) vs the incumbent (r3f1's table)
WG_TUNE = True
WG_LAB = False  # fixed-cost probes after the sweep (no effect on the table)
WG_MARGIN = 0.3  # us: adopt only wins of at least this much (same-run cold-L2 graph replay, 25 reps)
WG_BUDGET_S = 275.0
WG_TABLE: dict = {}  # frozen winners (filled in the frozen candidate)
WG_SHAPES = [("router", 128), ("router", 256), ("router", 32), ("router", 16), ("qkv_gate", 128), ("pooler", 128),
             ("unpooler", 128), ("o", 128), ("unpooler", 32), ("unpooler", 16), ("pooler", 32), ("qkv_gate", 32),
             ("pooler", 16), ("qkv_gate", 16), ("o", 32), ("o", 16), ("qkv_gate", 8), ("pooler", 8), ("qkv_gate", 1),
             ("pooler", 1), ("unpooler", 8), ("unpooler", 1), ("o", 8), ("o", 1), ("qkv_gate", 256), ("pooler", 256),
             ("unpooler", 256), ("o", 256)]
# ring stages per variant: ~180-200 KB (1 CTA/SM) for the BF16 streams; router splits only have 2-16 k-blocks
WG_STAGES = {0: 6, 1: 4, 2: 4, 3: 8, 4: 5, 5: 4, 6: 4, 7: 4, 8: 4, 9: 4, 10: 4, 11: 10, 12: 5, 13: 11, 14: 5, 15: 12,
             16: 5, 17: 12, 18: 6, 19: 10, 20: 11, 21: 12, 22: 4, 23: 5}


def _wg(var, sp, st=None, ev=0):
    return ("wg", (var, sp, WG_STAGES[var] if st is None else st, ev))


def _wg_cands(layer, m):
    P, C = 4, 132  # P: W prepacked, split-K through global slots; C: P + split-K inside a cluster of S CTAs over DSMEM
    if layer == "router":
        return {16: [_wg(10, 16, 8, ev=C), _wg(10, 16, 4, ev=C), _wg(10, 8, 8, ev=C), _wg(10, 16, 8, ev=P)],
                32: [_wg(5, 16, 8, ev=C), _wg(5, 16, 4, ev=C), _wg(5, 8, 8, ev=C), _wg(5, 16, 8, ev=P)],
                128: [_wg(7, 16, 6, ev=C), _wg(7, 16, 4, ev=C), _wg(7, 8, 8, ev=C), _wg(7, 16, 2, ev=C), _wg(9, 16, 4, ev=C),
                      _wg(7, 16, 6, ev=P)],
                256: [_wg(8, 16, 4, ev=C), _wg(8, 8, 4, ev=C), _wg(8, 16, 2, ev=C), _wg(8, 16, 4, ev=P)]}.get(m, [])
    if m <= 32:
        v2, v1 = {32: (11, 17), 16: (13, None), 8: (15, None), 1: (15, None)}[m]
        n = 1024 if layer == "unpooler" and m <= 8 else {"qkv_gate": 2304, "pooler": 4096, "unpooler": 8192, "o": 8192}[layer]
        k = {"qkv_gate": 8192, "pooler": 8192, "unpooler": 4096, "o": 1024}[layer]
        tiles = n // 128
        sp = max(1, min(132 // tiles, k // 64 // 2, 16))
        c = [_wg(v2, sp, ev=C), _wg(v2, sp, 4, ev=C)] if sp > 1 else [_wg(v2, 1, ev=P)]
        if sp > 2:
            c.append(_wg(v2, sp // 2, ev=C))
        if v1 is not None:
            sp1 = max(1, min(132 // (n // 64), k // 64 // 2, 16))
            c.append(_wg(v1, sp1, ev=C if sp1 > 1 else P))
        return c
    if m == 128:
        return {"qkv_gate": [_wg(0, 4, ev=C), _wg(3, 3, ev=C), _wg(0, 6, 4, ev=C), _wg(3, 2, ev=C), _wg(0, 6, ev=P)],
                "pooler": [_wg(3, 2, ev=C), _wg(0, 4, 4, ev=C), _wg(0, 2, ev=C), _wg(3, 2, ev=P)],
                "unpooler": [_wg(0, 2, ev=C), _wg(3, 1, ev=P), _wg(0, 2, 4, ev=C)],
                "o": [_wg(0, 2, ev=C), _wg(3, 1, ev=P)]}[layer]
    return {"qkv_gate": [_wg(2, 4, ev=C), _wg(4, 3, ev=C), _wg(4, 3, 3, ev=C)],
            "pooler": [_wg(4, 2, ev=C), _wg(2, 2, ev=C)],
            "unpooler": [_wg(4, 1, ev=P), _wg(2, 2, ev=C)],
            "o": [_wg(4, 1, ev=P), _wg(2, 2, ev=C)]}[layer]


def _wg_lab(state, weights, t_start, flush):
    """Fixed-cost probes: null mode (N: no loads, no MMA; launch + prologue + split-K reduce only) vs the real kernel."""
    dev = flush.device
    N = 64
    probes = [("router", 128, [_wg(7, 1, 6, ev=4 | N), _wg(7, 16, 6, ev=20 | N), _wg(7, 16, 6, ev=4 | N),
                               _wg(7, 32, 4, ev=20 | N), _wg(7, 16, 2, ev=20 | N), _wg(7, 16, 6, ev=20)]),
              ("unpooler", 1, [_wg(15, 1, 12, ev=4 | N), _wg(15, 1, 2, ev=4 | N), _wg(15, 16, 12, ev=20 | N),
                               _wg(15, 16, 12, ev=4 | N), _wg(15, 16, 12, ev=20)]),
              ("qkv_gate", 128, [_wg(0, 1, 6, ev=4 | N), _wg(3, 1, 8, ev=4 | N), _wg(3, 1, 2, ev=4 | N),
                                 _wg(0, 6, 6, ev=20 | N), _wg(0, 6, 6, ev=20)])]
    for layer, m, cands in probes:
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        x = torch.randn((m, k), device=dev).to(torch.bfloat16)
        res = [f"inc={_graph_time(lambda: _run(state['table'][(layer, m)], layer, x, n, state), flush, 15):.2f}"]
        for c in cands:
            if time.time() - t_start > WG_BUDGET_S - 5:
                break
            try:
                if not _wg_ok(m, n, k, c[1]):
                    res.append(f"{_fmt(c)}:notok")
                    continue
                _run(c, layer, x, n, state)
                torch.cuda.synchronize()
                res.append(f"{_fmt(c)}={_graph_time(lambda c=c: _run(c, layer, x, n, state), flush, 15):.2f}")
            except Exception as ex:  # noqa: BLE001
                res.append(f"{_fmt(c)}:{type(ex).__name__}")
                torch.cuda.synchronize()
        print(f"WGLAB {layer[:3]}{m} " + " ".join(res), flush=True)
    state["wg_err"].zero_()


def _wg_inputs(layer, m, k, n, w, gen, dev):
    """Check inputs at the bucket's m, a middle m and the smallest m of the bucket: (x, BF16-rounded FP64 reference,
    F.linear's error against it, unrounded reference rows for the probe check)."""
    i = M_BUCKETS.index(m)
    lo = M_BUCKETS[i - 1] + 1 if i else 1
    res = []
    for mm in sorted({m, lo + (m - lo) // 3, lo}, reverse=True):
        x = _synthetic_x(mm, k, gen, dev)
        r64 = x.double() @ w.double().T
        if w.dtype == torch.float32:  # router: absolute bound vs the FP64 reference (hi + lo passes at ~3e-6)
            res.append((x, r64, None, r64))
            continue
        rb = r64.to(torch.bfloat16).double()
        eb = float((F.linear(x, w).double() - rb).norm() / rb.norm())
        res.append((x, rb, eb, r64))
    return res


def _wg_check(c, layer, n, state, inputs):
    for x, rb, eb, r64 in inputs:
        mm = x.shape[0]
        for _ in range(2):
            state["wg_err"].zero_()
            o = _run(c, layer, x, n, state)
            torch.cuda.synchronize()
            fl = int(state["wg_err"].max())
            if fl:
                state["wg_err"].zero_()
                return f"timeout{fl} m{mm}"
            dt = torch.float32 if eb is None else torch.bfloat16
            if o.dtype != dt or tuple(o.shape) != (mm, n) or not bool(torch.isfinite(o).all()):
                return f"bad m{mm}"
            err = float((o.double() - rb).norm() / rb.norm())
            pr = list(range(0, mm, 5))
            perr = float(((o[pr].double() - r64[pr]).norm(dim=1) / r64[pr].norm(dim=1)).max())
            if not ((err <= 2e-5 and perr < 2e-4) if eb is None else (err <= max(PREC_FLOOR, PREC_RATIO * eb) and perr < 1e-3)):
                return f"err m{mm} {err:.1e}/{eb or 0:.1e}/{perr:.1e}"
    return None


def _wg_sweep(state, weights, t_start, flush):
    dev = flush.device
    gen = torch.Generator(device=dev).manual_seed(13579)
    table = state["table"]
    for layer, m in WG_SHAPES:
        if time.time() - t_start > WG_BUDGET_S - 25:
            print(f"WG BUDGET at {layer} m{m}", flush=True)
            break
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        inc = table[(layer, m)]
        inputs = _wg_inputs(layer, m, k, n, weights[layer][:n], gen, dev)
        if not _wg_cands(layer, m):
            continue
        x = inputs[0][0]
        res, bad = [], []
        for c in [inc] + [cc for cc in _wg_cands(layer, m) if cc != inc]:
            if time.time() - t_start > WG_BUDGET_S - 10:
                break
            try:
                if c != inc:
                    if not _wg_ok(m, n, k, c[1]) or _try_choice(c, layer, x, n, state) is None:
                        bad.append(f"{_fmt(c)}:launch")
                        continue
                    e = _wg_check(c, layer, n, state, inputs)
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
        if win != inc and not (top[0][0] < t_inc - WG_MARGIN):
            win = inc
        table[(layer, m)] = win
        if win != inc:
            state["prec_alt"].pop((layer, m), None)
        allr = sorted(res, key=lambda r: r[0])
        print(f"WG {layer[:3]}{m} inc={t_inc:.2f}:{_fmt(inc)} n={len(res)} bad={len(bad)} | "
              + " ".join(f"{t:.2f}:{_fmt(c)}" for t, c in top[:5]) + f" -> {_fmt(win)}"
              + (" | " + " ".join(f"{t:.1f}:{_fmt(c)}" for t, c in allr[4:12]) if len(allr) > 4 else "")
              + (f" | bad {' '.join(bad[:6])}" if bad else ""), flush=True)


def _wg_apply(state, weights, table):
    """Frozen WG_TABLE entries: adopt each after it runs and is correct here (else keep the incumbent)."""
    dev = weights["router"].device
    gen = torch.Generator(device=dev).manual_seed(97531)
    for key, c in table.items():
        layer, m = key
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        x = torch.zeros((m, k), device=dev, dtype=torch.bfloat16)
        if not _wg_ok(m, n, k, c[1]) or _try_choice(c, layer, x, n, state) is None:
            print(f"[wg] frozen {key} {_fmt(c)} does not run here; keeping {_fmt(state['table'][key])}", flush=True)
            continue
        e = _wg_check(c, layer, n, state, _wg_inputs(layer, m, k, n, weights[layer][:n], gen, dev))
        if e:
            print(f"[wg] frozen {key} {_fmt(c)} wrong here ({e}); keeping {_fmt(state['table'][key])}", flush=True)
            continue
        state["table"][key] = c
        state["prec_alt"].pop(key, None)


_post_prepare_r3 = _post_prepare


def _post_prepare(state, weights, t_start):
    _post_prepare_r3(state, weights, t_start)
    if _wg_build() is None:
        return
    _wg_state(state, weights["router"].device)
    _wg_apply(state, weights, WG_TABLE)
    if WG_TUNE:
        flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=weights["router"].device)
        try:
            _wg_sweep(state, weights, t_start, flush)
            if WG_LAB:
                _wg_lab(state, weights, t_start, flush)
        except Exception as e:  # noqa: BLE001
            print(f"[wg] sweep FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.synchronize()
        del flush
    used = [(k, c) for k, c in state["table"].items() if c[0] == "wg"]
    if not used:
        for key in ("wg_ws", "wg_cnt", "wg_err", "wg_regs"):
            state.pop(key, None)
    for (l, m), c in used:  # warm the smallest m of each bucket
        i = M_BUCKETS.index(m)
        lo = M_BUCKETS[i - 1] + 1 if i else 1
        _run(c, l, torch.zeros((lo, weights[l].shape[1]), device=weights[l].device, dtype=torch.bfloat16),
             _n_for(l, lo, weights[l].shape[0]), state)
    torch.cuda.synchronize()
    print("[wg-table] " + repr({k: c for k, c in sorted(used)}), flush=True)
    print("[table+r5] " + "; ".join(f"{l[:3]}{m}:{_fmt(c)}" for (l, m), c in sorted(state["table"].items())),
          flush=True)
