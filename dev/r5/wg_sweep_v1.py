# ================================================================ r5: wg in-prepare A/B per (layer, bucket) vs the incumbent (r3f1's table)
WG_TUNE = True
WG_MARGIN = 0.3  # us: adopt only wins of at least this much (same-run cold-L2 graph replay, 25 reps)
WG_BUDGET_S = 275.0
WG_TABLE: dict = {}  # frozen winners (filled in the frozen candidate)
WG_SHAPES = [("qkv_gate", 128), ("pooler", 128), ("qkv_gate", 256), ("pooler", 256), ("unpooler", 256),
             ("unpooler", 128), ("o", 256), ("o", 128)]
WG_STAGES = {0: 6, 1: 4, 2: 4, 3: 8, 4: 5}  # ~192-200 KB of ring per variant (1 CTA/SM)


def _wg(var, sp, st=None, ev=0):
    return ("wg", (var, sp, WG_STAGES[var] if st is None else st, ev))


def _wg_cands(layer, m):
    if m == 128:
        return {"qkv_gate": [_wg(0, 7), _wg(0, 6), _wg(1, 14), _wg(1, 12), _wg(3, 3), _wg(0, 7, ev=1), _wg(0, 7, ev=3),
                             _wg(0, 7, 4)],
                "pooler": [_wg(0, 4), _wg(0, 3), _wg(1, 8), _wg(3, 2), _wg(3, 1), _wg(0, 4, ev=1), _wg(0, 4, ev=3)],
                "unpooler": [_wg(0, 2), _wg(0, 1), _wg(1, 4), _wg(3, 1), _wg(0, 2, ev=3)],
                "o": [_wg(0, 2), _wg(0, 1), _wg(1, 4), _wg(3, 1)]}[layer]
    return {"qkv_gate": [_wg(2, 7), _wg(2, 6), _wg(4, 3), _wg(2, 7, ev=1), _wg(2, 7, ev=3), _wg(2, 5)],
            "pooler": [_wg(2, 4), _wg(2, 3), _wg(4, 2), _wg(4, 1), _wg(2, 4, ev=1), _wg(2, 4, ev=3)],
            "unpooler": [_wg(2, 2), _wg(2, 1), _wg(4, 1), _wg(2, 2, ev=3)],
            "o": [_wg(2, 2), _wg(2, 1), _wg(4, 1)]}[layer]


def _wg_inputs(layer, m, k, n, w, gen, dev):
    """Check inputs at the bucket's m, a middle m and the smallest m of the bucket: (x, BF16-rounded FP64 reference,
    F.linear's error against it, unrounded reference rows for the probe check)."""
    i = M_BUCKETS.index(m)
    lo = M_BUCKETS[i - 1] + 1
    res = []
    for mm in (m, lo + (m - lo) // 3, lo):
        x = _synthetic_x(mm, k, gen, dev)
        r64 = x.double() @ w.double().T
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
            if o.dtype != torch.bfloat16 or tuple(o.shape) != (mm, n) or not bool(torch.isfinite(o).all()):
                return f"bad m{mm}"
            err = float((o.double() - rb).norm() / rb.norm())
            pr = list(range(0, mm, 5))
            perr = float(((o[pr].double() - r64[pr]).norm(dim=1) / r64[pr].norm(dim=1)).max())
            if not (err <= max(PREC_FLOOR, PREC_RATIO * eb) and perr < 1e-3):
                return f"err m{mm} {err:.1e}/{eb:.1e}/{perr:.1e}"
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
