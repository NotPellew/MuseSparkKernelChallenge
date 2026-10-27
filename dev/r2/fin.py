# ================================================================ r2 check D: frozen A/B tables + same-run finalists sweep
# Frozen: lsk winners of 126c2749871c45e4 (LSK_TABLE), Triton TMA winners of 6139a01c36284bd0 (TMA_TABLE). Then, on the
# shapes where A, B and C's candidates are close or untested, every finalist is timed in the same run (cold-L2 graph
# replay, as the judge) and the fastest is adopted if it beats the incumbent by FIN_MARGIN.
FIN_TUNE = True
FIN_MARGIN = 0.15
FIN_BUDGET_S = 240.0
TMA_TABLE: dict = {
    ('o', 8): ('tma', (16, 64, 256, 1, 4, 4, 1, 0)),
    ('o', 16): ('tma', (16, 64, 256, 1, 4, 4, 1, 0)),
    ('o', 32): ('tma', (32, 64, 256, 1, 4, 4, 1, 0)),
    ('o', 64): ('tma', (64, 64, 128, 1, 4, 4, 0, 0)),
    ('router', 64): ('tma', (64, 64, 64, 33, 4, 4, 0, 1)),
    ('router', 128): ('tma', (128, 64, 64, 33, 4, 4, 0, 1)),
    ('router', 256): ('tma', (128, 64, 64, 16, 4, 4, 0, 1)),
}


def _tma_apply(state, weights, table):
    dev = weights["router"].device
    for key, c in table.items():
        layer, m = key
        n_full, k = weights[layer].shape
        ok = True
        i = M_BUCKETS.index(m)
        for mm in (m, M_BUCKETS[i - 1] + 1 if i else 1):  # both Triton M specializations of the bucket
            cc = _try_choice(c, layer, torch.zeros((mm, k), device=dev, dtype=torch.bfloat16), _n_for(layer, mm, n_full),
                             state)
            ok = ok and cc == c
        if ok:
            state["table"][key] = c
            state["prec_alt"].pop(key, None)  # tma accumulates and reduces in FP32


def _aws(c):
    """The same TMA router config with the self-resetting workspace instead of atomics into a zero-filled output."""
    return ("tma", c[1][:7] + (2,))


def _fin_cands(layer, m, n, k, inc, state):
    out = []
    lc = _lsk_cands(layer, m, n, k) if _LSK is not None else []
    if layer == "router":
        if m <= 32:
            out += lc
            if m == 32:
                tc = ("tma", (32, 64, 128, 16, 4, 5, 1, 1))
                out += [tc, _aws(tc)]
        else:
            if inc[0] == "tma":
                out.append(_aws(inc))
            bm = 64 if m <= 64 else 128
            for split in ((33, 16) if m <= 128 else (16, 8)):
                c = ("tma", (bm, 64, 64, split, 4, 4, 0, 1))
                out += [c, _aws(c)]
            out.append(TUNED_V2[("router", m)])  # Triton skinny re-tile (A)
            out += _sk_cands(layer, m, n, k, TUNED_V2[("router", m)])
    elif layer == "o":
        out += lc
        out.append(TUNED_V2[("o", m)])
    else:
        out += lc
        if m == 32 and layer in ("qkv_gate", "pooler"):
            out += _sk_cands(layer, m, n, k, TUNED_V2[(layer, m)])
            out.append(TUNED_V2[(layer, m)])
            if layer == "pooler":
                out.append(("tma", (32, 64, 256, 2, 4, 4, 1, 0)))
    seen, res = {inc}, []
    for c in out:
        if c not in seen:
            seen.add(c)
            res.append(c)
    return res


FIN_SHAPES = [("router", 256), ("router", 128), ("qkv_gate", 32), ("pooler", 32), ("router", 32), ("o", 32), ("o", 8),
              ("o", 16), ("router", 64), ("qkv_gate", 16), ("pooler", 16), ("unpooler", 32), ("unpooler", 16),
              ("router", 16)]


def _fin_sweep(state, weights, t_start, flush):
    gen = torch.Generator(device=flush.device).manual_seed(13579)
    lines, table = [], state["table"]
    for layer, m in FIN_SHAPES:
        if time.time() - t_start > FIN_BUDGET_S - 20:
            lines.append(f"BUDGET at {layer} m{m}")
            break
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        x = _synthetic_x(m, k, gen, flush.device)
        ref = x.double() @ weights[layer][:n].double().T
        tol = 2e-5 if layer == "router" else 5e-3
        inc = table[(layer, m)]
        res, bad, errs = [], 0, []
        for choice in [inc] + _fin_cands(layer, m, n, k, inc, state):
            if time.time() - t_start > FIN_BUDGET_S:
                break
            c = choice if choice[0] in ("lsk", "cublas", "cublas_t", "addmm", "tg") else _try_choice(choice, layer, x, n, state)
            if c is None:
                bad += 1
                continue
            try:
                outs = [_run(c, layer, x, n, state) for _ in range(2)]  # 2 calls: self-resetting workspaces stay clean
                torch.cuda.synchronize()
                err = max(float((o.double() - ref).norm() / ref.norm()) for o in outs)
                if not err < tol or not bool(torch.isfinite(outs[0]).all()):
                    bad += 1
                    errs.append(f"{_fmt(c)}:e{err:.1e}")
                    continue
                if c[0] in PREC_GUARD:  # no less precise than F.linear (SGLang's call) at this m
                    rb = ref.to(torch.bfloat16).double()
                    ec = float((outs[0].double() - rb).norm() / rb.norm())
                    eb = float((F.linear(x, weights[layer][:n]).double() - rb).norm() / rb.norm())
                    if ec > max(PREC_FLOOR, PREC_RATIO * eb):
                        bad += 1
                        errs.append(f"{_fmt(c)}:prec{ec:.1e}>{eb:.1e}")
                        continue
                res.append([_graph_time(lambda c=c: _run(c, layer, x, n, state), flush, 7), c])
            except Exception as e:  # noqa: BLE001
                bad += 1
                errs.append(f"{_fmt(c)}:{type(e).__name__}")
                torch.cuda.synchronize()
        res.sort(key=lambda r: r[0])
        top = res[:4] + [r for r in res[4:] if r[1] == inc]
        for r in top:
            r[0] = _graph_time(lambda c=r[1]: _run(c, layer, x, n, state), flush, 25)
        top.sort(key=lambda r: r[0])
        t_inc = next((t for t, c in top if c == inc), float("nan"))
        win = top[0][1] if top else inc
        if win != inc and not (top[0][0] < t_inc - FIN_MARGIN):
            win = inc
        if win != inc:
            o = _run(win, layer, x, n, state)
            torch.cuda.synchronize()
            if not float((o.double() - ref).norm() / ref.norm()) < tol:
                win = inc
        table[(layer, m)] = win
        if win != inc:
            state["prec_alt"].pop((layer, m), None)
        allr = sorted(res, key=lambda r: r[0])
        lines.append(f"FIN {layer[:3]}{m} inc={t_inc:.2f}:{_fmt(inc)} n={len(res)} bad={bad} | "
                     + " ".join(f"{t:.2f}:{_fmt(c)}" for t, c in top[:4]) + f" -> {_fmt(win)}"
                     + (" | " + " ".join(f"{t:.1f}:{_fmt(c)}" for t, c in allr[4:9]) if len(allr) > 4 else "")
                     + (f" | bad {' '.join(errs[:2])}" if errs else ""))
    print("\n".join(lines), flush=True)


def _post_prepare(state, weights, t_start):
    try:
        _lsk_post(state, weights, t_start)  # LSK_TUNE False: frozen LSK_TABLE only
    except Exception as e:  # noqa: BLE001
        print(f"[lsk] post FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
        torch.cuda.synchronize()
    _tma_apply(state, weights, TMA_TABLE)
    if FIN_TUNE:
        flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=weights["router"].device)
        try:
            _fin_sweep(state, weights, t_start, flush)
        except Exception as e:  # noqa: BLE001
            print(f"[fin] sweep FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.synchronize()
        del flush
    _sk_post(state, weights, t_start)  # SK_TUNE False: SK_TABLE only; warms sk entries, drops unused sk slots
    used = {("tma", l, m, c[1]) for (l, m), c in state["table"].items() if c[0] == "tma" and c[1][7] == 2}
    used |= {(l, m, c[1]) for (l, m), c in state["table"].items() if c[0] == "sk"}
    state["sk_slots"] = {k: v for k, v in state.get("sk_slots", {}).items() if k in used}
    if "lp" in state:
        lused = {l for (l, _), c in state["table"].items() if c[0] == "lsk"}
        state["lp"] = {l: w for l, w in state["lp"].items() if l in lused}
    for (l, m), c in state["table"].items():  # warm the smallest m of each bucket (second Triton M specialization)
        i = M_BUCKETS.index(m)
        lo = M_BUCKETS[i - 1] + 1 if i else 1
        _run(c, l, torch.zeros((lo, weights[l].shape[1]), device=weights[l].device, dtype=torch.bfloat16),
             _n_for(l, lo, weights[l].shape[0]), state)
    state["slots"] = _split_slots(state)
    torch.cuda.synchronize()
    print("[table+] " + "; ".join(f"{l[:3]}{m}:{_fmt(c)}" for (l, m), c in sorted(state["table"].items())), flush=True)
