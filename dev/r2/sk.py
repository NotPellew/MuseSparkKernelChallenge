# ================================================================ sk: one-kernel split-K / stream-K skinny GEMM (r2)
# Same swap-AB tiles as _skinny_kernel (W rows on the MMA M side, tokens on N, BF16 in, FP32 accumulate), but
#  * 1-D grid of G CTAs; CTA p owns k-block units [p*T/G, (p+1)*T/G) of T = tiles * nkb. G = tiles * SPLIT is plain
#    split-K (each CTA inside one tile); STREAM=True allows any G (stream-K: a CTA may finish one tile and start the
#    next, e.g. exactly 132 CTAs for qkv's 36 tiles).
#  * MODE 0 (split-K only): partial tiles go to a workspace slot per split; the CTA completing the tile's k-block count
#    sums ALL slots with independent loads (static_range, one L2 round trip instead of SPLIT dependent ones), fixed
#    order -> deterministic; no atomics on the output, no memset kernel (the router needs no zero-filled output).
#  * MODE 1: FP32 atomics into a zeroed workspace tile; the completing CTA copies the tile out and re-zeroes it (and its
#    counter), so the workspace is zero again after every call: one kernel, no memset node.
# A CTA that owns a whole tile stores directly. Counters count k-blocks, so stream-K's uneven pieces work unchanged.
# cfg = (BN, BM, BK, G_or_split, nw, ns, evict, mode, stream)  [stream=0: 4th field is SPLIT; 1: it is G]
SK_TUNE = True
SK_MARGIN = 0.15  # us (same-run graph replay, cold L2) an sk config must beat the incumbent by
SK_BUDGET_S = 250.0
SK_TABLE: dict = {}  # frozen winners: (layer, bucket) -> ("sk", cfg)


@triton.jit
def _sk_piece(x_ptr, w_ptr, w2_ptr, out_ptr, ws_ptr, cnt_ptr, pid, u, u_end, M, nkb, ntn,
              stride_xm, stride_wn, stride_om,
              BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, HILO: tl.constexpr,
              EVICT: tl.constexpr, MODE: tl.constexpr, SPLIT: tl.constexpr):
    tile = u // nkb
    kb_lo = u - tile * nkb
    kb_hi = tl.minimum(u_end - tile * nkb, nkb)
    pid_m = tile // ntn
    pid_n = tile - pid_m * ntn
    offs_nl = tl.arange(0, BLOCK_N)
    offs_ml = tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = pid_n * BLOCK_N + offs_nl
    offs_m = pid_m * BLOCK_M + offs_ml
    k0 = kb_lo * BLOCK_K
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k)[None, :]
    w2_ptrs = w2_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k)[None, :]
    x_ptrs = x_ptr + offs_m[None, :] * stride_xm + (k0 + offs_k)[:, None]
    m_mask = offs_m[None, :] < M
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for _ in range(kb_lo, kb_hi):
        xt = tl.load(x_ptrs, mask=m_mask, other=0.0)
        if EVICT:
            w = tl.load(w_ptrs, eviction_policy="evict_first")
        else:
            w = tl.load(w_ptrs)
        acc = tl.dot(w, xt, acc)
        if HILO:
            if EVICT:
                w2 = tl.load(w2_ptrs, eviction_policy="evict_first")
            else:
                w2 = tl.load(w2_ptrs)
            acc = tl.dot(w2, xt, acc)
            w2_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
        x_ptrs += BLOCK_K
    out_ptrs = out_ptr + offs_m[None, :] * stride_om + offs_n[:, None]
    nmine = kb_hi - kb_lo
    E: tl.constexpr = BLOCK_N * BLOCK_M
    idx = offs_nl[:, None] * BLOCK_M + offs_ml[None, :]
    if nmine == nkb:
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask)
    else:
        if MODE == 1:
            base = ws_ptr + tile * E
            tl.atomic_add(base + idx, acc, mask=m_mask, sem="relaxed", scope="gpu")
        else:
            base = ws_ptr + tile * (SPLIT * E)
            tl.store(base + (pid - tile * SPLIT) * E + idx, acc, mask=m_mask)
        tl.debug_barrier()
        done = tl.atomic_add(cnt_ptr + tile, nmine, sem="acq_rel", scope="gpu")
        if done + nmine == nkb:
            if MODE == 1:
                tot = tl.load(base + idx, mask=m_mask, other=0.0, cache_modifier=".cg")
                tl.store(base + idx, tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32), mask=m_mask)
            else:
                tot = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
                for s in tl.static_range(SPLIT):
                    tot += tl.load(base + s * E + idx, mask=m_mask, other=0.0, cache_modifier=".cg")
            tl.store(out_ptrs, tot.to(out_ptr.dtype.element_ty), mask=m_mask)
            tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")
    return tile * nkb + kb_hi


@triton.jit
def _sk_kernel(x_ptr, w_ptr, w2_ptr, out_ptr, ws_ptr, cnt_ptr, M, nkb, ntn, T, G,
               stride_xm, stride_wn, stride_om,
               BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, HILO: tl.constexpr,
               EVICT: tl.constexpr, MODE: tl.constexpr, SPLIT: tl.constexpr, STREAM: tl.constexpr):
    pid = tl.program_id(0)
    u = pid * T // G
    u_end = (pid + 1) * T // G
    if STREAM:
        while u < u_end:
            u = _sk_piece(x_ptr, w_ptr, w2_ptr, out_ptr, ws_ptr, cnt_ptr, pid, u, u_end, M, nkb, ntn,
                          stride_xm, stride_wn, stride_om, BLOCK_N, BLOCK_M, BLOCK_K, HILO, EVICT, MODE, SPLIT)
    else:
        _sk_piece(x_ptr, w_ptr, w2_ptr, out_ptr, ws_ptr, cnt_ptr, pid, u, u_end, M, nkb, ntn,
                  stride_xm, stride_wn, stride_om, BLOCK_N, BLOCK_M, BLOCK_K, HILO, EVICT, MODE, SPLIT)


def _sk_geom(m, n, k, cfg):
    bn, bm, bk, gs, nw, ns, ev, mode, stream = cfg
    nkb = k // bk
    ntn = n // bn
    tiles = ntn * -(-m // bm)
    g = gs if stream else tiles * gs
    return nkb, ntn, tiles, g


def _sk_ok(m, n, k, cfg, slot=None):
    bn, bm, bk, gs, nw, ns, ev, mode, stream = cfg
    if n % bn or k % bk or gs < 1:
        return False
    nkb, ntn, tiles, g = _sk_geom(m, n, k, cfg)
    if stream and (mode != 1 or g > tiles * nkb):
        return False
    if not stream and gs > nkb:
        return False
    need_ws = tiles * bn * bm * (1 if mode == 1 else gs)
    ws_cap, cnt_cap = (0, 0) if slot is None else (slot[0].numel(), slot[1].numel())
    return need_ws <= ws_cap and tiles <= cnt_cap


def _sk(x, w, w2, cfg, slot, out_dtype):
    m, k = x.shape
    n = w.shape[0]
    bn, bm, bk, gs, nw, ns, ev, mode, stream = cfg
    nkb, ntn, tiles, g = _sk_geom(m, n, k, cfg)
    out = torch.empty((m, n), dtype=out_dtype, device=x.device)
    ws, cnt = slot
    _sk_kernel[(g,)](
        x, w, w if w2 is None else w2, out, ws, cnt, m, nkb, ntn, tiles * nkb, g,
        x.stride(0), w.stride(0), out.stride(0),
        BLOCK_N=bn, BLOCK_M=bm, BLOCK_K=bk, HILO=w2 is not None, EVICT=bool(ev), MODE=mode,
        SPLIT=1 if stream else gs, STREAM=bool(stream), num_warps=nw, num_stages=ns)
    return out


def _sk_slot(state, layer, bucket, cfg):
    """Zeroed workspace + counters owned by this (layer, bucket, cfg): MODE 1 relies on them being zero between calls
    (every call leaves them zero again); MODE 0 only on the counters."""
    key = (layer, bucket, cfg)
    sl = state.setdefault("sk_slots", {})
    if key not in sl:
        n = state["router_hi" if layer == "router" else layer].shape[0]
        bn, bm, bk, gs, nw, ns, ev, mode, stream = cfg
        m_pad = -(-bucket // bm) * bm
        tiles = (n // bn) * (m_pad // bm)
        nws = tiles * bn * bm * (1 if mode == 1 else gs)
        sl[key] = (torch.zeros(nws, dtype=torch.float32, device=state["ws"].device),
                   torch.zeros(tiles, dtype=torch.int32, device=state["ws"].device))
    return sl[key]


_run_sk_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "sk":
        m, k = x.shape
        b = next((bb for bb in M_BUCKETS if m <= bb), M_BUCKETS[-1])
        sl = state.get("sk_slots", {}).get((layer, b, choice[1]))
        if sl is None and not torch.cuda.is_current_stream_capturing():
            sl = _sk_slot(state, layer, b, choice[1])
        if sl is None or not _sk_ok(m, n, k, choice[1], sl):
            return _run_sk_base(TUNED_V2.get((layer, b), _default_choice(layer, m)), layer, x, n, state)
        if layer == "router":
            return _sk(x, state["router_hi"][:n], state["router_lo"][:n], choice[1], sl, torch.float32)
        return _sk(x, state[layer][:n], None, choice[1], sl, torch.bfloat16)
    return _run_sk_base(choice, layer, x, n, state, slot)


_fmt_sk_base = _fmt


def _fmt(c):
    if c[0] == "sk":
        bn, bm, bk, gs, nw, ns, ev, mode, stream = c[1]
        return f"K{bn}/{bm}/{bk}/{'G' if stream else 's'}{gs}/w{nw}/st{ns}{'e' if ev else ''}{'A' if mode else 'R'}"
    return _fmt_sk_base(c)


_try_choice_sk_base = _try_choice


def _try_choice(choice, layer, x, n, state):
    if choice[0] != "sk":
        return _try_choice_sk_base(choice, layer, x, n, state)
    m, k = x.shape
    b = next((bb for bb in M_BUCKETS if m <= bb), M_BUCKETS[-1])
    while True:
        try:
            if not _sk_ok(m, n, k, choice[1], _sk_slot(state, layer, b, choice[1])):
                return None
            _run(choice, layer, x, n, state)
            torch.cuda.synchronize()
            return choice
        except triton.runtime.errors.OutOfResources:
            c = choice[1]
            if c[5] <= 2:
                return None
            choice = ("sk", c[:5] + (c[5] - 1,) + c[6:])
        except Exception:  # noqa: BLE001
            torch.cuda.synchronize()
            return None


# ---------------------------------------------------------------- in-prepare H200 sweep (check runs)
SK_SHAPES = [("router", 128), ("router", 256), ("qkv_gate", 32), ("pooler", 32), ("router", 64)]


def _sk_cands(layer, m, n, k, inc):
    """~3-5 configs per shape (Triton compile time dominates the sweep)."""
    hilo = layer == "router"
    bm = 16 if m <= 16 else 32 if m <= 32 else 64 if m <= 64 else 128
    out = []
    if inc[0] == "skinny":  # the incumbent tile with this kernel's reductions (isolates the memset / reduce cost)
        bn, ibm, bk, split, nw, ns, ev, at = inc[1]
        out.append(("sk", (bn, ibm, bk, split, nw, ns, ev, 1 if (at or split > 8) else 0, 0)))
        if at and split <= 16 and m <= 32:
            out.append(("sk", (bn, ibm, bk, split, nw, ns, ev, 0, 0)))
    if hilo:
        if m <= 32:
            out.append(("sk", (32, bm, 128, 8, 4, 4, 1, 0, 0)))
            out.append(("sk", (32, bm, 128, NUM_SMS, 4, 4, 1, 1, 1)))
        else:
            out.append(("sk", (32, 64, 128, 4, 4, 3, 1, 1, 0)))
            out.append(("sk", (64, 64, 64, 8, 4, 4, 1, 1, 0)))
    elif layer == "qkv_gate":
        for split in (3, 4, 6):
            out.append(("sk", (64, bm, 256, split, 4, 4, 1, 0, 0)))
        out.append(("sk", (64, bm, 256, NUM_SMS, 4, 4, 1, 1, 1)))
    elif layer == "pooler":
        out.append(("sk", (64, bm, 256, 3, 4, 4, 1, 0, 0)))
        out.append(("sk", (64, bm, 256, NUM_SMS, 4, 4, 1, 1, 1)))
    else:  # unpooler-1024 (m <= 8; incumbent tinygemm2)
        out.append(("sk", (64, bm, 256, 8, 4, 4, 0, 0, 0)))
        out.append(("sk", (32, bm, 256, 4, 4, 4, 0, 0, 0)))
        out.append(("sk", (64, bm, 128, NUM_SMS, 4, 4, 0, 1, 1)))
    seen, res = set(), []
    for c in out:
        if c not in seen:
            seen.add(c)
            res.append(c)
    return res


def _sk_sweep(state, weights, t_start, flush):
    gen = torch.Generator(device=flush.device).manual_seed(97531)
    lines, table = [], state["table"]
    for layer, m in SK_SHAPES:
        if time.time() - t_start > SK_BUDGET_S - 25:
            lines.append(f"BUDGET at {layer} m{m}")
            break
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        x = _synthetic_x(m, k, gen, flush.device)
        ref = x.double() @ weights[layer][:n].double().T
        tol = 2e-5 if layer == "router" else 5e-3
        inc = table[(layer, m)]
        res, bad, errs = [], 0, []
        for choice in [inc] + _sk_cands(layer, m, n, k, inc):
            if time.time() - t_start > SK_BUDGET_S:
                break
            c = _try_choice(choice, layer, x, n, state) if choice[0] == "sk" else choice
            if c is None:
                bad += 1
                continue
            try:
                out = _run(c, layer, x, n, state)
                out2 = _run(c, layer, x, n, state)  # second call: the self-reset left the workspace clean
                torch.cuda.synchronize()
                err = max(float((o.double() - ref).norm() / ref.norm()) for o in (out, out2))
                if not err < tol or not bool(torch.isfinite(out).all()):
                    bad += 1
                    errs.append(f"{_fmt(c)}:e{err:.1e}")
                    continue
                res.append([_graph_time(lambda c=c: _run(c, layer, x, n, state), flush, 7), c])
            except Exception as e:  # noqa: BLE001
                bad += 1
                errs.append(f"{_fmt(c)}:{type(e).__name__}")
                torch.cuda.synchronize()
        res.sort(key=lambda r: r[0])
        top = res[:3] + [r for r in res[3:] if r[1] == inc]
        for r in top:
            r[0] = _graph_time(lambda c=r[1]: _run(c, layer, x, n, state), flush, 25)
        top.sort(key=lambda r: r[0])
        t_inc = next((t for t, c in top if c == inc), float("nan"))
        win = top[0][1] if top else inc
        if win != inc and not (top[0][0] < t_inc - SK_MARGIN):
            win = inc
        if win != inc:  # verify the winner once more after the timing loop (workspace still clean)
            o = _run(win, layer, x, n, state)
            torch.cuda.synchronize()
            if not float((o.double() - ref).norm() / ref.norm()) < tol:
                win = inc
        table[(layer, m)] = win
        if win != inc:
            state["prec_alt"].pop((layer, m), None)  # sk accumulates and reduces in FP32
        allr = sorted(res, key=lambda r: r[0])
        lines.append(f"SK {layer[:3]}{m} inc={t_inc:.2f}:{_fmt(inc)} n={len(res)} bad={bad} | "
                     + " ".join(f"{t:.2f}:{_fmt(c)}" for t, c in top[:3]) + f" -> {_fmt(win)}"
                     + (" | " + " ".join(f"{t:.1f}:{_fmt(c)}" for t, c in allr[3:8]) if len(allr) > 3 else "")
                     + (f" | bad {' '.join(errs[:2])}" if errs else ""))
    print("\n".join(lines), flush=True)


def _sk_post(state, weights, t_start):
    dev = weights["router"].device
    if SK_TUNE:
        flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
        try:
            _sk_sweep(state, weights, t_start, flush)
        except Exception as e:  # noqa: BLE001
            print(f"[sk] sweep FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.synchronize()
        del flush
    else:
        for key, c in SK_TABLE.items():
            layer, m = key
            n = _n_for(layer, m, weights[layer].shape[0])
            x = torch.zeros((m, weights[layer].shape[1]), device=dev, dtype=torch.bfloat16)
            if _try_choice(c, layer, x, n, state) == c:
                state["table"][key] = c
                state["prec_alt"].pop(key, None)
    used = {(l, m, c[1]) for (l, m), c in state["table"].items() if c[0] == "sk"}
    state["sk_slots"] = {k: v for k, v in state.get("sk_slots", {}).items() if k in used or k[0] == "tma"}
    # warm every sk entry at the smallest m of its bucket too (no compile during capture)
    for (l, m), c in state["table"].items():
        if c[0] == "sk":
            i = M_BUCKETS.index(m)
            lo = M_BUCKETS[i - 1] + 1 if i else 1
            n = _n_for(l, lo, weights[l].shape[0])
            _run(c, l, torch.zeros((lo, weights[l].shape[1]), device=dev, dtype=torch.bfloat16), n, state)
    torch.cuda.synchronize()
    print("[table+sk] " + "; ".join(f"{l[:3]}{m}:{_fmt(c)}" for (l, m), c in sorted(state["table"].items())
                                    if c[0] == "sk"), flush=True)

