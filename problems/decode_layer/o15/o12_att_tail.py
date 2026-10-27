# ============================================================================ o12 attention
# o15/make_o12_att.py: attention_decode F-c12 routes in the layer (SL2 PIPE / SW / UNR, compact RoPE in the WV9
# pre-kernel). Rows, in decode-value order:
#   t1f   T1f  SL2 n2/c132 push + PIPE + SW (attention full d1 F-c12 route; never PDL: ncl > 1)
#   t32s  T32s SL2 n7 push + PIPE + SW (attention sliding d32; PIPE is never PDL-launched)
#   t1s   T1s  SL2 n16 push + UNR, PDL (attention sliding d1) instead of the r3 SL fork (16, 0)
#   t16s  T16s SL2 n6 push + SW, PDL (attention sliding d16) instead of the r3 SL fork (8, 0)
#   t256s T256s the plan's WV9 route + 'pf' (compact RoPE in _qkv_post_kernel, attention lab 8)
# --lab: in-prepare paired A/B after the whole prepare (wraps the outermost prepare). Adopt a row iff the
# attention-only paired median <= O12A_RULE[0] AND the whole-layer paired median <= O12A_RULE[1], numerics as
# _o11_pair (same experts, out / stream rel < 1e-2, _agree), rdy 0 after every phase. Medians of per-pair
# ratios (order alternates per pair, 256 MB read flush before every replay) with 95 % order-statistic CIs, logged.
# --freeze: O12A_ADOPT (the lab's final "[o12a] ADOPT" line) baked into DEFAULT_PLANS; _a9_gate checks them.
O12A_LAB = False  # o12a-mode
O12A_ADOPT = frozenset()  # o12a-adopt
O12A_RULE = (0.97, 1.000)  # (attention-only, whole layer) paired-median bars
O12A_PAIRS = (120, 240)  # paired replays: attention-only, whole layer (+240 once if the layer CI is wider than 1.005)
O12A_END_S = 272.0  # a row starts only if its predicted end (x the build factor) is before this (judge kills at 300 s)
O12A_ROW_S = 8.0  # s per row: synthetic input, 2 eager snapshots, 4 graph captures, the replays

# tag: (plan bucket, plan key, layer, batch, q_len, a9 route; None = derived from the plan's route)
O12A_ROWS = {
    "t1f": (1, "a9_f", "full", 1, 1, ("sl2", (2, 0, 8, 132, 7), 0)),
    "t32s": (32, "a9_s", "sliding", 32, 1, ("sl2", (7, 0, 8, 1, 7), 0)),
    "t1s": (1, "a9_s", "sliding", 1, 1, ("sl2", (16, 0, 8, 1, 9), 1)),
    "t16s": (16, "a9_s", "sliding", 16, 1, ("sl2", (6, 0, 8, 1, 5), 1)),
    "t256s": (256, "a9_s", "sliding", 32, 8, None),
}


def _o12a_route(tag, plan):
    """The row's candidate a9 route for this plan (None: not applicable)."""
    route = O12A_ROWS[tag][5]
    if route is not None:
        return route
    cur = plan.get(O12A_ROWS[tag][1])
    if not cur or cur[0] != "wv9":
        return None
    wc = cur[1]
    return ("wv9", tuple(wc[:2]) + ((wc[2] if len(wc) > 2 else ""), "pf"), cur[2])


def _o12a_apply_adopt():
    for tag in O12A_ROWS:
        if tag in O12A_ADOPT:
            b, key = O12A_ROWS[tag][:2]
            route = _o12a_route(tag, DEFAULT_PLANS[b])
            assert route is not None, tag
            DEFAULT_PLANS[b][key] = route


_o12a_apply_adopt()


def _o12a_attn(data, state, plan, qkv):
    """The plan's attention call alone, exactly as _layer dispatches it (qkv = the plain qkv GEMM output)."""
    cfg = data["config"]
    pdl = plan["pdl"]
    c = _attn_choice(state, cfg, data["page_table"].shape, plan)
    qkv3 = qkv.view(cfg["batch"], cfg["q_len"], QKV_N)
    if c[0] == "sl":
        return _run_sl(data, qkv3, c[1], state, pdl and bool(plan.get("sl_pdl", 0)))
    if c[0] == "sl2":
        return _run_sl2(data, qkv3, c[1], state, pdl and bool(c[2]))
    if c[0] == "wv9":
        return _run_wv9(data, qkv, c[1], state, pdl)
    if c[0] == "wv8":
        return _run_wv8(data, qkv, c[1], state, pdl)
    if c[0] == "c1":
        return _run_c1(data, qkv3, c[1], state)
    raise RuntimeError(f"o12a: no attention-only timing for route {c[0]}")


def _o12a_graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def _o12a_pairs(gb, gc, n, flush):
    """n paired replays (base / cand order alternates), each after a 256 MB read flush: (ratios cand/base, tb, tc)."""
    evs = []
    for i in range(n):
        order = (0, 1) if i % 2 == 0 else (1, 0)
        pair = [None, None]
        for w in order:
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            flush.sum()
            a.record()
            (gb, gc)[w].replay()
            b.record()
            pair[w] = (a, b)
        evs.append(pair)
    torch.cuda.synchronize()
    tb = [p[0][0].elapsed_time(p[0][1]) * 1e3 for p in evs]
    tc = [p[1][0].elapsed_time(p[1][1]) * 1e3 for p in evs]
    return [c / b for b, c in zip(tb, tc)], tb, tc


def _o12a_ci(r):
    """(median, lo, hi): 95 % distribution-free CI of the median from order statistics."""
    r = sorted(r)
    n = len(r)
    k = max(0, int(n / 2 - 0.98 * math.sqrt(n)))
    return statistics.median(r), r[k], r[n - 1 - k]


def _o12a_pair(state, data, base, cand, key, tag):
    """(attention-only median, layer median, layer CI hi) or None (numerics, rdy, route not taken, error)."""
    ms = state.get("ms") or {}
    rdy = ms.get("rdy")

    def rdy_bad(what):
        if rdy is not None and int(rdy.sum()) != 0:
            print(f"[o12a] {tag}: {what} left rdy {int(rdy.sum())}", flush=True)
            rdy.zero_()
            torch.cuda.synchronize()
            return True
        return False

    cfg = data["config"]
    taken = _attn_choice(state, cfg, data["page_table"].shape, cand)
    if taken != cand[key]:
        print(f"[o12a] {tag}: route not taken ({taken[0]}{taken[1:] if len(taken) > 1 else ''})", flush=True)
        return None
    if rdy is not None:
        rdy.zero_()
        torch.cuda.synchronize()
    ref = _snapshot(data, state, base)
    if rdy_bad("base"):
        return None
    snap = _snapshot(data, state, cand)
    if rdy_bad("cand"):
        return None
    ok, _conclusive, msg = _agree(snap, ref)
    same = (snap[2].sort(-1).values == ref[2].sort(-1).values).all(-1)
    e_o = _rel(snap[0][same], ref[0][same]) if bool(same.any()) else 1.0
    e_s = _rel(snap[1][same], ref[1][same]) if bool(same.any()) else 1.0
    if not (ok and e_o < 1e-2 and e_s < 1e-2 and bool(same.any())):
        print(f"[o12a] {tag}: BAD {msg} out {e_o:.2e} st {e_s:.2e}", flush=True)
        return None
    del snap, ref
    w = state["qkv_gate"]
    x = data["attn_input"]
    assert w.dim() == 2 and w.shape[1] == x.shape[1] and w.shape[0] == QKV_N, (tuple(w.shape), QKV_N)
    qkv = (x @ w.t()).contiguous()
    graphs = {}
    try:
        graphs["ab"] = _o12a_graph(lambda: _o12a_attn(data, state, base, qkv))
        graphs["ac"] = _o12a_graph(lambda: _o12a_attn(data, state, cand, qkv))
        graphs["lb"] = _o12a_graph(lambda: _layer(data, state, base))
        graphs["lc"] = _o12a_graph(lambda: _layer(data, state, cand))
    except Exception as e:  # noqa: BLE001
        print(f"[o12a] {tag}: GRAPH {type(e).__name__}: {str(e)[:160]}", flush=True)
        torch.cuda.synchronize()
        if rdy is not None:
            rdy.zero_()
        return None
    flush = torch.empty(256 * 2**20 // 4, dtype=torch.float32, device=x.device)
    ra, tab, tac = _o12a_pairs(graphs["ab"], graphs["ac"], O12A_PAIRS[0], flush)
    rl, tlb, tlc = _o12a_pairs(graphs["lb"], graphs["lc"], O12A_PAIRS[1], flush)
    lm, llo, lhi = _o12a_ci(rl)
    if lhi > 1.005 and lm <= O12A_RULE[1]:  # wide CI near the bar: once more
        r2, b2, c2 = _o12a_pairs(graphs["lb"], graphs["lc"], O12A_PAIRS[1], flush)
        rl, tlb, tlc = rl + r2, tlb + b2, tlc + c2
        lm, llo, lhi = _o12a_ci(rl)
    graphs["lc"].replay()
    torch.cuda.synchronize()
    bad = rdy_bad("replays")
    del graphs, flush
    if bad:
        return None
    am, alo, ahi = _o12a_ci(ra)
    print(f"[o12a] RATIO {tag} attn {am:.4f} [{alo:.4f}, {ahi:.4f}] {statistics.median(tab):.2f}->"
          f"{statistics.median(tac):.2f}us n{len(ra)} | layer {lm:.4f} [{llo:.4f}, {lhi:.4f}] "
          f"{statistics.median(tlb):.1f}->{statistics.median(tlc):.1f}us n{len(rl)} | out {e_o:.1e} st {e_s:.1e} {msg}",
          flush=True)
    return am, lm, lhi


def _o12a_lab(state):
    """In-prepare paired A/B of the rows (lab file only). O12A_SKIP_LAB=1: local gate, no A/B."""
    if _ms_os.environ.get("O12A_SKIP_LAB") == "1":
        print("[o12a] A/B skipped (O12A_SKIP_LAB=1, local gate). Not an adoption.", flush=True)
        return
    dev = state["qkv_gate"].device
    P = state["plans"]
    adopted = []
    for i, (tag, (b, key, layer, batch, q_len, _r)) in enumerate(O12A_ROWS.items()):
        if b not in P:
            continue
        t, f = _bt(), _bfactor()
        if t + f * O12A_ROW_S > O12A_END_S:
            print(f"[o12a] {tag}: skipped (prepare at {t:.0f}s, +{f * O12A_ROW_S:.0f} > {O12A_END_S:.0f})", flush=True)
            continue
        plan = P[b]
        route = _o12a_route(tag, plan)
        if route is None or plan.get(key) == route:
            print(f"[o12a] {tag}: no candidate (plan {key} = {plan.get(key)})", flush=True)
            continue
        cand = dict(plan, **{key: route})
        t0 = time.time()
        res = None
        try:
            data = _synthetic_input(batch, q_len, 80000, layer, dev, seed=12300 + i)
            print(f"[o12a] {tag}: B{batch} L{q_len} {layer} base {plan.get(key) or 'sl ' + str(plan.get('sl'))} "
                  f"cand {route}", flush=True)
            res = _o12a_pair(state, data, dict(plan), cand, key, tag)
            del data
        except Exception as e:  # noqa: BLE001
            print(f"[o12a] {tag}: ERR {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if res is not None and res[0] <= O12A_RULE[0] and res[1] <= O12A_RULE[1]:
            P[b][key] = route
            adopted.append(tag)
            print(f"[o12a] ADOPT {tag} attn {res[0]:.4f} layer {res[1]:.4f} (CI hi {res[2]:.4f}) "
                  f"[{time.time() - t0:.1f}s]", flush=True)
        else:
            print(f"[o12a] REJECT {tag} {None if res is None else tuple(round(v, 4) for v in res)} "
                  f"[{time.time() - t0:.1f}s]", flush=True)
    print(f"[o12a] ADOPT {' '.join(adopted) if adopted else 'none'}", flush=True)


_o12a_prepare_prev = prepare


def prepare(weights):  # noqa: F811
    state = _o12a_prepare_prev(weights)
    if O12A_LAB:
        try:
            _o12a_lab(state)
        except Exception as e:  # noqa: BLE001
            print(f"[o12a] lab failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.synchronize()
        print(f"[budget] prepare (o12a) done at {_bt():.1f}s", flush=True)
    return state
