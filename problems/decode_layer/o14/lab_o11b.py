# ============================================================================ O11B LAB (CHECK ONLY; o14/make_o11b.py)
# In-prepare paired A/B for the D8 rows only. _cz_setup already ran the lossless FP64 check and the
# exception probes; a row that failed those is not in state["cz_o11b"] and stays on the plain plan.
# Adopt one route only when both scored layers of its bucket replay at cand/base <= 0.97, the layer
# agrees (same experts, out/stream rel < 1e-2) and rdy sums to 0. o at T=8/16/32 replaces skinny_fused,
# so the candidate runs the norm-gate kernel plus the compressed GEMM.


O11B_END_S = 275.0  # leave the second warm-up and the 290 failsafe; the judge kills prepare at 300
O11B_ROUNDS = 4
O11B_REPS = 21
O11B_BAR = 0.97
O11B_ROUTES = ((1, "o"), (8, "o"), (16, "o"), (32, "o"), (32, "qkv"), (32, "pooler"), (32, "unpooler"))


def _o11b_graphs(state, data, plans):
    graphs = {}
    for name, plan in plans:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            _layer(data, state, plan)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _layer(data, state, plan)
        graphs[name] = g
    return graphs


def _o11b_pair(state, data, base_plan, cand_plan, tag):
    """(ratio cand/base, out rel, stream rel) or None when the layer numerics fail."""
    ms = state.get("ms") or {}
    rdy = ms.get("rdy")
    if rdy is not None:
        rdy.zero_()
        torch.cuda.synchronize()
    ref = _snapshot(data, state, base_plan)
    if rdy is not None and int(rdy.sum()) != 0:
        print(f"[o11b] {tag}: base left rdy {int(rdy.sum())}", flush=True)
        return None
    try:
        snap = _snapshot(data, state, cand_plan)
    except Exception as e:
        print(f"[o11b] {tag}: ERR {type(e).__name__}: {str(e)[:140]}", flush=True)
        torch.cuda.synchronize()
        if rdy is not None:
            rdy.zero_()
        return None
    if rdy is not None and int(rdy.sum()) != 0:
        print(f"[o11b] {tag}: cand left rdy {int(rdy.sum())}", flush=True)
        rdy.zero_()
        return None
    ok, _conclusive, msg = _agree(snap, ref)
    same = (snap[2].sort(-1).values == ref[2].sort(-1).values).all(-1)
    e_o = _rel(snap[0][same], ref[0][same]) if bool(same.any()) else 1.0
    e_s = _rel(snap[1][same], ref[1][same]) if bool(same.any()) else 1.0
    if not (ok and e_o < 1e-2 and e_s < 1e-2 and bool(same.any())):
        print(f"[o11b] {tag}: BAD {msg} out {e_o:.2e} st {e_s:.2e}", flush=True)
        return None
    try:
        graphs = _o11b_graphs(state, data, (("base", base_plan), ("cand", cand_plan)))
    except Exception as e:
        print(f"[o11b] {tag}: GRAPH {type(e).__name__}: {str(e)[:140]}", flush=True)
        torch.cuda.synchronize()
        if rdy is not None:
            rdy.zero_()
        return None
    dev = data["stream"].device
    flush = torch.empty(256 * 2**20 // 4, dtype=torch.float32, device=dev)
    ts = {"base": [], "cand": []}
    for r in range(O11B_ROUNDS):
        order = ("base", "cand") if r % 2 == 0 else ("cand", "base")
        for name in order:
            ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(O11B_REPS)]
            for a, b in ev:
                flush.sum()
                a.record()
                graphs[name].replay()
                b.record()
            torch.cuda.synchronize()
            v = sorted(a.elapsed_time(b) * 1e3 for a, b in ev)
            ts[name].append(v[len(v) // 2])
    graphs["cand"].replay()
    torch.cuda.synchronize()
    if rdy is not None and int(rdy.sum()) != 0:
        print(f"[o11b] {tag}: replay left rdy {int(rdy.sum())}", flush=True)
        rdy.zero_()
        del graphs
        return None
    ratios = [c / b for b, c in zip(ts["base"], ts["cand"])]
    ratio = statistics.median(ratios)
    print(f"[o11b] RATIO {tag} {ratio:.4f} base {statistics.median(ts['base']):.1f} "
          f"cand {statistics.median(ts['cand']):.1f} out {e_o:.2e} st {e_s:.2e}", flush=True)
    del graphs
    return ratio


def _o11b_trim(state):
    """Drop exception lists the final plans do not launch, and release packs no route adopted."""
    geo = {(CZ_LSKC_VARS[c[1][0]][1] * 16, c[1][1]) for p in state["plans"].values() for c in p.values()
           if isinstance(c, tuple) and len(c) == 3 and c[0] == "lskc"}
    for lc in list((state.get("cz") or {}).values()):
        lc["exc"] = {g: e for g, e in lc["exc"].items() if g in geo}
    state.pop("cz_o11b", None)
    if state.get("cz") == {}:
        state["cz"] = None


def _o11b_lab(state):
    """Adopt each D8 route whose checks passed and whose two scored layers both clear O11B_BAR."""
    dev = state["qkv_gate"].device
    ready = {(b, p): (cfg, lc) for b, p, cfg, lc in state.get("cz_o11b") or ()}
    base_plans = {b: dict(p) for b, p in state["plans"].items()}
    adopted = []
    if state.get("cz") is None:
        state["cz"] = {}

    def room(tag):
        if _bt() > O11B_END_S:
            print(f"[o11b] {tag}: skipped (prepare at {_bt():.0f}s)", flush=True)
            return False
        return True

    for b, proj in O11B_ROUTES:
        tag = f"T{b} {proj}"
        hit = ready.get((b, proj))
        if hit is None:
            print(f"[o11b] {tag}: checks did not pass; plain kept", flush=True)
            continue
        cfg, lc = hit
        ptr = state[_CZ_W[proj]].data_ptr()
        had = ptr in state["cz"]
        state["cz"][ptr] = lc
        ratios = {}
        batch, q_len = SWEEP_SHAPES[b]
        base = base_plans[b]
        cand = dict(base)
        cand[proj] = ("lskc", tuple(cfg), base[proj])
        for layer, bit in (("sliding", "s"), ("full", "f")):
            ltag = f"{tag}{bit}"
            if not room(ltag):
                ratios[bit] = None
                continue
            try:
                data = _synthetic_input(batch, q_len, 80000, layer, dev, seed=2100 + b + (bit == "f") + len(proj))
                print(f"[o11b] {ltag}: B{batch} L{q_len} {layer}", flush=True)
                ratios[bit] = _o11b_pair(state, data, dict(base), dict(cand), ltag)
            except Exception as e:
                print(f"[o11b] {ltag}: ERR {type(e).__name__}: {str(e)[:160]}", flush=True)
                torch.cuda.synchronize()
                ratios[bit] = None
            torch.cuda.empty_cache()
        take = (ratios.get("s") is not None and ratios.get("f") is not None
                and ratios["s"] <= O11B_BAR and ratios["f"] <= O11B_BAR)
        if take:
            state["plans"][b][proj] = ("lskc", tuple(cfg), base[proj])
            adopted.append(f"T{b}:{proj}")
            print(f"[o11b] ADOPT {tag} s {ratios['s']:.4f} f {ratios['f']:.4f}", flush=True)
        else:
            if not had:
                state["cz"].pop(ptr, None)
            print(f"[o11b] REJECT {tag} s {ratios.get('s')} f {ratios.get('f')}", flush=True)
    names = " ".join(adopted) if adopted else "none"
    print(f"[o11b] ADOPT {names}", flush=True)
    _o11b_trim(state)
