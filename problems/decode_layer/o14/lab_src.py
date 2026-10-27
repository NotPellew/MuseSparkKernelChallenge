# ============================================================================ O11 LAB (CHECK ONLY; o14/make_o11a.py --lab)
# In-prepare paired A/B. Ratio is candidate/base (median of per-round medians' pairs). Adopt only at <= 0.97
# with numerics (same experts, out/stream rel < 1e-2, rdy sum 0 after the eager snapshot). mkw on one plan
# bucket is adopted only when both scored layers of that bucket clear the bar. D8 is not in this lab.


def _o11_route_stats(ids):
    ids = ids.long()
    pairs = torch.bincount((ids // LOCAL_EXPERTS).flatten(), minlength=N_EXPERTS // LOCAL_EXPERTS)
    w = int(pairs.argmax())
    loc = ids[(ids >= LOCAL_EXPERTS * w) & (ids < LOCAL_EXPERTS * (w + 1))] - LOCAL_EXPERTS * w
    cnt = torch.bincount(loc, minlength=LOCAL_EXPERTS)
    nz = cnt[cnt > 0]
    return w, int(nz.sum()), int(nz.numel()), int(nz.max()) if nz.numel() else 0


_O11_TARGET = {128: (190.8, 23.28, 53.48), 256: (395.2, 24.01, 130.75)}


def _o11_data(state, batch, q_len, layer, dev, seed, plan):
    """One _synthetic_input; for T128/T256 keep the draw closest to the MoE-track judge-mean routing."""
    T = batch * q_len
    tgt = _O11_TARGET.get(T)
    best = None
    data = None
    for k in range(4 if tgt else 1):
        data = _synthetic_input(batch, q_len, 80000, layer, dev, seed=seed * 131 + k)
        snap = _snapshot(data, state, plan)
        w, p, e, m = _o11_route_stats(snap[2])
        j = 0.0 if not tgt else abs(p / tgt[0] - 1) + abs(e / tgt[1] - 1) + 0.5 * abs(m / tgt[2] - 1)
        if best is None or j < best[0]:
            best = (j, k, w, p, e, m, data)
    j, k, w, p, e, m, data = best
    data["local_start"].fill_(LOCAL_EXPERTS * w)
    info = f"draw {k} range {w} pairs {p} experts {e} max {m}"
    return data, info


def _o11_with_var(plan, key, var):
    p = dict(plan)
    _o11_set_var(p, key, var)
    return p


def _o11_graphs(state, data, plans):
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


def _o11_pair(state, data, base_plan, cand_plan, tag):
    """(ratio cand/base, out rel, stream rel) or None when numerics fail. rdy is checked outside the graph."""
    ms = state.get("ms") or {}
    rdy = ms.get("rdy")
    if rdy is not None:
        rdy.zero_()
        torch.cuda.synchronize()
    ref = _snapshot(data, state, base_plan)
    if rdy is not None and int(rdy.sum()) != 0:
        print(f"[o11] {tag}: base left rdy {int(rdy.sum())}", flush=True)
        return None
    try:
        snap = _snapshot(data, state, cand_plan)
    except Exception as e:
        print(f"[o11] {tag}: ERR {type(e).__name__}: {str(e)[:140]}", flush=True)
        torch.cuda.synchronize()
        if rdy is not None:
            rdy.zero_()
        return None
    if rdy is not None and int(rdy.sum()) != 0:
        print(f"[o11] {tag}: cand left rdy {int(rdy.sum())}", flush=True)
        rdy.zero_()
        return None
    ok, _conclusive, msg = _agree(snap, ref)
    same = (snap[2].sort(-1).values == ref[2].sort(-1).values).all(-1)
    e_o = _rel(snap[0][same], ref[0][same]) if bool(same.any()) else 1.0
    e_s = _rel(snap[1][same], ref[1][same]) if bool(same.any()) else 1.0
    if not (ok and e_o < 1e-2 and e_s < 1e-2 and bool(same.any())):
        print(f"[o11] {tag}: BAD {msg} out {e_o:.2e} st {e_s:.2e}", flush=True)
        return None
    try:
        graphs = _o11_graphs(state, data, (("base", base_plan), ("cand", cand_plan)))
    except Exception as e:
        print(f"[o11] {tag}: GRAPH {type(e).__name__}: {str(e)[:140]}", flush=True)
        torch.cuda.synchronize()
        if rdy is not None:
            rdy.zero_()
        return None
    dev = data["stream"].device
    flush = torch.empty(256 * 2**20 // 4, dtype=torch.float32, device=dev)
    ts = {"base": [], "cand": []}
    for r in range(O11_LAB_ROUNDS):
        order = ("base", "cand") if r % 2 == 0 else ("cand", "base")
        for name in order:
            ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(O11_LAB_REPS)]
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
        print(f"[o11] {tag}: replay left rdy {int(rdy.sum())}", flush=True)
        rdy.zero_()
        del graphs
        return None
    ratios = [c / b for b, c in zip(ts["base"], ts["cand"])]
    ratio = statistics.median(ratios)
    print(f"[o11] RATIO {tag} {ratio:.4f} base {statistics.median(ts['base']):.1f} "
          f"cand {statistics.median(ts['cand']):.1f} out {e_o:.2e} st {e_s:.2e}", flush=True)
    del graphs
    return ratio


def _o11_lab(state):
    """In-prepare paired A/B. The judge runs this. O11_SKIP_LAB=1 is the local gate only."""
    if _ms_os.environ.get("O11_SKIP_LAB") == "1":
        print("[o11] A/B skipped (O11_SKIP_LAB=1, local gate). Not a judge adoption.", flush=True)
        return
    dev = state["qkv_gate"].device
    adopted = []
    P = state["plans"]

    def room(tag):
        if _bt() > O11_LAB_END_S:
            print(f"[o11] {tag}: skipped (prepare at {_bt():.0f}s)", flush=True)
            return False
        return True

    def both_mkw(bucket, batch, q_len, seed):
        if bucket not in (state.get("ms") or {}).get("kw", {}):
            print(f"[o11] T{bucket} mkw: no kw entry", flush=True)
            return
        ratios = {}
        plan = P[bucket]
        for layer, bit in (("sliding", "s"), ("full", "f")):
            tag = f"T{bucket}{bit} mkw"
            if not room(tag):
                return
            try:
                data, info = _o11_data(state, batch, q_len, layer, dev, seed + (bit == "f"), plan)
                print(f"[o11] {tag}: B{batch} L{q_len} {layer} {info}", flush=True)
                ratios[bit] = _o11_pair(state, data, dict(plan), dict(plan, mkw=1), tag)
            except Exception as e:
                print(f"[o11] {tag}: ERR {type(e).__name__}: {str(e)[:160]}", flush=True)
                torch.cuda.synchronize()
                ratios[bit] = None
            torch.cuda.empty_cache()
        if ratios.get("s") is not None and ratios.get("f") is not None and ratios["s"] <= 0.97 and ratios["f"] <= 0.97:
            P[bucket]["mkw"] = 1
            adopted.append(f"mkw{bucket}")
            print(f"[o11] ADOPT mkw{bucket} s {ratios['s']:.4f} f {ratios['f']:.4f}", flush=True)
        else:
            print(f"[o11] REJECT mkw{bucket} s {ratios.get('s')} f {ratios.get('f')}", flush=True)

    def one_wv(tag, bucket, key, var, batch, q_len, layer, seed):
        if not room(tag):
            return
        plan = P[bucket]
        if not plan.get(key) or plan[key][0] != "wv9":
            print(f"[o11] {tag}: plan has no wv9", flush=True)
            return
        cand = _o11_with_var(plan, key, var)
        cfg = cand[key][1][1]
        if _cid9(cfg) not in _WV9.get("cfgs", ()):
            print(f"[o11] {tag}: cfg {cfg} not compiled ({_cid9(cfg)})", flush=True)
            return
        try:
            data, info = _o11_data(state, batch, q_len, layer, dev, seed, plan)
            print(f"[o11] {tag}: B{batch} L{q_len} {layer} {info}", flush=True)
            ratio = _o11_pair(state, data, dict(plan), cand, tag)
        except Exception as e:
            print(f"[o11] {tag}: ERR {type(e).__name__}: {str(e)[:160]}", flush=True)
            torch.cuda.synchronize()
            ratio = None
        torch.cuda.empty_cache()
        if ratio is not None and ratio <= 0.97:
            _o11_set_var(P[bucket], key, var)
            adopted.append(tag.split()[0])
            print(f"[o11] ADOPT {tag} {ratio:.4f}", flush=True)
        else:
            print(f"[o11] REJECT {tag} {ratio}", flush=True)

    if state.get("ms") is not None and (state["ms"].get("kw") or {}):
        both_mkw(256, 32, 8, 1101)
        both_mkw(128, 16, 8, 1103)
    else:
        print("[o11] mkw parts skipped (no kw table)", flush=True)
    one_wv("wv9t128f", 128, "a9_f", 15136, 16, 8, "full", 1201)
    one_wv("wv9t256f", 256, "a9_f", 15136, 32, 8, "full", 1202)
    one_wv("wv9t8f", 8, "a9_f", 14848, 1, 8, "full", 1203)
    one_wv("wv9t256s", 256, "a9_s", 14848, 32, 8, "sliding", 1204)
    names = " ".join(adopted) if adopted else "none"
    print(f"[o11] ADOPT {names}", flush=True)
