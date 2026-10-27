
# ============================================================================ round o9: TUNE11 + LAB12 (prepare only)
# TUNE11 (adopting by 0.3%): the attention track's r8 routes per bucket and layer kind, in-layer, graph replay, cold L2,
# judge-shaped synthetic inputs (T <= 8: the seed hitting the most local experts).
# LAB12 (measure only, never adopted; _rt modes are wrong-by-design LAB inputs for 1/4): where the side-stream router
# costs time, and whether a PDL pooler pays once the side stream is empty (decides the router-into-pooler fusion).
TUNE11 = True
TUNE11_ADOPT = True
TUNE11_BUDGET_S = 110.0
TUNE11_FORCE_LOCAL = False  # local testing only
LAB12 = True
LAB12_BUDGET_S = 60.0
# bucket -> {layer kind: [(name, a9 route)]}
A9_CANDS = {
    1: {"sliding": [("sl2n16p", ("sl2", (16, 0), 1))], "full": [("slf132", ("sl2", (2, 0, 8, 132), 0))]},
    8: {"sliding": [("wv8s33v3", ("wv8", (33, 3), 0))], "full": [("wv8s132", ("wv8", (132, 25089), 0))]},
    16: {"sliding": [("sl2n6pu_p", ("sl2", (6, 0, 8, 1, 1), 1)), ("sl2n6pu", ("sl2", (6, 0, 8, 1, 1), 0))]},
    32: {"sliding": [("sl2n7pu_p", ("sl2", (7, 0, 8, 1, 1), 1)), ("sl2n7pu", ("sl2", (7, 0, 8, 1, 1), 0))]},
    128: {"sliding": [("sl2n6w16_p", ("sl2", (6, 0, 16), 1)), ("sl2n6w16", ("sl2", (6, 0, 16), 0))]},
    256: {"sliding": [("sl2n7_p", ("sl2", (7, 0), 1)), ("sl2n7", ("sl2", (7, 0), 0))]},
}
TUNE11_ORDER = (8, 1, 16, 32, 128, 256)


def _ab11(state, b, cands, flush, lines, tag, layer, adopt=True, prep=None):
    """_ab8 for one layer kind; prep(data) runs once per input before the candidates (LAB setup)."""
    base_name = cands[0][0]
    data, nloc = _o8_data(state, b, layer, cands[0][1])
    if prep is not None:
        prep(data)
    ref = _snapshot(data, state, cands[0][1])
    graphs, ts, bad = {}, {}, set()
    for ci, (name, plan) in enumerate(cands):
        ran, ok, msg = _run_checked(data, state, plan, None if ci == 0 else ref)
        if not ok:
            bad.add(name)
            lines.append(f"[{tag}] T{b}{layer[0]} {name}: BAD {msg}")
            continue
        try:
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                _layer(data, state, ran)
            torch.cuda.current_stream().wait_stream(st)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _layer(data, state, ran)
            graphs[name] = g
            ts[name] = []
        except Exception as e:  # noqa: BLE001
            bad.add(name)
            lines.append(f"[{tag}] T{b}{layer[0]} {name}: GRAPH ERR {type(e).__name__}: {str(e)[:80]}")
    if base_name not in graphs:
        lines.append(f"[{tag}] T{b}{layer[0]}: no baseline graph, skipped")
        return dict(cands[0][1])
    for _ in range(TUNE3_ROUNDS):
        for name, g in graphs.items():
            ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(TUNE_REPS)]
            for e0, e1 in ev:
                flush.sum()
                e0.record()
                g.replay()
                e1.record()
            torch.cuda.synchronize()
            v = sorted(e0.elapsed_time(e1) * 1e3 for e0, e1 in ev)
            ts[name].append(v[len(v) // 2])
    med = {n: statistics.median(v) for n, v in ts.items()}
    lines.append(f"[{tag}] T{b}{layer[0]}" + (f" (loc {nloc})" if nloc >= 0 else "") + " " + " ".join(
        f"{n}={med[n]:.1f}({min(ts[n]):.1f}-{max(ts[n]):.1f})" for n in med))
    del graphs, data, ref
    torch.cuda.empty_cache()
    rel = {n: med[n] / med[base_name] for n in med}
    pick = min(rel, key=rel.get)
    if pick != base_name and rel[pick] > 1.0 - TUNE3_MARGIN:
        pick = base_name
    if not adopt:
        return dict(cands[0][1])
    lines.append(f"[{tag}] T{b}{layer[0]} -> {pick}")
    return dict(cands[[n for n, _ in cands].index(pick)][1])


def _lab12_prep(state, plan):
    def prep(data):
        state["dbg"] = {}
        try:
            _layer(data, state, plan)
            torch.cuda.synchronize()
        finally:
            dbg = state.pop("dbg", None)
        state["_lab_logits"] = dbg["logits"].clone()
        state["_lab_rt"] = (dbg["ids"].clone(), dbg["tw"].clone(), dbg["lids"].clone())
    return prep


def _tune11(state):
    t0 = time.time()
    dev = state["qkv_gate"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    lines = []
    for b in TUNE11_ORDER:
        for layer, alts in A9_CANDS.get(b, {}).items():
            if time.time() - t0 > TUNE11_BUDGET_S or _over_guard():
                lines.append(f"[o9] budget hit before T{b}{layer[0]}: plan kept")
                continue
            key = "a9_s" if layer == "sliding" else "a9_f"
            base = dict(state["plans"][b], **{key: 0})
            cands = [("base", base)]
            for name, route in alts:
                if route[0] == "sl2" and state.get("sl2") is None or route[0] == "wv8" and state.get("wv8") is None:
                    continue
                cands.append((name, dict(base, **{key: route})))
            if len(cands) == 1:
                continue
            try:
                state["plans"][b] = _ab11(state, b, cands, flush, lines, "o9", layer)
            except Exception as e:  # noqa: BLE001
                lines.append(f"[o9] T{b}{layer[0]} ERR {type(e).__name__}: {str(e)[:100]}")
                state["plans"][b] = base
    print(f"[tune11] {time.time() - t0:.1f}s {torch.cuda.get_device_name()}")
    print("\n".join(lines), flush=True)
    print("[plans_o9] " + repr({b: {k: state["plans"][b].get(k, 0) for k in ("a9_s", "a9_f")}
                                for b in (1, 8, 16, 32, 128, 256)}), flush=True)
    # stage attribution of the adopted plans (prefix graphs), T1/T8 both layer kinds
    lines = []
    for b, layer in ((1, "sliding"), (1, "full"), (8, "sliding"), (8, "full")):
        if _over_guard():
            break
        try:
            data, nloc = _o8_data(state, b, layer, state["plans"][b])
            plan, cum, prev, parts = state["plans"][b], [], 0.0, []
            for k in range(1, len(STAGES) + 1):
                pk = dict(plan, _stop=k if k < len(STAGES) else 99)
                cum.append(_graph_time(lambda: _layer(data, state, pk), flush, reps=11))
            for nm, c in zip(STAGES, cum):
                parts.append(f"{nm}{c - prev:.1f}")
                prev = c
            lines.append(f"[o9] STG T{b}{layer[0]}: " + " ".join(parts) + f" ={cum[-1]:.1f}")
            del data
        except Exception as e:  # noqa: BLE001
            lines.append(f"[o9] STG T{b}{layer[0]}: ERR {type(e).__name__}: {str(e)[:60]}")
    print("\n".join(lines), flush=True)
    if LAB12:
        _lab12(state, flush)
    del flush


def _lab12(state, flush):
    """Router chain-tax LAB (measure only). _rt: 0 side-stream router + routing (as kernel_fn) | 1 no router GEMM
    (routing reads the logits of an earlier run on the same input: LAB) | 2 router + routing on the main stream
    before the pooler | 3 the same after the pooler | 4 no router, no routing (ids/weights of an earlier run: LAB).
    pool1 / pool2: pooler lsk PDL mode 1 (W pre-issued before the wait) / 2 (wait first)."""
    t0 = time.time()
    lines = []
    for b, layer in ((1, "sliding"), (8, "sliding"), (16, "sliding"), (1, "full"), (8, "full")):
        if time.time() - t0 > LAB12_BUDGET_S or _over_guard():
            lines.append(f"[lab12] budget hit before T{b}{layer[0]}")
            break
        base = dict(state["plans"][b])
        if base["pooler"][0] != "lsk" or not base.get("pdl"):
            continue
        p1, p2 = _lsk_mode(base["pooler"], 1), _lsk_mode(base["pooler"], 2)
        cands = [("base", base), ("rt1", dict(base, _rt=1)), ("rt4", dict(base, _rt=4)),
                 ("rt4p1", dict(base, _rt=4, pooler=p1)), ("rt4p2", dict(base, _rt=4, pooler=p2)),
                 ("rt2", dict(base, _rt=2)), ("rt3", dict(base, _rt=3)), ("rt3p1", dict(base, _rt=3, pooler=p1)),
                 ("rt3p2", dict(base, _rt=3, pooler=p2)), ("p1", dict(base, pooler=p1))]
        try:
            _ab11(state, b, cands, flush, lines, "lab12", layer, adopt=False, prep=_lab12_prep(state, base))
        except Exception as e:  # noqa: BLE001
            lines.append(f"[lab12] T{b}{layer[0]} ERR {type(e).__name__}: {str(e)[:100]}")
    state.pop("_lab_logits", None)
    state.pop("_lab_rt", None)
    print(f"[lab12] {time.time() - t0:.1f}s")
    print("\n".join(lines), flush=True)


def _lsk_mode(c, upd):
    return (c[0], tuple(c[1][:4]) + (upd,), c[2]) if c[0] == "lsk" else c

