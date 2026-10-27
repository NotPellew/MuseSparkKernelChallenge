# ============================================================================ round 3b: cluster-boundary A/B (prepare only)
TUNE3B = True
TUNE3B_ADOPT = True  # False: lab mode (A/B printed, the file's plans stay)
TUNE3B_BUCKETS = (1, 8, 16, 32, 128, 256)


def _ab_bucket(state, b, cands, flush, lines, tag):
    """Time the candidate plans of bucket b (sliding + full, TUNE3_ROUNDS interleaved rounds of graph replays, cold
    L2), each checked against the first candidate; returns the winning plan (the first unless one beats it by
    TUNE3_MARGIN in summed relative time)."""
    dev = state["qkv_gate"].device
    batch, q_len = SWEEP_SHAPES[b]
    base_name = cands[0][0]
    score = {n: 0.0 for n, _ in cands}
    bad = set()
    for layer in ("sliding", "full"):
        data = _synthetic_input(batch, q_len, TUNE3_CTX, layer, dev, seed=b + (layer == "full"))
        ref = _snapshot(data, state, cands[0][1])
        graphs, ts = {}, {}
        for ci, (name, plan) in enumerate(cands):
            if name in bad:
                continue
            ran, ok, msg = _run_checked(data, state, plan, None if ci == 0 else ref)
            if not ok:
                bad.add(name)
                lines.append(f"[{tag}] T{b}{layer[0]} {name}: BAD {msg}")
                continue
            if ran is not plan:
                plan = ran
                cands[ci] = (name, ran)
            try:
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    _layer(data, state, plan)
                torch.cuda.current_stream().wait_stream(s)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    _layer(data, state, plan)
                graphs[name] = g
                ts[name] = []
            except Exception as e:  # noqa: BLE001
                bad.add(name)
                lines.append(f"[{tag}] T{b}{layer[0]} {name}: GRAPH ERR {type(e).__name__}: {str(e)[:80]}")
        if base_name not in graphs:
            lines.append(f"[{tag}] T{b}{layer[0]}: no baseline graph, bucket skipped")
            return cands[0][1]
        for _ in range(TUNE3_ROUNDS):
            for name, g in graphs.items():
                ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                      for _ in range(TUNE_REPS)]
                for a, e in ev:
                    flush.sum()
                    a.record()
                    g.replay()
                    e.record()
                torch.cuda.synchronize()
                v = sorted(a.elapsed_time(e) * 1e3 for a, e in ev)
                ts[name].append(v[len(v) // 2])
        med = {n: statistics.median(v) for n, v in ts.items()}
        for n in score:
            if n in med:
                score[n] += med[n] / med[base_name]
            else:
                bad.add(n)
        lines.append(f"[{tag}] T{b}{layer[0]} " + " ".join(
            f"{n}={med[n]:.1f}({min(ts[n]):.1f}-{max(ts[n]):.1f})" for n in med))
        del graphs, data, ref
        torch.cuda.empty_cache()
    ok = {n: s for n, s in score.items() if n not in bad}
    pick = min(ok, key=ok.get) if ok else base_name
    if pick != base_name and ok[pick] > ok.get(base_name, 2.0) - TUNE3_MARGIN * 2:
        pick = base_name
    lines.append(f"[{tag}] T{b} score " + " ".join(f"{n}={s:.4f}" for n, s in ok.items()) + f" -> {pick}")
    return dict(cands[[n for n, _ in cands].index(pick)][1])


def _tune3b(state):
    t0 = time.time()
    dev = state["qkv_gate"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    lines = []
    for b in TUNE3B_BUCKETS:
        if time.time() - t0 > TUNE3_BUDGET_S:
            lines.append(f"[r3b] budget hit before T{b}: plan kept")
            continue
        base = dict(state["plans"][b])
        cands = [("base", base), ("all_p", dict(base, cbnd=(1, 1, 1, 1))), ("all_n", dict(base, cbnd=(1, 1, 1, 0)))]
        for up in (1, 0):  # the cluster kernels PDL-launched or not (lsk lost 2-7 us per layer with PDL in R3-1)
            for i, nm in enumerate(("attn", "rown", "ffn")):
                cb = [1, 1, 1, up]
                cb[i] = 0
                cands.append((f"-{nm}_{'p' if up else 'n'}", dict(base, cbnd=tuple(cb))))
        state["plans"][b] = _ab_bucket(state, b, cands, flush, lines, "r3b")
    # stage attribution of the adopted plans (prefix graphs, sliding layer): where the time goes now
    for b in TUNE3B_BUCKETS:
        if time.time() - t0 > TUNE3_BUDGET_S + 30:
            break
        try:
            batch, q_len = SWEEP_SHAPES[b]
            data = _synthetic_input(batch, q_len, TUNE3_CTX, "sliding", dev, seed=b)
            plan, cum, prev, parts = state["plans"][b], [], 0.0, []
            for k in range(1, len(STAGES) + 1):
                pk = dict(plan, _stop=k if k < len(STAGES) else 99)
                cum.append(_graph_time(lambda: _layer(data, state, pk), flush, reps=11))
            for nm, c in zip(STAGES, cum):
                parts.append(f"{nm}{c - prev:.1f}")
                prev = c
            lines.append(f"[r3b] STG T{b}s: " + " ".join(parts) + f" ={cum[-1]:.1f}")
            del data
        except Exception as e:  # noqa: BLE001
            lines.append(f"[r3b] STG T{b}s: ERR {type(e).__name__}: {str(e)[:60]}")
    del flush
    print(f"[tune3b] {time.time() - t0:.1f}s {torch.cuda.get_device_name()}")
    print("\n".join(lines), flush=True)
    print("[plans_r3b] " + repr({b: {k: v for k, v in state["plans"][b].items() if not k.startswith("_")}
                                 for b in TUNE3B_BUCKETS}), flush=True)


