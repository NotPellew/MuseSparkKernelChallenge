

# ---- r21k ptx paired lab: B=exact r20, K=PTX K2 only (DFL retained), A=PTX K1+K2 (DF off).
PTL_SIZES = (16, 32, 1, 8, 64, 4, 12, 24, 48)
PTL_SKEW = (16, 32, 64)
PTL_SEEDS = (11, 22, 33, 44, 55)
PTL_ROUNDS = 6
PTL_DEADLINE_S = 258.0
_PTL_T0 = [0.0]


def _ptl_time(fn, flush, reps=11):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for a, b in ev:
        flush.add_(1.0)
        a.record()
        g.replay()
        b.record()
    torch.cuda.synchronize()
    ts = sorted(a.elapsed_time(b) * 1e3 for a, b in ev)
    del g
    return ts[len(ts) // 2]


def _ptl(state, weights):
    t0 = time.time()
    dev = weights["w13"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    try:
        for bs, dist in [(b, "normal") for b in PTL_SIZES] + [(b, "skewed") for b in PTL_SKEW]:
            if time.time() - _PTL_T0[0] > PTL_DEADLINE_S:
                print(f"[ptl] deadline before bs{bs} {dist}", flush=True)
                break
            bucket = _bucket(bs)
            names = ["B"]
            if state.get("ptx_k2", {}).get(bucket, False):
                names.append("K")
            if state.get("ptx_both", {}).get(bucket, False):
                names.append("A")
            if len(names) == 1:
                print(f"bs{bs} {dist}: baseline only", flush=True)
                continue
            datas = [_synth(bs, seed * 1000 + bs, dist, dev) for seed in PTL_SEEDS]

            def run(name, d):
                x, ids, topw = d["hidden_states"], d["topk_ids"], d["topk_weights"]
                if name == "B":
                    return _run_chunk_ptx_prior(x, ids, topw, state, 0, 32)
                return _ptx_run(x, ids, topw, state, bucket, name, 0, 32)

            eq = {n: 0.0 for n in names}
            req = {n: 0.0 for n in names}
            for i, d in enumerate(datas):
                base = run("B", d).float()
                for n in names[1:]:
                    got = run(n, d).float()
                    eq[n] = max(eq[n], _rel(got, base))
                    if i == 0:
                        req[n] = _rel(got, _ref_out(d, weights))
            torch.cuda.synchronize()
            names = [n for n in names if n == "B" or (eq[n] < 2e-3 and req[n] < 1e-2)]
            full = {n: [] for n in names}
            for rnd in range(2 * PTL_ROUNDS):
                for n in (names if rnd % 2 == 0 else names[::-1]):
                    for d in datas:
                        full[n].append(_ptl_time(lambda: run(n, d), flush))
            reset = int(state["rdy"].abs().sum()) == 0
            print(f"bs{bs} {dist} PTL B={statistics.mean(full['B']):.3f} " + " ".join(
                f"{n}={statistics.mean(full[n]):.3f}/r{statistics.mean(z / b for z, b in zip(full[n], full['B'])):.4f},"
                f"{statistics.median(z / b for z, b in zip(full[n], full['B'])):.4f}/eq{eq[n]:.0e}/ref{req[n]:.0e}"
                for n in names[1:]) + f" reset={reset}", flush=True)

            ch = _pick(state, bs)
            v1, c1, v2, c2, pdl = ch[:5]
            x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, fz = _knobs(ch)
            d = datas[0]
            inter = torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=dev)
            y = torch.empty((bs * 8, HD), dtype=torch.float32, device=dev)

            def k1(name):
                if name == "B":
                    return _gemm1(state, v1, _grid(v1, bs, c1), d["topk_ids"], d["hidden_states"], inter,
                                  0, 32, False, x1, pf1, pm, ev1, w2kb, w2when)
                return _ptx_k1(state, PTX_K1_VI[v1], _grid(PTX_K1_VI[v1], bs, c1), d["topk_ids"],
                               d["hidden_states"], inter, 0, 32, x1)

            kal1 = {n: [] for n in ("B", "A")}
            for rnd in range(4):
                for n in (("B", "A") if rnd % 2 == 0 else ("A", "B")):
                    kal1[n].append(_ptl_time(lambda: k1(n), flush, reps=9))
            print(f"bs{bs} {dist} K1 B={statistics.mean(kal1['B']):.3f} "
                  f"A={statistics.mean(kal1['A']):.3f}/r{statistics.mean(kal1['A']) / statistics.mean(kal1['B']):.4f}", flush=True)
            _gemm1(state, v1, _grid(v1, bs, c1), d["topk_ids"], d["hidden_states"], inter, 0, 32, False,
                   x1, pf1, pm, ev1, w2kb, w2when)
            torch.cuda.synchronize()

            def k2(name):
                if name == "B":
                    return _gemm2(state, v2, _grid(v2, bs, c2), d["topk_ids"], inter, y, 0, 32, False,
                                  x2, pf2, pm, ev2)
                return _ptx_k2(state, PTX_K2_VI[v2], _grid(PTX_K2_VI[v2], bs, c2), d["topk_ids"], inter, y,
                               0, 32, False, 0, v1)

            kal2 = {n: [] for n in ("B", "K")}
            for rnd in range(4):
                for n in (("B", "K") if rnd % 2 == 0 else ("K", "B")):
                    kal2[n].append(_ptl_time(lambda: k2(n), flush, reps=9))
            print(f"bs{bs} {dist} K2 B={statistics.mean(kal2['B']):.3f} "
                  f"K={statistics.mean(kal2['K']):.3f}/r{statistics.mean(kal2['K']) / statistics.mean(kal2['B']):.4f}", flush=True)
            del inter, y
    finally:
        del flush
    print(f"[ptl] done {time.time() - t0:.1f}s {torch.cuda.get_device_name()}", flush=True)


_prepare_ptl = prepare


def prepare(weights):
    _PTL_T0[0] = time.time()
    state = _prepare_ptl(weights)
    if state.get("mode") == "fused" and (state.get("ptx_k2") or state.get("ptx_both")):
        try:
            _ptl(state, weights)
        except Exception as e:  # noqa: BLE001
            torch.cuda.synchronize()
            state["rdy"].zero_()
            print(f"[ptl] failed {type(e).__name__}: {str(e)[:400]}", flush=True)
    state["ptx_k2"], state["ptx_both"] = {}, {}
    print("[ptl] timed = exact r20_fc (ptx disabled after lab)", flush=True)
    return state
