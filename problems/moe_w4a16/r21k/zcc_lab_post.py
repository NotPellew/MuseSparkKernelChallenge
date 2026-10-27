

# ---- r21k cluster-K3 paired lab (check only): B=exact r20, C2/C4 leave K1/K2 unchanged.
ZCL2_SIZES = (16, 32, 1, 8, 64, 4, 12, 24, 48)
ZCL2_SKEW = (16, 32, 64)
ZCL2_SEEDS = (11, 22, 33, 44, 55)
ZCL2_ROUNDS = 6
ZCL2_DEADLINE_S = 258.0
_ZCL2_T0 = [0.0]


def _zcl2_time(fn, flush, reps=11):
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


def _zcl2(state, weights):
    t0 = time.time()
    dev = weights["w13"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    try:
        for bs, dist in [(b, "normal") for b in ZCL2_SIZES] + [(b, "skewed") for b in ZCL2_SKEW]:
            if time.time() - _ZCL2_T0[0] > ZCL2_DEADLINE_S:
                print(f"[zcl2] deadline before bs{bs} {dist}", flush=True)
                break
            bucket = _bucket(bs)
            names = ["B"] + [f"C{cl}" for cl in (2, 4) if state.get("zcc", {}).get(cl, {}).get(bucket, False)]
            if len(names) == 1:
                print(f"bs{bs} {dist}: baseline only", flush=True)
                continue
            datas = [_synth(bs, seed * 1000 + bs, dist, dev) for seed in ZCL2_SEEDS]

            def run(name, d):
                x, ids, topw = d["hidden_states"], d["topk_ids"], d["topk_weights"]
                if name == "B":
                    return _run_chunk_zcc_prior(x, ids, topw, state, 0, 32)
                return _zcc_run(x, ids, topw, state, bucket, int(name[1]), 0, 32)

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
            for rnd in range(2 * ZCL2_ROUNDS):
                for n in (names if rnd % 2 == 0 else names[::-1]):
                    for d in datas:
                        full[n].append(_zcl2_time(lambda: run(n, d), flush))
            reset = int(state["rdy"].abs().sum()) == 0
            print(f"bs{bs} {dist} ZCL2 B={statistics.mean(full['B']):.3f} " + " ".join(
                f"{n}={statistics.mean(full[n]):.3f}/r{statistics.mean(z / b for z, b in zip(full[n], full['B'])):.4f},"
                f"{statistics.median(z / b for z, b in zip(full[n], full['B'])):.4f}/eq{eq[n]:.0e}/ref{req[n]:.0e}"
                for n in names[1:]) + f" reset={reset}", flush=True)
            ch = _pick(state, bs)
            v1, c1, v2, c2, pdl = ch[:5]
            x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, fz = _knobs(ch)
            d = datas[0]
            inter = torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=dev)
            y = torch.empty((bs * 8, HD), dtype=torch.float32, device=dev)
            _gemm1(state, v1, _grid(v1, bs, c1), d["topk_ids"], d["hidden_states"], inter, 0, 32, False,
                   x1, pf1, pm, ev1, w2kb, w2when)
            _gemm2(state, v2, _grid(v2, bs, c2), d["topk_ids"], inter, y, 0, 32, False, x2, pf2, pm, ev2)
            torch.cuda.synchronize()

            def k3(name):
                out = torch.empty((bs, HD), dtype=torch.bfloat16, device=dev)
                if name == "B":
                    return _EXT.combine(d["topk_ids"], d["topk_weights"], y, state["norm_w"], out, 0, 32,
                                        False, state["rdy"], 0)
                return _EXT.combine_cl(int(name[1]), d["topk_ids"], d["topk_weights"], y, state["norm_w"], out,
                                       0, 32, False, state["rdy"], 0)

            kal = {n: [] for n in names}
            for rnd in range(4):
                for n in (names if rnd % 2 == 0 else names[::-1]):
                    kal[n].append(_zcl2_time(lambda: k3(n), flush, reps=9))
            print(f"bs{bs} {dist} K3 B={statistics.mean(kal['B']):.3f} " + " ".join(
                f"{n}={statistics.mean(kal[n]):.3f}/r{statistics.mean(kal[n]) / statistics.mean(kal['B']):.4f}"
                for n in names[1:]), flush=True)
            del inter, y
    finally:
        del flush
    print(f"[zcl2] done {time.time() - t0:.1f}s {torch.cuda.get_device_name()}", flush=True)


_prepare_zcl2 = prepare


def prepare(weights):
    _ZCL2_T0[0] = time.time()
    state = _prepare_zcl2(weights)
    if state.get("mode") == "fused" and state.get("zcc"):
        try:
            _zcl2(state, weights)
        except Exception as e:  # noqa: BLE001
            torch.cuda.synchronize()
            state["rdy"].zero_()
            print(f"[zcl2] failed {type(e).__name__}: {str(e)[:400]}", flush=True)
    state["zcc"] = {}
    print("[zcl2] timed = exact r20_fc (zcc disabled after lab)", flush=True)
    return state
