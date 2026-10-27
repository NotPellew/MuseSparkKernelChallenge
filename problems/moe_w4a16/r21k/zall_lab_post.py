

# ---- r21k second lab: B=r20, Z=grid-fused zgc, F=separate z/rstd K2 + flat K3, C2/C4=cluster K3.
ZAL_SIZES = (16, 32, 1, 8, 64, 4, 12, 24, 48)
ZAL_SKEW = (16, 32, 64)
ZAL_SEEDS = (11, 22, 33, 44, 55)
ZAL_ROUNDS = 5
ZAL_DEADLINE_S = 258.0
_ZAL_T0 = [0.0]


def _zal_time(fn, flush, reps=11):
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


def _zal_reset(state):
    return (int(state["rdy"].abs().sum()) == 0 and int(state["zc_cnt"].abs().sum()) == 0
            and int(state["zc_bar"].abs().sum()) == 0)


def _zal(state, weights):
    t0 = time.time()
    dev = weights["w13"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    try:
        for bs, dist in [(b, "normal") for b in ZAL_SIZES] + [(b, "skewed") for b in ZAL_SKEW]:
            if time.time() - _ZAL_T0[0] > ZAL_DEADLINE_S:
                print(f"[zal] deadline before bs{bs} {dist}", flush=True)
                break
            bucket = _bucket(bs)
            names = ["B"]
            if state.get("zc", {}).get(bucket, False):
                names.append("Z")
            if state.get("zf", {}).get(bucket, False):
                names.append("F")
            for cl in (2, 4):
                if state.get("zcc", {}).get(cl, {}).get(bucket, False):
                    names.append(f"C{cl}")
            if len(names) == 1:
                print(f"bs{bs} {dist}: baseline only", flush=True)
                continue
            datas = [_synth(bs, seed * 1000 + bs, dist, dev) for seed in ZAL_SEEDS]

            def run(name, d):
                x, ids, topw = d["hidden_states"], d["topk_ids"], d["topk_weights"]
                if name == "B":
                    return _run_chunk_zc_r20(x, ids, topw, state, 0, 32)
                if name == "Z":
                    return _zc_run(x, ids, topw, state, bucket, 0, 32)
                if name == "F":
                    return _zf_run(x, ids, topw, state, bucket, 0, 32)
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
            if not _zal_reset(state):
                print(f"bs{bs} {dist}: RESET FAILURE", flush=True)
                continue
            full = {n: [] for n in names}
            for rnd in range(2 * ZAL_ROUNDS):
                for n in (names if rnd % 2 == 0 else names[::-1]):
                    for d in datas:
                        full[n].append(_zal_time(lambda: run(n, d), flush))
            print(f"bs{bs} {dist} ZAL B={statistics.mean(full['B']):.3f} " + " ".join(
                f"{n}={statistics.mean(full[n]):.3f}/r{statistics.mean(z / b for z, b in zip(full[n], full['B'])):.4f},"
                f"{statistics.median(z / b for z, b in zip(full[n], full['B'])):.4f}/eq{eq[n]:.0e}/ref{req[n]:.0e}"
                for n in names[1:]) + f" reset={_zal_reset(state)}", flush=True)
    finally:
        del flush
    print(f"[zal] done {time.time() - t0:.1f}s {torch.cuda.get_device_name()}", flush=True)


_prepare_zal = prepare


def prepare(weights):
    _ZAL_T0[0] = time.time()
    state = _prepare_zal(weights)
    if state.get("mode") == "fused":
        try:
            _zal(state, weights)
        except Exception as e:  # noqa: BLE001
            torch.cuda.synchronize()
            _zc_reset(state)
            print(f"[zal] failed {type(e).__name__}: {str(e)[:400]}", flush=True)
    state["zc"] = {}
    state["zf"] = {}
    state["zcc"] = {}
    print("[zal] timed = exact r20_fc (all experimental routes disabled)", flush=True)
    return state
