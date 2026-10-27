

# ---- r21k zgc paired lab (check only): timed route is restored to exact r20_fc after prepare.
ZCL_SIZES = (16, 32, 1, 8, 64, 4, 12, 24, 48)
ZCL_SKEW = (16, 32, 64)
ZCL_SEEDS = (11, 22, 33, 44, 55)
ZCL_ROUNDS = 6
ZCL_DEADLINE_S = 258.0
_ZCL_T0 = [0.0]


def _zcl_time(fn, flush, reps=11):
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


def _zcl_reset_check(state):
    return (int(state["rdy"].abs().sum()) == 0 and int(state["zc_cnt"].abs().sum()) == 0
            and int(state["zc_bar"].abs().sum()) == 0)


def _zcl(state, weights):
    t0 = time.time()
    dev = weights["w13"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    try:
        for bs, dist in [(b, "normal") for b in ZCL_SIZES] + [(b, "skewed") for b in ZCL_SKEW]:
            if time.time() - _ZCL_T0[0] > ZCL_DEADLINE_S:
                print(f"[zcl] deadline before bs{bs} {dist}", flush=True)
                break
            bucket = _bucket(bs)
            if not state.get("zc", {}).get(bucket, False):
                print(f"bs{bs} {dist} Z unavailable", flush=True)
                continue
            datas = [_synth(bs, seed * 1000 + bs, dist, dev) for seed in ZCL_SEEDS]
            eq, req = 0.0, 0.0
            for i, d in enumerate(datas):
                x, ids, topw = d["hidden_states"], d["topk_ids"], d["topk_weights"]
                base = _run_chunk_zc_r20(x, ids, topw, state, 0, 32).float()
                got = _zc_run(x, ids, topw, state, bucket, 0, 32).float()
                eq = max(eq, _rel(got, base))
                if i == 0:
                    req = _rel(got, _ref_out(d, weights))
            torch.cuda.synchronize()
            if not (eq < 2e-3 and req < 1e-2 and _zcl_reset_check(state)):
                print(f"bs{bs} {dist} Z REJECT eq={eq:.2e} ref={req:.2e} reset={_zcl_reset_check(state)}", flush=True)
                continue
            full = {"B": [], "Z": []}
            for rnd in range(2 * ZCL_ROUNDS):
                for name in (("B", "Z") if rnd % 2 == 0 else ("Z", "B")):
                    for d in datas:
                        x, ids, topw = d["hidden_states"], d["topk_ids"], d["topk_weights"]
                        fn = (lambda: _run_chunk_zc_r20(x, ids, topw, state, 0, 32)) if name == "B" else \
                             (lambda: _zc_run(x, ids, topw, state, bucket, 0, 32))
                        full[name].append(_zcl_time(fn, flush))
            ratios = [z / b for z, b in zip(full["Z"], full["B"])]
            deltas = [z - b for z, b in zip(full["Z"], full["B"])]
            print(f"bs{bs} {dist} ZCL B={statistics.mean(full['B']):.3f} "
                  f"Z={statistics.mean(full['Z']):.3f} "
                  f"ratio={statistics.mean(ratios):.4f}/{statistics.median(ratios):.4f} "
                  f"delta={statistics.mean(deltas):+.3f}/{statistics.median(deltas):+.3f}us "
                  f"eq={eq:.1e} ref={req:.1e} reset={_zcl_reset_check(state)}", flush=True)
    finally:
        del flush
    print(f"[zcl] done {time.time() - t0:.1f}s {torch.cuda.get_device_name()}", flush=True)


_prepare_zcl = prepare


def prepare(weights):
    _ZCL_T0[0] = time.time()
    state = _prepare_zcl(weights)
    if state.get("mode") == "fused" and state.get("zc"):
        try:
            _zcl(state, weights)
        except Exception as e:  # noqa: BLE001
            torch.cuda.synchronize()
            _zc_reset(state)
            print(f"[zcl] failed {type(e).__name__}: {str(e)[:400]}", flush=True)
    state["zc"] = {}
    print("[zcl] timed = exact r20_fc (zc disabled after lab)", flush=True)
    return state
