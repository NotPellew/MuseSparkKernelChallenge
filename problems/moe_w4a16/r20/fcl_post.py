

# =============================================================================================== r20 fc coop lab (check only)
# cand_r20fcl_lab.py = cand_r20_fc.py + this post (generated from r20/fbl_post.py by r20/mk_fcl.sh): the COOP-ONLY cut of
# the fb lab (no second module): C11 = fc (fence 1, cooperative 1) vs C10 = fence 1, ordinary launch, same module.
# kernel_fn and every timed path are cand_r20_fc.py's.
# In prepare, after fb's own prepare: a second wsk module of the same variant with WSK_PFENCE 0 (fa's consumer release),
# then paired FULL timings (graph replay, cold L2, 5 routings, alternating order) of the fused entry in four configs:
#   C11 = fb (fence 1, cooperative 1)   C10 = fence 1, ordinary launch   C01 = fence 0, cooperative 1
#   C00 = fence 0, ordinary launch (= fa's fused kernel and launch)
# Output per bs: "bsN FB C00=<us> C11+d/+d C10+d/+d C01+d/+d" (mean / median paired deltas vs C00, us) + eq vs C00.
FBL_SIZES = (128, 256, 96, 181, 200, 362)
FBL_ROUNDS = 6
FBL_SEEDS = (11, 22, 33, 44, 55)
FBL_DEADLINE_S = 255.0
_FBL_T0 = [0.0]


def _fbl_time(fn, flush, reps=11):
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


def _fbl(state, weights):
    global WSK_DEFINES, WSK_COOP
    t0 = time.time()
    dev = weights["w13"].device
    ext1 = _WSK["ext"]
    cfgs = {"C10": (ext1, 0), "C11": (ext1, 1)}
    coop0 = WSK_COOP

    def run(cfg, ent, d):
        global WSK_COOP
        _WSK["ext"], WSK_COOP = cfgs[cfg]
        try:
            return _ws_fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, ent, 0, 32)
        finally:
            _WSK["ext"], WSK_COOP = ext1, coop0

    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    try:
        for bs in FBL_SIZES:
            if time.time() - _FBL_T0[0] > FBL_DEADLINE_S:
                print(f"[fbl] deadline before bs{bs}", flush=True)
                break
            b = _bucket(bs)
            ent = state["ws"].get(b)
            if ent is None or not (WS_MINBS.get(b, 0) <= bs <= state["ws_mx"].get(b, 0)):
                print(f"[fbl] bs{bs}: no ws entry", flush=True)
                continue
            datas = [_synth(bs, s * 1000 + bs, "normal", dev) for s in FBL_SEEDS]
            eq = {}
            for d in datas:
                base = run("C10", ent, d).float()
                for c in ("C11",):
                    got = run(c, ent, d).float()
                    eq[c] = max(eq.get(c, 0.0), _rel(got, base))
            torch.cuda.synchronize()
            t = {}
            order = list(cfgs)
            for rnd in range(2 * FBL_ROUNDS):
                for c in (order if rnd % 2 == 0 else order[::-1]):
                    for d in datas:
                        t.setdefault(c, []).append(_fbl_time(lambda: run(c, ent, d), flush))
            torch.cuda.synchronize()
            base = t["C10"]
            print(f"bs{bs} FCL C10={statistics.mean(base):.1f} " + " ".join(
                f"{c}{statistics.mean(x - y for x, y in zip(t[c], base)):+.2f}/"
                f"{statistics.median(x - y for x, y in zip(t[c], base)):+.2f}" for c in ("C11",))
                + " eq " + " ".join(f"{c}={eq[c]:.0e}" for c in ("C11",))
                + f" rdy={int(state['rdy'].abs().sum())}", flush=True)
    finally:
        _WSK["ext"], WSK_COOP = ext1, coop0
        del flush
    print(f"[fbl] done {time.time() - t0:.1f}s {torch.cuda.get_device_name()}", flush=True)


_prepare_fb = prepare


def prepare(weights):
    _FBL_T0[0] = time.time()
    state = _prepare_fb(weights)
    if state.get("ws"):
        try:
            _fbl(state, weights)
        except Exception as e:  # noqa: BLE001
            torch.cuda.synchronize()
            state["rdy"].zero_()
            print(f"[fbl] failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
    print(f"[fbl] timed = fb: ws buckets {sorted(state.get('ws', {}))} coop {WSK_COOP}", flush=True)
    return state
