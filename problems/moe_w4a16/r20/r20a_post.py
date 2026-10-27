# ---- r20a lab (stage 1 of DESIGN_r20.md): timed = cand_r19_fc.py's path exactly (WS_TABLE empty; 4th FC sample).
# After FC's prepare, the wsk module is built (WS_ALWAYS_BUILD) and repacked; LAB_SIZES are timed as graph replays
# with a cold L2 (512 MB add_ before each replay), every entry on the same 5 routings, LAB_ROUNDS x 2 orders.
# FULL entries: B = kernel_fn's path (board DFL at buckets <= 128); B0 = the same board kernels without DF;
# V* = wsk K1 + the bucket's board K2 (PDL, DF off) + combine. K-alone K1: B0's K1 vs every wsk K1, plus the
# streaming probes P* (producer + mbarrier ring only: weights + x bytes through the ring, no decode / MMA / stores).
# Every FULL entry: max rel diff vs B (eager, 5 routings) and rel err vs the fp32 torch reference (1 routing).
LAB_WS = {"V1": (4, 4, 2, 5, 16, 1, 0), "V2": (4, 4, 1, 10, 16, 1, 0), "V3": (4, 2, 2, 5, 32, 1, 0),
          "V4": (2, 2, 2, 5, 16, 2, 0), "V5": (2, 1, 2, 5, 32, 2, 0), "V6": (4, 1, 2, 8, 32, 1, 0)}
LAB_PROBE = {"P2": (4, 4, 1, 10, 16, 1, 1), "P6": (4, 1, 2, 8, 32, 1, 1)}
WSK_VARIANTS = list(LAB_WS.values()) + list(LAB_PROBE.values())
WS_ALWAYS_BUILD = True
WS_TABLE = {}
LAB_SIZES = (16, 32, 8, 128, 64, 12)
LAB_E = {16: ("B", "B0", "V1", "V2", "V4", "V3"), 32: ("B", "B0", "V1", "V2", "V3", "V6"),
         8: ("B", "B0", "V1", "V2", "V4"), 128: ("B", "B0", "V3", "V6", "V5"), 64: ("B", "B0", "V3", "V6"),
         12: ("B", "B0", "V1", "V2", "V4")}
LAB_P = {16: ("P2", "P6"), 32: ("P2", "P6"), 8: ("P2",), 128: ("P6",), 64: (), 12: ()}
LAB_SEEDS = (11, 22, 33, 44, 55)
LAB_ROUNDS = 3
LAB_DEADLINE_S = 262.0   # seconds after prepare() started: no new lab section starts later
_T_PREP0 = [0.0]


def _lab_graph_time(fn, flush, reps=11):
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


def _lab_ok(state, key, bs):
    return state["ws_occ"][_wsk_vid(key)].get(bs, 0) > 0


def _lab_entries(state, bs):
    tb = DEFAULTS[_bucket(bs)]
    bk1, bk2 = ("b", tb[0], tb[1]), ("b", tb[2], tb[3])
    ents = []
    for n in LAB_E[bs]:
        if n == "B":
            ents.append((n, None))
        elif n == "B0":
            ents.append((n, ("kw", (bk1, bk2))))
        elif _lab_ok(state, LAB_WS[n], bs):
            ents.append((n, ("ws", LAB_WS[n])))
    return ents, bk1


def _lab_run(state, n, ent, d):
    if ent is None:
        return kernel_fn(d, state)   # the board path exactly as timed at buckets <= 128 (state["ws"] / ["kw"] empty)
    if ent[0] == "kw":
        return _kw_fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, ent[1], 0, 32)
    return _ws_fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, ent[1], 0, 32)


def _lab20(state, weights):
    t0 = time.time()
    dev = weights["w13"].device
    if not state.get("ws_occ"):
        print("[lab] wsk unavailable, no lab", flush=True)
        return
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    tiny = torch.zeros(1, device=dev)
    print(f"[cal] empty={_lab_graph_time(lambda: tiny.add_(1), flush):.2f}", flush=True)
    for bs in LAB_SIZES:
        if time.time() - _T_PREP0[0] > LAB_DEADLINE_S:
            print(f"[lab] deadline before bs{bs}", flush=True)
            break
        datas = [_synth(bs, s * 1000 + bs, "normal", dev) for s in LAB_SEEDS]
        st_ = []
        for d in datas:
            ids = d["topk_ids"]
            loc = ids[(ids >= 0) & (ids < 32)]
            cnt = torch.bincount(loc.long(), minlength=32)
            st_.append(f"{int((cnt > 0).sum())}e/{int(cnt.sum())}p/max{int(cnt.max())}")
        ents, bk1 = _lab_entries(state, bs)
        names = [n for n, _ in ents]
        md = {n: 0.0 for n in names}
        ref = _ref_out(datas[0], weights)
        rerr = {}
        for i, d in enumerate(datas):
            base = _lab_run(state, "B", None, d).float()
            for n, ent in ents:
                got = _lab_run(state, n, ent, d).float()
                md[n] = max(md[n], _rel(got, base)) if bool(torch.isfinite(got).all()) else float("inf")
                if i == 0:
                    rerr[n] = _rel(got, ref)
        torch.cuda.synchronize()
        bad = {n for n in names if not (md[n] < 2e-3 and rerr[n] < 1e-2)}
        wq = max(names, key=lambda n: md[n])
        wr = max(names, key=lambda n: rerr[n])
        print(f"bs{bs} {' '.join(st_)} | eq<={md[wq]:.1e}({wq}) ref<={rerr[wr]:.1e}({wr}) B_ref={rerr['B']:.1e}"
              f" bad={sorted(bad)} rdy={int(state['rdy'].abs().sum())}", flush=True)
        ents = [(n, e) for n, e in ents if n not in bad]
        names = [n for n, _ in ents]
        full = {}
        for rnd in range(2 * LAB_ROUNDS):
            for n, ent in (ents if rnd % 2 == 0 else ents[::-1]):
                for d in datas:
                    full.setdefault(n, []).append(_lab_graph_time(lambda: _lab_run(state, n, ent, d), flush))
        torch.cuda.synchronize()
        base = full["B"]
        print(f"bs{bs} FULL B={statistics.mean(base):.1f} " + " ".join(
            f"{n}{statistics.mean(x - y for x, y in zip(full[n], base)):+.1f}/"
            f"{statistics.median(x - y for x, y in zip(full[n], base)):+.1f}" for n in names[1:])
            + f" rdy={int(state['rdy'].abs().sum())}", flush=True)
        # K1 alone (no PDL): B0's K1 vs every wsk K1 and the streaming probes
        inter = torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=dev)
        k1 = [("K1b", None)] + [(n, LAB_WS[n]) for n, e in ents if e is not None and e[0] == "ws"]
        k1 += [(n, LAB_PROBE[n]) for n in LAB_P[bs] if _lab_ok(state, LAB_PROBE[n], bs)]
        kal = {}
        for rnd in range(2):
            for n, key in (k1 if rnd == 0 else k1[::-1]):
                for d in datas:
                    if key is None:
                        fn = lambda: _kw_k1(state, bk1, bs, d["topk_ids"], d["hidden_states"], inter, 0, 32)
                    else:
                        vi = _wsk_vid(key)
                        fn = lambda: _wsk_k1(state, vi, d["topk_ids"], d["hidden_states"], inter, 0, 32)
                    kal.setdefault(n, []).append(_lab_graph_time(fn, flush, reps=9))
        torch.cuda.synchronize()
        b0 = kal["K1b"]
        mb = statistics.mean(int(x.split("e/")[0]) for x in st_) * 18.87   # mean W13 MB of the 5 routings
        print(f"bs{bs} K1 K1b={statistics.mean(b0):.1f} ({mb / statistics.mean(b0):.2f} TB/s) " + " ".join(
            f"{n}{statistics.mean(x - y for x, y in zip(kal[n], b0)):+.1f}({mb / statistics.mean(kal[n]):.2f})"
            for n, _ in k1[1:]), flush=True)
        del inter
        print(f"bs{bs} best={min(names, key=lambda n: statistics.mean(full[n]))} t={time.time() - t0:.0f}s", flush=True)
    del flush
    state["rdy"].zero_()
    torch.cuda.synchronize()
    print(f"[lab] done {time.time() - t0:.1f}s {torch.cuda.get_device_name()} torch {torch.__version__}", flush=True)


_prepare_r20 = prepare


def prepare(weights):
    _T_PREP0[0] = time.time()
    state = _prepare_r20(weights)
    if state.get("mode") == "fused":
        kw_saved = dict(state.get("kw", {}))
        ws_saved = dict(state.get("ws", {}))
        state["kw"] = {}   # B = the board path during the lab
        state["ws"] = {}
        try:
            _lab20(state, weights)
        except Exception as e:  # noqa: BLE001
            torch.cuda.synchronize()
            state["rdy"].zero_()
            print(f"[lab] failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
        state["kw"] = kw_saved   # timed = FC's table (as self-tested in prepare)
        state["ws"] = ws_saved   # empty (WS_TABLE = {})
        print(f"[lab] timed kw buckets {sorted(state['kw'])} ws buckets {sorted(state['ws'])}", flush=True)
    return state
