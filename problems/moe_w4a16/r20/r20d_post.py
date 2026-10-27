# ---- r20d lab (stages 1-4 of DESIGN_r20.md on the v3 engine): timed = cand_r19_fc.py's path (WS_TABLE empty).
# F* = stage 4: ONE persistent wsk launch (K1 tasks then K2 tasks through the same ring, DFL release / poll inside the
# grid) + combine.
# FULL entries: B = kernel_fn's path (board DFL), B0 = board kernels without DF, A* = wsk K1 + board K2 (key, df),
# W* = wsk K1 + wsk K2 (k1, df, k2): df 1 = wsk K1 releases rdy[e] per task, wsk K2's x warps poll it (acquire) per
# expert, combine resets; df 0 = PDL, wsk K2's x warps run griddepcontrol.wait first. K1 alone: B0's K1 vs wsk K1s;
# K2 alone (same inter from one eager run, no PDL): B0's K2 vs wsk K2s. Otherwise as r20a / r20c.
K1V = {"a": (4, 4, 2, 5, 16, 1, 0, 1), "c": (4, 1, 2, 8, 32, 1, 0, 1)}
K2V = {"a": (4, 4, 2, 5, 16, 1, 0, 0), "c": (4, 1, 2, 8, 32, 1, 0, 0)}
LAB_WS = {"Aa": (K1V["a"], 0), "Aad": (K1V["a"], 1), "Ac": (K1V["c"], 0), "Acd": (K1V["c"], 1),
          "Wa": (K1V["a"], 0, K2V["a"]), "Wad": (K1V["a"], 1, K2V["a"]), "Wcd": (K1V["c"], 1, K2V["c"]),
          "Fa": ("F", (4, 4, 2, 5, 16, 1, 0, 2)), "Fc": ("F", (4, 1, 2, 8, 32, 1, 0, 2)), "Fe": ("F", (4, 2, 2, 7, 16, 1, 0, 2)),
          "Fh": ("F", (4, 1, 4, 4, 32, 1, 0, 2)), "Fi": ("F", (2, 2, 2, 5, 16, 2, 0, 2)),
          "Fj": ("F", (4, 2, 2, 4, 16, 1, 0, 2, 2)), "Fk": ("F", (4, 1, 2, 4, 32, 1, 0, 2, 2)),   # Fj / Fk: RW 2
          # *E: EP 1 (WG0 warp 3 reduces / stores / releases; consumers only hand over their accumulators)
          "FaE": ("F", (4, 4, 2, 5, 16, 1, 0, 2, 1, 1)), "FcE": ("F", (4, 1, 2, 5, 32, 1, 0, 2, 1, 1)),
          "FeE": ("F", (4, 2, 2, 6, 16, 1, 0, 2, 1, 1)), "FjE": ("F", (4, 2, 2, 3, 16, 1, 0, 2, 2, 1)),
          # bucket 256: r19's hot / cold hybrid with the cold experts (<= 32 tokens) on fused wsk, hot on mkw W128
          "HWc": ("HW", 32, (4, 1, 2, 8, 32, 1, 0, 2), (2, 1, 128, 8, 1), (2, 1, 128, 8, 1)),
          "HWk": ("HW", 32, (4, 1, 2, 4, 32, 1, 0, 2, 2), (2, 1, 128, 8, 1), (2, 1, 128, 8, 1))}
LAB_PROBE = {"P1": (4, 4, 2, 5, 16, 1, 1, 1), "P6": (4, 1, 2, 8, 32, 1, 1, 1),   # producer side only (no decode / MMA)
             "R0": (4, 4, 2, 5, 16, 1, 2, 1)}   # R0: launch + routing build only (M7: per-CTA routing cost)
LAB_P = {16: ("P1", "P6", "R0"), 32: ("P1", "P6", "R0"), 8: ("P1", "R0"), 128: ("P6", "R0"), 64: (), 12: (),
         1: ("P1", "R0"), 256: ("P6", "R0")}
WSK_VARIANTS = sorted({_wsk_norm(k) for k in list(K1V.values()) + list(K2V.values())
                       + [e[1] for e in LAB_WS.values() if e[0] == "F"] + [e[2] for e in LAB_WS.values() if e[0] == "HW"]
                       + list(LAB_PROBE.values())})
WS_ALWAYS_BUILD = True
WS_TABLE = {}
LAB_SIZES = (16, 1, 32, 8, 128, 256, 64, 12)   # priority order: the deadline guard drops the tail
LAB_E = {16: ("B", "B0", "Aad", "Wad", "Fa", "FaE", "Fe", "FeE", "Fi", "Fj", "FjE"),
         1: ("B", "B0", "Wad", "Fa", "FaE", "Fe", "Fi", "Fj"),
         32: ("B", "B0", "Acd", "Wcd", "Fc", "FcE", "Fe", "FeE", "Fh", "Fk"),
         8: ("B", "B0", "Aad", "Wad", "Fa", "FaE", "Fi", "Fj"),
         128: ("B", "B0", "Acd", "Wcd", "Fc", "FcE", "Fh", "Fk"),
         256: ("B", "H", "HWc", "HWk", "Fc", "Fk"),   # H = FC's bucket-256 hybrid (KW_TABLE[256]) as timed
         64: ("B", "B0", "Wcd", "Fc", "FcE", "Fk"),
         12: ("B", "B0", "Wad", "Fa", "FaE", "Fj")}
LAB_SEEDS = (11, 22, 33, 44, 55)
LAB_ROUNDS = 3
LAB_DEADLINE_S = 262.0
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
        elif n == "H":
            if bs <= BS_CHUNK and _bucket(bs) in KW_TABLE:
                ents.append((n, ("kw", KW_TABLE[_bucket(bs)])))
        else:
            ent = LAB_WS[n]
            keys = [ent[1]] if ent[0] == "F" else [ent[2]] if ent[0] == "HW" else [ent[0]] + list(ent[2:])
            hot_ok = ent[0] != "HW" or all(state["kw_occ"][_mkw_vid(hk, g)].get(bs, 0) > 0
                                           for hk, g in ((ent[3], True), (ent[4], False)))
            if hot_ok and all(_lab_ok(state, k, bs) for k in keys):
                ents.append((n, ("ws", ent)))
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
        _tb = DEFAULTS[_bucket(bs)]
        bk2 = ("b", _tb[2], _tb[3])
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
        # K1 alone (no PDL): B0's K1 vs every distinct wsk K1; K2 alone on one K1 output: B0's K2 vs every wsk K2
        inter = torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=dev)
        yb = torch.empty((bs * 8, HD), dtype=torch.float32, device=dev)
        k1s, k2s = [("K1b", None)], [("K2b", None)]
        for n, e in ents:
            if e is not None and e[0] == "ws" and e[1][0] not in ("F", "HW"):
                if e[1][0] not in [k for _, k in k1s]:
                    k1s.append((n, e[1][0]))
                if len(e[1]) > 2 and e[1][2] not in [k for _, k in k2s]:
                    k2s.append((n, e[1][2]))
        k1s += [(n, LAB_PROBE[n]) for n in LAB_P[bs] if _lab_ok(state, LAB_PROBE[n], bs)]
        v1b = _vid(*bk1[1][:5], 1, 0, *bk1[1][5:])
        v2b = _vid(*bk2[1][:5], 0, 0, *bk2[1][5:])
        if not (_smem_ok(v1b, bs) and _smem_ok(v2b, bs)):   # the board baseline does not fit here (local sm_120)
            print(f"bs{bs} K-alone skipped (board kernels not runnable at this bs on this GPU)", flush=True)
            del inter, yb
            continue
        _kw_k1(state, bk1, bs, datas[0]["topk_ids"], datas[0]["hidden_states"], inter, 0, 32)
        torch.cuda.synchronize()
        kal = {}
        for rnd in range(2):
            for n, key in (k1s if rnd == 0 else k1s[::-1]):
                for d in datas:
                    if key is None:
                        fn = lambda: _kw_k1(state, bk1, bs, d["topk_ids"], d["hidden_states"], inter, 0, 32)
                    else:
                        vi = _wsk_vid(key)
                        fn = lambda: _wsk_k1(state, vi, d["topk_ids"], d["hidden_states"], inter, 0, 32)
                    kal.setdefault(("K1", n), []).append(_lab_graph_time(fn, flush, reps=9))
            d0 = datas[0]
            for n, key in (k2s if rnd == 0 else k2s[::-1]):
                for _ in range(len(datas)):
                    if key is None:
                        fn = lambda: _kw_k2(state, bk2, bs, d0["topk_ids"], inter, yb, 0, 32, False)
                    else:
                        vi = _wsk_vid(key)
                        fn = lambda: _wsk_k2(state, vi, d0["topk_ids"], inter, yb, 0, 32, K1V["a"], df=0, pdl=False)
                    kal.setdefault(("K2", n), []).append(_lab_graph_time(fn, flush, reps=9))
        torch.cuda.synchronize()
        mb = statistics.mean(int(x.split("e/")[0]) for x in st_) * 18.87
        for kk, lst, mbk in (("K1", k1s, mb), ("K2", k2s, mb / 2)):
            b0 = kal[(kk, lst[0][0])]
            print(f"bs{bs} {kk} {lst[0][0]}={statistics.mean(b0):.1f} ({mbk / statistics.mean(b0):.2f} TB/s) " + " ".join(
                f"{n}{statistics.mean(x - y for x, y in zip(kal[(kk, n)], b0)):+.1f}({mbk / statistics.mean(kal[(kk, n)]):.2f})"
                for n, _ in lst[1:]), flush=True)
        del inter, yb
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
