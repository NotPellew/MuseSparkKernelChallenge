
# ---- r19b lab (round 12, check 2): hot/cold hybrid (board kernels for the cold experts, mkw W128 for experts with more
# than thr pairs) at the scored large shapes, W128 crossover sizes for the nearby buckets, one-pass W128 above 1024,
# latency probes W4c (4 warpgroups, 256 rows per task) / Wm64 (NT64 at 2 CTAs/SM). Same method as r19a.
# Timed = FC's table (KW_TABLE empty -> every bucket on the board path). After prepare's mkw build + repack, LAB_SIZES
# are timed as graph replays with a cold L2 (512 MB add_ before each replay), every entry on the same 5 routings,
# AB_ROUNDS x 2 orders; FULL = the whole kernel_fn path (K1 + K2 + K3); K-alone = one GEMM per graph (no PDL).
# Entries: B = the board path as kernel_fn runs it (DFL where the table has it); B0 = the same board kernels without DF
# (through _kw_fused); W* = mkw K1 + mkw K2; W64b = mkw K1 + board K2; bW64 = board K1 + mkw K2.
# Every entry: max rel diff vs B (eager, 5 routings) and rel err vs the fp32 torch reference (1 routing).
MKW_VARIANTS = []
LAB_W = {"W128": (2, 1, 128, 8, 1), "W4c": (4, 1, 64, 6, 1), "Wm64": (2, 1, 64, 6, 2)}
for _k in LAB_W.values():
    for _g in (1, 0):
        MKW_VARIANTS.append(_k[:4] + (_g, _k[4]))
KW_TABLE = {}
MKW_ALWAYS_BUILD = True
LAB_SIZES = (256, 128, 1024, 512, 700, 384, 600, 1100, 1536)
LAB_E = {256: ("B", "B0", "H16", "H32", "H64", "W128", "W4c", "Wm64"), 128: ("B", "B0", "H16", "H32"),
         1024: ("B", "B0", "H32", "H64", "W128", "W4c", "Wm64"), 512: ("B", "B0", "H32", "H64", "W128"),
         700: ("B", "H32", "W128"), 384: ("B", "H32", "H64", "W128"), 600: ("B", "H32", "W128"),
         1100: ("B", "W128"), 1536: ("B", "W128")}
LAB_SEEDS = (11, 22, 33, 44, 55)
LAB_ROUNDS = 3
LAB_DEADLINE_S = 272.0   # seconds after prepare() started: no new lab section starts later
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


def _lab_entries(state, bs):
    b = _bucket(bs)
    tb = DEFAULTS[b]
    bk1, bk2 = ("b", tb[0], tb[1]), ("b", tb[2], tb[3])
    w = LAB_W["W128"]
    defs = {"B": None, "B0": (bk1, bk2)}
    for n, k in LAB_W.items():
        defs[n] = (("w", k), ("w", k))
    for thr in (16, 32, 64):
        defs[f"H{thr}"] = ("H", thr, bk1, bk2, w, w)
    ok = []
    for n in LAB_E[bs]:
        kw = defs[n]
        if kw is None:
            ok.append((n, kw))
            continue
        good = True
        for spec, gated in _kw_specs(kw):
            if spec[0] == "w":
                vi = _mkw_vid(spec[1], gated)
                good = good and state["kw_occ"][vi].get(bs, 0) > 0
            else:
                vi = _vid(*spec[1][:5], 1 if gated else 0, 0, *spec[1][5:])
                good = good and bs <= BS_CHUNK and _smem_ok(vi, bs)
        if good:
            ok.append((n, kw))
    return ok


def _lab_run(state, n, kw, d, bs):
    if kw is None:
        return kernel_fn(d, state)   # the board path exactly as timed (state["kw"] is empty during the lab)
    return _kw_fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, kw, 0, 32)


def _lab19(state, weights):
    t0 = time.time()
    dev = weights["w13"].device
    if not state.get("kw_occ"):
        print("[lab] mkw unavailable, no lab", flush=True)
        return
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    tiny = torch.zeros(1, device=dev)
    lines = []
    lines.append(f"[cal] empty={_lab_graph_time(lambda: tiny.add_(1), flush):.2f}")
    print(lines[-1], flush=True)
    for bs in LAB_SIZES:
        if time.time() - _T_PREP0[0] > LAB_DEADLINE_S:
            lines.append(f"[lab] deadline before bs{bs}")
            print(lines[-1], flush=True)
            break
        datas = [_synth(bs, s * 1000 + bs, "normal", dev) for s in LAB_SEEDS]
        st_ = []
        for d in datas:
            ids = d["topk_ids"]
            loc = ids[(ids >= 0) & (ids < 32)]
            cnt = torch.bincount(loc.long(), minlength=32)
            st_.append(f"{int((cnt > 0).sum())}e/{int(cnt.sum())}p/max{int(cnt.max())}")
        ents = _lab_entries(state, bs)
        names = [n for n, _ in ents]
        # correctness: every entry vs B (eager, all routings) and vs the fp32 reference (first routing)
        md = {n: 0.0 for n in names}
        ref = _ref_out(datas[0], weights)
        rerr = {}
        for i, d in enumerate(datas):
            base = _lab_run(state, "B", None, d, bs).float()
            for n, kw in ents:
                got = _lab_run(state, n, kw, d, bs).float()
                if not bool(torch.isfinite(got).all()):
                    md[n] = float("inf")
                md[n] = max(md[n], _rel(got, base))
                if i == 0:
                    rerr[n] = _rel(got, ref)
        torch.cuda.synchronize()
        bad = {n for n in names if not (md[n] < 2e-3 and rerr[n] < 1e-2)}
        wq = max(names, key=lambda n: md[n])
        wr = max(names, key=lambda n: rerr[n])
        lines.append(f"bs{bs} {' '.join(st_)} | eq<={md[wq]:.1e}({wq}) ref<={rerr[wr]:.1e}({wr}) B_ref={rerr['B']:.1e}"
                     f" bad={sorted(bad)} rdy={int(state['rdy'].abs().sum())}")
        print(lines[-1], flush=True)
        ents = [(n, kw) for n, kw in ents if n not in bad]
        names = [n for n, _ in ents]
        full = {}
        for rnd in range(2 * LAB_ROUNDS):
            for n, kw in (ents if rnd % 2 == 0 else ents[::-1]):
                for d in datas:
                    full.setdefault(n, []).append(_lab_graph_time(lambda: _lab_run(state, n, kw, d, bs), flush))
        torch.cuda.synchronize()
        base = full["B"]
        lines.append(f"bs{bs} FULL B={statistics.mean(base):.1f} " + " ".join(
            f"{n}{statistics.mean(x - y for x, y in zip(full[n], base)):+.1f}/{statistics.median(x - y for x, y in zip(full[n], base)):+.1f}"
            for n in names[1:]) + f" rdy={int(state['rdy'].abs().sum())}")
        print(lines[-1], flush=True)
        # K-alone: each distinct K1 / K2 spec alone (no PDL); K2 reads one K1 output
        inter = torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=dev)
        yb = torch.empty((bs * 8, HD), dtype=torch.float32, device=dev)
        k1s, k2s = {}, {}
        for n, kw in ents:
            if kw is None or kw[0] == "H":
                continue
            k1s.setdefault(kw[0], n)
            k2s.setdefault(kw[1], n)
        kal = {}
        d0 = datas[0]
        if not k1s:
            del inter, yb
            continue
        _kw_k1(state, next(iter(k1s)), bs, d0["topk_ids"], d0["hidden_states"], inter, 0, 32)
        torch.cuda.synchronize()
        for rnd in range(2):
            for spec, n in (list(k1s.items()) if rnd == 0 else list(k1s.items())[::-1]):
                for d in datas:
                    kal.setdefault(("K1", n), []).append(_lab_graph_time(
                        lambda: _kw_k1(state, spec, bs, d["topk_ids"], d["hidden_states"], inter, 0, 32), flush, reps=9))
            for spec, n in (list(k2s.items()) if rnd == 0 else list(k2s.items())[::-1]):
                for d in datas:
                    kal.setdefault(("K2", n), []).append(_lab_graph_time(
                        lambda: _kw_k2(state, spec, bs, d["topk_ids"], inter, yb, 0, 32, False), flush, reps=9))
        torch.cuda.synchronize()
        for kk, dct in (("K1", k1s), ("K2", k2s)):
            ns = list(dct.values())
            b0 = kal[(kk, ns[0])]
            lines.append(f"bs{bs} {kk} {ns[0]}={statistics.mean(b0):.1f} " + " ".join(
                f"{n}{statistics.mean(x - y for x, y in zip(kal[(kk, n)], b0)):+.1f}" for n in ns[1:]))
            print(lines[-1], flush=True)
        del inter, yb
        print(f"bs{bs} best={min(names, key=lambda n: statistics.mean(full[n]))} t={time.time() - t0:.0f}s", flush=True)
    del flush
    state["rdy"].zero_()
    torch.cuda.synchronize()
    print(f"[lab] done {time.time() - t0:.1f}s {torch.cuda.get_device_name()} torch {torch.__version__}", flush=True)


_prepare_r19 = prepare


def prepare(weights):
    _T_PREP0[0] = time.time()
    state = _prepare_r19(weights)
    if state.get("mode") == "fused":
        try:
            _lab19(state, weights)
        except Exception as e:  # noqa: BLE001
            torch.cuda.synchronize()
            state["rdy"].zero_()
            print(f"[lab] failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
        state["kw"] = {}   # timed = the board path
    return state
