# ======== appended: r12 lab (dev/r12/lab_tail.py). prepare() only. Does not change the scored route.
# Times cuBLASLt (wider heuristic + tile/split/stage/cluster/swizzle mutations), a few quack SM90
# BF16 GEMMs, and the existing lsk/lzk guards, against kernel_fn at the 8 scored m=128/256 shapes.
# Graph replay, cold L2, paired. A win is a confirmed median cand/inc <= 0.97 that is not the incumbent.

_LT_LAB_DECL = (
    "torch::Tensor lt_algos(int64_t M, int64_t N, int64_t K, int64_t wt, int64_t nreq, int64_t ws_max);\n"
    "torch::Tensor lt_algo_attrs(torch::Tensor algo);\n"
    "torch::Tensor lt_algo_build(int64_t M, int64_t N, int64_t K, int64_t wt, torch::Tensor attrs);\n"
    "void lt_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor algo, torch::Tensor ws, "
    "int64_t wt);")
_R12LT = {"mod": None, "err": None}
R12_WS = 192 * 2**20
R12_SHAPES = (("o", 256), ("qkv_gate", 256), ("o", 128), ("qkv_gate", 128),
              ("pooler", 256), ("pooler", 128), ("unpooler", 256), ("unpooler", 128))
R12_TILES = (18, 20, 21, 23, 24, 28, 32, 135, 15, 17, 19, 27, 30, 31, 33, 14, 16, 22, 25, 136, 137, 152, 208)
R12_STAGES = (35, 18, 17, 16, 36, 34)
R12_CLUSTERS = (0, 5, 7, 4, 2, 3, 6, 8)
R12_SPLITS = (1, 2, 3, 4, 6, 8, 12, 16)
# LT search stops starting work at R12_LT_STOP so a few quack compiles still fit under 300 s.
# Base prepare on the H200 is ~90-140 s; the lab's own load_inline is inside this window.
R12_LT_STOP = 205.0
R12_Q_START = 230.0         # skip quack entirely past this (LT already used the budget)
R12_Q_COMPILE = 255.0       # do not start another quack compile past this
R12_SHAPE_S = 13.0          # first four shapes (furthest from the floor); the last four get 8 s
R12_HEUR_N = 32
R12_HEUR_KEEP = 6           # graphed heuristic hits per layout; id 66 is still a mutation base
R12_GRAPH_CAP = 32


def _r12_lt_module():
    if _R12LT["mod"] is None and _R12LT["err"] is None:
        try:
            import hashlib

            from torch.utils.cpp_extension import load_inline

            t0 = time.time()
            tag = hashlib.sha1(_LT_LAB_SRC.encode()).hexdigest()[:12]
            _R12LT["mod"] = load_inline(name=f"okc_ltlab_{tag}", cpp_sources=[_LT_LAB_DECL, _LT_LAB_SRC],
                                        with_cuda=True,
                                        functions=["lt_algos", "lt_algo_attrs", "lt_algo_build", "lt_gemm"],
                                        verbose=False)
            print(f"[r12lt] built in {time.time() - t0:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            txt = str(e)
            errs = [ln for ln in txt.splitlines() if "error" in ln.lower()][:6]
            _R12LT["err"] = f"{type(e).__name__}: " + (" | ".join(errs) if errs else txt[-600:])
            print(f"[r12lt] build failed: {_R12LT['err'][:1500]}", flush=True)
    return _R12LT["mod"]


def _r12_ws_of(blob):
    """Workspace bytes stored at offset 64 of a 72-byte algo blob. Huge if the blob is not one."""
    if blob.numel() != 72:
        return 1 << 62
    b = blob.detach().cpu().contiguous()
    return int(b.view(torch.int64)[8].item())


def _r12_attrs_of(mod, blob):
    return tuple(int(v) for v in mod.lt_algo_attrs(blob).tolist())


def _r12_aname(wt, a):
    return f"LT{'t' if wt else ''}:{a[0]}/{a[1]}/k{a[2]}r{a[3]}/s{a[4]}c{a[5]}/st{a[6]}/i{a[7]}/cl{a[8]}"


def _r12_device_ok():
    try:
        torch.cuda.synchronize()
        return True
    except Exception as e:  # noqa: BLE001
        print(f"LABABORT device {type(e).__name__}: {str(e)[:160]}", flush=True)
        return False


def _r12_capture(fn):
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
    return g


def _r12_paired(g_inc, g_cand, flush, reps):
    ev_i, ev_c = [], []
    for i in range(reps):
        seq = ((g_inc, ev_i), (g_cand, ev_c)) if i % 2 == 0 else ((g_cand, ev_c), (g_inc, ev_i))
        for g, bucket in seq:
            flush.sum()
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            g.replay()
            b.record()
            bucket.append((a, b))
    torch.cuda.synchronize()
    ti = [a.elapsed_time(b) * 1e3 for a, b in ev_i]
    tc = [a.elapsed_time(b) * 1e3 for a, b in ev_c]
    ratios = sorted(c / i for i, c in zip(ti, tc) if i > 0)
    med = lambda xs: sorted(xs)[len(xs) // 2]  # noqa: E731
    return med(ti), med(tc), ratios[len(ratios) // 2]


def _r12_prec(out, rb, refb, eb, bit_exact):
    if out.dtype != torch.bfloat16 or tuple(out.shape) != tuple(rb.shape) or not bool(torch.isfinite(out).all()):
        return False, 0.0, "bad output"
    ec = float((out.double() - rb.double()).norm() / rb.double().norm().clamp(min=1e-30))
    if ec > max(PREC_FLOOR, PREC_RATIO * eb):
        return False, ec, f"err {ec:.1e}>F {eb:.1e}"
    rows = torch.arange(0, out.shape[0], 5, device=out.device)
    if bit_exact:
        if not torch.equal(out[rows], refb[rows]):
            return False, ec, "probe"
    else:
        diff = (out[rows].double() - refb[rows].double()).norm(dim=-1) / refb[rows].double().norm(dim=-1).clamp(min=1e-30)
        if float(diff.max()) > 1e-3:
            return False, ec, f"probe {float(diff.max()):.1e}"
    return True, ec, ""


def _r12_poison(g, y, rb, refb, eb, bit_exact):
    y.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    return _r12_prec(y, rb, refb, eb, bit_exact)


def _r12_scan_compressed(weights):
    hits_l, hits_z = [], []
    for layer, m in R12_SHAPES:
        n = _n_for(layer, m, weights[layer].shape[0])
        k = weights[layer].shape[1]
        good = [var for var in LSK_VARS if _lsk_ok(m, n, k, (var, 1, 0, 0), False)]
        if good:
            hits_l.append(f"{layer[:3]}{m}:{good[:4]}")
        goodz = [var for var in LZK_VARS if _lzk_ok(m, n, k, (var, 1, 0, 0))]
        if goodz:
            hits_z.append(f"{layer[:3]}{m}:{goodz[:4]}")
    print(f"LSKMAX launchable@128/256: {hits_l or 'NONE'} (guard m<=LSK_MAX_ROWS*NB*8={LSK_MAX_ROWS * 4 * 8})",
          flush=True)
    print(f"LZKMAX launchable@128/256: {hits_z or 'NONE'} (guard m<=LZK_MAX_ROWS*NB*8={LZK_MAX_ROWS * 4 * 8})",
          flush=True)
    return hits_l, hits_z


def _r12_muts(base):
    """One-knob neighbours of a 9-tuple. Priority 0 is split-K (the bandwidth knob), then tiles."""
    id_, tile, sk, red, sw, custom, stages, inner, cluster = base
    out = []
    for s in R12_SPLITS:
        for r in ((0,) if s == 1 else (1, 2)):
            out.append((0, (id_, tile, s, r, sw, custom, stages, inner, cluster)))
    for ti in R12_TILES:
        out.append((1, (id_, ti, sk, red if sk > 1 else 0, sw, custom, stages, inner, cluster)))
    for cl in R12_CLUSTERS:
        out.append((2, (id_, tile, sk, red, sw, custom, stages, inner, cl)))
    for st in R12_STAGES:
        out.append((3, (id_, tile, sk, red, sw, custom, st, inner, cluster)))
    for sw2 in (0, 1, 2):
        out.append((4, (id_, tile, sk, red, sw2, custom, stages, inner, cluster)))
    for cu in (0, 1, 2, 3):
        out.append((5, (id_, tile, sk, red, sw, cu, stages, inner, cluster)))
    return out


def _r12_same_inc(kind, payload, inc_choice):
    if kind == "lt" and inc_choice[0] == "lt":
        wt, attrs = payload
        key = inc_choice[1][2]
        return key[2] == wt and tuple(key[3]) == tuple(attrs)
    return kind in ("cublas", "cublas_t", "addmm") and inc_choice[0] == kind


def _r12_release(ranked):
    """Drop CUDA graph and captured-output references so the graph pool can reuse the memory."""
    for i, r in enumerate(ranked):
        if len(r) > 5 and (r[5] is not None or r[7] is not None):
            ranked[i] = r[:5] + (None, r[6], None)


def _r12_shape(mod, state, weights, layer, m, flush, ws, t_start, do_null, shape_s):
    dev = weights[layer].device
    n_full, k = weights[layer].shape
    n = _n_for(layer, m, n_full)
    w = weights[layer][:n]
    gen = torch.Generator(device=dev).manual_seed(4242 + m + (0 if layer != "o" else 17))
    x = _synthetic_x(m, k, gen, dev)
    ref = (x.double() @ w.double().T).to(torch.bfloat16)
    rb = ref.double()
    eb = float((F.linear(x, w).double() - rb).norm() / rb.norm().clamp(min=1e-30))
    inc_choice = state["table"][(layer, m)]
    snap = inc_choice
    hold = {}

    def inc_fn():
        hold["y"] = kernel_fn({"x": x, "config": {"m": m, "n": n, "k": k, "layer": layer}}, state)

    t_shape = time.time()
    deadline = t_shape + shape_s
    print(f"LABSHAPE {layer[:3]} {m} inc={_fmt(inc_choice)} t={time.time() - t_start:.1f}s", flush=True)
    try:
        g_inc = _r12_capture(inc_fn)
    except Exception as e:  # noqa: BLE001
        print(f"LABBAD {layer[:3]} {m} inc-capture {type(e).__name__}: {str(e)[:120]}", flush=True)
        return _r12_device_ok()
    y_inc = hold["y"]
    # The graph must actually write the output. Bit-exact probe rows are required of an LT we might
    # freeze (_lt_err), but the incumbent only has to clear the same rel-L2 bar; a note is enough.
    ok, _, why = _r12_poison(g_inc, y_inc, rb, ref, eb, False)
    if not ok:
        print(f"LABBAD {layer[:3]} {m} inc-graph {why}", flush=True)
        del g_inc
        return _r12_device_ok()
    okx, _, whyx = _r12_prec(y_inc, rb, ref, eb, True)
    if not okx:
        print(f"LABNOTE {layer[:3]} {m} inc probe not bit-exact ({whyx})", flush=True)
    if do_null:
        try:
            g2 = _r12_capture(inc_fn)
            _, _, nr = _r12_paired(g_inc, g2, flush, 12)
            print(f"LABNULL {layer[:3]} {m} ratio={nr:.4f}", flush=True)
            del g2
        except Exception as e:  # noqa: BLE001
            print(f"LABNULL {layer[:3]} {m} FAILED {type(e).__name__}: {str(e)[:80]}", flush=True)
            if not _r12_device_ok():
                return False
    # re-capture incumbent: the null capture's last kernel_fn overwrote hold, and poison ran.
    # g_inc is still the first graph. Keep it.

    wt_cache = {}

    def wmat(wt):
        if wt not in wt_cache:
            wt_cache[wt] = w if wt == 0 else w.t().contiguous()
        return wt_cache[wt]

    y = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    ranked = []
    seen = set()
    n_bad = n_slow = n_graph = n_try = 0
    bad_ex = ""
    # one incumbent replay to scale the eager filter (eager pays a launch; graph does not)
    _inc_scale = [20.0]
    try:
        ev = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        flush.sum()
        ev[0].record()
        g_inc.replay()
        ev[1].record()
        torch.cuda.synchronize()
        _inc_scale[0] = max(5.0, ev[0].elapsed_time(ev[1]) * 1e3)
    except Exception:  # noqa: BLE001
        if not _r12_device_ok():
            del g_inc
            return False

    def consider(kind, payload, make_fn, bit_exact):
        """'ok' keep going, 'stop' this shape is out of time, 'dead' the context is gone.

        make_fn must return the tensor it wrote. The captured call's tensor (box['y']) is what a
        later poison-replay checks, including library GEMMs whose output is allocated inside the graph.
        """
        nonlocal n_bad, n_slow, n_graph, n_try, bad_ex
        if time.time() > deadline or time.time() - t_start > R12_LT_STOP or n_graph >= R12_GRAPH_CAP:
            return "stop"
        n_try += 1
        box = {}

        def fn():
            box["y"] = make_fn()
            return box["y"]

        try:
            out = fn()
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            n_bad += 1
            bad_ex = bad_ex or f"{type(e).__name__}:{str(e)[:60]}"
            return "dead" if not _r12_device_ok() else "ok"
        okp, _, why = _r12_prec(out, rb, ref, eb, bit_exact)
        if not okp:
            n_bad += 1
            bad_ex = bad_ex or why
            return "ok"
        try:
            fn()
            torch.cuda.synchronize()
            ev = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            ev[0].record()
            fn()
            ev[1].record()
            torch.cuda.synchronize()
            eager = ev[0].elapsed_time(ev[1]) * 1e3
        except Exception as e:  # noqa: BLE001
            n_bad += 1
            bad_ex = bad_ex or f"{type(e).__name__}:{str(e)[:40]}"
            return "dead" if not _r12_device_ok() else "ok"
        if eager > _inc_scale[0] * 2.2 + 30:
            n_slow += 1
            return "ok"
        try:
            g = _r12_capture(fn)
            ti, tc, ratio = _r12_paired(g_inc, g, flush, 4)
            n_graph += 1
            ranked.append((ratio, ti, tc, kind, payload, g, bit_exact, box))
        except Exception as e:  # noqa: BLE001
            n_bad += 1
            bad_ex = bad_ex or f"graph {type(e).__name__}:{str(e)[:50]}"
            return "dead" if not _r12_device_ok() else "ok"
        return "ok"

    def add_lt(wt, blob, attrs):
        if blob.numel() != 72 or (wt, attrs) in seen or _r12_ws_of(blob) > R12_WS:
            return "ok"
        seen.add((wt, attrs))
        blob = blob.cpu().contiguous()
        wm = wmat(wt)

        def make(blob=blob, wm=wm, wt=wt):
            mod.lt_gemm(x, wm, y, blob, ws, wt)
            return y

        return consider("lt", (wt, attrs, blob), make, True)

    dead = False
    stop = False

    def take(st):
        nonlocal dead, stop
        if st == "dead":
            dead = True
        elif st == "stop":
            stop = True
        return st

    try:
        for kind, make in (
            ("cublas", lambda: x @ w.T),
            ("cublas_t", lambda: torch.mm(x, wmat(1))),
            ("addmm", lambda: torch.addmm(state["zb"][:n], x, w.T)),
        ):
            if take(consider(kind, None, make, True)) != "ok":
                break
        if not stop and not dead and inc_choice[0] == "lt":
            wt = inc_choice[1][1]
            attrs = tuple(int(v) for v in inc_choice[1][2][3])
            blob = mod.lt_algo_build(m, n, k, wt, torch.tensor(attrs, dtype=torch.int64))
            take(add_lt(wt, blob, attrs))
        heur_best = []
        id66 = {}
        if not stop and not dead:
            for wt in (0, 1):
                if time.time() > deadline or time.time() - t_start > R12_LT_STOP:
                    stop = True
                    break
                try:
                    wmat(wt)
                    algos = mod.lt_algos(m, n, k, wt, R12_HEUR_N, R12_WS)
                except Exception as e:  # noqa: BLE001
                    print(f"LABBAD {layer[:3]} {m} heur wt={wt} {type(e).__name__}: {str(e)[:100]}", flush=True)
                    if not _r12_device_ok():
                        dead = True
                        break
                    continue
                kept = 0
                for i in range(int(algos.shape[0])):
                    blob = algos[i].clone()
                    attrs = _r12_attrs_of(mod, blob)
                    if attrs[0] == 66 and wt not in id66:
                        id66[wt] = attrs
                    if stop or kept >= R12_HEUR_KEEP or time.time() > deadline:
                        continue
                    before = len(ranked)
                    if take(add_lt(wt, blob, attrs)) == "dead":
                        break
                    if len(ranked) > before:
                        kept += 1
                        heur_best.append((ranked[-1][0], wt, attrs))
                if dead:
                    break
        if not dead:
            heur_best.sort()
            bases = []
            for _, bwt, battrs in heur_best:
                if all(b[0] != bwt for b in bases):
                    bases.append((bwt, battrs))
                if len(bases) == 2:
                    break
            for bwt, battrs in id66.items():
                if not any(b[0] == bwt and tuple(b[1]) == tuple(battrs) for b in bases):
                    bases.append((bwt, battrs))
            if not bases and not stop:
                seed = (66, 20, 1, 0, 0, 0, 35, 0, 0)
                blob = mod.lt_algo_build(m, n, k, 1, torch.tensor(seed, dtype=torch.int64))
                if blob.numel() == 72:
                    bases.append((1, _r12_attrs_of(mod, blob)))
            queue = []
            for bi, (bwt, battrs) in enumerate(bases):
                for pri, na in _r12_muts(battrs):
                    queue.append((pri, bi, bwt, na))
            queue.sort(key=lambda t: (t[0], t[1]))
            print(f"LABSEARCH {layer[:3]} {m} bases={len(bases)} muts={len(queue)} heur_graph={len(heur_best)}",
                  flush=True)
            if not stop:
                for _, _, bwt, na in queue:
                    if time.time() > deadline or time.time() - t_start > R12_LT_STOP or n_graph >= R12_GRAPH_CAP:
                        break
                    if (bwt, na) in seen:
                        continue
                    blob = mod.lt_algo_build(m, n, k, bwt, torch.tensor(na, dtype=torch.int64))
                    if blob.numel() != 72:
                        continue
                    if take(add_lt(bwt, blob, _r12_attrs_of(mod, blob))) != "ok":
                        break
            ranked.sort(key=lambda r: r[0])
            if ranked:
                def _nm(r):
                    return _r12_aname(r[4][0], r[4][1]) if r[3] == "lt" else str(r[3])

                print(f"LABRANK {layer[:3]} {m} " + " ".join(f"{r[0]:.4f}:{_nm(r)}" for r in ranked[:5]),
                      flush=True)
            wins = []
            confirm = [r for r in ranked if r[0] <= 1.02][:3] or ranked[:1]
            for _, _, _, kind, payload, g, bit_exact, box in confirm:
                if time.time() - t_start > 270:
                    break
                try:
                    ti, tc, ratio = _r12_paired(g_inc, g, flush, 16)
                    okp, _, why = _r12_poison(g, box["y"], rb, ref, eb, bit_exact)
                    name = _r12_aname(payload[0], payload[1]) if kind == "lt" else kind
                    if not okp:
                        print(f"LABDROP {layer[:3]} {m} {name} graph-poison {why}", flush=True)
                        continue
                    pct = 100.0 * (1.0 - ratio)
                    same = _r12_same_inc(kind, payload[:2] if kind == "lt" else None, inc_choice)
                    print(f"LABTOP {layer[:3]} {m} {tc:.2f} {pct:.2f} {ratio:.4f} {name}"
                          f"{' SAME' if same else ''} inc={ti:.2f}", flush=True)
                    if ratio <= 0.97 and not same:
                        if kind == "lt":
                            wt, attrs, blob = payload
                            print(f"LABWIN {layer} {m} {pct:.2f} lt {wt} "
                                  + " ".join(str(int(v)) for v in attrs) + f" {_r12_ws_of(blob)}", flush=True)
                        else:
                            print(f"LABWIN {layer} {m} {pct:.2f} {kind}", flush=True)
                        wins.append(ratio)
                except Exception as e:  # noqa: BLE001
                    print(f"LABBAD {layer[:3]} {m} confirm {type(e).__name__}: {str(e)[:80]}", flush=True)
                    if not _r12_device_ok():
                        dead = True
                        break
            if ranked and ranked[0][3] == "lt":
                best_name = _r12_aname(ranked[0][4][0], ranked[0][4][1])
            elif ranked:
                best_name = str(ranked[0][3])
            else:
                best_name = "-"
            best_pct = 100.0 * (1.0 - ranked[0][0]) if ranked else float("nan")
            print(f"LABTABLE {layer[:3]} {m} screen_best={best_pct:.2f} {best_name} try={n_try} "
                  f"graph={n_graph} bad={n_bad} slow={n_slow} wins={len(wins)} {time.time() - t_shape:.1f}s"
                  + (f" badex={bad_ex}" if bad_ex and not wins else ""), flush=True)
    finally:
        _r12_release(ranked)
        del g_inc
        if state["table"][(layer, m)] != snap:
            state["table"][(layer, m)] = snap
            print(f"LABBUG {layer[:3]} {m} table restored", flush=True)
    return not dead


def _r12_quack(state, weights, flush, t_start, wins_out):
    if time.time() - t_start > R12_Q_START:
        print(f"LABQ skipped budget elapsed={time.time() - t_start:.1f}s", flush=True)
        return True
    try:
        from quack.gemm_config import GemmConfig as QGemmConfig
        from quack.gemm_interface import gemm_tuned as q_gemm_tuned
    except Exception as e:  # noqa: BLE001
        print(f"LABQ import {type(e).__name__}: {str(e)[:200]}", flush=True)
        return True
    # (layer, m, tm, tn, cm, cn, pp, swap, sk, mode) — swap puts W on tile M, batch on tile N.
    # Order is the shapes furthest from the floor. Compiles are shape-specific; cap the count.
    plan = (
        ("o", 256, 128, 256, 1, 2, 0, 1, 4, 0),
        ("qkv_gate", 256, 128, 256, 1, 2, 0, 1, 8, 0),
        ("o", 128, 128, 128, 1, 2, 1, 1, 4, 0),
        ("qkv_gate", 128, 128, 128, 1, 2, 1, 1, 8, 0),
        ("pooler", 256, 128, 256, 1, 2, 0, 1, 4, 0),
        ("pooler", 128, 128, 128, 2, 1, 1, 1, 4, 0),
        ("unpooler", 256, 128, 256, 1, 2, 0, 1, 2, 0),
        ("unpooler", 128, 128, 128, 1, 2, 1, 1, 2, 0),
    )
    compiled = 0
    last_dt = 0.0
    for layer, m, tm, tn, cm, cn, pp, swap, sk, mode in plan:
        # At most three compiles, and stop after one that took over 25 s, so prepare stays under 300 s.
        if compiled >= 3 or time.time() - t_start > R12_Q_COMPILE or (compiled >= 1 and last_dt > 25):
            print(f"LABQ stop compiled={compiled} elapsed={time.time() - t_start:.1f}s", flush=True)
            break
        dev = weights[layer].device
        n = _n_for(layer, m, weights[layer].shape[0])
        k = weights[layer].shape[1]
        w = weights[layer][:n]
        # B is (K, N). These scored m use the full N; contiguous() covers a narrowed unpooler too.
        b = w.t().contiguous()
        gen = torch.Generator(device=dev).manual_seed(9000 + m)
        x = _synthetic_x(m, k, gen, dev)
        ref = (x.double() @ w.double().T).to(torch.bfloat16)
        rb = ref.double()
        eb = float((F.linear(x, w).double() - rb).norm() / rb.norm().clamp(min=1e-30))
        y = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        cfg = QGemmConfig(tile_m=tm, tile_n=tn, cluster_m=cm, cluster_n=cn, cluster_k=1, pingpong=bool(pp),
                          swap_ab=bool(swap), split_k=sk, is_dynamic_persistent=False, max_swizzle_size=8,
                          device_capacity=9)
        name = f"Q{tm}x{tn}c{cm}x{cn}pp{pp}sw{swap}k{sk}m{mode}"

        def fn(cfg=cfg, sk=sk, mode=mode):
            q_gemm_tuned.fn(x, b, y, config=cfg, split_k=sk, split_k_mode=mode, dynamic_scheduler=False)

        t0 = time.time()
        try:
            fn()
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            last_dt = time.time() - t0
            print(f"LABQ {layer[:3]} {m} {name} FAIL {type(e).__name__}: {str(e)[:140]} ({last_dt:.1f}s)",
                  flush=True)
            if not _r12_device_ok():
                return False
            if last_dt > 25:
                print(f"LABQ stop compiled={compiled} elapsed={time.time() - t_start:.1f}s", flush=True)
                break
            continue
        compiled += 1
        dt = time.time() - t0
        last_dt = dt
        okp, ec, why = _r12_prec(y, rb, ref, eb, False)
        if not okp:
            print(f"LABQ {layer[:3]} {m} {name} prec {why} err={ec:.1e} compile={dt:.1f}s", flush=True)
            continue
        hold = {}

        def inc_fn():
            hold["y"] = kernel_fn({"x": x, "config": {"m": m, "n": n, "k": k, "layer": layer}}, state)

        try:
            g_inc = _r12_capture(inc_fn)
            g = _r12_capture(fn)
            okg, _, whyg = _r12_poison(g, y, rb, ref, eb, False)
            if not okg:
                print(f"LABQ {layer[:3]} {m} {name} graph-poison {whyg} compile={dt:.1f}s", flush=True)
                del g, g_inc
                continue
            ti, tc, ratio = _r12_paired(g_inc, g, flush, 16)
            del g, g_inc
        except Exception as e:  # noqa: BLE001
            print(f"LABQ {layer[:3]} {m} {name} graph {type(e).__name__}: {str(e)[:120]} compile={dt:.1f}s",
                  flush=True)
            if not _r12_device_ok():
                return False
            continue
        pct = 100.0 * (1.0 - ratio)
        print(f"LABQ {layer[:3]} {m} {name} {tc:.2f}us pct={pct:.2f} ratio={ratio:.4f} inc={ti:.2f} "
              f"compile={dt:.1f}s", flush=True)
        if ratio <= 0.97:
            print(f"LABWIN {layer} {m} {pct:.2f} qk {tm} {tn} {cm} {cn} {pp} {swap} {sk} {mode}", flush=True)
            wins_out.append((layer, m, pct, "qk", (tm, tn, cm, cn, pp, swap, sk, mode)))
    return True


def _r12_lab(state, weights, t_start):
    t_lab = time.time()
    print(f"[r12lab] start ws={R12_WS} lt_stop={R12_LT_STOP:.0f}s graph_cap={R12_GRAPH_CAP}", flush=True)
    wins = []
    try:
        _r12_scan_compressed(weights)
        # lsk/lzk cannot launch at these m (MAX_ROWS * max NB * 8 = 64). The scan prints that and stops.
        mod = _r12_lt_module()
        if mod is None:
            print("[r12lab] no lt module", flush=True)
        else:
            flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=weights["router"].device)
            ws = torch.empty(R12_WS, dtype=torch.uint8, device=weights["router"].device)
            first = True
            for i, (layer, m) in enumerate(R12_SHAPES):
                if time.time() - t_start > R12_LT_STOP:
                    print(f"LABSTOP elapsed={time.time() - t_start:.1f}s before {layer[:3]} {m}", flush=True)
                    break
                shape_s = R12_SHAPE_S if i < 4 else 8.0
                try:
                    if _r12_shape(mod, state, weights, layer, m, flush, ws, t_start, first, shape_s) is False:
                        break
                except Exception as e:  # noqa: BLE001
                    print(f"LABBAD {layer[:3]} {m} shape {type(e).__name__}: {str(e)[:160]}", flush=True)
                    if not _r12_device_ok():
                        break
                first = False
            del flush, ws
        if time.time() - t_start < R12_Q_START:
            flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=weights["router"].device)
            _r12_quack(state, weights, flush, t_start, wins)
            del flush
    except Exception as e:  # noqa: BLE001
        print(f"[r12lab] FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
        torch.cuda.synchronize()
    print(f"[r12lab] {time.time() - t_lab:.1f}s elapsed_prepare={time.time() - t_start:.1f}s", flush=True)
    print("LABDONE", flush=True)


_post_prepare_r12_base = _post_prepare


def _post_prepare(state, weights, t_start):
    _post_prepare_r12_base(state, weights, t_start)
    try:
        _r12_lab(state, weights, t_start)
    except Exception as e:  # noqa: BLE001
        print(f"[r12lab] post FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
        torch.cuda.synchronize()
