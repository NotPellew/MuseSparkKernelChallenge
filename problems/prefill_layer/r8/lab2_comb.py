# ------------------------------------------------------------------ LAB 8 (prepare only; measurements, no choices)
LAB = True
LAB_BUDGET_S = 165.0
PREP_HARD_S = 262.0  # prepare may run 300 s: the LAB stops starting new work past this
# busiest-GPU local route counts under routers drawn like the judge's (simulated locally, r6/judge_counts.py)
LAB8_COUNTS = {
    753: ((666, 381, 143, 127, 40, 25, 20, 11, 5, 4, 2, 1),
          (572, 215, 176, 104, 94, 60, 57, 45, 25, 24, 12, 12, 4, 4, 2, 2, 1, 1)),
    3012: ((2165, 1225, 720, 426, 410, 204, 152, 98, 80, 77, 48, 45, 42, 35, 9, 2),
           (2255, 764, 734, 452, 353, 238, 193, 169, 160, 121, 93, 37, 33, 12, 12, 10, 3, 2, 1, 1, 1)),
}
LAB8_THR = 128
# quack SM90 configs (tile_m, tile_n, cluster_m, pingpong); index 0 = the shipped one
LAB8_G1 = ((128, 256, 2, 0), (128, 192, 1, 1), (128, 128, 1, 1), (128, 256, 1, 0), (128, 192, 2, 0), (256, 128, 2, 0),
           (128, 128, 2, 0), (128, 160, 1, 1), (128, 192, 1, 0), (64, 256, 1, 1), (256, 192, 2, 0))
LAB8_G2 = ((128, 256, 1, 0), (128, 128, 1, 1), (128, 192, 1, 1), (128, 128, 1, 0), (128, 192, 1, 0), (64, 256, 1, 1),
           (128, 256, 2, 0), (128, 128, 2, 0), (256, 128, 1, 0), (128, 160, 1, 1), (128, 192, 2, 0), (256, 128, 2, 0),
           (64, 128, 1, 1))
# dequant: (rows, K, warps) grid kernel or (rows, K, warps, programs per SM) persistent hot-only kernel; [0] = shipped
LAB8_DEQ = ((32, 256, 4), (64, 256, 8), (32, 512, 4), (32, 512, 8), (16, 512, 4), (64, 512, 8), (32, 256, 8),
            (32, 256, 4, 8), (32, 256, 4, 16), (32, 512, 4, 8), (64, 256, 8, 4), (64, 256, 8, 8), (16, 512, 4, 16),
            (32, 512, 8, 4))
LAB8_LAYER = ((1, 753, 753), (4, 753, 3012), (1, 16384, 16384))  # (batch, q_len, bucket) of the in-layer A/B
LAB8_D16K = (11059, 3799, 3496, 1748, 1004, 727, 268, 216, 83, 50, 25, 24, 19, 12, 2, 1)


def _lab_print(*a):
    print("LAB", *a, flush=True)


def _lab_deadline(part_s):
    return min(time.time() + part_s, _PREP_T0[0] + PREP_HARD_S)


def _lab_hot_setup(T, counts, gen, dev, state):
    """Routing with exactly `counts`, the hf hot split (thr LAB8_THR), quack's cu/idx/v/posmap for the hot routes,
    and the dequant scratch of the hot experts (shipped cfg)."""
    lid, w, cnt = _lab_routing(T, counts, gen, dev)
    state["cnt"].zero_()
    state["cnt"][:N_LOCAL].copy_(cnt)
    n_routes = T * TOPK
    lidc = torch.empty(n_routes, dtype=torch.int32, device=dev)
    lidh = torch.empty(n_routes, dtype=torch.int32, device=dev)
    cnth = torch.empty(N_LOCAL, dtype=torch.int32, device=dev)
    _hsplit_kernel[(triton.cdiv(n_routes, 1024),)](lid, state["cnt"], lidc, lidh, n_routes, LAB8_THR, BLOCK=1024,
                                                   num_warps=4)
    _hcnt_kernel[(1,)](state["cnt"], cnth, LAB8_THR, E=N_LOCAL, num_warps=1)
    cu = torch.empty(N_LOCAL + 1, dtype=torch.int32, device=dev)
    idx = torch.zeros(n_routes, dtype=torch.int32, device=dev)
    vrow = torch.empty(n_routes, dtype=torch.float32, device=dev)
    posmap = torch.empty(n_routes, dtype=torch.int32, device=dev)
    _qalign_kernel[(1,)](cnth, cu, state["cur"], n_routes, E=N_LOCAL, num_warps=1)
    _qscatter_kernel[(triton.cdiv(n_routes, 1024),)](lidh, state["cur"], cu, state["gs13"], idx, vrow, posmap,
                                                     n_routes, E=N_LOCAL, TOPK_=TOPK, BLOCK=1024, num_warps=4)
    _dequant(state["w13r"], state["w13s"], state["scratch13"], LAB8_DEQ[0], cnth)
    _dequant(state["w2r"], state["w2s"], state["scratch2"], LAB8_DEQ[0], cnth)
    x = torch.randn((T, D_EXPERT), generator=gen, device=dev).to(torch.bfloat16)
    torch.cuda.synchronize()
    nh = int(cnth.sum())
    return dict(lid=lid, w=w, cnt=cnt, cnth=cnth, cu=cu, idx=idx, vrow=vrow, posmap=posmap, x=x, nh=nh,
                hot=[int(c) for c in cnth.tolist() if c > 0])


def _lab_q(state, flush, dev, gen, deadline):
    """quack GEMM1 / GEMM2 alone on the hot experts' routes (judge-like counts): per config us and rel diff vs the
    shipped config's output (rows of the hot routes)."""
    res_all = {}
    for T in (753, 3012):
        for li, counts in enumerate(LAB8_COUNTS[T]):
            if time.time() > deadline:
                _lab_print("q budget hit")
                return res_all
            hs = _lab_hot_setup(T, counts, gen, dev, state)
            n_routes = T * TOPK
            nh = hs["nh"]
            post0 = torch.empty((n_routes, D_EXPERT), dtype=torch.bfloat16, device=dev)
            y0 = torch.empty((n_routes, D_EXPERT), dtype=torch.bfloat16, device=dev)
            post = torch.empty_like(post0)
            y = torch.empty_like(y0)

            def g1(c, out):
                _q_g1_epi(hs["x"], state["q_b13"], None, out={"postact": out}, store_d=False, tuned=False,
                          config=_qcfg(c), cu_seqlens_m=hs["cu"], A_idx=hs["idx"], concat_layout=("B",), v=hs["vrow"])

            def g2(c, inp, out):
                _q_gemm_tuned.fn(inp, state["q_b2"], out, cu_seqlens_m=hs["cu"], config=_qcfg(c))
            g1(LAB8_G1[0], post0)
            g2(LAB8_G2[0], post0, y0)
            torch.cuda.synchronize()
            line = [f"T={T}#{li} hot {hs['hot']} nh {nh}"]
            for c in LAB8_G1:
                if time.time() > deadline:
                    line.append("budget hit")
                    break
                try:
                    g1(c, post)
                    torch.cuda.synchronize()
                    e = _rel(post[:nh], post0[:nh])
                    t = _graph_time(lambda: g1(c, post), flush, reps=9)
                    res_all.setdefault((T, "g1", c), []).append(t if e < 1e-2 else float("inf"))
                    line.append(f"G1 {c} {t:.1f} d{e:.0e}")
                except Exception as ex:  # noqa: BLE001
                    res_all.setdefault((T, "g1", c), []).append(float("inf"))
                    line.append(f"G1 {c} ERR {type(ex).__name__}: {str(ex)[:80]}")
            for c in LAB8_G2:
                if time.time() > deadline:
                    line.append("budget hit")
                    break
                try:
                    g2(c, post0, y)
                    torch.cuda.synchronize()
                    e = _rel(y[:nh], y0[:nh])
                    t = _graph_time(lambda: g2(c, post0, y), flush, reps=9)
                    res_all.setdefault((T, "g2", c), []).append(t if e < 1e-2 else float("inf"))
                    line.append(f"G2 {c} {t:.1f} d{e:.0e}")
                except Exception as ex:  # noqa: BLE001
                    res_all.setdefault((T, "g2", c), []).append(float("inf"))
                    line.append(f"G2 {c} ERR {type(ex).__name__}: {str(ex)[:80]}")
            _lab_print("q " + " | ".join(line))
            del hs, post0, y0, post, y
            state["cnt"].zero_()
            torch.cuda.empty_cache()
    return res_all


def _lab_d(state, flush, dev, gen, deadline):
    """Dequant of the hot experts alone (judge-like counts, 753 and 3012 lists, plus 16K-like hot sets): us per cfg,
    bit-exact vs the shipped cfg on the hot experts' scratch."""
    res_all = {}
    sets = [(T, li, counts) for T in (753, 3012) for li, counts in enumerate(LAB8_COUNTS[T])]
    if LAB8_D16K:
        sets.append((16384, 0, LAB8_D16K))
    for T, li, counts in sets:
        if time.time() > deadline:
            _lab_print("d budget hit")
            return res_all
        cnth = torch.zeros(N_LOCAL, dtype=torch.int32, device=dev)
        g = torch.Generator().manual_seed(T + li)
        perm = torch.randperm(N_LOCAL, generator=g)[: len(counts)]
        for c, e in zip(counts, perm.tolist()):
            if c > LAB8_THR:
                cnth[e] = c
        hot = (cnth > 0).nonzero().flatten().tolist()
        for e in hot:
            state["scratch13"][e].fill_(float("nan"))
            state["scratch2"][e].fill_(float("nan"))
        _dequant(state["w13r"], state["w13s"], state["scratch13"], LAB8_DEQ[0], cnth)
        _dequant(state["w2r"], state["w2s"], state["scratch2"], LAB8_DEQ[0], cnth)
        r13 = state["scratch13"][hot].clone()
        r2 = state["scratch2"][hot].clone()
        line = [f"T={T}#{li} hot experts {len(hot)}"]
        for c in LAB8_DEQ:
            if time.time() > deadline:
                line.append("budget hit")
                break
            try:
                for e in hot:
                    state["scratch13"][e].fill_(float("nan"))
                    state["scratch2"][e].fill_(float("nan"))

                def run():
                    _dequant(state["w13r"], state["w13s"], state["scratch13"], c, cnth)
                    _dequant(state["w2r"], state["w2s"], state["scratch2"], c, cnth)
                run()
                torch.cuda.synchronize()
                ok = bool(torch.equal(state["scratch13"][hot], r13) and torch.equal(state["scratch2"][hot], r2))
                t = _graph_time(run, flush, reps=9)
                gb = len(hot) * (2 * D_EXPERT * D_EXPERT * (0.5 + 1 / 16 + 2) + D_EXPERT * D_EXPERT * (0.5 + 1 / 16 + 2)) / 1e9
                res_all.setdefault((T, c), []).append(t if ok else float("inf"))
                line.append(f"{c} {t:.1f}us {gb / t * 1e3:.2f}TB/s {'exact' if ok else 'MISMATCH'}")
            except Exception as ex:  # noqa: BLE001
                res_all.setdefault((T, c), []).append(float("inf"))
                line.append(f"{c} ERR {type(ex).__name__}: {str(ex)[:80]}")
        _lab_print("d " + " | ".join(line))
        del r13, r2
        torch.cuda.empty_cache()
    return res_all


def _lab_best(res, keys, base):
    """argmin over keys of the summed times (all lists measured and finite), the base if within 1%."""
    tot = {}
    n = max((len(res.get(k) or ()) for k in keys), default=0)
    for k in keys:
        v = res.get(k)
        if v and len(v) == n and all(math.isfinite(x) for x in v):
            tot[k] = sum(v)
    if not tot:
        return base, tot
    b = min(tot, key=tot.get)
    if base in tot and tot[b] > 0.99 * tot[base]:
        b = base
    return b, tot


def _lab_bnd(state, flush, dev, gen, deadline):
    """Boundary pair alone: shipped (w16 / w8) vs the recompute pair (w16 / w8 / w4) at T = 16384, 3012, 753; s2 and
    hidden bit-equality vs the shipped pair."""
    for T in (16384, 3012, 753):
        if time.time() > deadline:
            _lab_print("bnd budget hit")
            return
        a = torch.randn((T, HIDDEN), generator=gen, device=dev).to(torch.bfloat16)
        f = torch.randn((T, HIDDEN), generator=gen, device=dev).to(torch.bfloat16)
        s = torch.randn((T, HIDDEN), generator=gen, device=dev)
        h0, o0, h1, o1 = (torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev) for _ in range(4))
        s1, s20, s21 = (torch.empty((T, HIDDEN), dtype=torch.float32, device=dev) for _ in range(3))
        rs = torch.empty((T,), dtype=torch.float32, device=dev)

        def old(nw, h_, o_, s2_):
            _boundary_kernel[(T,)](a, s, h_, s1, state["alpha1"], state["beta1"], state["alpha1"], state["pre_ffn_w"],
                                   POST_NORM_EPS, RMS_EPS, H=HIDDEN, POSTW=False, num_warps=nw)
            _boundary_kernel[(T,)](f, s1, o_, s2_, state["alpha2"], state["beta2"], state["post_ffn_w"],
                                   state["next_pre_w"], POST_NORM_EPS, RMS_EPS, H=HIDDEN, POSTW=True, num_warps=nw)

        def rc(nw):
            _bnd1_rc_kernel[(T,)](a, s, h1, rs, state["alpha1"], state["beta1"], state["pre_ffn_w"], POST_NORM_EPS,
                                  RMS_EPS, H=HIDDEN, num_warps=nw)
            _bnd2_rc_kernel[(T,)](f, a, rs, s, o1, s21, state["alpha1"], state["beta1"], state["alpha2"],
                                  state["beta2"], state["post_ffn_w"], state["next_pre_w"], POST_NORM_EPS, RMS_EPS,
                                  H=HIDDEN, num_warps=nw)
        old(16, h0, o0, s20)
        res = []
        for rep in range(2):
            for kind, nw in (("old", 16), ("rc", 16), ("old", 8), ("rc", 8), ("rc", 4)):
                if kind == "old":
                    t = _graph_time(lambda: old(nw, h1, o1, s21), flush)
                    old(nw, h1, o1, s21)
                else:
                    t = _graph_time(lambda: rc(nw), flush)
                    rc(nw)
                torch.cuda.synchronize()
                eq = bool(torch.equal(s21, s20) and torch.equal(o1, o0) and torch.equal(h1, h0))
                gb = T * HIDDEN * (24 if kind == "old" else 22) / 1e9
                res.append(f"{kind} w{nw} {t:.1f}us {gb / t * 1e3:.2f}TB/s {'eq' if eq else 'NE'}")
        _lab_print(f"bnd T={T}: " + " | ".join(res))
        del a, f, s, h0, o0, h1, o1, s1, s20, s21, rs
        torch.cuda.empty_cache()


def _lab_layer(state, flush, dev, gen, deadline, picks):
    """Whole layer (synthetic, judge-like router boost skew 0.2), paired order-alternated A/B at 1 x 753, 4 x 753
    (sliding, ctx 4096) and 1 x 16384 (sliding, ctx 0): f2 vs the LAB picks."""
    global BOOST_SKEW
    real = state["router_bias"].clone()
    skew0 = BOOST_SKEW
    try:
        BOOST_SKEW = 0.2
        boost, rpt, top = _router_boost(state, dev)
        _lab_print(f"layer boost skew 0.2: routes/token {rpt:.2f} top share {top:.2f}")
        state["router_bias"].copy_(real + boost)
        for B, L, tb in LAB8_LAYER:
            base_moe = state["tuned"][("moe", tb)]
            q1, q2 = picks.get((tb, "g1"), base_moe[2]), picks.get((tb, "g2"), base_moe[3])
            dq = picks.get((tb, "deq"), LAB8_DEQ[0])
            d0 = LAB8_DEQ[0]  # f2's dequant cfg (the timed table may differ)
            plans = [("f2", base_moe, d0, ("old", 16))]
            if (q1, q2) != tuple(base_moe[2:4]):
                plans.append((f"q {q1}/{q2}", base_moe[:2] + (q1, q2) + base_moe[4:], d0, ("old", 16)))
            if dq != d0:
                plans.append((f"d {dq}", base_moe, dq, ("old", 16)))
            plans.append(("rc16", base_moe, d0, ("rc", 16)))
            if len(plans) > 2:
                plans.append(("all", base_moe[:2] + (q1, q2) + base_moe[4:], dq, ("rc", 16)))
            for seed_i in range(1 if tb == 16384 else 2):
                if time.time() > deadline:
                    _lab_print("layer budget hit")
                    return
                data = _synth_case(B, 4096 if tb < 16384 else 0, "sliding", L, 1, dev, gen)
                base = _plan_for(data, state)
                ts = {p[0]: [] for p in plans}
                outs = {}
                for rnd in range(4):
                    order = plans if rnd % 2 == 0 else plans[::-1]
                    for n, mc, dq_, bnd in order:
                        if time.time() > deadline:
                            break
                        try:
                            pl = dict(base, moe=mc, bnd=bnd)

                            def run():
                                state["deq_force"] = dq_
                                try:
                                    return _layer(data, state, pl)
                                finally:
                                    state["deq_force"] = None
                            if rnd == 0:
                                outs[n] = [t_.clone() for t_ in run()]
                            ts[n].append(_graph_time(run, flush, reps=5 if tb == 16384 else 7))
                        except Exception as e:  # noqa: BLE001
                            ts[n].append(float("nan"))
                            _lab_print(f"layer B={B} T={B * L} {n} ERR {type(e).__name__}: {str(e)[:150]}")
                c = sorted(state["cnt"][:N_LOCAL].tolist(), reverse=True)
                ref = outs.get("f2")
                line = [f"layer B={B} T={B * L} #{seed_i} counts {c[:12]} sum {sum(c)}"]
                for n, *_ in plans:
                    v = sorted(t for t in ts[n] if t == t)
                    med = v[len(v) // 2] if v else float("nan")
                    if n in outs and ref is not None:
                        same = all(torch.equal(x_, y_) for x_, y_ in zip(outs[n], ref))
                        d = "same" if same else f"d{_rel(outs[n][1] - state['alpha1'] * state['alpha2'] * data['stream'], ref[1] - state['alpha1'] * state['alpha2'] * data['stream']):.1e}"
                    else:
                        d = "-"
                    line.append(f"{n} {med:.0f}us [{' '.join(f'{t:.0f}' for t in ts[n])}] {d}")
                _lab_print(" | ".join(line))
                del data, outs, ref
                state["cnt"].zero_()
                torch.cuda.empty_cache()
    finally:
        BOOST_SKEW = skew0
        state["router_bias"].copy_(real)
        state["deq_force"] = None


def _lab(state):
    t0 = time.time()
    dev = state["qkv_gate"].device
    gen = torch.Generator(device=dev).manual_seed(4248)
    flush = torch.empty(512 << 18, dtype=torch.float32, device=dev)
    _lab_print(f"start: prepare elapsed {t0 - _PREP_T0[0]:.1f}s")
    end = min(t0 + LAB_BUDGET_S, _PREP_T0[0] + PREP_HARD_S)
    picks = {}
    try:
        rq = _lab_q(state, flush, dev, gen, min(end, time.time() + 0.42 * LAB_BUDGET_S))
        for tb in (753, 3012):
            b1, tot1 = _lab_best(rq, [(tb, "g1", c) for c in LAB8_G1], (tb, "g1", LAB8_G1[0]))
            b2, tot2 = _lab_best(rq, [(tb, "g2", c) for c in LAB8_G2], (tb, "g2", LAB8_G2[0]))
            picks[(tb, "g1")], picks[(tb, "g2")] = b1[2], b2[2]
            _lab_print(f"q pick T={tb}: G1 {b1[2]} ({' '.join(f'{k[2]}:{v:.0f}' for k, v in sorted(tot1.items(), key=lambda kv: kv[1])[:5])}) "
                       f"G2 {b2[2]} ({' '.join(f'{k[2]}:{v:.0f}' for k, v in sorted(tot2.items(), key=lambda kv: kv[1])[:5])})")
    except Exception as e:  # noqa: BLE001
        _lab_print(f"q FAILED {type(e).__name__}: {str(e)[:300]}")
    state["cnt"].zero_()
    _lab_print(f"q done {time.time() - t0:.1f}s")
    try:
        rd = _lab_d(state, flush, dev, gen, min(end, time.time() + 0.17 * LAB_BUDGET_S))
        for tb in (753, 3012, 16384):
            b, tot = _lab_best(rd, [(tb, c) for c in LAB8_DEQ], (tb, LAB8_DEQ[0]))
            picks[(tb, "deq")] = b[1]
            _lab_print(f"d pick T={tb}: {b[1]} ({' '.join(f'{k[1]}:{v:.0f}' for k, v in sorted(tot.items(), key=lambda kv: kv[1])[:5])})")
    except Exception as e:  # noqa: BLE001
        _lab_print(f"d FAILED {type(e).__name__}: {str(e)[:300]}")
    state["cnt"].zero_()
    _lab_print(f"d done {time.time() - t0:.1f}s")
    try:
        _lab_layer(state, flush, dev, gen, end - 12.0, picks)
    except Exception as e:  # noqa: BLE001
        _lab_print(f"layer FAILED {type(e).__name__}: {str(e)[:300]}")
    state["cnt"].zero_()
    state["deq_force"] = None
    _lab_print(f"layer done {time.time() - t0:.1f}s")
    try:
        _lab_bnd(state, flush, dev, gen, end)
    except Exception as e:  # noqa: BLE001
        _lab_print(f"bnd FAILED {type(e).__name__}: {str(e)[:300]}")
    del flush
    state["cnt"].zero_()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    _lab_print(f"total {time.time() - t0:.1f}s (prepare elapsed {time.time() - _PREP_T0[0]:.1f}s)")


# ------------------------------------------------------------------ LAB 8b: small kernels in situ (num_warps variants)
LAB8B_KERNELS = {  # module-level kernel name -> (output arg indices, num_warps variants; first = shipped)
    "_rownorm_kernel": ((2,), (8, 4, 2, 16)),
    "_wsum_hf_kernel": ((8,), (8, 4, 16)),
    "_qkpost_kernel": ((4,), (4, 2, 8)),
    "_onorm_kernel": ((2,), (4, 2, 8)),
}
LAB8B_CASES = ((1, 16384, 0, 16384), (4, 753, 4096, 3012), (1, 753, 4096, 753))  # (batch, q_len, ctx, bucket)


class _LabRec:
    """Stands in for a @triton.jit kernel at module level: launches it unchanged and keeps the last launch."""

    def __init__(self, k):
        self.k = k
        self.last = None

    def __getitem__(self, grid):
        def call(*a, **kw):
            self.last = (grid, a, dict(kw))
            return self.k[grid](*a, **kw)
        return call


def _lab_small(state, flush, dev, gen, deadline):
    g = globals()
    for B, L, ctx, tb in LAB8B_CASES:
        if time.time() > deadline:
            _lab_print("small budget hit")
            return
        data = _synth_case(B, ctx, "sliding", L, 1, dev, gen)
        plan = _plan_for(data, state)
        recs = {}
        try:
            for name in LAB8B_KERNELS:
                recs[name] = _LabRec(g[name])
                g[name] = recs[name]
            _layer(data, state, plan)
            torch.cuda.synchronize()
        finally:
            for name, r in recs.items():
                g[name] = r.k
        line = [f"T={B * L}"]
        for name, (outs, nws) in LAB8B_KERNELS.items():
            r = recs[name]
            if r.last is None:
                line.append(f"{name} not launched")
                continue
            grid, a, kw = r.last
            refs = [a[i].clone() for i in outs]
            res = []
            for nw in nws:
                if time.time() > deadline:
                    break
                try:
                    kw2 = dict(kw, num_warps=nw)

                    def run():
                        r.k[grid](*a, **kw2)
                    run()
                    torch.cuda.synchronize()
                    d = max(_rel(a[i], ref) for i, ref in zip(outs, refs))
                    t = _graph_time(run, flush, reps=9)
                    res.append(f"w{nw} {t:.1f} d{d:.0e}")
                except Exception as e:  # noqa: BLE001
                    res.append(f"w{nw} ERR {type(e).__name__}: {str(e)[:60]}")
            line.append(f"{name.strip('_')} " + " ".join(res))
        _lab_print("small " + " | ".join(line))
        del data, recs
        state["cnt"].zero_()
        torch.cuda.empty_cache()


LAB8B_PG = ((128, 256, 2, 0), (64, 256, 1, 1))  # G1 configs tried with / without the pre-gather


def _lab_pg(state, flush, dev, gen, deadline):
    """GEMM1 with quack's gather (A_idx) vs one gather kernel + GEMM1 on the pre-gathered rows (TMA A), hot routes of
    judge-like lists; rel diff of postact vs the shipped gather config. -> {(T, cfg, pre): [us per list]}"""
    res_all = {}
    for T in (753, 3012):
        for li, counts in enumerate(LAB8_COUNTS[T]):
            if time.time() > deadline:
                _lab_print("pg budget hit")
                return res_all
            hs = _lab_hot_setup(T, counts, gen, dev, state)
            n_routes = T * TOPK
            nh = hs["nh"]
            post0 = torch.empty((n_routes, D_EXPERT), dtype=torch.bfloat16, device=dev)
            post = torch.empty_like(post0)
            xs = torch.empty((n_routes, D_EXPERT), dtype=torch.bfloat16, device=dev)

            def g1(c, out, pre):
                if pre:
                    _qgather_kernel[(triton.cdiv(n_routes, 4),)](hs["x"], hs["idx"], hs["cu"], xs, E=N_LOCAL,
                                                                K=D_EXPERT, BR=4, num_warps=4)
                    _q_g1_epi(xs, state["q_b13"], None, out={"postact": out}, store_d=False, tuned=False,
                              config=_qcfg(c), cu_seqlens_m=hs["cu"], concat_layout=("B",), v=hs["vrow"])
                else:
                    _q_g1_epi(hs["x"], state["q_b13"], None, out={"postact": out}, store_d=False, tuned=False,
                              config=_qcfg(c), cu_seqlens_m=hs["cu"], A_idx=hs["idx"], concat_layout=("B",),
                              v=hs["vrow"])
            g1(LAB8B_PG[0], post0, False)
            torch.cuda.synchronize()
            line = [f"T={T}#{li} nh {nh}"]
            for c in LAB8B_PG:
                for pre in (False, True):
                    if time.time() > deadline:
                        break
                    try:
                        g1(c, post, pre)
                        torch.cuda.synchronize()
                        e = _rel(post[:nh], post0[:nh])
                        t = _graph_time(lambda: g1(c, post, pre), flush, reps=9)
                        res_all.setdefault((T, c, pre), []).append(t if e < 1e-2 else float("inf"))
                        line.append(f"{c}{' pg' if pre else ''} {t:.1f} d{e:.0e}")
                    except Exception as ex:  # noqa: BLE001
                        line.append(f"{c}{' pg' if pre else ''} ERR {type(ex).__name__}: {str(ex)[:80]}")
            if True:
                try:
                    tg = _graph_time(lambda: _qgather_kernel[(triton.cdiv(n_routes, 4),)](
                        hs["x"], hs["idx"], hs["cu"], xs, E=N_LOCAL, K=D_EXPERT, BR=4, num_warps=4), flush, reps=9)
                    line.append(f"gather alone {tg:.1f}")
                except Exception as ex:  # noqa: BLE001
                    line.append(f"gather ERR {type(ex).__name__}")
            _lab_print("pg " + " | ".join(line))
            del hs, post0, post, xs
            state["cnt"].zero_()
            torch.cuda.empty_cache()
    return res_all


# ------------------------------------------------------------------ LAB 8c (round-8 lab 2): timed = cand_r8_f1 table
LAB8C_SETS = (  # (T, counts, G1 configs, G2 configs); first entries = the F1 table's
    (753, LAB8_COUNTS[753][0], ((128, 256, 2, 0), (128, 224, 2, 0), (64, 256, 2, 1), (64, 192, 2, 1), (128, 192, 2, 1)),
     ((128, 192, 2, 0), (128, 192, 2, 1), (128, 160, 2, 0), (128, 224, 2, 0), (128, 128, 2, 1), (64, 192, 2, 1),
      (128, 176, 2, 0), (64, 256, 2, 1))),
    (753, LAB8_COUNTS[753][1], ((128, 256, 2, 0), (128, 224, 2, 0), (64, 256, 2, 1), (64, 192, 2, 1), (128, 192, 2, 1)),
     ((128, 192, 2, 0), (128, 192, 2, 1), (128, 160, 2, 0), (128, 224, 2, 0), (128, 128, 2, 1), (64, 192, 2, 1),
      (128, 176, 2, 0), (64, 256, 2, 1))),
    (3012, LAB8_COUNTS[3012][0], ((128, 256, 2, 0), (128, 224, 2, 0), (128, 192, 2, 1), (192, 256, 2, 0)),
     ((128, 256, 2, 0), (128, 224, 2, 0), (128, 192, 2, 1), (192, 256, 2, 0), (256, 160, 2, 0))),
    (3012, LAB8_COUNTS[3012][1], ((128, 256, 2, 0), (128, 224, 2, 0), (128, 192, 2, 1), (192, 256, 2, 0)),
     ((128, 256, 2, 0), (128, 224, 2, 0), (128, 192, 2, 1), (192, 256, 2, 0), (256, 160, 2, 0))),
    (16384, LAB8_D16K, ((128, 256, 2, 0), (128, 192, 2, 0), (128, 256, 1, 0), (128, 224, 2, 0)),
     ((128, 256, 1, 0), (128, 256, 2, 0), (128, 192, 2, 0), (256, 128, 1, 0), (128, 224, 2, 0))),
)
LAB8C_DEQ = ((16, 512, 4, 16), (32, 512, 4, 8), (16, 512, 2, 32), (16, 1024, 4, 16), (8, 1024, 4, 16),
             (32, 512, 4, 16), (8, 512, 2, 32), (32, 256, 4, 16))


def _lab_q2(state, flush, dev, gen, deadline):
    res_all = {}
    for T, counts, l1, l2 in LAB8C_SETS:
        if time.time() > deadline:
            _lab_print("q2 budget hit")
            return res_all
        hs = _lab_hot_setup(T, counts, gen, dev, state)
        n_routes = T * TOPK
        nh = hs["nh"]
        post0 = torch.empty((n_routes, D_EXPERT), dtype=torch.bfloat16, device=dev)
        y0 = torch.empty((n_routes, D_EXPERT), dtype=torch.bfloat16, device=dev)
        post = torch.empty_like(post0)
        y = torch.empty_like(y0)

        def g1(c, out):
            _q_g1_epi(hs["x"], state["q_b13"], None, out={"postact": out}, store_d=False, tuned=False,
                      config=_qcfg(c), cu_seqlens_m=hs["cu"], A_idx=hs["idx"], concat_layout=("B",), v=hs["vrow"])

        def g2(c, inp, out):
            _q_gemm_tuned.fn(inp, state["q_b2"], out, cu_seqlens_m=hs["cu"], config=_qcfg(c))
        g1(l1[0], post0)
        g2(l2[0], post0, y0)
        torch.cuda.synchronize()
        line = [f"T={T} hot {hs['hot']} nh {nh}"]
        for kind, lst in (("G1", l1), ("G2", l2)):
            for c in lst:
                if time.time() > deadline:
                    line.append("budget hit")
                    break
                try:
                    if kind == "G1":
                        g1(c, post)
                        fn = (lambda c=c: g1(c, post))
                        o, o0 = post, post0
                    else:
                        g2(c, post0, y)
                        fn = (lambda c=c: g2(c, post0, y))
                        o, o0 = y, y0
                    torch.cuda.synchronize()
                    e = _rel(o[:nh], o0[:nh])
                    t = _graph_time(fn, flush, reps=9)
                    res_all.setdefault((T, kind, c), []).append(t if e < 1e-2 else float("inf"))
                    line.append(f"{kind} {c} {t:.1f} d{e:.0e}")
                except Exception as ex:  # noqa: BLE001
                    res_all.setdefault((T, kind, c), []).append(float("inf"))
                    line.append(f"{kind} {c} ERR {type(ex).__name__}: {str(ex)[:80]}")
        _lab_print("q2 " + " | ".join(line))
        del hs, post0, y0, post, y
        state["cnt"].zero_()
        torch.cuda.empty_cache()
    return res_all


def _lab_d2(state, flush, dev, gen, deadline):
    global LAB8_DEQ
    keep = LAB8_DEQ
    try:
        LAB8_DEQ = LAB8C_DEQ
        return _lab_d(state, flush, dev, gen, deadline)
    finally:
        LAB8_DEQ = keep


def _lab_layer2(state, flush, dev, gen, deadline, picks):
    """Whole layer, paired A/B (skew 0.2) at 1 x 753 and 4 x 753: F1 vs alternatives."""
    global BOOST_SKEW
    real = state["router_bias"].clone()
    skew0 = BOOST_SKEW
    try:
        BOOST_SKEW = 0.2
        boost, rpt, top = _router_boost(state, dev)
        state["router_bias"].copy_(real + boost)
        for B, L, tb in ((1, 753, 753), (4, 753, 3012)):
            base_moe = state["tuned"][("moe", tb)]
            d1 = state["tuned"].get(("deq_cfg",))
            plans = [("f1", base_moe, d1)]
            q1, q2 = picks.get((tb, "G1"), base_moe[2]), picks.get((tb, "G2"), base_moe[3])
            if (q1, q2) != tuple(base_moe[2:4]):
                plans.append((f"q {q1}/{q2}", base_moe[:2] + (q1, q2) + base_moe[4:], d1))
            if picks.get((tb, "pg")):
                plans.append(("pg", base_moe[:2] + (tuple(q1[:4]) + (1,), q2) + base_moe[4:], d1))
            plans.append(("d (32,512,4,8)", base_moe, (32, 512, 4, 8)))
            dp = picks.get((tb, "deq"))
            if dp is not None and dp not in (d1, (32, 512, 4, 8)):
                plans.append((f"d {dp}", base_moe, dp))
            for seed_i in range(2):
                if time.time() > deadline:
                    _lab_print("layer2 budget hit")
                    return
                data = _synth_case(B, 4096, "sliding", L, 1, dev, gen)
                base = _plan_for(data, state)
                ts = {p[0]: [] for p in plans}
                outs = {}
                for rnd in range(4):
                    order = plans if rnd % 2 == 0 else plans[::-1]
                    for n, mc, dq_ in order:
                        if time.time() > deadline:
                            break
                        try:
                            pl = dict(base, moe=mc)

                            def run():
                                state["deq_force"] = dq_
                                try:
                                    return _layer(data, state, pl)
                                finally:
                                    state["deq_force"] = None
                            if rnd == 0:
                                outs[n] = [t_.clone() for t_ in run()]
                            ts[n].append(_graph_time(run, flush, reps=7))
                        except Exception as e:  # noqa: BLE001
                            ts[n].append(float("nan"))
                            _lab_print(f"layer2 B={B} {n} ERR {type(e).__name__}: {str(e)[:150]}")
                c = sorted(state["cnt"][:N_LOCAL].tolist(), reverse=True)
                ref = outs.get("f1")
                line = [f"layer2 B={B} T={B * L} #{seed_i} counts {c[:10]} sum {sum(c)}"]
                for n, *_ in plans:
                    v = sorted(t for t in ts[n] if t == t)
                    med = v[len(v) // 2] if v else float("nan")
                    same = (n in outs and ref is not None and all(torch.equal(x_, y_) for x_, y_ in zip(outs[n], ref)))
                    line.append(f"{n} {med:.0f}us [{' '.join(f'{t:.0f}' for t in ts[n])}] {'same' if same else 'DIFF'}")
                _lab_print(" | ".join(line))
                del data, outs, ref
                state["cnt"].zero_()
                torch.cuda.empty_cache()
    finally:
        BOOST_SKEW = skew0
        state["router_bias"].copy_(real)
        state["deq_force"] = None


LAB_BUDGET_S = 185.0


def _lab(state):
    t0 = time.time()
    dev = state["qkv_gate"].device
    gen = torch.Generator(device=dev).manual_seed(4249)
    flush = torch.empty(512 << 18, dtype=torch.float32, device=dev)
    _lab_print(f"start: prepare elapsed {t0 - _PREP_T0[0]:.1f}s")
    end = min(t0 + LAB_BUDGET_S, _PREP_T0[0] + PREP_HARD_S)
    picks = {}
    steps = (("q2", 0.40), ("pg", 0.10), ("d2", 0.10), ("small", 0.12), ("layer2", 1.0))
    for name, frac in steps:
        dl = min(end, time.time() + frac * LAB_BUDGET_S)
        try:
            if name == "q2":
                rq = _lab_q2(state, flush, dev, gen, dl)
                for tb in (753, 3012, 16384):
                    for kind in ("G1", "G2"):
                        keys = [k for k in rq if k[0] == tb and k[1] == kind]
                        if not keys:
                            continue
                        base = next(s for s in LAB8C_SETS if s[0] == tb)[2 if kind == "G1" else 3][0]
                        b, tot = _lab_best(rq, keys, (tb, kind, base))
                        picks[(tb, kind)] = b[2]
                        _lab_print(f"q2 pick T={tb} {kind} {b[2]} ({' '.join(f'{k[2]}:{v:.0f}' for k, v in sorted(tot.items(), key=lambda kv: kv[1])[:4])})")
            elif name == "pg":
                rp = _lab_pg(state, flush, dev, gen, dl)
                for tb in (753, 3012):
                    c0 = state["tuned"][("moe", tb)][2]
                    a_, b_ = rp.get((tb, c0, False)), rp.get((tb, c0, True))
                    if a_ and b_ and len(a_) == len(b_) and all(math.isfinite(x) for x in a_ + b_):
                        picks[(tb, "pg")] = sum(b_) < 0.98 * sum(a_)
                        _lab_print(f"pg pick T={tb}: {picks[(tb, 'pg')]} (gather {sum(a_):.0f} vs pre-gather {sum(b_):.0f})")
            elif name == "d2":
                rd = _lab_d2(state, flush, dev, gen, dl)
                for tb in (753, 3012, 16384):
                    b, tot = _lab_best(rd, [(tb, c) for c in LAB8C_DEQ], (tb, LAB8C_DEQ[0]))
                    picks[(tb, "deq")] = b[1]
                    _lab_print(f"d2 pick T={tb}: {b[1]} ({' '.join(f'{k[1]}:{v:.0f}' for k, v in sorted(tot.items(), key=lambda kv: kv[1])[:4])})")
            elif name == "small":
                _lab_small(state, flush, dev, gen, dl)
            elif name == "layer2":
                _lab_layer2(state, flush, dev, gen, end - 8.0, picks)
        except Exception as e:  # noqa: BLE001
            _lab_print(f"{name} FAILED {type(e).__name__}: {str(e)[:300]}")
        state["cnt"].zero_()
        state["deq_force"] = None
        _lab_print(f"{name} done {time.time() - t0:.1f}s")
    del flush
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    _lab_print(f"total {time.time() - t0:.1f}s (prepare elapsed {time.time() - _PREP_T0[0]:.1f}s)")
