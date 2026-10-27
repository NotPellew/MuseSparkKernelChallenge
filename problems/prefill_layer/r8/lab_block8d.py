

# ------------------------------------------------------------------ LAB 8d (round-8 lab 3): timed = F2 table
_PG = (128, 256, 2, 0, 1)
LAB8D_SETS = (  # (T, counts, G1 configs, G2 configs); first = the timed table's
    (753, LAB8_COUNTS[753][0],
     (_PG, (128, 256, 2, 0, 1, 1), (128, 192, 2, 1, 1, 1), (128, 256, 2, 0, 1, 0, 4), (128, 256, 2, 0, 1, 0, 1),
      (64, 256, 2, 1, 1), (128, 224, 2, 0, 1, 1), (128, 256, 2, 0)),
     ((128, 192, 2, 0), (128, 192, 2, 0, 0, 1), (128, 192, 2, 1, 0, 1), (128, 160, 2, 0, 0, 1), (128, 192, 2, 0, 0, 0, 4),
      (128, 128, 2, 1, 0, 1))),
    (753, LAB8_COUNTS[753][1],
     (_PG, (128, 256, 2, 0, 1, 1), (128, 192, 2, 1, 1, 1), (128, 256, 2, 0, 1, 0, 4), (128, 256, 2, 0, 1, 0, 1),
      (64, 256, 2, 1, 1), (128, 224, 2, 0, 1, 1), (128, 256, 2, 0)),
     ((128, 192, 2, 0), (128, 192, 2, 0, 0, 1), (128, 192, 2, 1, 0, 1), (128, 160, 2, 0, 0, 1), (128, 192, 2, 0, 0, 0, 4),
      (128, 128, 2, 1, 0, 1))),
    (3012, LAB8_COUNTS[3012][0],
     ((128, 256, 2, 0), _PG, (128, 256, 2, 0, 1, 1), (128, 224, 2, 0, 1, 1), (128, 192, 2, 1, 1, 1),
      (128, 256, 2, 0, 1, 0, 4), (128, 256, 2, 0, 1, 0, 16)),
     ((128, 256, 2, 0), (128, 256, 2, 0, 0, 1), (128, 192, 2, 1, 0, 1), (128, 256, 2, 0, 0, 0, 4),
      (128, 256, 2, 0, 0, 0, 16))),
    (3012, LAB8_COUNTS[3012][1],
     ((128, 256, 2, 0), _PG, (128, 256, 2, 0, 1, 1), (128, 224, 2, 0, 1, 1), (128, 192, 2, 1, 1, 1),
      (128, 256, 2, 0, 1, 0, 4), (128, 256, 2, 0, 1, 0, 16)),
     ((128, 256, 2, 0), (128, 256, 2, 0, 0, 1), (128, 192, 2, 1, 0, 1), (128, 256, 2, 0, 0, 0, 4),
      (128, 256, 2, 0, 0, 0, 16))),
    (16384, LAB8_D16K,
     ((128, 256, 2, 0), _PG, (128, 256, 2, 0, 1, 1), (128, 256, 2, 0, 1, 0, 16), (128, 256, 2, 0, 0, 0, 16)),
     ((128, 256, 1, 0), (128, 256, 1, 0, 0, 1), (128, 256, 2, 0, 0, 1), (128, 256, 1, 0, 0, 0, 16),
      (128, 256, 1, 0, 0, 0, 4))),
)


def _lab_g1(hs, state, c, out, xs, n_routes):
    if len(c) > 4 and c[4]:
        _qgather_kernel[(triton.cdiv(n_routes, 4),)](hs["x"], hs["idx"], hs["cu"], xs, E=N_LOCAL, K=D_EXPERT, BR=4,
                                                    num_warps=4)
        _q_g1_epi(xs, state["q_b13"], None, out={"postact": out}, store_d=False, tuned=False, config=_qcfg(c),
                  cu_seqlens_m=hs["cu"], concat_layout=("B",), v=hs["vrow"])
    else:
        _q_g1_epi(hs["x"], state["q_b13"], None, out={"postact": out}, store_d=False, tuned=False, config=_qcfg(c),
                  cu_seqlens_m=hs["cu"], A_idx=hs["idx"], concat_layout=("B",), v=hs["vrow"])


def _lab_q3(state, flush, dev, gen, deadline):
    res_all = {}
    for T, counts, l1, l2 in LAB8D_SETS:
        if time.time() > deadline:
            _lab_print("q3 budget hit")
            return res_all
        hs = _lab_hot_setup(T, counts, gen, dev, state)
        n_routes = T * TOPK
        nh = hs["nh"]
        post0 = torch.empty((n_routes, D_EXPERT), dtype=torch.bfloat16, device=dev)
        y0 = torch.empty((n_routes, D_EXPERT), dtype=torch.bfloat16, device=dev)
        post = torch.empty_like(post0)
        y = torch.empty_like(y0)
        xs = torch.empty((n_routes, D_EXPERT), dtype=torch.bfloat16, device=dev)

        def g2(c, inp, out):
            _q_gemm_tuned.fn(inp, state["q_b2"], out, cu_seqlens_m=hs["cu"], config=_qcfg(c))
        _lab_g1(hs, state, l1[0], post0, xs, n_routes)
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
                        fn = (lambda c=c: _lab_g1(hs, state, c, post, xs, n_routes))
                        o, o0 = post, post0
                    else:
                        fn = (lambda c=c: g2(c, post0, y))
                        o, o0 = y, y0
                    o[:nh].fill_(float("nan"))
                    fn()
                    torch.cuda.synchronize()
                    e = _rel(o[:nh], o0[:nh])
                    t = _graph_time(fn, flush, reps=9)
                    res_all.setdefault((T, kind, c), []).append(t if e < 1e-2 else float("inf"))
                    line.append(f"{kind} {c} {t:.1f} d{e:.0e}")
                except Exception as ex:  # noqa: BLE001
                    res_all.setdefault((T, kind, c), []).append(float("inf"))
                    line.append(f"{kind} {c} ERR {type(ex).__name__}: {str(ex)[:80]}")
        _lab_print("q3 " + " | ".join(line))
        del hs, post0, y0, post, y, xs
        state["cnt"].zero_()
        torch.cuda.empty_cache()
    return res_all


@triton.jit
def _bnd_v_kernel(br_ptr, s_ptr, out_ptr, sout_ptr, alpha_ptr, beta_ptr, postw_ptr, prew_ptr, eps_post, eps_pre, T,
                  NPROG, H: tl.constexpr, POSTW: tl.constexpr, EVL: tl.constexpr, CS: tl.constexpr,
                  PERS: tl.constexpr):
    """_boundary_kernel with streaming cache hints (EVL: evict_first on the per-row loads; CS: .cs stores) and an
    optional persistent row loop; same arithmetic (bit-exact at the same num_warps)."""
    offs = tl.arange(0, H)
    if PERS:
        t0 = tl.program_id(0)
        step = NPROG
    else:
        t0 = tl.program_id(0)
        step = T
    for tt in range(t0, T, step):
        t = tt.to(tl.int64)
        if EVL:
            b = tl.load(br_ptr + t * H + offs, eviction_policy="evict_first").to(tl.float32)
        else:
            b = tl.load(br_ptr + t * H + offs).to(tl.float32)
        if POSTW:
            b = b * (1.0 + tl.load(postw_ptr + offs).to(tl.float32))
        nb = b * tl.rsqrt(tl.sum(b * b, 0) / H + eps_post)
        if EVL:
            sv = tl.load(s_ptr + t * H + offs, eviction_policy="evict_first")
        else:
            sv = tl.load(s_ptr + t * H + offs)
        sn = tl.load(alpha_ptr + offs) * sv + tl.load(beta_ptr + offs) * nb
        if CS:
            tl.store(sout_ptr + t * H + offs, sn, cache_modifier=".cs")
        else:
            tl.store(sout_ptr + t * H + offs, sn)
        r = tl.rsqrt(tl.sum(sn * sn, 0) / H + eps_pre)
        o = (sn * r * (1.0 + tl.load(prew_ptr + offs).to(tl.float32))).to(tl.bfloat16)
        if CS:
            tl.store(out_ptr + t * H + offs, o, cache_modifier=".cs")
        else:
            tl.store(out_ptr + t * H + offs, o)


LAB8D_BND = (("old", 16, 0, 0, 0), ("v", 16, 1, 0, 0), ("v", 16, 0, 1, 0), ("v", 16, 1, 1, 0), ("v", 16, 0, 0, 4),
             ("v", 16, 0, 0, 2), ("v", 8, 0, 0, 0), ("v", 8, 1, 1, 0), ("v", 32, 0, 0, 0))


def _lab_bnd3(state, flush, dev, gen, deadline):
    nsm = _num_sms(dev)
    for T in (16384, 3012):
        if time.time() > deadline:
            _lab_print("bnd3 budget hit")
            return
        a = torch.randn((T, HIDDEN), generator=gen, device=dev).to(torch.bfloat16)
        f = torch.randn((T, HIDDEN), generator=gen, device=dev).to(torch.bfloat16)
        s = torch.randn((T, HIDDEN), generator=gen, device=dev)
        h0, o0, h1, o1 = (torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev) for _ in range(4))
        s10, s20, s11, s21 = (torch.empty((T, HIDDEN), dtype=torch.float32, device=dev) for _ in range(4))

        def run(v, h_, s1_, o_, s2_):
            kind, nw, evl, cs, pers = v
            if kind == "old":
                _boundary_kernel[(T,)](a, s, h_, s1_, state["alpha1"], state["beta1"], state["alpha1"],
                                       state["pre_ffn_w"], POST_NORM_EPS, RMS_EPS, H=HIDDEN, POSTW=False, num_warps=nw)
                _boundary_kernel[(T,)](f, s1_, o_, s2_, state["alpha2"], state["beta2"], state["post_ffn_w"],
                                       state["next_pre_w"], POST_NORM_EPS, RMS_EPS, H=HIDDEN, POSTW=True, num_warps=nw)
                return
            g = (min(T, pers * nsm),) if pers else (T,)
            npg = g[0]
            _bnd_v_kernel[g](a, s, h_, s1_, state["alpha1"], state["beta1"], state["alpha1"], state["pre_ffn_w"],
                             POST_NORM_EPS, RMS_EPS, T, npg, H=HIDDEN, POSTW=False, EVL=bool(evl), CS=bool(cs),
                             PERS=bool(pers), num_warps=nw)
            _bnd_v_kernel[g](f, s1_, o_, s2_, state["alpha2"], state["beta2"], state["post_ffn_w"], state["next_pre_w"],
                             POST_NORM_EPS, RMS_EPS, T, npg, H=HIDDEN, POSTW=True, EVL=bool(evl), CS=bool(cs),
                             PERS=bool(pers), num_warps=nw)
        run(LAB8D_BND[0], h0, s10, o0, s20)
        torch.cuda.synchronize()
        res = []
        for rep in range(2):
            for v in LAB8D_BND:
                if time.time() > deadline:
                    break
                try:
                    t = _graph_time(lambda: run(v, h1, s11, o1, s21), flush)
                    run(v, h1, s11, o1, s21)
                    torch.cuda.synchronize()
                    eq = bool(torch.equal(s21, s20) and torch.equal(o1, o0) and torch.equal(h1, h0))
                    res.append(f"{v} {t:.1f}us {T * HIDDEN * 24 / t / 1e6:.2f}TB/s {'eq' if eq else 'NE'}")
                except Exception as ex:  # noqa: BLE001
                    res.append(f"{v} ERR {type(ex).__name__}: {str(ex)[:60]}")
        _lab_print(f"bnd3 T={T}: " + " | ".join(res))
        del a, f, s, h0, o0, h1, o1, s10, s20, s11, s21
        torch.cuda.empty_cache()


def _lab_layer3(state, flush, dev, gen, deadline, picks):
    """Whole layer, paired A/B (skew 0.2) at 1 x 753 and 4 x 753: the timed table vs alternatives."""
    global BOOST_SKEW
    real = state["router_bias"].clone()
    skew0 = BOOST_SKEW
    try:
        BOOST_SKEW = 0.2
        boost, rpt, top = _router_boost(state, dev)
        state["router_bias"].copy_(real + boost)
        for B, L, tb in ((1, 753, 753), (4, 753, 3012)):
            bm = state["tuned"][("moe", tb)]
            plans = [("f2", bm)]
            if tb == 753:
                plans.append(("f1 (no pg)", bm[:2] + ((128, 256, 2, 0), bm[3]) + bm[4:]))
            else:
                plans.append(("pg", bm[:2] + (_PG, bm[3]) + bm[4:]))
            q1, q2 = picks.get((tb, "G1"), bm[2]), picks.get((tb, "G2"), bm[3])
            if (q1, q2) != tuple(bm[2:4]) and (q1, q2) != tuple(plans[1][1][2:4]):
                plans.append((f"q {q1}/{q2}", bm[:2] + (q1, q2) + bm[4:]))
            for seed_i in range(2):
                if time.time() > deadline:
                    _lab_print("layer3 budget hit")
                    return
                data = _synth_case(B, 4096, "sliding", L, 1, dev, gen)
                base = _plan_for(data, state)
                ts = {p[0]: [] for p in plans}
                outs = {}
                for rnd in range(4):
                    order = plans if rnd % 2 == 0 else plans[::-1]
                    for n, mc in order:
                        if time.time() > deadline:
                            break
                        try:
                            pl = dict(base, moe=mc)
                            if rnd == 0:
                                outs[n] = [t_.clone() for t_ in _layer(data, state, pl)]
                            ts[n].append(_graph_time(lambda: _layer(data, state, pl), flush, reps=7))
                        except Exception as e:  # noqa: BLE001
                            ts[n].append(float("nan"))
                            _lab_print(f"layer3 B={B} {n} ERR {type(e).__name__}: {str(e)[:150]}")
                c = sorted(state["cnt"][:N_LOCAL].tolist(), reverse=True)
                ref = outs.get("f2")
                line = [f"layer3 B={B} T={B * L} #{seed_i} counts {c[:10]} sum {sum(c)}"]
                for n, _ in plans:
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


LAB_BUDGET_S = 185.0


def _lab(state):
    t0 = time.time()
    dev = state["qkv_gate"].device
    gen = torch.Generator(device=dev).manual_seed(4250)
    flush = torch.empty(512 << 18, dtype=torch.float32, device=dev)
    _lab_print(f"start: prepare elapsed {t0 - _PREP_T0[0]:.1f}s")
    end = min(t0 + LAB_BUDGET_S, _PREP_T0[0] + PREP_HARD_S)
    picks = {}
    for name, frac in (("q3", 0.45), ("bnd3", 0.12), ("small", 0.10), ("layer3", 1.0)):
        dl = min(end, time.time() + frac * LAB_BUDGET_S)
        try:
            if name == "q3":
                rq = _lab_q3(state, flush, dev, gen, dl)
                for tb in (753, 3012, 16384):
                    for kind in ("G1", "G2"):
                        keys = [k for k in rq if k[0] == tb and k[1] == kind]
                        if not keys:
                            continue
                        base = next(s_ for s_ in LAB8D_SETS if s_[0] == tb)[2 if kind == "G1" else 3][0]
                        b, tot = _lab_best(rq, keys, (tb, kind, base))
                        picks[(tb, kind)] = b[2]
                        _lab_print(f"q3 pick T={tb} {kind} {b[2]} ({' '.join(f'{k[2]}:{v:.0f}' for k, v in sorted(tot.items(), key=lambda kv: kv[1])[:5])})")
            elif name == "bnd3":
                _lab_bnd3(state, flush, dev, gen, dl)
            elif name == "small":
                _lab_small(state, flush, dev, gen, dl)
            elif name == "layer3":
                _lab_layer3(state, flush, dev, gen, end - 8.0, picks)
        except Exception as e:  # noqa: BLE001
            _lab_print(f"{name} FAILED {type(e).__name__}: {str(e)[:300]}")
        state["cnt"].zero_()
        _lab_print(f"{name} done {time.time() - t0:.1f}s")
    del flush
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    _lab_print(f"total {time.time() - t0:.1f}s (prepare elapsed {time.time() - _PREP_T0[0]:.1f}s)")
