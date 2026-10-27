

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
