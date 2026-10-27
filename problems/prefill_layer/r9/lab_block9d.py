# ------------------------------------------------------------------ LAB 9d (prepare only; measurements, no choices)
LAB = True
LAB_BUDGET_S = 120.0
PREP_HARD_S = 268.0  # prepare may run 300 s: the LAB stops starting new work past this
# full busiest-GPU count lists (judge-like, r6/judge_counts.py); the cold part = counts <= 128
LAB9_LISTS = (
    (753, (666, 381, 143, 127, 40, 25, 20, 11, 5, 4, 2, 1)),
    (753, (572, 215, 176, 104, 94, 60, 57, 45, 25, 24, 12, 12, 4, 4, 2, 2, 1, 1)),
    (3012, (2165, 1225, 720, 426, 410, 204, 152, 98, 80, 77, 48, 45, 42, 35, 9, 2)),
    (3012, (2255, 764, 734, 452, 353, 238, 193, 169, 160, 121, 93, 37, 33, 12, 12, 10, 3, 2, 1, 1, 1)),
)
LAB9_FX = ("b256", "b1024")
LAB9_REPS = 7
LAB9_PAIRS = None  # (K1, K2) variant index pairs for the cold sweep (None: all adjacent pairs)
LAB9_LAYER = ((1, 753, 753), (4, 753, 3012), (2, 1506, 3012), (1, 16384, 16384))  # (batch, q_len, bucket)
LAB9_LAYER_CK = None  # plans of the in-layer A/B: list of (name, ck_force (None = fx), thr override or None, ov or None)


def _lab_print(*a):
    print("LAB", *a, flush=True)


def _lab9_case(T, counts, gen, dev, state):
    lid, w, cnt = _lab_routing(T, counts, gen, dev)
    state["cnt"].zero_()
    state["cnt"][:N_LOCAL].copy_(cnt)
    n_routes = T * TOPK
    lidc = torch.empty(n_routes, dtype=torch.int32, device=dev)
    lidh = torch.empty(n_routes, dtype=torch.int32, device=dev)
    _hsplit_kernel[(triton.cdiv(n_routes, 1024),)](lid, state["cnt"], lidc, lidh, n_routes, 128, BLOCK=1024,
                                                   num_warps=4)
    x = (torch.randn((T, D_EXPERT), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
    torch.cuda.synchronize()
    return lid, w, cnt, lidc, x


def _lab_ck(state, flush, dev, gen, deadline):
    """cold path alone (thr 128): fx configs vs ck variant pairs, us per call (graph replay, cold L2)"""
    res = {}
    pairs = LAB9_PAIRS or [(i, i + 1) for i in range(0, len(CK_VARIANTS), 2)]
    for li, (T, counts) in enumerate(LAB9_LISTS):
        if time.time() > deadline:
            _lab_print("ck budget hit")
            return res
        lid, w, cnt, lidc, x = _lab9_case(T, counts, gen, dev, state)
        cold = [c for c in counts if c <= 128]
        line = [f"T={T}#{li} cold {cold} ({sum(cold)} routes)"]
        yf_ref = None
        pick = _fx_pick(state, "b256", T)
        if pick is not None:
            yf_ref = _fx_y(x, lidc.view(T, TOPK), state, pick).clone()
            for name in LAB9_FX:
                pk = _fx_pick(state, name, T)
                if pk is None or time.time() > deadline:
                    continue
                t = _graph_time(lambda: _fx_y(x, lidc.view(T, TOPK), state, pk), flush, reps=LAB9_REPS)
                res.setdefault(("fx", name), []).append(t)
                line.append(f"fx {name} {t:.1f}")
        rows = (lidc >= 0).nonzero().squeeze(1)
        for v1, v2 in pairs:
            if time.time() > deadline:
                line.append("budget hit")
                break
            if _CK["occ"][v1] <= 0 or _CK["occ"][v2] <= 0:
                line.append(f"ck{v1},{v2} nofit")
                continue
            try:
                y, posc = _ck_y(x, lidc, state, 128, v1, v2)
                torch.cuda.synchronize()
                pc = posc.long()
                okm = bool(((pc >= 0) == (lidc >= 0)).all())
                d = _rel(y[pc[rows]], yf_ref[rows]) if yf_ref is not None else -1.0
                t = _graph_time(lambda: _ck_y(x, lidc, state, 128, v1, v2), flush, reps=LAB9_REPS)
                good = d < 1e-2 and okm
                res.setdefault(("ck", v1, v2), []).append(t if good else float("inf"))
                # K1 / K2 alone (setup + scatter outside the graph)
                ext = _CK["ext"]
                nsm = _num_sms(dev)
                P = y.shape[0]
                plan = torch.empty(1 + 3 * N_LOCAL, dtype=torch.int32, device=dev)
                pe = torch.empty(2 * N_LOCAL, dtype=torch.int32, device=dev)
                cur = torch.empty(N_LOCAL, dtype=torch.int32, device=dev)
                ctr = torch.empty(2, dtype=torch.int32, device=dev)
                xrow = torch.empty(P, dtype=torch.int32, device=dev)
                posc2 = torch.empty(T * TOPK, dtype=torch.int32, device=dev)
                inter = torch.empty((P, D_EXPERT), dtype=torch.bfloat16, device=dev)
                y2 = torch.empty((P, D_EXPERT), dtype=torch.float32, device=dev)
                ext.setup(state["cnt"], 128, plan, pe, cur, ctr)
                ext.scatter(lidc, pe, cur, xrow, posc2)
                z = state["fx_zrow"]

                def k1():
                    ctr.zero_()
                    ext.gemm(v1, nsm * _CK["occ"][v1], plan, xrow, state["fx_w13_q"], state["fx_w13_s"],
                             state["fx_w13_gs"], x, inter, z, ctr[0:1], state["fx_w13_nrb"])

                def k2():
                    ctr.zero_()
                    ext.gemm(v2, nsm * _CK["occ"][v2], plan, xrow, state["fx_w2_q"], state["fx_w2_s"],
                             state["fx_w2_gs"], inter, y2, z, ctr[1:2], state["fx_w2_nrb"])
                t1 = _graph_time(k1, flush, reps=LAB9_REPS)
                t2 = _graph_time(k2, flush, reps=LAB9_REPS)
                res.setdefault(("k1", v1), []).append(t1 if good else float("inf"))
                res.setdefault(("k2", v2), []).append(t2 if good else float("inf"))
                line.append(f"ck{v1},{v2} {CK_VARIANTS[v1][:4]} occ{_CK['occ'][v1]}/{_CK['occ'][v2]} {t:.1f} "
                            f"(K1 {t1:.1f} K2 {t2:.1f}) d{d:.0e}{'' if okm else ' MASKBAD'}")
                del y, posc, plan, pe, cur, ctr, xrow, posc2, inter, y2
            except Exception as ex:  # noqa: BLE001
                res.setdefault(("ck", v1, v2), []).append(float("inf"))
                line.append(f"ck{v1},{v2} ERR {type(ex).__name__}: {str(ex)[:120]}")
        _lab_print("ck " + " | ".join(line))
        del lid, w, cnt, lidc, x, yf_ref
        torch.cuda.empty_cache()
    return res


def _lab_layer9(state, flush, dev, gen, deadline, plans):
    """Paired in-layer A/B (router boost skew 0.2): the shipped table (fx cold path) vs ck plans."""
    global BOOST_SKEW
    real = state["router_bias"].clone()
    skew0 = BOOST_SKEW
    try:
        BOOST_SKEW = 0.2
        boost, rpt, top = _router_boost(state, dev)
        state["router_bias"].copy_(real + boost)
        for B, L, tb in LAB9_LAYER:
            bm = state["tuned"][("moe", tb)]
            plans_all = plans
            plans = [p for p in plans_all if len(p) < 5 or p[4] is None or tb in p[4]]
            for seed_i in range(3 if B * L == 753 else (2 if (B * L <= 3012 and L == 753) else 1)):
                if time.time() > deadline:
                    _lab_print("layer9 budget hit")
                    return
                data = _synth_case(B, 4096, "sliding", L, 1, dev, gen)
                base = _plan_for(data, state)
                ts = {p[0]: [] for p in plans}
                outs = {}
                for rnd in range(4):
                    order = plans if rnd % 2 == 0 else plans[::-1]
                    for n, ckf, thr, ov, *_ in order:
                        if time.time() > deadline:
                            break
                        try:
                            mc = bm if ov is None else tuple(bm[:5]) + (bm[5] if len(bm) > 5 else 0, ov)
                            if ckf == "tbl":
                                state.pop("ck_force", None)
                            else:
                                state["ck_force"] = None if ckf is None else (tuple(ckf) + ((thr,) if thr else ()))
                            pl = dict(base, moe=mc)
                            if rnd == 0:
                                outs[n] = [t_.clone() for t_ in _layer(data, state, pl)]
                            ts[n].append(_graph_time(lambda: _layer(data, state, pl), flush, reps=7))
                        except Exception as e:  # noqa: BLE001
                            ts[n].append(float("nan"))
                            _lab_print(f"layer9 B={B} {n} ERR {type(e).__name__}: {str(e)[:150]}")
                        finally:
                            state.pop("ck_force", None)
                c = sorted(state["cnt"][:N_LOCAL].tolist(), reverse=True)
                ref = outs.get(plans[0][0])
                line = [f"layer9 B={B} T={B * L} #{seed_i} counts {c[:12]} sum {sum(c)}"]
                for n, *_ in plans:
                    v = sorted(t for t in ts[n] if t == t)
                    med = v[len(v) // 2] if v else float("nan")
                    d = max(_rel(x_, y_) for x_, y_ in zip(outs[n][:2], ref[:2])) if (n in outs and ref) else -1.0
                    ids = bool(torch.equal(outs[n][2], ref[2])) if (n in outs and ref) else False
                    line.append(f"{n} {med:.0f}us [{' '.join(f'{t:.0f}' for t in ts[n])}] d{d:.0e}{'' if ids else ' IDS'}")
                _lab_print(" | ".join(line))
                del data, outs, ref
                state["cnt"].zero_()
                torch.cuda.empty_cache()
            plans = plans_all
    finally:
        BOOST_SKEW = skew0
        state["router_bias"].copy_(real)


def _lab(state):
    t0 = time.time()
    dev = state["qkv_gate"].device
    gen = torch.Generator(device=dev).manual_seed(4251)
    flush = torch.empty(512 << 18, dtype=torch.float32, device=dev)
    _lab_print(f"start: prepare elapsed {t0 - _PREP_T0[0]:.1f}s ck_ok={state.get('ck_ok')}")
    end = min(t0 + LAB_BUDGET_S, _PREP_T0[0] + PREP_HARD_S)
    if state.get("ck_ok"):
        best = None
        try:
            res = _lab_ck(state, flush, dev, gen, min(end, time.time() + 0.45 * LAB_BUDGET_S))
            full = {k: sum(v) for k, v in res.items() if len(v) == len(LAB9_LISTS)}
            for kind in ("ck", "k1", "k2"):
                tot = {k: v for k, v in full.items() if k[0] == kind}
                if tot:
                    _lab_print(f"{kind} ranking " + " ".join(f"{k[1:]}:{v:.0f}" for k, v in
                                                            sorted(tot.items(), key=lambda kv: kv[1])[:8]))
            b1 = min((k for k in full if k[0] == "k1"), key=full.get, default=None)
            b2 = min((k for k in full if k[0] == "k2"), key=full.get, default=None)
            if b1 and b2 and full[b1] < float("inf") and full[b2] < float("inf"):
                best = ("ck", b1[1], b2[1])
                _lab_print(f"ck pick K1 {b1[1]} {CK_VARIANTS[b1[1]]} K2 {b2[1]} {CK_VARIANTS[b2[1]]}")
        except Exception as e:  # noqa: BLE001
            _lab_print(f"ck FAILED {type(e).__name__}: {str(e)[:300]}")
        state["cnt"].zero_()
        try:
            plans = LAB9_LAYER_CK
            if plans is None:
                b = best[1:] if best else (0, 1)
                t0b = (0, 1)
                plans = [("fx", None, None, None, None), ("tbl", "tbl", None, None, None),
                         ("t256", t0b, 256, None, (753,)),
                         ("t384", t0b, 384, None, (753, 3012)), ("t256 ov66", t0b, 256, 66, (753,)),
                         ("t256 16K", t0b, 256, None, (16384,)), ("ov132 16K", t0b, None, 132, (16384,)),
                         ("new t256", b, 256, None, (753, 3012)), ("new", b, None, None, (16384,))]
            _lab_layer9(state, flush, dev, gen, end - 3.0, plans)
        except Exception as e:  # noqa: BLE001
            _lab_print(f"layer9 FAILED {type(e).__name__}: {str(e)[:300]}")
    state["cnt"].zero_()
    _lab_print(f"done {time.time() - t0:.1f}s")
    del flush
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
