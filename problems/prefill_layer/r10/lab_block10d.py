# ------------------------------------------------------------------ LAB 10a (prepare only; measurements, no choices)
LAB = True
LAB_BUDGET_S = 95.0
PREP_HARD_S = 262.0  # prepare may run 300 s: the LAB stops starting new work past this
LAB10_LISTS = (
    (753, (666, 381, 143, 127, 40, 25, 20, 11, 5, 4, 2, 1)),
    (753, (572, 215, 176, 104, 94, 60, 57, 45, 25, 24, 12, 12, 4, 4, 2, 2, 1, 1)),
    (3012, (2165, 1225, 720, 426, 410, 204, 152, 98, 80, 77, 48, 45, 42, 35, 9, 2)),
    (3012, (2255, 764, 734, 452, 353, 238, 193, 169, 160, 121, 93, 37, 33, 12, 12, 10, 3, 2, 1, 1, 1)),
)
LAB10_REPS = 7
LAB10_LAYER = ((1, 753, 753), (4, 753, 3012), (1, 16384, 16384))  # (batch, q_len, bucket)
LAB10_PAIRS = [("w", 0, 1), ("w", 2, 3), ("w", 4, 5), ("w", 10, 11), ("w", 12, 13)]  # timed pairs (self-tested); probes: LAB10_PROBES, last
LAB10_PROBES = [("w", 6, 7), ("w", 8, 9)]  # ("w" | "w2", K1, K2) pairs timed by the LAB (None: every self-tested pair that passed)
LAB10_LAYER_PLANS = None  # in-layer plans (name, ck_force, thr, ov, buckets); None: built from the two best pairs


def _lab_print(*a):
    print("LAB", *a, flush=True)


def _lab10_diag(state, dev, gen):
    """ckw K1 vs the torch reference on one expert (40 routes): rel err by warp row block (rb % 4) and token % 8."""
    T, counts = 300, (40,)
    lid, w, cnt = _lab_routing(T, counts, gen, dev)
    state["cnt"].zero_()
    state["cnt"][:N_LOCAL].copy_(cnt)
    x = (torch.randn((T, D_EXPERT), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
    e = int(torch.nonzero(cnt).flatten()[0])
    n_routes = T * TOPK
    lidc = torch.empty(n_routes, dtype=torch.int32, device=dev)
    lidh = torch.empty(n_routes, dtype=torch.int32, device=dev)
    _hsplit_kernel[(triton.cdiv(n_routes, 1024),)](lid, state["cnt"], lidc, lidh, n_routes, 128, BLOCK=1024,
                                                   num_warps=4)
    ext = _CK["ext"]
    for v1 in (sorted({p[0] for p in CKW_SELFTEST}) if "kw_w13_q" in state else []):
        P = min(n_routes, N_LOCAL * 128)
        plan = torch.empty(1 + 3 * N_LOCAL, dtype=torch.int32, device=dev)
        pe = torch.empty(2 * N_LOCAL, dtype=torch.int32, device=dev)
        cur = torch.empty(N_LOCAL, dtype=torch.int32, device=dev)
        ctr = torch.empty(2, dtype=torch.int32, device=dev)
        xrow = torch.empty(P, dtype=torch.int32, device=dev)
        posc = torch.empty(n_routes, dtype=torch.int32, device=dev)
        inter = torch.zeros((P, D_EXPERT), dtype=torch.bfloat16, device=dev)
        ext.setup(state["cnt"], 128, plan, pe, cur, ctr)
        ext.scatter(lidc, pe, cur, xrow, posc)
        ext.ckw_gemm(v1, _num_sms(dev), plan, xrow, state["kw_w13_q"], state["kw_w13_s"], state["fx_w13_gs"], x,
                     inter, ctr[0:1], state["kw_w13_nrb"])
        torch.cuda.synchronize()
        c = int(cnt[e])
        xr = x[xrow[:c].long()]
        w13 = _torch_decode(state["w13r"][e], state["w13s"][e])
        h = (xr @ w13.T).float() * state["gs13"][e]
        ref = (F.silu(h[:, :D_EXPERT]) * h[:, D_EXPERT:])
        got = inter[:c].float()
        tot = _rel(got, ref)
        by_rb = []
        for m in range(4):  # output column o = rb * 8 + g: rb % 4 = the warp of the warpgroup
            cols = torch.arange(D_EXPERT, device=dev)
            sel = ((cols // 8) % 4) == m
            by_rb.append(_rel(got[:, sel], ref[:, sel]))
        by_tok = [_rel(got[i::8], ref[i::8]) for i in range(8)]
        _lab_print(f"diag ckw K1 v{v1} {CKW_VARIANTS[v1]} expert {e} routes {c}: rel {tot:.2e} | by warp "
                   + " ".join(f"{v:.1e}" for v in by_rb) + " | by token%8 " + " ".join(f"{v:.1e}" for v in by_tok)
                   + f" | ref norm {float(ref.norm()):.3e} got norm {float(got.norm()):.3e}")
    state["cnt"].zero_()


def _lab10_cold(state, flush, dev, gen, deadline):
    """cold path alone (thr 128): fx b256, ck (F2 pair), ckw pairs; then every expert (thr big): F2's MoE vs all-ckw"""
    pairs = _lab10_pairs(state)
    res = {}
    for li, (T, counts) in enumerate(LAB10_LISTS):
        if time.time() > deadline:
            _lab_print("cold budget hit")
            return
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
        cold = [c for c in counts if c <= 128]
        line = [f"T={T}#{li} cold {sum(cold)} routes on {len(cold)}"]
        rows = (lidc >= 0).nonzero().squeeze(1)
        yf_ref = None
        pick = _fx_pick(state, "b256", T)
        if pick is not None:
            yf_ref = _fx_y(x, lidc.view(T, TOPK), state, pick).clone()
            t = _graph_time(lambda: _fx_y(x, lidc.view(T, TOPK), state, pick), flush, reps=LAB10_REPS)
            line.append(f"fx b256 {t:.1f}")
        try:
            t = _graph_time(lambda: _ck_y(x, lidc, state, 128, 0, 1), flush, reps=LAB10_REPS)
            line.append(f"ck01 {t:.1f}")
        except Exception as ex:  # noqa: BLE001
            line.append(f"ck ERR {type(ex).__name__}")
        for p in pairs:
            if time.time() > deadline:
                break
            try:
                y, posc = _cky(x, lidc, state, 128, p)
                torch.cuda.synchronize()
                pc = posc.long()
                d = _rel(y[pc[rows]], yf_ref[rows]) if yf_ref is not None else -1.0
                t = _graph_time(lambda: _cky(x, lidc, state, 128, p), flush, reps=LAB10_REPS)
                res.setdefault(("cold",) + p, []).append(t if d < 1e-2 else float("inf"))
                line.append(f"{_lab10_pn(p)} {t:.1f} d{d:.0e}")
            except Exception as ex:  # noqa: BLE001
                res.setdefault(("cold",) + p, []).append(float("inf"))
                line.append(f"{_lab10_pn(p)} ERR {type(ex).__name__}: {str(ex)[:100]}")
        _lab_print("cold " + " | ".join(line))
        # the whole MoE of the bucket: F2's path vs all-ckw (and ckw cold beside the hot quack path)
        tb = _t_bucket(T)
        ch = state["tuned"][("moe", tb)]
        line = [f"T={T}#{li} MoE"]
        ref = _moe_reference(x, w, lid, state)
        state.pop("ck_force", None)
        try:
            out = _moe_ours(x, w, lid, state, ch)
            t = _graph_time(lambda: _moe_ours(x, w, lid, state, ch), flush, reps=LAB10_REPS)
            line.append(f"tbl {t:.1f} e{_rel(out, ref):.0e}")
        except Exception as ex:  # noqa: BLE001
            line.append(f"tbl ERR {type(ex).__name__}: {str(ex)[:100]}")
        try:
            state["ck_force"] = None  # the F2 path of the bucket's choice with the fx cold path
            out = _moe_ours(x, w, lid, state, ch)
            t = _graph_time(lambda: _moe_ours(x, w, lid, state, ch), flush, reps=LAB10_REPS)
            line.append(f"fx {t:.1f} e{_rel(out, ref):.0e}")
        except Exception as ex:  # noqa: BLE001
            line.append(f"fx ERR {type(ex).__name__}: {str(ex)[:100]}")
        finally:
            state.pop("ck_force", None)
        for p in pairs:
            for nm, thr in (("cold", 128), ("t256", 256), ("t512", 512), ("all", 1 << 20)):
                if time.time() > deadline:
                    break
                try:
                    state["ck_force"] = tuple(p) + (thr,)
                    out = _moe_ours(x, w, lid, state, ch)
                    e_ = _rel(out, ref)
                    t = _graph_time(lambda: _moe_ours(x, w, lid, state, ch), flush, reps=LAB10_REPS)
                    res.setdefault((nm,) + p, []).append(t if e_ < 2e-2 else float("inf"))
                    line.append(f"{_lab10_pn(p)} {nm} {t:.1f} e{e_:.0e}")
                except Exception as ex:  # noqa: BLE001
                    res.setdefault((nm,) + p, []).append(float("inf"))
                    line.append(f"{_lab10_pn(p)} {nm} ERR {type(ex).__name__}: {str(ex)[:100]}")
                finally:
                    state.pop("ck_force", None)
        _lab_print(" | ".join(line))
        del lid, w, cnt, lidc, lidh, x, yf_ref, ref
        state["cnt"].zero_()
        torch.cuda.empty_cache()
    return res


def _lab10_pn(p):
    v = CKW_VARIANTS if p[0] == "w" else CKW2_VARIANTS
    return f"{p[0]}{p[1]},{p[2]}{tuple(v[p[1]][:4])}"


def _lab10_pairs(state):
    if LAB10_PAIRS is not None:
        return [tuple(p) for p in LAB10_PAIRS if tuple(p) not in state.get("ckw_bad", {})]
    good = state.get("ckw_good", set())
    out = [("w",) + tuple(p) for p in CKW_SELFTEST] + [("w2",) + tuple(p) for p in CKW2_SELFTEST]
    return [p for p in out if p in good]


def _lab10_layer(state, flush, dev, gen, deadline, plans):
    """Paired in-layer A/B (router boost skew 0.2): the shipped table vs ckw plans."""
    global BOOST_SKEW
    real = state["router_bias"].clone()
    skew0 = BOOST_SKEW
    try:
        BOOST_SKEW = 0.2
        boost, rpt, top = _router_boost(state, dev)
        state["router_bias"].copy_(real + boost)
        for B, L, tb in LAB10_LAYER:
            bm = state["tuned"][("moe", tb)]
            pl_b = [p for p in plans if p[4] is None or tb in p[4]]
            for seed_i in range(3 if B * L == 753 else (2 if B * L <= 3012 else 1)):
                if time.time() > deadline:
                    _lab_print("layer budget hit")
                    return
                data = _synth_case(B, 4096, "sliding", L, 1, dev, gen)
                base = _plan_for(data, state)
                ts = {p[0]: [] for p in pl_b}
                outs = {}
                for rnd in range(4):
                    order = pl_b if rnd % 2 == 0 else pl_b[::-1]
                    for n, ckf, thr, ov, _b in order:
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
                            _lab_print(f"layer B={B} {n} ERR {type(e).__name__}: {str(e)[:150]}")
                        finally:
                            state.pop("ck_force", None)
                c = sorted(state["cnt"][:N_LOCAL].tolist(), reverse=True)
                ref = outs.get(pl_b[0][0])
                line = [f"layer B={B} T={B * L} #{seed_i} counts {c[:12]} sum {sum(c)}"]
                for n, *_ in pl_b:
                    v = sorted(t for t in ts[n] if t == t)
                    med = v[len(v) // 2] if v else float("nan")
                    d = max(_rel(x_, y_) for x_, y_ in zip(outs[n][:2], ref[:2])) if (n in outs and ref) else -1.0
                    ids = bool(torch.equal(outs[n][2], ref[2])) if (n in outs and ref) else False
                    line.append(f"{n} {med:.0f}us [{' '.join(f'{t:.0f}' for t in ts[n])}] d{d:.0e}{'' if ids else ' IDS'}")
                _lab_print(" | ".join(line))
                del data, outs, ref
                state["cnt"].zero_()
                torch.cuda.empty_cache()
    finally:
        BOOST_SKEW = skew0
        state["router_bias"].copy_(real)


def _lab(state):
    t0 = time.time()
    dev = state["qkv_gate"].device
    gen = torch.Generator(device=dev).manual_seed(4253)
    _lab_print(f"start: prepare elapsed {t0 - _PREP_T0[0]:.1f}s ck_ok={state.get('ck_ok')} ckw_ok={state.get('ckw_ok')}")
    end = min(t0 + LAB_BUDGET_S, _PREP_T0[0] + PREP_HARD_S)
    if state.get("ck_ok") and "kw_w13_q" in state:
        try:
            _lab10_diag(state, dev, gen)
        except Exception as e:  # noqa: BLE001
            _lab_print(f"diag FAILED {type(e).__name__}: {str(e)[:300]}")
    if not _lab10_pairs(state):
        _lab_print("no ckw pair passed its self-test: no timing")
        return
    flush = torch.empty(512 << 18, dtype=torch.float32, device=dev)
    try:
        res = _lab10_cold(state, flush, dev, gen, min(end, time.time() + 0.45 * LAB_BUDGET_S)) or {}
    except Exception as e:  # noqa: BLE001
        res = {}
        _lab_print(f"cold FAILED {type(e).__name__}: {str(e)[:300]}")
    state["cnt"].zero_()
    try:
        pairs = _lab10_pairs(state)
        full = {k: sum(v) for k, v in res.items() if len(v) == len(LAB10_LISTS)}
        for kind in ("cold", "t256", "t512", "all"):
            tot = sorted(((v, k[1:]) for k, v in full.items() if k[0] == kind))
            _lab_print(f"ranking {kind}: " + " ".join(f"{_lab10_pn(p)}:{v:.0f}" for v, p in tot))
        def best(kind, n):
            tot = sorted(((v, k[1:]) for k, v in full.items() if k[0] == kind and v < float("inf")))
            return [p for _, p in tot[:n]] or pairs[:n]
        bc = best("cold", 1)[0]
        ba = best("all", 2)
        plans = LAB10_LAYER_PLANS or ([("tbl", "tbl", None, None, None), ("fx", None, None, None, (753,)),
                                       ("cold " + _lab10_pn(bc), bc, 128, None, (753, 3012, 16384)),
                                       ("t256 " + _lab10_pn(bc), bc, 256, None, (753, 3012)),
                                       ("t512 " + _lab10_pn(bc), bc, 512, None, (3012,))]
                                      + [("all " + _lab10_pn(p), p, 1 << 20, None, (753, 3012)) for p in ba])
        _lab10_layer(state, flush, dev, gen, end - 3.0, plans)
    except Exception as e:  # noqa: BLE001
        _lab_print(f"layer FAILED {type(e).__name__}: {str(e)[:300]}")
    state["cnt"].zero_()
    try:  # probes last (wrong output by design): cold-alone time of the load path / decode path of the F4 kernel
        for li, (T, counts) in enumerate(LAB10_LISTS):
            if time.time() > end + 15.0:
                break
            lid, w, cnt = _lab_routing(T, counts, gen, dev)
            state["cnt"].zero_()
            state["cnt"][:N_LOCAL].copy_(cnt)
            n_routes = T * TOPK
            lidc = torch.empty(n_routes, dtype=torch.int32, device=dev)
            lidh = torch.empty(n_routes, dtype=torch.int32, device=dev)
            _hsplit_kernel[(triton.cdiv(n_routes, 1024),)](lid, state["cnt"], lidc, lidh, n_routes, 1 << 20,
                                                           BLOCK=1024, num_warps=4)
            x = (torch.randn((T, D_EXPERT), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
            line = [f"T={T}#{li} all {sum(counts)} routes"]
            for p in [LAB10_PAIRS[0]] + list(LAB10_PROBES):
                t = _graph_time(lambda: _cky(x, lidc, state, 1 << 20, p), flush, reps=LAB10_REPS)
                line.append(f"{_lab10_pn(p)} {t:.1f}")
            _lab_print("probe " + " | ".join(line))
            del lid, w, cnt, lidc, lidh, x
            state["cnt"].zero_()
    except Exception as e:  # noqa: BLE001
        _lab_print(f"probe FAILED {type(e).__name__}: {str(e)[:300]}")
    state["cnt"].zero_()
    _lab_print(f"done {time.time() - t0:.1f}s")
    del flush
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
