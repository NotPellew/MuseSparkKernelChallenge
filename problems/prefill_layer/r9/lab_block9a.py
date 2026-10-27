# ------------------------------------------------------------------ LAB 9a (prepare only; measurements, no choices)
LAB = True
LAB_BUDGET_S = 120.0
PREP_HARD_S = 265.0  # prepare may run 300 s: the LAB stops starting new work past this
# full busiest-GPU count lists (judge-like, r6/judge_counts.py); the cold part = counts <= 128
LAB9_LISTS = (
    (753, (666, 381, 143, 127, 40, 25, 20, 11, 5, 4, 2, 1)),
    (753, (572, 215, 176, 104, 94, 60, 57, 45, 25, 24, 12, 12, 4, 4, 2, 2, 1, 1)),
    (3012, (2165, 1225, 720, 426, 410, 204, 152, 98, 80, 77, 48, 45, 42, 35, 9, 2)),
    (3012, (2255, 764, 734, 452, 353, 238, 193, 169, 160, 121, 93, 37, 33, 12, 12, 10, 3, 2, 1, 1, 1)),
    (4096, (11059 // 4, 3799 // 4, 3496 // 4, 1748 // 4, 1004 // 4, 727 // 4, 83, 50, 25, 24, 19, 12, 2, 1)),
)
LAB9_FX = ("b256", "b512", "b1024", "f3")
LAB9_REPS = 9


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
    ext = _CK["ext"]
    nsm = _num_sms(dev)
    for T, counts in LAB9_LISTS:
        if time.time() > deadline:
            _lab_print("ck budget hit")
            return
        lid, w, cnt, lidc, x = _lab9_case(T, counts, gen, dev, state)
        cold = [c for c in counts if c <= 128]
        line = [f"T={T} cold {cold} ({sum(cold)} routes)"]
        # reference: fx b256 rows of the cold routes
        yf_ref = None
        pick = _fx_pick(state, "b256", T)
        if pick is not None:
            yf_ref = _fx_y(x, lidc.view(T, TOPK), state, pick).clone()
            for name in LAB9_FX:
                if time.time() > deadline:
                    break
                pk = _fx_pick(state, name, T)
                if pk is None:
                    continue
                t = _graph_time(lambda: _fx_y(x, lidc.view(T, TOPK), state, pk), flush, reps=LAB9_REPS)
                line.append(f"fx {name} {t:.1f}")
        rows = (lidc >= 0).nonzero().squeeze(1)
        for vi in range(0, len(CK_VARIANTS), 2):
            if time.time() > deadline:
                line.append("budget hit")
                break
            if _CK["occ"][vi] <= 0 or _CK["occ"][vi + 1] <= 0:
                line.append(f"ck{vi} {CK_VARIANTS[vi][:4]} nofit")
                continue
            try:
                y, posc = _ck_y(x, lidc, state, 128, vi, vi + 1)
                torch.cuda.synchronize()
                pc = posc.long()
                okm = bool(((pc >= 0) == (lidc >= 0)).all())
                d = _rel(y[pc[rows]], yf_ref[rows]) if yf_ref is not None else -1.0
                t = _graph_time(lambda: _ck_y(x, lidc, state, 128, vi, vi + 1), flush, reps=LAB9_REPS)
                # K1 / K2 alone (setup + scatter outside)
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
                    ext.gemm(vi, nsm * _CK["occ"][vi], plan, xrow, state["fx_w13_q"], state["fx_w13_s"],
                             state["fx_w13_gs"], x, inter, z, ctr[0:1], state["fx_w13_nrb"])

                def k2():
                    ctr.zero_()
                    ext.gemm(vi + 1, nsm * _CK["occ"][vi + 1], plan, xrow, state["fx_w2_q"], state["fx_w2_s"],
                             state["fx_w2_gs"], inter, y2, z, ctr[1:2], state["fx_w2_nrb"])
                t1 = _graph_time(k1, flush, reps=LAB9_REPS)
                t2 = _graph_time(k2, flush, reps=LAB9_REPS)
                line.append(f"ck{vi} {CK_VARIANTS[vi][:4]} occ{_CK['occ'][vi]}/{_CK['occ'][vi + 1]} {t:.1f} "
                            f"(K1 {t1:.1f} K2 {t2:.1f}) d{d:.0e}{'' if okm else ' MASKBAD'}")
                del plan, pe, cur, ctr, xrow, posc2, inter, y2, y, posc
            except Exception as ex:  # noqa: BLE001
                line.append(f"ck{vi} ERR {type(ex).__name__}: {str(ex)[:120]}")
        _lab_print("ck " + " | ".join(line))
        del lid, w, cnt, lidc, x, yf_ref
        torch.cuda.empty_cache()


def _lab(state):
    t0 = time.time()
    dev = state["qkv_gate"].device
    gen = torch.Generator(device=dev).manual_seed(4251)
    flush = torch.empty(512 << 18, dtype=torch.float32, device=dev)
    _lab_print(f"start: prepare elapsed {t0 - _PREP_T0[0]:.1f}s ck_ok={state.get('ck_ok')}")
    end = min(t0 + LAB_BUDGET_S, _PREP_T0[0] + PREP_HARD_S)
    if state.get("ck_ok") or "ext" in _CK:
        try:
            _lab_ck(state, flush, dev, gen, end - 5.0)
        except Exception as e:  # noqa: BLE001
            _lab_print(f"ck FAILED {type(e).__name__}: {str(e)[:300]}")
    state["cnt"].zero_()
    _lab_print(f"done {time.time() - t0:.1f}s")
    del flush
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
