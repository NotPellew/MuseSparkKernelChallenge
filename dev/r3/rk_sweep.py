
# ================================================================ r3: G's TMA router kernel with a PDL-hidden zero fill ("tmap")
@triton.jit
def _tmap_kernel(x_desc, w_desc, w2_desc, out_ptr, M, nkb, split, stride_om,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SWAP: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    kb0 = pid_k * nkb // split
    kb1 = (pid_k + 1) * nkb // split
    m0 = pid_m * BM
    n0 = pid_n * BN
    if SWAP:
        acc = tl.zeros((BN, BM), dtype=tl.float32)
    else:
        acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kb in range(kb0, kb1):
        k = kb * BK
        a = x_desc.load([m0, k])
        b = w_desc.load([n0, k])
        b2 = w2_desc.load([n0, k])
        if SWAP:
            acc = tl.dot(b, a.T, acc)
            acc = tl.dot(b2, a.T, acc)
        else:
            acc = tl.dot(a, b.T, acc)
            acc = tl.dot(a, b2.T, acc)
    offs_m = m0 + tl.arange(0, BM)
    offs_n = n0 + tl.arange(0, BN)
    if SWAP:
        out_ptrs = out_ptr + offs_m[None, :] * stride_om + offs_n[:, None]
        mask = offs_m[None, :] < M
    else:
        out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :]
        mask = offs_m[:, None] < M
    tl.extra.cuda.gdc_wait()  # the zero fill kernel (launched just before, triggers dependents at its start)
    tl.atomic_add(out_ptrs, acc, mask=mask, sem="relaxed", scope="gpu")


def _tmap(x, n, cfg, state):
    m, k = x.shape
    bm, bn, bk, split, nw, ns, sw, at = cfg
    wd = _tma_wdesc(state, "router_hi", n, bn, bk)
    wd2 = _tma_wdesc(state, "router_lo", n, bn, bk)
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    err = _RK.rk_zero_launch(out.data_ptr(), m * n // 4, torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"rk_zero cuda error {err}")
    xd = _TDesc.from_tensor(x, [bm, bk])
    _tmap_kernel[(n // bn, split, -(-m // bm))](
        xd, wd, wd2, out, m, k // bk, split, out.stride(0),
        BM=bm, BN=bn, BK=bk, SWAP=bool(sw), num_warps=nw, num_stages=ns, launch_pdl=True)
    return out


_run_tmap_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "tmap":
        m, k = x.shape
        if not (layer == "router" and _RK is not None and x.is_contiguous() and x.data_ptr() % 16 == 0
                and _tma_ok(m, n, k, choice[1]) and (m * n) % 4 == 0):
            b = next((bb for bb in M_BUCKETS if m <= bb), M_BUCKETS[-1])
            return _run_tmap_base(TUNED_V2.get((layer, b), _default_choice(layer, m)), layer, x, n, state)
        return _tmap(x, n, choice[1], state)
    return _run_tmap_base(choice, layer, x, n, state, slot)


_fmt_tmap_base = _fmt


def _fmt(c):
    if c[0] == "tmap":
        return "P" + _fmt_tmap_base(("tma", c[1]))
    return _fmt_tmap_base(c)


_try_choice_tmap_base = _try_choice


def _try_choice(choice, layer, x, n, state):
    if choice[0] not in ("tmap", "rk"):
        return _try_choice_tmap_base(choice, layer, x, n, state)
    try:
        _run(choice, layer, x, n, state)
        torch.cuda.synchronize()
        return choice
    except Exception:  # noqa: BLE001
        torch.cuda.synchronize()
        return None


# ================================================================ r3: rk / tmap in-prepare A/B per (layer, bucket) vs the incumbent (G's table)
RK_TUNE = True
RK_MARGIN = 0.3  # us: adopt only wins of at least this much (same-run cold-L2 graph replay, 25 reps)
RK_BUDGET_S = 270.0
RK_TABLE: dict = {}  # frozen winners (filled in the frozen candidate)
RK_SHAPES = [("pooler", 16), ("unpooler", 16), ("qkv_gate", 16), ("pooler", 32), ("unpooler", 32), ("qkv_gate", 32),
             ("qkv_gate", 8), ("pooler", 8), ("unpooler", 8), ("qkv_gate", 1), ("pooler", 1), ("unpooler", 1),
             ("o", 16), ("o", 32), ("o", 8), ("o", 1), ("router", 128), ("router", 256), ("router", 32),
             ("qkv_gate", 128), ("pooler", 128), ("o", 128), ("unpooler", 128)]


def _rk(var, sc, sa=1, ev=0, pdl=1):
    return ("rk", (var, sc, sa, ev, pdl, 0))


def _rk_cands(layer, m, inc):
    c = []
    if layer == "router":
        if m == 32:  # MB=1 variants (1 CTA/SM): keep the clusters co-resident (judge die: 15 x 8, 30 x 4, ~66 x 2)
            c = [_rk(57, 2, 16), _rk(57, 1, 32), _rk(57, 4, 7), _rk(0, 8, 4)]
            c.append(("tmap", (32, 64, 128, 16, 4, 5, 1, 1)))
        elif m == 64:
            c = [_rk(1, 8, 4), _rk(1, 16, 2), _rk(4, 16, 1), _rk(4, 8, 2), _rk(0, 16, 1), _rk(0, 8, 2)]
            c.append(("tmap", (64, 64, 64, 33, 4, 4, 0, 1)))
        elif m == 128:
            c = [_rk(56, 2, 16), _rk(56, 1, 32), _rk(56, 4, 7), _rk(56, 2, 16, 0, 0), _rk(2, 8, 4)]
            c += [("tmap", (128, 64, 64, 33, 4, 4, 0, 1)), ("tmap", (128, 64, 64, 16, 4, 4, 0, 1))]
        elif m == 256:
            c = [_rk(58, 2, 16), _rk(58, 1, 32), _rk(58, 4, 7), _rk(56, 2, 8), _rk(8, 16, 1)]
            c.append(("tmap", (128, 64, 64, 16, 4, 4, 0, 1)))
    elif m == 128:  # mma.sync rk with one 128-token tile per CTA, 1 CTA/SM (<= 255 registers)
        sc = {"qkv_gate": (7, 4), "pooler": (2, 3), "o": (2, 1), "unpooler": (2, 1)}[layer]
        c = [_rk(v, s) for v in (29, 30, 31) for s in sc]
    else:
        v128, v256 = {1: ((52, 42, 27), (28,)), 8: ((52, 42, 27), (28,)), 16: ((50, 43, 40, 24), (53, 44)),
                      32: ((51, 41, 45, 25), (54, 23))}[m]
        sc128, sc256 = {"qkv_gate": ((7, 8), (14, 16)), "pooler": ((4, 3), (8, 7)),
                        "unpooler": ((2, 1), (4, 3)) if m > 8 else ((16, 8), (16, 8)), "o": ((2, 1), (4, 2))}[layer]
        # MB=1 (deep-D, 1 CTA/SM) variants: cluster counts the judge die co-schedules at one CTA per SM
        sc128_1, sc256_1 = {"qkv_gate": ((6, 4), (8,)), "pooler": ((3, 2), (6, 4)),
                            "unpooler": ((2,), (3, 2)) if m > 8 else ((8, 4), (8, 4)), "o": ((2,), (2,))}[layer]
        for v in v128:
            c += [_rk(v, sc) for sc in (sc128_1 if v >= 50 else sc128)]
        for v in v256:
            c += [_rk(v, sc) for sc in (sc256_1 if v >= 50 else sc256)]
        c.append(_rk(v128[0], sc128_1[0], 1, 1))  # evict_first W
    return [x for x in c if x != inc]


def _rk_check(c, layer, m, k, n, state, gen, dev, w64):
    """Correct at the bucket's m and at a smaller m of the bucket (masking), twice (no state carried over)."""
    i = M_BUCKETS.index(m)
    hilo = layer == "router"
    tol, ptol = (2e-5, 2e-4) if hilo else (5e-3, 1e-3)
    for mm in (m, M_BUCKETS[i - 1] + 1 + (m - M_BUCKETS[i - 1]) // 3):
        x = _synthetic_x(mm, k, gen, dev)
        ref = x.double() @ w64.T
        for _ in range(2):
            o = _run(c, layer, x, n, state)
            torch.cuda.synchronize()
            if o.dtype != (torch.float32 if hilo else torch.bfloat16) or not bool(torch.isfinite(o).all()):
                return f"bad m{mm}"
            err = float((o.double() - ref).norm() / ref.norm())
            pr = [r for r in range(0, mm, 5)]
            perr = float(((o[pr].double() - ref[pr]).norm(dim=1) / ref[pr].norm(dim=1)).max())
            if not (err < tol and perr < ptol):
                return f"err m{mm} {err:.1e}/{perr:.1e}"
    return None


def _rk_packs(state, weights):
    lp = state.get("lp", {})
    if "rkp" not in state:
        r = lp.get("router")
        state["rkp"] = r if r is not None else _lsk_pack_hilo(state["router_hi"], state["router_lo"])
    rkb = state.setdefault("rkb", {})
    for l in ("qkv_gate", "o", "pooler", "unpooler"):
        if l not in rkb:
            w = lp.get(l)
            n, k = weights[l].shape
            rkb[l] = w if w is not None and tuple(w.shape) == (n // 16, k // 64, 4, 32, 8) else _lsk_pack(weights[l])


def _rk_sweep(state, weights, t_start, flush):
    dev = flush.device
    gen = torch.Generator(device=dev).manual_seed(24680)
    table, lines = state["table"], []
    occ = []
    for var in sorted(RK_VARS):
        if RK_VARS[var][5] == 2:
            continue
        for sc in (1, 2, 4, 7, 8, 14, 16):
            occ.append(f"{var}/{sc}:{_RK.rk_clusters(var, sc, 0)}")
    lines.append("RKOCC " + " ".join(occ))
    for layer, m in RK_SHAPES:
        if time.time() - t_start > RK_BUDGET_S - 25:
            lines.append(f"RK BUDGET at {layer} m{m}")
            break
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        w64 = weights[layer][:n].double()
        inc = table[(layer, m)]
        x = _synthetic_x(m, k, gen, dev)
        res, bad = [], []
        for c in [inc] + _rk_cands(layer, m, inc):
            if time.time() - t_start > RK_BUDGET_S - 10:
                break
            try:
                if c != inc:
                    cc = _try_choice(c, layer, x, n, state)
                    if cc is None:
                        bad.append(f"{_fmt(c)}:launch")
                        continue
                    e = _rk_check(c, layer, m, k, n, state, gen, dev, w64)
                    if e:
                        bad.append(f"{_fmt(c)}:{e}")
                        continue
                res.append([_graph_time(lambda c=c: _run(c, layer, x, n, state), flush, 7), c])
            except Exception as ex:  # noqa: BLE001
                bad.append(f"{_fmt(c)}:{type(ex).__name__}:{str(ex)[:60]}")
                torch.cuda.synchronize()
        res.sort(key=lambda r: r[0])
        top = res[:4] + [r for r in res[4:] if r[1] == inc]
        for r in top:
            r[0] = _graph_time(lambda c=r[1]: _run(c, layer, x, n, state), flush, 25)
        top.sort(key=lambda r: r[0])
        t_inc = next((t for t, c in top if c == inc), float("nan"))
        win = top[0][1] if top else inc
        if win != inc and not (top[0][0] < t_inc - RK_MARGIN):
            win = inc
        table[(layer, m)] = win
        if win != inc:
            state["prec_alt"].pop((layer, m), None)
        allr = sorted(res, key=lambda r: r[0])
        lines.append(f"RK {layer[:3]}{m} inc={t_inc:.2f}:{_fmt(inc)} n={len(res)} bad={len(bad)} | "
                     + " ".join(f"{t:.2f}:{_fmt(c)}" for t, c in top[:5]) + f" -> {_fmt(win)}"
                     + (" | " + " ".join(f"{t:.1f}:{_fmt(c)}" for t, c in allr[4:12]) if len(allr) > 4 else "")
                     + (f" | bad {' '.join(bad[:4])}" if bad else ""))
        print(lines[-1], flush=True)
    print(lines[0], flush=True)


def _rk_apply(state, weights, table):
    """Frozen RK_TABLE entries: adopt each after it runs and is correct here (else keep G's entry)."""
    dev = weights["router"].device
    gen = torch.Generator(device=dev).manual_seed(97531)
    for key, c in table.items():
        layer, m = key
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        x = torch.zeros((m, k), device=dev, dtype=torch.bfloat16)
        if c[0] == "rk":
            var, sc, sa = c[1][:3]
            tn, mt = _rk_geom(var)
            need = (n // tn) * sa * -(-m // mt)
            ns = RK_VARS[var][3]
            smem = max((ns if ns else -(-(k // 64) // (sc * sa))) * mt * 128, mt * tn * 4, c[1][5])  # as launch()
            have = _RK.rk_clusters(var, sc, smem) if sc > 1 else 10**9
            if have < need:
                print(f"[rk] frozen {key} {_fmt(c)}: this die co-schedules {have} < {need} clusters; keeping "
                      f"{_fmt(state['table'][key])}", flush=True)
                continue
        if _try_choice(c, layer, x, n, state) is None:
            print(f"[rk] frozen {key} {_fmt(c)} does not run here; keeping {_fmt(state['table'][key])}", flush=True)
            continue
        e = _rk_check(c, layer, m, k, n, state, gen, dev, weights[layer][:n].double())
        if e:
            print(f"[rk] frozen {key} {_fmt(c)} wrong here ({e}); keeping {_fmt(state['table'][key])}", flush=True)
            continue
        state["table"][key] = c
        state["prec_alt"].pop(key, None)


_post_prepare_r2 = _post_prepare


def _post_prepare(state, weights, t_start):
    _post_prepare_r2(state, weights, t_start)
    if _rk_build() is None:
        return
    _rk_packs(state, weights)
    _rk_apply(state, weights, RK_TABLE)
    if RK_TUNE:
        flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=weights["router"].device)
        try:
            _rk_sweep(state, weights, t_start, flush)
        except Exception as e:  # noqa: BLE001
            print(f"[rk] sweep FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.synchronize()
        del flush
    used = {l for (l, _), c in state["table"].items() if c[0] == "rk"}
    if "router" not in used:
        state.pop("rkp", None)
    state["rkb"] = {l: w for l, w in state.get("rkb", {}).items() if l in used}
    for (l, m), c in state["table"].items():  # warm the smallest m of each bucket
        if c[0] in ("rk", "tmap"):
            i = M_BUCKETS.index(m)
            lo = M_BUCKETS[i - 1] + 1 if i else 1
            _run(c, l, torch.zeros((lo, weights[l].shape[1]), device=weights[l].device, dtype=torch.bfloat16),
                 _n_for(l, lo, weights[l].shape[0]), state)
    torch.cuda.synchronize()
    print("[rk-table] " + repr({k: c for k, c in sorted(state["table"].items()) if c[0] in ("rk", "tmap")}), flush=True)
    print("[table+r3] " + "; ".join(f"{l[:3]}{m}:{_fmt(c)}" for (l, m), c in sorted(state["table"].items())),
          flush=True)
