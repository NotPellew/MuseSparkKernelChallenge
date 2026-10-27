
# ---- r16a lab (LA, DESIGN_r9 stage 1): S3-lite PDL dataflow (DF). The pdl field of an entry carries the DF mode:
# 1 = PDL only (board R1), 3 = PDL + DF with one release per task (named barrier of the ks == 0 warps + thread 0),
# 7 = PDL + DF with a release per ks == 0 warp (lane 0 after __syncwarp), 23 = per-warp release deferred to the next
# task's first super-step (after its stage consume, before the next weight issue; REL2). In DF mode K2 skips griddepcontrol.wait and
# acquire-polls its task's expert counter before the task's first inter load; K3 zeroes the counters.
# Timed = R1 + DFd at every bucket (judge tests exercise DF). In prepare (printed): paired order-
# alternated FULL A/B per bucket (scored + nearby sizes) of R1 vs DF modes, K-alone A/B (K1 alone = release cost
# with no consumer, R-rel; K2 alone with satisfied counters = poll cost), output equality DF vs R1, and at bs128/256
# the verify template sweep (occupancy control m1, a4both, RB1 x a4 at 2 CTAs/SM) with compute-/weights-only probes.
_DFG, _DFW, _DFD = 3, 7, 23   # dflow 1 / 1|2 / 1|2|8 (REL2: per-warp release deferred to the next task's 1st step)


def _dfl(pdl):
    return (int(pdl) >> 1) & 31   # dflow bits (r16b: + 16 = DFz lazy flush; flush window = pdl >> 6)


def _dff(pdl):
    return int(pdl) >> 6


def _k1nrbg(state, v1, df):
    nw, ks, rb = VARIANTS[v1][0], VARIANTS[v1][1], VARIANTS[v1][2]
    rbg = nw // ks
    return (state["w13_nrb"] // (rbg * rb)) * (rbg if df & 2 else 1)


def _gemm1(state, vi, grid, ids, x, inter, lstart, lcount, pdl, xpf, pfd, pfm, evf, w2kb, w2when, fz=0, cnt=None, dflow=0,
           dfl=0):
    z = state["zrow"]
    il = "j" if _is_il2(vi) else "i" if _is_il(vi) else ""
    _EXT.gemm(vi, grid, ids, state["w13_q" + il], state["w13_s" + il], state["w13_gs"], x, inter, z, lstart, lcount,
              state["w13_nrb"], pdl, xpf, pfd, pfm, evf, state["w2_q"], state["w2_s"], state["w2_nrb"], w2kb, w2when,
              fz, cnt if fz else z, z, z, z, dflow, state["rdy"], 0, 0, 0, *((dfl,) if _DFZ_ARG else ()))


def _gemm2(state, vi, grid, ids, inter, y, lstart, lcount, pdl, xpf, pfd, pfm, evf, fz=0, cnt=None, topw=None, out=None,
           dflow=0, v1=-1):
    z = state["zrow"]
    il = "j" if _is_il2(vi) else "i" if _is_il(vi) else ""
    nt8, ad, nrbg = (VARIANTS[v1][3], VARIANTS[v1][8], _k1nrbg(state, v1, dflow)) if dflow else (0, 0, 0)
    _EXT.gemm(vi, grid, ids, state["w2_q" + il], state["w2_s" + il], state["w2_gs"], inter, y, z, lstart, lcount,
              state["w2_nrb"], pdl, xpf, pfd, pfm, evf, state["w2_q"], state["w2_s"], state["w2_nrb"], 0, 0,
              fz, cnt if fz else z, topw if fz else z, state["norm_w"] if fz else z, out if fz else z,
              dflow, state["rdy"], nt8, ad, nrbg, *((0,) if _DFZ_ARG else ()))


def _fused(x, ids, topw, state, choice, lstart, lcount):
    ext = _EXT
    bs = x.shape[0]
    v1, c1, v2, c2, pdl = choice[:5]
    df, fl = _dfl(pdl), _dff(pdl)
    x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, fz = _knobs(choice)
    if v1 < 0:   # no single-kernel path in this build: use the 3-kernel default
        v1, c1, v2, c2, pdl = state["fallback3"][:5]
        x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, fz = KNOBS0
        df = 0
    if not state["sf_fast"]:
        v1, v2 = state["sfgen_ids"]
    if fz and not state.get("fz_ok", False):
        fz = 0
    if fz:
        df = 0   # DF runs with the separate combine kernel only (it resets the counters)
    if not (_smem_ok(v1, bs) and _smem_ok(v2, bs)):   # shape-only: this variant cannot run at this bs here
        v1, c1, v2, c2 = state["fallback3"][:4]
    if df:
        x2 = 0   # no L1 prefetch of inter lines ahead of their expert's poll
    pdl = int(pdl) & 1
    inter = torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((bs * 8, HD), dtype=torch.float32, device=x.device)
    out = torch.empty((bs, HD), dtype=torch.bfloat16, device=x.device)
    if fz:   # combine folded into K2 (K1 zeroes the per-token arrival counters)
        cnt = torch.empty((bs,), dtype=torch.int32, device=x.device)
        _gemm1(state, v1, _grid(v1, bs, c1), ids, x, inter, lstart, lcount, False, x1, pf1, pm, ev1, w2kb, w2when, 1, cnt)
        _gemm2(state, v2, _grid(v2, bs, c2), ids, inter, y, lstart, lcount, bool(pdl), x2, pf2, pm, ev2, 1, cnt, topw, out)
        return out
    _gemm1(state, v1, _grid(v1, bs, c1), ids, x, inter, lstart, lcount, False, x1, pf1, pm, ev1, w2kb, w2when, dflow=df, dfl=fl)
    _gemm2(state, v2, _grid(v2, bs, c2), ids, inter, y, lstart, lcount, bool(pdl), x2, pf2, pm, ev2, dflow=df, v1=v1)
    ext.combine(ids, topw, y, state["norm_w"], out, lstart, lcount, bool(pdl), state["rdy"], 32 if df else 0)
    return out


_prepare_r15 = prepare
_RDY = [None]
_DFZ_ARG = False   # r16b+: the gemm binding takes the DFz flush window


def prepare(weights):
    # r16 DF counters: scratch, zero before the first call, returned to zero by every call's K3
    _RDY[0] = torch.zeros(32, dtype=torch.int32, device=weights["w13"].device)
    return _prepare_r15(weights)


def _rdy_of(state):
    r = state.get("rdy")
    if r is None:
        r = _RDY[0]
        state["rdy"] = r
    return r


_gemm1_r16, _gemm2_r16, _fused_r16 = _gemm1, _gemm2, _fused


def _gemm1(state, *a, **k):
    _rdy_of(state)
    return _gemm1_r16(state, *a, **k)


def _gemm2(state, *a, **k):
    _rdy_of(state)
    return _gemm2_r16(state, *a, **k)


def _fused(x, ids, topw, state, choice, lstart, lcount):
    _rdy_of(state)
    return _fused_r16(x, ids, topw, state, choice, lstart, lcount)


_DFB = 33554432   # dss bit: DF-capable build of a variant (board kernels stay byte-identical without it)


def _dfk(k):
    return k[:4] + (k[4] + _DFB,) + k[5:]


def _df(e, mode=_DFG):
    return (_dfk(e[0]), e[1], _dfk(e[2]), e[3], mode)


_K = dict(K)
_K.update({
    "k1m1": (8, 2, 2, 2, 1 + _XS, 0, 1),                    # occupancy control: the board's K1 at 1 CTA/SM
    "k2m1": (8, 2, 2, 2, 1 + _XS + _CA + _PW, 0, 1),
    "k1r1a4": (8, 2, 1, 4, 1 + _XS, 1, 2),                  # r8 A shape with the xs ring: RB1 x <= 32 tokens, 2 CTAs/SM
    "k2r1a4": (8, 2, 1, 4, 1 + _XS + _CA + _PW, 1, 2),
})
_CPS16 = {k: (1 if v[0] == 16 else v[6]) for k, v in _K.items()}


def _mk16(base, k1=None, k2=None, pdl=1):
    return ((_K[k1] if k1 else base[0]), (_CPS16[k1] if k1 else base[1]), (_K[k2] if k2 else base[2]),
            (_CPS16[k2] if k2 else base[3]), pdl)


R1F = {b: tuple(R1[b]) if b in R1 else tuple(B[b]) for b in B}   # board table (cand_r15_f1 DEFAULTS at 1..256)
R1F[1024] = ((8, 1, 2, 4, 1, 1, 1), 1, (8, 2, 2, 2, 513, 0, 2), 2, 1)
NEAR = {4: 1, 12: 16, 24: 32, 48: 32, 96: 128, 192: 256, 384: 256, 600: 512}

AB = {}
for _b in (1, 8, 16, 32, 128, 256):
    AB[_b] = [("R1", R1F[_b], 0), ("DFg", _df(R1F[_b]), 0), ("DFw", _df(R1F[_b], _DFW), 0), ("DFd", _df(R1F[_b], _DFD), 0)]
AB[1] += [("k2k8", _mk16(R1F[1], k2="k2k8rb2"), 0), ("k2k8DFg", _df(_mk16(R1F[1], k2="k2k8rb2")), 0)]
for _b in (128, 256):
    AB[_b] += [("m1", _mk16(R1F[_b], "k1m1", "k2m1"), 0), ("a4both", _mk16(R1F[_b], "k1a4m1", "k2a4m1"), 0),
               ("r1a4", _mk16(R1F[_b], "k1r1a4", "k2r1a4"), 0), ("k1r1a4", _mk16(R1F[_b], "k1r1a4"), 0),
               ("a4bothDFg", _df(_mk16(R1F[_b], "k1a4m1", "k2a4m1")), 0),
               ("r1a4DFg", _df(_mk16(R1F[_b], "k1r1a4", "k2r1a4")), 0)]
for _n, _b in NEAR.items():
    AB[_n] = [("R1", R1F[_b], 0), ("DFg", _df(R1F[_b]), 0), ("DFd", _df(R1F[_b], _DFD), 0)]
AB[192] += [("a4both", _mk16(R1F[256], "k1a4m1", "k2a4m1"), 0), ("a4bothDFg", _df(_mk16(R1F[256], "k1a4m1", "k2a4m1")), 0)]
AB_BUCKETS = (256, 128, 1, 16, 32, 8, 192, 384, 96, 48, 24, 12, 4, 600)
_PRC, _PRW = 131072, 196608   # compute only / weights only (no x loads, no dequant/MMA)


def _pk(k, add):
    return k[:4] + (k[4] + add,) + k[5:]


PROBES = {}
for _b in (256, 128):
    PROBES[_b] = []
    for _k, _c, _g in ((R1F[_b][0], R1F[_b][1], 1), (R1F[_b][2], R1F[_b][3], 0), (_K["k1m1"], 1, 1), (_K["k1a4m1"], 1, 1),
                       (_K["k1r1a4"], 2, 1), (_K["k2a4m1"], 1, 0), (_K["k2r1a4"], 2, 0)):
        if _b == 128 and _k in (_K["k2a4m1"], _K["k1m1"]):
            continue
        PROBES[_b].append((_g, _k, _c, _pk(_k, _PRC), "comp"))
        if _b == 256 and _k in (R1F[_b][0], _K["k1a4m1"], _K["k1r1a4"]):
            PROBES[_b].append((_g, _k, _c, _pk(_k, _PRW), "wonly"))

PROBES[16] = [(1, R1F[16][0], R1F[16][1], _pk(R1F[16][0], _PRW), "wonly"), (0, R1F[16][2], R1F[16][3], _pk(R1F[16][2], _PRW), "wonly")]
LABSTREAM_BS = (16, 256)   # rider U: flat read of the touched experts' packed codes (r15 lab_stream) vs the wonly probes

DEFAULTS = {b: _df(R1F[b], _DFD) for b in R1F}   # timed = R1 + DFd (deferred per-warp release) everywhere
BUCKETS = tuple(sorted(DEFAULTS))
_k1, _k2 = {(8, 4, 1, 1, 1, 3, 0)}, {(8, 4, 1, 1, 1 + 256 * XLD2, 3, 0)}   # + fallback3
for _e in list(DEFAULTS.values()) + [x[1] for l in AB.values() for x in l]:
    for _k, _dst in ((_e[0], _k1), (_e[2], _k2)):
        nw, ks, rb, nt8, dss, ad, minb = _k
        _dst.add((nw, ks, rb, nt8, dss, minb, ad))
for _b in PROBES:
    for _g, _k, _c, _kp, _tag in PROBES[_b]:
        for _kk in (_k, _kp):
            nw, ks, rb, nt8, dss, ad, minb = _kk
            (_k1 if _g else _k2).add((nw, ks, rb, nt8, dss, minb, ad))
_K1_SHAPES, _K2_SHAPES = tuple(sorted(_k1)), tuple(sorted(_k2))
VARIANTS = []
for _gated, _shapes in ((1, _K1_SHAPES), (0, _K2_SHAPES)):
    for _nw, _ks, _rb, _nt8, _dss, _minb, _ad in _shapes:
        VARIANTS.append((_nw, _ks, _rb, _nt8, _dss, _gated, _minb, 0, _ad))
    VARIANTS.append((8, 2, 1, 2, 2 + (0 if _gated else 256 * XLD2), _gated, 2, 1, 0))   # generic-scale fallback variant


def _tune(state, weights):
    t0 = time.time()
    dev = weights["w13"].device
    rdy = _rdy_of(state)
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    tiny = torch.zeros(1, device=dev)
    lines = _PL()
    lines.append(f"[cal] empty={_graph_time(lambda: tiny.add_(1), flush):.2f}")
    table = dict(state["table"])

    def ch_of(e, pf2):
        k1, c1, k2, c2, pdl = e
        v1 = _vid(*k1[:5], 1, 0, k1[5], k1[6])
        v2 = _vid(*k2[:5], 0, 0, k2[5], k2[6])
        kn = list(KNOBS0)
        kn[3] = pf2
        return (v1, c1, v2, c2, pdl) + tuple(kn)

    for bs in AB_BUCKETS:
        if time.time() - t0 > TUNE_BUDGET_S:
            lines.append(f"[tune] budget hit before bs{bs}")
            break
        datas = [_synth(bs, s * 1000 + bs, "normal", dev) for s in TUNE_SEEDS]
        nexp = []
        for d in datas:
            ids = d["topk_ids"]
            nexp.append(int(ids[(ids >= 0) & (ids < 32)].unique().numel()))
        names = [x[0] for x in AB[bs]]
        chs = {}
        for n, e, pf2 in AB[bs]:
            try:
                chs[n] = ch_of(e, pf2)
            except KeyError:
                continue
        names = [n for n in names if n in chs and _smem_ok(chs[n][0], bs) and _smem_ok(chs[n][2], bs)]
        # output equality vs the first entry (DF races would show here), eager, every data
        md = 0.0
        for d in datas:
            ref = _fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, chs[names[0]], 0, 32).float()
            for n in names[1:]:
                got = _fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, chs[n], 0, 32).float()
                md = max(md, _rel(got, ref))
        torch.cuda.synchronize()
        lines.append(f"bs{bs} eq max rel diff vs {names[0]} = {md:.2e} rdy_after={int(rdy.abs().sum())}")
        inter = torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=dev)
        yb = torch.empty((bs * 8, HD), dtype=torch.float32, device=dev)
        c0 = chs[names[0]]
        _gemm1(state, c0[0], _grid(c0[0], bs, c0[1]), datas[0]["topk_ids"], datas[0]["hidden_states"], inter, 0, 32, False, 0, 0, 0, 0, 0, 0)
        torch.cuda.synchronize()
        rdy[:32].fill_(1 << 30)   # K-alone: K1 releases into a high value, K2 polls pass at once (pure poll cost)
        rdy[32:].zero_()
        dqr = rdy[32:] if rdy.numel() > 32 else None   # DQ build: the K2 queue counter is reset in every K2-alone graph
        kal = {}
        for rnd in range(2 * AB_ROUNDS):
            for n in (names if rnd % 2 == 0 else names[::-1]):
                c = chs[n]
                df = _dfl(c[4])
                for d in datas:
                    t1 = _graph_time(lambda: _gemm1(state, c[0], _grid(c[0], bs, c[1]), d["topk_ids"], d["hidden_states"], inter, 0, 32, False, 0, 0, 0, 0, 0, 0, dflow=df, dfl=_dff(c[4])), flush, reps=9)
                    t2 = _graph_time(lambda: (dqr.zero_() if dqr is not None else None, _gemm2(state, c[2], _grid(c[2], bs, c[3]), d["topk_ids"], inter, yb, 0, 32, False, 0, 0, 0, 0, dflow=df, v1=c[0])), flush, reps=9)
                    kal.setdefault((n, 1), []).append(t1)
                    kal.setdefault((n, 2), []).append(t2)
        torch.cuda.synchronize()
        rdy.zero_()
        for kk in (1, 2):
            b0 = kal[(names[0], kk)]
            lines.append(f"bs{bs} K{kk} alone " + " | ".join(
                f"{n}={statistics.mean(kal[(n, kk)]):.2f} d={statistics.mean(x - y for x, y in zip(kal[(n, kk)], b0)):+.2f}" for n in names))
        del inter, yb
        full = {}
        for rnd in range(2 * AB_ROUNDS):
            for n in (names if rnd % 2 == 0 else names[::-1]):
                c = chs[n]
                for d in datas:
                    t = _graph_time(lambda: _fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, c, 0, 32),
                                    flush, reps=11)
                    full.setdefault(n, []).append(t)
        torch.cuda.synchronize()
        base = full[names[0]]
        lines.append(f"bs{bs} experts={nexp} FULL " + " | ".join(
            f"{n}={statistics.mean(full[n]):.2f} d={statistics.mean(x - y for x, y in zip(full[n], base)):+.2f}"
            f" med_d={statistics.median(x - y for x, y in zip(full[n], base)):+.2f}" for n in names)
            + f" rdy_after={int(rdy.abs().sum())}")
        best = min(names, key=lambda n: statistics.mean(full[n]))
        lines.append(f"bs{bs} best={best} {_fmt_c(chs[best])} pdl={chs[best][4]}")
        if bs in PROBES:   # lab probe: K alone (no PDL, no DF), full kernel vs compute-only / weights-only
            inter = torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=dev)
            yb = torch.empty((bs * 8, HD), dtype=torch.float32, device=dev)
            for d in datas[:1]:
                _gemm1(state, c0[0], _grid(c0[0], bs, c0[1]), d["topk_ids"], d["hidden_states"], inter, 0, 32, False, 0, 0, 0, 0, 0, 0)
            torch.cuda.synchronize()
            for g, k, c, kp, tag in PROBES[bs]:
                if time.time() - t0 > TUNE_BUDGET_S:
                    lines.append(f"[tune] budget hit in bs{bs} probes")
                    break
                tt = {}
                for rnd in range(4):
                    for kk, nm in (((k, "full"), (kp, tag)) if rnd % 2 == 0 else ((kp, tag), (k, "full"))):
                        vi = _vid(*kk[:5], g, 0, kk[5], kk[6])
                        if not _smem_ok(vi, bs):
                            continue
                        for d in datas:
                            if g:
                                fn = lambda: _gemm1(state, vi, _grid(vi, bs, c), d["topk_ids"], d["hidden_states"], inter, 0, 32, False, 0, 0, 0, 0, 0, 0)
                            else:
                                fn = lambda: _gemm2(state, vi, _grid(vi, bs, c), d["topk_ids"], inter, yb, 0, 32, False, 0, 0, 0, 0)
                            tt.setdefault(nm, []).append(_graph_time(fn, flush, reps=9))
                if "full" not in tt or tag not in tt:
                    continue
                mbs = statistics.mean(nexp) * EXP_BYTES["w13" if g else "w2"] / 1e6
                lines.append(f"bs{bs} PROBE K{1 if g else 2} {_fmt_v(_vid(*k[:5], g, 0, k[5], k[6]))}c{c} {mbs:.0f}MB full={statistics.mean(tt['full']):.2f}"
                             f" {tag}={statistics.mean(tt[tag]):.2f}")
            del inter, yb
        if bs in LABSTREAM_BS and time.time() - t0 < TUNE_BUDGET_S:
            try:
                _lab_stream_lines(state, bs, datas, flush, lines)
            except Exception as e:  # noqa: BLE001
                lines.append(f"[lab] stream failed: {type(e).__name__}: {str(e)[:120]}")
        torch.cuda.synchronize()
    del flush
    rdy.zero_()
    torch.cuda.synchronize()
    print(f"[tune] done {time.time() - t0:.1f}s {torch.cuda.get_device_name()} torch {torch.__version__}", flush=True)
    return table


AB_ROUNDS = 4
TUNE = True
TUNE_KEEP_DEFAULTS = True
TUNE_BUDGET_S = 170.0
