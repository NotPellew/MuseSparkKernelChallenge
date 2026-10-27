# ---- r15a lab = r14f lab (BK per-warp TMA ring A/B + loads-only probes) with incremental printing.
# ---- r14f lab (BK: TMA cp.async.bulk weight ring, mbarrier per stage; rental / next round). Derived from r14e (CX: cp.async weight ring + shared x ring, one commit group per super-step); derived from r14d lab (check file). r14 build. Timed = M (C2 1.699x). In prepare: cp.async (CPA) weight rings (real prefetch
# depth S via wait_group, vs the register ring whose stages share one SASS scoreboard) at bs16/32/8: K1/K2 alone + FULL,
# and loads-only probes reg vs CPA s4/s8. (r14c header follows)
# In prepare: FULL + K1/K2-alone A/B of the weight layout: M2 vs IL (row-block-interleaved codes/scales) vs IL2 (codes and
# scales of a group's super-step in one 18 KB block) vs IL2 on K1 only; loads-only probes base vs IL2 at bs16/256.
# (r14b header follows) In prepare (printed only): paired,
# order-alternated FULL A/B per bucket of M vs M + LH (.L2::256B weight loads) vs M + PL2 (K2 bulk-prefetches n more super-steps of its first task into
# L2 before the PDL wait; a.pfd) vs deeper (d2) register rings now that U2 removed their MOV overhead.
FEATURES = {"PF": 0, "EVF": 0, "W2PF": 0, "XPF": 0, "FUSE": 0, "TIM": 0}
KN_COARSE = ((0, 0, 0),)
KN_FINE = ((0, 0, 0),)
W2_OPTS = ((0, 0),)
XLD2 = 2
_U2, _PW, _LH, _IL, _IL2 = 8192, 16384, 32768, 262144, 524288

F3 = {
    1: ((8, 4, 1, 1, 2050, 0, 2), 2, (8, 4, 1, 1, 2561, 0, 3), 3, 1),
    8: ((8, 4, 1, 1, 2049, 0, 3), 3, (8, 4, 1, 1, 2561, 0, 3), 3, 1),
    16: ((8, 2, 1, 1, 2050, 0, 2), 2, (8, 1, 1, 1, 641, 0, 2), 2, 1),
    32: ((8, 2, 1, 1, 65, 0, 3), 3, (8, 1, 1, 1, 642, 0, 2), 2, 1),
    128: ((8, 2, 2, 2, 2049, 0, 2), 2, (8, 2, 2, 2, 2561, 0, 2), 2, 1),
    256: ((8, 2, 2, 2, 2049, 0, 2), 2, (8, 2, 2, 2, 2561, 0, 2), 2, 1),
    512: ((8, 2, 2, 2, 146, 0, 2), 2, (8, 2, 2, 2, 658, 0, 2), 2, 1),
    1024: ((8, 1, 2, 4, 1, 1, 1), 1, (8, 2, 2, 2, 513, 0, 2), 2, 1),
}


def _isreg(k):
    return k[4] % 64 < 16


def _with(k, add, dss=None):
    if not _isreg(k):
        return k
    d = k[4] if dss is None else k[4] - k[4] % 64 + dss
    return k[:4] + (d + add,) + k[5:]


def _ent(e, a1, a2, d1=None, d2=None, c1=None, c2=None, m1=None, m2=None):
    k1, k2 = _with(e[0], a1, d1), _with(e[2], a2, d2)
    if m1:
        k1 = k1[:6] + (m1,)
    if m2:
        k2 = k2[:6] + (m2,)
    return (k1, c1 or e[1], k2, c2 or e[3], e[4])


# M: C1 (4f7226a6f4204b68) per-kernel winners: PW on every register-ring K2, U2 only on the d2 kernels (bs16 K1, bs32 K2)
M = {b: _ent(F3[b], 0, _PW) for b in F3}
M[16] = _ent(F3[16], _U2, _PW)
M[32] = _ent(F3[32], 0, _U2 + _PW)
M[1024] = F3[1024]


def _plus(e, a1, a2):
    return (_with(e[0], a1), e[1], _with(e[2], a2), e[3], e[4])


# M2 = M + C2 winners: bs16 K2 d2+U2+PW, bs32 K2 RB=2 (+PW)
M2 = dict(M)
M2[16] = (M[16][0], M[16][1], (8, 1, 1, 1, 642 + _U2 + _PW, 0, 2), 2, 1)
M2[32] = (M[32][0], M[32][1], (8, 1, 2, 1, 641 + _PW, 0, 2), 2, 1)
B = M2
ILB = {b: (M if b == 32 else M2)[b] for b in M2}   # IL needs RBG*RB <= 8: bs32 IL entries use M's K2 (642)
B = M   # timed = M (C2 1.699x)
_X2, _X4, _CA = 64, 128, 512


def _rep(e, k1=None, c1=None, k2=None, c2=None):
    return (k1 or e[0], c1 or e[1], k2 or e[2], c2 or e[3], 1)


_XS, _BK = 2048, 1048576
BKK1 = [("bk1s4xs", (8, 2, 1, 1, 20 + _XS + _BK, 0, 2), 2), ("bk1s8xs", (8, 2, 1, 1, 24 + _XS + _BK, 0, 1), 1),
        ("bk1s4x4", (8, 2, 1, 1, 20 + _X4 + _BK, 0, 2), 2), ("bkk1s4xs", (8, 1, 1, 1, 20 + _XS + _BK, 0, 2), 2)]
BKK2 = [("bk2s4xs", (8, 1, 1, 1, 20 + _XS + _CA + _BK, 0, 2), 2), ("bk2s4x4", (8, 1, 1, 1, 20 + _X4 + _CA + _BK, 0, 2), 2),
        ("bk2s8xs", (8, 1, 1, 1, 24 + _XS + _CA + _BK, 0, 2), 1)]
AB = {b: [("M", M[b], 0)] + [(n, _rep(M[b], k1=k, c1=c), 0) for n, k, c in BKK1]
         + [(n, _rep(M[b], k2=k, c2=c), 0) for n, k, c in BKK2]
         + [("bkboth", _rep(M[b], k1=BKK1[0][1], c1=2, k2=BKK2[0][1], c2=2), 0)] for b in (16, 32)}
BK8 = ((8, 4, 1, 1, 18 + _XS + _BK, 0, 2), (8, 4, 1, 1, 18 + _XS + _CA + _BK, 0, 2))
for _b in (1, 8):
    AB[_b] = [("M", M[_b], 0), ("bkk1", _rep(M[_b], k1=BK8[0], c1=2), 0), ("bkk2", _rep(M[_b], k2=BK8[1], c2=2), 0),
              ("bkboth", _rep(M[_b], k1=BK8[0], c1=2, k2=BK8[1], c2=2), 0)]
BKB = ((8, 2, 2, 2, 18 + _XS + _BK, 0, 2), (8, 2, 2, 2, 18 + _XS + _CA + _BK, 0, 2))
for _b in (128, 256):
    AB[_b] = [("M", M[_b], 0), ("bkk1", _rep(M[_b], k1=BKB[0], c1=2), 0), ("bkk2", _rep(M[_b], k2=BKB[1], c2=2), 0),
              ("bkboth", _rep(M[_b], k1=BKB[0], c1=2, k2=BKB[1], c2=2), 0)]
_PR1, _PR2 = 65536, 131072
PROBE_BUCKETS = (16, 32, 256)


def _pr(k):
    return k[:4] + (k[4] + _PR1,) + k[5:]


PROBES = {b: [(1, M[b][0], M[b][1], _pr(M[b][0]), "loads"), (0, M[b][2], M[b][3], _pr(M[b][2]), "loads"),
              (1, BKK1[0][1], 2, _pr(BKK1[0][1]), "loads"), (0, BKK2[0][1], 2, _pr(BKK2[0][1]), "loads"),
              (1, BKK1[1][1], 1, _pr(BKK1[1][1]), "loads")] for b in (16, 32)}
PROBES[256] = [(1, M[256][0], M[256][1], _pr(M[256][0]), "loads"), (1, BKB[0], 2, _pr(BKB[0]), "loads")]
AB_BUCKETS = (16, 32, 8, 1, 128, 256)
DEFAULTS = dict(B)
BUCKETS = tuple(sorted(DEFAULTS))
C3_TOP = {b: ([], []) for b in BUCKETS}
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

_fmt_v_r11 = _fmt_v


def _fmt_v(i):
    dss = VARIANTS[i][4]
    return (_fmt_v_r11(i) + ("u2" if (dss // 8192) % 2 else "") + ("pw" if (dss // 16384) % 2 else "")
            + ("lh" if (dss // 32768) % 2 else "") + ("il" if (dss // 262144) % 2 else "") + ("il2" if (dss // 524288) % 2 else "") + {1: "PRload", 2: "PRcomp"}.get((dss // 65536) % 4, ""))


AB_ROUNDS = 4


class _PL(list):   # r15: every result line printed as soon as it exists (a crash later keeps it)
    def append(self, x):
        print(x, flush=True)
        super().append(x)


def _tune(state, weights):
    t0 = time.time()
    dev = weights["w13"].device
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
        kn[3] = pf2   # pf2 -> a.pfd of K2 = PL2 super-steps (MOE_PF compiled out)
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
        inter = torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=dev)
        yb = torch.empty((bs * 8, HD), dtype=torch.float32, device=dev)
        c0 = chs[names[0]]
        _gemm1(state, c0[0], _grid(c0[0], bs, c0[1]), datas[0]["topk_ids"], datas[0]["hidden_states"], inter, 0, 32, False, 0, 0, 0, 0, 0, 0)
        torch.cuda.synchronize()
        kal = {}
        for rnd in range(2 * AB_ROUNDS):
            for n in (names if rnd % 2 == 0 else names[::-1]):
                c = chs[n]
                for d in datas:
                    t1 = _graph_time(lambda: _gemm1(state, c[0], _grid(c[0], bs, c[1]), d["topk_ids"], d["hidden_states"], inter, 0, 32, False, 0, 0, 0, 0, 0, 0), flush, reps=9)
                    t2 = _graph_time(lambda: _gemm2(state, c[2], _grid(c[2], bs, c[3]), d["topk_ids"], inter, yb, 0, 32, False, 0, 0, 0, 0), flush, reps=9)
                    kal.setdefault((n, 1), []).append(t1)
                    kal.setdefault((n, 2), []).append(t2)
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
        base = full[names[0]]
        lines.append(f"bs{bs} experts={nexp} FULL " + " | ".join(
            f"{n}={statistics.mean(full[n]):.2f} d={statistics.mean(x - y for x, y in zip(full[n], base)):+.2f}"
            f" med_d={statistics.median(x - y for x, y in zip(full[n], base)):+.2f}" for n in names))
        best = min(names, key=lambda n: statistics.mean(full[n]))
        lines.append(f"bs{bs} best={best} {_fmt_c(chs[best])} pf2={chs[best][8]}")
        if bs in PROBES:   # lab probe: K alone (no PDL), full kernel vs loads-only vs compute-only
            inter = torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=dev)
            yb = torch.empty((bs * 8, HD), dtype=torch.float32, device=dev)
            c0 = chs[names[0]]
            for d in datas[:1]:
                _gemm1(state, c0[0], _grid(c0[0], bs, c0[1]), d["topk_ids"], d["hidden_states"], inter, 0, 32, False, 0, 0, 0, 0, 0, 0)
            torch.cuda.synchronize()
            for g, k, c, kp, tag in PROBES[bs]:
                tt = {}
                for rnd in range(4):
                    for kk, nm in (((k, "full"), (kp, tag)) if rnd % 2 == 0 else ((kp, tag), (k, "full"))):
                        vi = _vid(*kk[:5], g, 0, kk[5], kk[6])
                        for d in datas:
                            if g:
                                fn = lambda: _gemm1(state, vi, _grid(vi, bs, c), d["topk_ids"], d["hidden_states"], inter, 0, 32, False, 0, 0, 0, 0, 0, 0)
                            else:
                                fn = lambda: _gemm2(state, vi, _grid(vi, bs, c), d["topk_ids"], inter, yb, 0, 32, False, 0, 0, 0, 0)
                            tt.setdefault(nm, []).append(_graph_time(fn, flush, reps=9))
                mbs = statistics.mean(nexp) * EXP_BYTES["w13" if g else "w2"] / 1e6
                lines.append(f"bs{bs} PROBE K{1 if g else 2} {_fmt_v(_vid(*k[:5], g, 0, k[5], k[6]))} {mbs:.0f}MB full={statistics.mean(tt['full']):.2f}"
                             f" {tag}={statistics.mean(tt[tag]):.2f}")
            del inter, yb
        torch.cuda.synchronize()
    del flush
    print(f"[tune] done {time.time() - t0:.1f}s {torch.cuda.get_device_name()} torch {torch.__version__}", flush=True)
    return table


TUNE = True
TUNE_KEEP_DEFAULTS = True
TUNE_BUDGET_S = 200.0
