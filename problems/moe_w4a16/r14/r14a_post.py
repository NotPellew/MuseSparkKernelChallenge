# ---- r14a lab (check file). r14 build = r11 + U2 (register weight ring unrolled 2x per stage: no ring MOVs at the
# loop edge) + PW (K2 prologue weight loads as weak ld.global so ptxas keeps them above griddepcontrol.wait).
# Timed DEFAULTS = F3 table with U2 on every register-ring K1/K2 and PW on every register-ring K2.
# In prepare (printed only): paired, order-alternated FULL A/B per bucket {F3, U2, PW, U2+PW}, plus K1/K2 alone.
FEATURES = {"PF": 0, "EVF": 0, "W2PF": 0, "XPF": 0, "FUSE": 0, "TIM": 0}
KN_COARSE = ((0, 0, 0),)
KN_FINE = ((0, 0, 0),)
W2_OPTS = ((0, 0),)
XLD2 = 2
_U2, _PW = 8192, 16384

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


def _with(k, add):
    return k if not _isreg(k) else k[:4] + (k[4] + add,) + k[5:]


def _ent(e, a1, a2):
    return (_with(e[0], a1), e[1], _with(e[2], a2), e[3], e[4])


AB = {b: {"F3": F3[b], "U2": _ent(F3[b], _U2, _U2), "PW": _ent(F3[b], 0, _PW), "U2PW": _ent(F3[b], _U2, _U2 + _PW)}
      for b in F3}
DEFAULTS = {b: AB[b]["U2PW"] for b in F3}
BUCKETS = tuple(sorted(DEFAULTS))
C3_TOP = {b: ([], []) for b in BUCKETS}
_k1, _k2 = {(8, 4, 1, 1, 1, 3, 0)}, {(8, 4, 1, 1, 1 + 256 * XLD2, 3, 0)}   # + fallback3
for _b in AB:
    for _e in AB[_b].values():
        for _k, _dst in ((_e[0], _k1), (_e[2], _k2)):
            nw, ks, rb, nt8, dss, ad, minb = _k
            _dst.add((nw, ks, rb, nt8, dss, minb, ad))
_K1_SHAPES, _K2_SHAPES = tuple(sorted(_k1)), tuple(sorted(_k2))
VARIANTS = []
for _gated, _shapes in ((1, _K1_SHAPES), (0, _K2_SHAPES)):
    for _nw, _ks, _rb, _nt8, _dss, _minb, _ad in _shapes:
        VARIANTS.append((_nw, _ks, _rb, _nt8, _dss, _gated, _minb, 0, _ad))
    VARIANTS.append((8, 2, 1, 2, 2 + (0 if _gated else 256 * XLD2), _gated, 2, 1, 0))   # generic-scale fallback variant

_fmt_v_r11 = _fmt_v


def _fmt_v(i):
    dss = VARIANTS[i][4]
    return _fmt_v_r11(i) + ("u2" if (dss // 8192) % 2 else "") + ("pw" if (dss // 16384) % 2 else "")


AB_BUCKETS = (16, 32, 1, 8, 128, 256)
AB_ROUNDS = 3


def _tune(state, weights):
    t0 = time.time()
    dev = weights["w13"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    tiny = torch.zeros(1, device=dev)
    lines = [f"[cal] empty={_graph_time(lambda: tiny.add_(1), flush):.2f}"]
    table = dict(state["table"])

    def ch_of(e):
        k1, c1, k2, c2, pdl = e
        v1 = _vid(*k1[:5], 1, 0, k1[5], k1[6])
        v2 = _vid(*k2[:5], 0, 0, k2[5], k2[6])
        return (v1, c1, v2, c2, pdl) + KNOBS0

    for bs in AB_BUCKETS:
        if time.time() - t0 > TUNE_BUDGET_S:
            lines.append(f"[tune] budget hit before bs{bs}")
            break
        datas = [_synth(bs, s * 1000 + bs, "normal", dev) for s in TUNE_SEEDS]
        nexp = []
        for d in datas:
            ids = d["topk_ids"]
            nexp.append(int(ids[(ids >= 0) & (ids < 32)].unique().numel()))
        bufs = [(torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=dev),
                 torch.empty((bs * 8, HD), dtype=torch.float32, device=dev)) for _ in datas]
        names = list(AB[bs])
        chs = {n: ch_of(AB[bs][n]) for n in names}
        # K alone (no PDL): K1 F3 vs U2, K2 F3 vs U2 (inter from a K1 run)
        for d, b in zip(datas, bufs):
            c = chs["F3"]
            _gemm1(state, c[0], _grid(c[0], bs, c[1]), d["topk_ids"], d["hidden_states"], b[0], 0, 32, False, 0, 0, 0, 0, 0, 0)
        torch.cuda.synchronize()
        kal = {}
        for rnd in range(AB_ROUNDS):
            for n in (names if rnd % 2 == 0 else names[::-1]):
                if n not in ("F3", "U2"):
                    continue
                c = chs[n]
                for i, (d, b) in enumerate(zip(datas, bufs)):
                    t1 = _graph_time(lambda: _gemm1(state, c[0], _grid(c[0], bs, c[1]), d["topk_ids"], d["hidden_states"],
                                                    b[0], 0, 32, False, 0, 0, 0, 0, 0, 0), flush, reps=9)
                    t2 = _graph_time(lambda: _gemm2(state, c[2], _grid(c[2], bs, c[3]), d["topk_ids"], b[0], b[1], 0, 32,
                                                    False, 0, 0, 0, 0), flush, reps=9)
                    kal.setdefault((n, "K1"), []).append(t1)
                    kal.setdefault((n, "K2"), []).append(t2)
        for kn in ("K1", "K2"):
            a, u = kal[("F3", kn)], kal[("U2", kn)]
            lines.append(f"bs{bs} {kn} alone F3={statistics.mean(a):.2f} U2={statistics.mean(u):.2f} "
                         f"d={statistics.mean(x - y for x, y in zip(u, a)):+.2f} ({_fmt_v(chs['F3'][0 if kn == 'K1' else 2])}"
                         f" -> {_fmt_v(chs['U2'][0 if kn == 'K1' else 2])})")
        full = {}
        for rnd in range(2 * AB_ROUNDS):
            for n in (names if rnd % 2 == 0 else names[::-1]):
                c = chs[n]
                for i, d in enumerate(datas):
                    t = _graph_time(lambda: _fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, c, 0, 32),
                                    flush, reps=11)
                    full.setdefault(n, []).append(t)
        base = full["F3"]
        lines.append(f"bs{bs} experts={nexp} FULL " + " | ".join(
            f"{n}={statistics.mean(full[n]):.2f} d={statistics.mean(x - y for x, y in zip(full[n], base)):+.2f}"
            f" med_d={statistics.median(x - y for x, y in zip(full[n], base)):+.2f}" for n in names))
        best = min(names, key=lambda n: statistics.mean(full[n]))
        lines.append(f"bs{bs} best={best} {_fmt_c(chs[best])}")
        del bufs
        torch.cuda.synchronize()
    del flush
    print(f"[tune] {time.time() - t0:.1f}s {torch.cuda.get_device_name()} torch {torch.__version__}", flush=True)
    print("\n".join(lines), flush=True)
    return table


TUNE = True
TUNE_KEEP_DEFAULTS = True
TUNE_BUDGET_S = 200.0
