
# ---- r18c lab (round 11): L13 code layout (r18/l13_patches.py; dss + 134217728 per variant): the same NVFP4 code bits
# re-placed in each 32-bit word so the dequant to the bf16 MMA fragment takes 9 integer ops instead of 11 (2 IMAD.SHL +
# 2 SHF.L.W + 5 LOP3 vs 4 IMAD + 1 SHF + 6 LOP3); fragment values bit-identical (r18 check: 20000 random words, and the
# eq lines below). r18b: removing 2 FMA-pipe ops per q-word (HS probe) was worth 1.3-2.7% K-alone. Prepare builds an
# L13 copy of the local experts' codes (scales shared) before the A/B. Timed = FA (3rd FA sample).
_L13B = 134217728
POS13 = [[[0] * 4 for _ in range(2)] for _ in range(4)]
for _h in range(2):
    for _b in range(4):
        _t = _TGT[_b] + 16 * _h
        POS13[0][_h][_b] = _t - 2
        POS13[1][_h][_b] = _t - 6
        POS13[2][_h][_b] = (_t - 12) % 32
        POS13[3][_h][_b] = (_t - 8) % 32 if _b == 0 else _t
assert sorted(p for o in POS13 for h in o for p in h) == list(range(32))


def _isl13(vi):
    return (VARIANTS[vi][4] // _L13B) % 2 == 1


def _make_l13(state, weights):
    global POS
    if "w13_qn" in state:
        return
    old = POS
    POS = POS13
    try:
        out = _repack(weights, LOCAL0, NLOCAL)
    finally:
        POS = old
    state["w13_qn"], state["w2_qn"] = out["w13_q"], out["w2_q"]
    del out
    torch.cuda.synchronize()


def _st13(state):
    s = state.get("_st13")
    if s is None:
        s = dict(state)
        s["w13_q"], s["w2_q"] = state["w13_qn"], state["w2_qn"]
        state["_st13"] = s
    return s


_gemm1_r18b, _gemm2_r18b = _gemm1, _gemm2


def _gemm1(state, vi, *a, **k):
    _rdy_of(state)
    return _gemm1_r18b(_st13(state) if _isl13(vi) else state, vi, *a, **k)


def _gemm2(state, vi, *a, **k):
    _rdy_of(state)
    return _gemm2_r18b(_st13(state) if _isl13(vi) else state, vi, *a, **k)


_tune_r18b = _tune


def _tune(state, weights):
    _make_l13(state, weights)
    return _tune_r18b(state, weights)


def _l13(e):
    return (e[0][:4] + (e[0][4] + _L13B,) + e[0][5:], e[1], e[2][:4] + (e[2][4] + _L13B,) + e[2][5:], e[3], e[4])


AB = {}
for _b, _src in ((16, 16), (32, 32), (8, 8), (1, 1), (128, 128), (256, 256), (12, 16), (24, 32), (48, 32), (4, 4),
                 (96, 128), (192, 256), (512, 512), (1024, 1024)):
    AB[_b] = [("FA", FA_DEF[_src], 0), ("L13", _l13(FA_DEF[_src]), 0)]
AB_BUCKETS = (16, 32, 8, 1, 128, 256, 12, 24, 48, 4, 96, 192, 512, 1024)
PROBES = {}
DEFAULTS = dict(FA_DEF)
BUCKETS = tuple(sorted(DEFAULTS))
AB_ROUNDS = 3
TUNE_SEEDS = (11, 22, 33, 44, 55, 66, 77)
TUNE_BUDGET_S = 150.0
_k1, _k2 = {(8, 4, 1, 1, 1, 3, 0)}, {(8, 4, 1, 1, 1 + 256 * XLD2, 3, 0)}   # + fallback3
for _e in list(DEFAULTS.values()) + [x[1] for l in AB.values() for x in l]:
    for _k, _dst in ((_e[0], _k1), (_e[2], _k2)):
        nw, ks, rb, nt8, dss, ad, minb = _k
        _dst.add((nw, ks, rb, nt8, dss, minb, ad))
_K1_SHAPES, _K2_SHAPES = tuple(sorted(_k1)), tuple(sorted(_k2))
VARIANTS = []
for _gated, _shapes in ((1, _K1_SHAPES), (0, _K2_SHAPES)):
    for _nw, _ks, _rb, _nt8, _dss, _minb, _ad in _shapes:
        VARIANTS.append((_nw, _ks, _rb, _nt8, _dss, _gated, _minb, 0, _ad))
    VARIANTS.append((8, 2, 1, 2, 2 + (0 if _gated else 256 * XLD2), _gated, 2, 1, 0))   # generic-scale fallback variant
