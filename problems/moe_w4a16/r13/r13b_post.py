# ---- r13b lab (check file, information for the next round / rental). Timed = F2 with dynamic task fetching (dy) on
# every K1/K2 at bs1-256 (judge-routing test of dy). In prepare (printed only): per bucket F2 vs F2+dy, adaptive tile
# widths (a2/a4 with the shared x ring) at bs16-256, bs8 K2 one-stage rings; LAB tail (dy vs static end-time spread).
FEATURES = {"PF": 0, "EVF": 0, "W2PF": 0, "XPF": 0, "FUSE": 0, "TIM": 0}
KN_COARSE = ((0, 0, 0),)
KN_FINE = ((0, 0, 0),)
W2_OPTS = ((0, 0),)
XLD2 = 2
_D = 8192
F2 = {
    1: ((8, 4, 1, 1, 2049, 0, 3), 3, (8, 4, 1, 1, 641, 0, 2), 2, 1),
    8: ((8, 4, 1, 1, 2049, 0, 3), 3, (8, 4, 1, 1, 2561, 0, 3), 3, 1),
    16: ((8, 2, 1, 1, 2050, 0, 2), 2, (8, 1, 1, 1, 641, 0, 2), 2, 1),
    32: ((8, 2, 1, 2, 2050, 1, 2), 2, (8, 1, 1, 1, 641, 0, 2), 2, 1),
    128: ((8, 2, 2, 2, 2049, 0, 2), 2, (8, 2, 2, 2, 2561, 0, 2), 2, 1),
    256: ((8, 2, 2, 2, 2049, 0, 2), 2, (8, 2, 2, 2, 2561, 0, 2), 2, 1),
    512: ((8, 2, 2, 2, 146, 0, 2), 2, (8, 2, 2, 2, 658, 0, 2), 2, 1),
    1024: ((8, 1, 2, 4, 1, 1, 1), 1, (8, 2, 2, 2, 513, 0, 2), 2, 1),
}


def _dy(k):
    nw, ks, rb, nt8, dss, ad, mb = k
    return (nw, ks, rb, nt8, dss + _D, ad, mb)


EXTRA = {
    1: ([((8, 4, 1, 1, 2050, 0, 2), 2)], [((8, 4, 1, 1, 2561, 0, 3), 3)]),
    8: ([], [((8, 4, 1, 1, 641, 0, 2), 2), ((8, 4, 1, 1, 641, 0, 3), 3)]),
    16: ([((8, 2, 1, 2, 2050, 1, 2), 2)], [((8, 1, 1, 2, 641, 1, 2), 2)]),
    32: ([((8, 2, 1, 2, 2049, 1, 3), 3), ((8, 4, 1, 2, 2049, 1, 3), 3)], [((8, 1, 1, 2, 641, 1, 2), 2)]),
    128: ([((8, 1, 1, 4, 2049, 1, 2), 2), ((8, 2, 1, 2, 2050, 1, 2), 2), ((8, 2, 1, 4, 2049, 1, 2), 2)],
          [((8, 2, 1, 4, 2561, 1, 2), 2), ((8, 2, 1, 2, 2561, 1, 2), 2)]),
    256: ([((8, 1, 1, 4, 2049, 1, 2), 2), ((8, 2, 1, 4, 2049, 1, 2), 2)],
          [((8, 2, 1, 4, 2561, 1, 2), 2), ((8, 2, 1, 2, 2561, 1, 2), 2)]),
}
CANDS = {}
for _b, e in F2.items():
    if _b in EXTRA:
        CANDS[_b] = ([(e[0], e[1]), (_dy(e[0]), e[1])] + EXTRA[_b][0], [(e[2], e[3]), (_dy(e[2]), e[3])] + EXTRA[_b][1])
    else:
        CANDS[_b] = ([(e[0], e[1])], [(e[2], e[3])])
DEFAULTS = {b: ((_dy(e[0]), e[1], _dy(e[2]), e[3], 1) if b <= 256 else e) for b, e in F2.items()}
BUCKETS = tuple(sorted(DEFAULTS))
LAB_K2_FLAVORS = []
LAB_BIG = []
C3_TOP = {b: (list(CANDS[b][0]), list(CANDS[b][1])) for b in CANDS}
_k1, _k2 = {(8, 4, 1, 1, 1, 3, 0)}, {(8, 4, 1, 1, 1 + 256 * XLD2, 3, 0)}   # + fallback3
for _b, (_l1, _l2) in C3_TOP.items():
    for _l, _dst in ((_l1, _k1), (_l2, _k2)):
        for (nw, ks, rb, nt8, dss, ad, minb), _c in _l:
            _dst.add((nw, ks, rb, nt8, dss, minb, ad))
for _b, _e in DEFAULTS.items():
    for _k, _dst in ((_e[0], _k1), (_e[2], _k2)):
        nw, ks, rb, nt8, dss, ad, minb = _k
        _dst.add((nw, ks, rb, nt8, dss, minb, ad))
_K1_SHAPES, _K2_SHAPES = tuple(sorted(_k1)), tuple(sorted(_k2))
VARIANTS = []
for _gated, _shapes in ((1, _K1_SHAPES), (0, _K2_SHAPES)):
    for _nw, _ks, _rb, _nt8, _dss, _minb, _ad in _shapes:
        VARIANTS.append((_nw, _ks, _rb, _nt8, _dss, _gated, _minb, 0, _ad))
    VARIANTS.append((8, 2, 1, 2, 2 + (0 if _gated else 256 * XLD2), _gated, 2, 1, 0))   # generic-scale fallback variant
TUNE = True
TUNE_KEEP_DEFAULTS = True
