# local test: F1 with dynamic task fetching on every K1/K2 (incl. KS 1/2/4/8, DSS 1/2, xs2, XD, adaptive)
FEATURES = {"PF": 0, "EVF": 0, "W2PF": 0, "XPF": 0, "FUSE": 0, "TIM": 0}
XLD2 = 2
_D = 8192
DEFAULTS = {
    1: ((8, 4, 1, 1, 2050 + _D, 0, 2), 2, (8, 4, 1, 1, 2561 + _D, 0, 3), 3, 1),
    8: ((8, 8, 1, 1, 1 + _D, 0, 3), 3, (8, 4, 1, 1, 2561 + _D, 0, 3), 3, 1),
    16: ((8, 2, 1, 1, 2050 + _D, 0, 2), 2, (8, 1, 1, 1, 642 + _D, 0, 2), 2, 1),
    32: ((8, 2, 1, 1, 65 + _D, 0, 3), 3, (8, 1, 1, 2, 2562 + _D, 1, 2), 2, 1),
    128: ((8, 2, 2, 2, 2049 + _D, 0, 2), 2, (8, 2, 2, 2, 2561 + _D, 0, 2), 2, 1),
    256: ((8, 2, 2, 2, 2049 + _D, 0, 2), 2, (8, 2, 2, 2, 2561, 0, 2), 2, 1),
    1024: ((8, 1, 2, 4, 1 + _D, 1, 1), 1, (8, 2, 2, 2, 513 + _D, 0, 2), 2, 1),
}
BUCKETS = tuple(sorted(DEFAULTS))
_k1, _k2 = {(8, 4, 1, 1, 1, 3, 0)}, {(8, 4, 1, 1, 1 + 512, 3, 0)}
for _b, _e in DEFAULTS.items():
    for _k, _dst in ((_e[0], _k1), (_e[2], _k2)):
        nw, ks, rb, nt8, dss, ad, minb = _k
        _dst.add((nw, ks, rb, nt8, dss, minb, ad))
_K1_SHAPES, _K2_SHAPES = tuple(sorted(_k1)), tuple(sorted(_k2))
VARIANTS = []
for _gated, _shapes in ((1, _K1_SHAPES), (0, _K2_SHAPES)):
    for _nw, _ks, _rb, _nt8, _dss, _minb, _ad in _shapes:
        VARIANTS.append((_nw, _ks, _rb, _nt8, _dss, _gated, _minb, 0, _ad))
    VARIANTS.append((8, 2, 1, 2, 2 + (0 if _gated else 512), _gated, 2, 1, 0))
TUNE = False
