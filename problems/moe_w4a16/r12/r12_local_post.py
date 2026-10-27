# local test build: stream-K K2 (sk) on every bucket incl. x ring / XD / cp.async S4 shapes
FEATURES = {"PF": 0, "EVF": 0, "W2PF": 0, "XPF": 0, "FUSE": 0, "TIM": 0}
XLD2 = 2
_CA, _X2, _X3, _SK = 512, 2048, 3072, 4096
DEFAULTS = {
    1: ((8, 4, 1, 1, 2 + _X3, 0, 2), 2, (8, 4, 1, 1, 1 + _CA + _X2 + _SK, 0, 3), 3, 1),
    8: ((8, 4, 1, 1, 1 + _X3, 0, 3), 3, (8, 4, 1, 1, 1 + 64 + _CA + _SK, 0, 3), 3, 1),
    16: ((8, 4, 1, 1, 1 + _X3, 0, 3), 3, (8, 1, 1, 1, 1 + _CA + _X2 + _SK, 0, 3), 3, 1),
    32: ((8, 2, 1, 1, 1 + _X3, 0, 3), 3, (8, 2, 1, 1, 1 + _CA + 1024 + _SK, 0, 3), 3, 1),
    128: ((8, 2, 2, 2, 146, 0, 2), 2, (8, 2, 1, 1, 20 + _CA + _SK, 0, 2), 2, 1),
    256: ((8, 2, 2, 2, 146, 0, 2), 2, (8, 2, 2, 2, 1 + _CA + _X2 + _SK, 0, 2), 2, 1),
    1024: ((8, 1, 2, 4, 1, 1, 1), 1, (8, 2, 2, 2, 1 + _CA + _SK, 0, 2), 2, 1),
}
BUCKETS = tuple(sorted(DEFAULTS))
_k1, _k2 = {(8, 4, 1, 1, 1, 3, 0)}, {(8, 4, 1, 1, 1 + _CA, 3, 0)}
for _b, _e in DEFAULTS.items():
    for _k, _dst in ((_e[0], _k1), (_e[2], _k2)):
        nw, ks, rb, nt8, dss, ad, minb = _k
        _dst.add((nw, ks, rb, nt8, dss, minb, ad))
_K1_SHAPES, _K2_SHAPES = tuple(sorted(_k1)), tuple(sorted(_k2))
VARIANTS = []
for _gated, _shapes in ((1, _K1_SHAPES), (0, _K2_SHAPES)):
    for _nw, _ks, _rb, _nt8, _dss, _minb, _ad in _shapes:
        VARIANTS.append((_nw, _ks, _rb, _nt8, _dss, _gated, _minb, 0, _ad))
    VARIANTS.append((8, 2, 1, 2, 2 + (0 if _gated else _CA), _gated, 2, 1, 0))
TUNE = False
