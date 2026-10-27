
# ---- local-only: 16-warp CTAs (NW 16): K2 KS2 x RBG8 (x per weight as KS1/RBG8, 2x finer waves at 1 CTA/SM),
# K1 KS2 x RBG8 (half M's x per weight) and KS4 x RBG4
_N16 = {
    "k2n16x4": (16, 2, 1, 1, 1 + _X4 + _CA + 16384, 0, 1),     # PW prologue, XD4, plain-ld inter
    "k2n16d2": (16, 2, 1, 1, 2 + _X4 + _CA + 16384 + 8192, 0, 1),
    "k2n16xs": (16, 2, 1, 1, 1 + _XS + _CA + 16384, 0, 1),
    "k1n16xs": (16, 2, 1, 1, 1 + _XS, 0, 1),
    "k1n16x2": (16, 2, 1, 1, 1 + _X2, 0, 1),
    "k1n16k4": (16, 4, 1, 1, 1 + _XS, 0, 1),
    "k1n16u2": (16, 2, 1, 1, 2 + _XS + 8192, 0, 1),
}
AB = {}
for _b in (16, 32, 8, 1, 128, 256):
    AB[_b] = [("M", M[_b], 0)]
    for _n, _k in _N16.items():
        if _n.startswith("k2"):
            AB[_b].append((_n, _rep(M[_b], k2=_k, c2=1), 0))
        else:
            AB[_b].append((_n, _rep(M[_b], k1=_k, c1=1), 0))
_k1, _k2 = set(_K1_SHAPES), set(_K2_SHAPES)
for _l in AB.values():
    for _n, _e, _p in _l:
        for _k, _dst in ((_e[0], _k1), (_e[2], _k2)):
            nw, ks, rb, nt8, dss, ad, minb = _k
            _dst.add((nw, ks, rb, nt8, dss, minb, ad))
_K1_SHAPES, _K2_SHAPES = tuple(sorted(_k1)), tuple(sorted(_k2))
VARIANTS = []
for _gated, _shapes in ((1, _K1_SHAPES), (0, _K2_SHAPES)):
    for _nw, _ks, _rb, _nt8, _dss, _minb, _ad in _shapes:
        VARIANTS.append((_nw, _ks, _rb, _nt8, _dss, _gated, _minb, 0, _ad))
    VARIANTS.append((8, 2, 1, 2, 2 + (0 if _gated else 256 * XLD2), _gated, 2, 1, 0))
TUNE = False
