
# ---- compile-only probe: RB4 / KS8 shapes for bs16/32 (register / spill check)
_T = {"k1rb4": (8, 2, 4, 1, 1 + _XS, 0, 2), "k1k4rb4": (8, 4, 4, 1, 1 + _XS, 0, 2), "k1k8rb2": (8, 8, 2, 1, 1 + _XS, 0, 2),
      "k2rb4": (8, 2, 4, 1, 1 + _XS + _CA + 16384, 0, 2), "k2k4rb4": (8, 4, 4, 1, 1 + _XS + _CA + 16384, 0, 2),
      "k2k8rb2": (8, 8, 2, 1, 1 + _XS + _CA + 16384, 0, 2), "k1rb4m1": (8, 2, 4, 1, 1 + _XS, 0, 1),
      "k2rb4m1": (8, 2, 4, 1, 1 + _XS + _CA + 16384, 0, 1), "k1rb2d2": (8, 2, 2, 1, 2 + _XS, 0, 2),
      "k2rb2d2": (8, 2, 2, 1, 2 + _XS + _CA + 16384, 0, 2), "k1rb2d2m1": (8, 2, 2, 1, 2 + _XS + 8192, 0, 1),
      "k2rb2x4m1": (8, 2, 2, 1, 2 + _X4 + _CA + 16384 + 8192, 0, 1)}
AB = {16: [("M", M[16], 0)] + [(n, _rep(M[16], k1=k, c1=k[6]) if n.startswith("k1") else _rep(M[16], k2=k, c2=k[6]), 0) for n, k in _T.items()]}
_k1, _k2 = set(), set()
for _l in AB.values():
    for _n, _e, _p in _l:
        for _k, _dst in ((_e[0], _k1), (_e[2], _k2)):
            nw, ks, rb, nt8, dss, ad, minb = _k
            _dst.add((nw, ks, rb, nt8, dss, minb, ad))
VARIANTS = []
for _gated, _shapes in ((1, sorted(_k1)), (0, sorted(_k2))):
    for _nw, _ks, _rb, _nt8, _dss, _minb, _ad in _shapes:
        VARIANTS.append((_nw, _ks, _rb, _nt8, _dss, _gated, _minb, 0, _ad))
