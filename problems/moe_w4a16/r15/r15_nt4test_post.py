
# ---- compile-only probe: bs128/256 wide adaptive tiles with RB2 (dequant amortised over up to 32 tokens)
_T = {"k1a4m1": (8, 2, 2, 4, 1 + _XS, 1, 1), "k2a4m1": (8, 2, 2, 4, 1 + _XS + _CA + 16384, 1, 1),
      "k1a4m2": (8, 2, 2, 4, 1 + _XS, 1, 2), "k2a4m2": (8, 2, 2, 4, 1 + _XS + _CA + 16384, 1, 2),
      "k1n4m1": (8, 2, 2, 4, 1 + _XS, 0, 1), "k1r1a4": (8, 2, 1, 4, 1 + _XS, 1, 2), "k2r1a4": (8, 2, 1, 4, 1 + _XS + _CA + 16384, 1, 2),
      "k1k4rb2n2": (8, 4, 2, 2, 1 + _XS, 0, 2), "k2k4rb2n2": (8, 4, 2, 2, 1 + _XS + _CA + 16384, 0, 2)}
AB = {128: [("M", M[128], 0)] + [(n, _rep(M[128], k1=k, c1=k[6]) if n.startswith("k1") else _rep(M[128], k2=k, c2=k[6]), 0) for n, k in _T.items()]}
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
