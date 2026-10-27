
# ---- local-only extra PT entries (sm_120 has 99 KB smem): odd ring depths (u % DSS with DSS not dividing NSS),
# KS=4 (bs1/8 shape) and RB=2 NT8=2 (bs128/256 shape) code paths at shallow depth
_LX = {16: [("pk1s3xs", _rep(M[16], k1=_pk(8, 2, 1, 1, 3, _XS, 2), c1=2), 0),
            ("pk2s5x4", _rep(M[16], k2=_pk(8, 1, 1, 1, 5, _X4 + _CA, 1), c2=1), 0),
            ("pk2s3xs", _rep(M[16], k2=_pk(8, 1, 1, 1, 3, _XS + _CA, 2), c2=2), 0)],
       8: [("pk4s2", _rep(M[8], k1=_pk(8, 4, 1, 1, 2, _XS, 2), c1=2, k2=_pk(8, 4, 1, 1, 2, _XS + _CA, 2), c2=2), 0),
           ("pk4s3x4", _rep(M[8], k1=_pk(8, 4, 1, 1, 3, _X4, 2), c1=2, k2=_pk(8, 4, 1, 1, 3, _X4 + _CA, 2), c2=2), 0)],
       32: [("pk2s5xsbo", _bo(_rep(M[32], k1=_pk(8, 2, 1, 1, 3, _XS, 2), c1=2, k2=_pk(8, 1, 1, 1, 5, _X4 + _CA, 1), c2=1)), 0)],
       1: [("pk4s2", _rep(M[1], k1=_pk(8, 4, 1, 1, 2, _XS, 2), c1=2, k2=_pk(8, 4, 1, 1, 2, _XS + _CA, 2), c2=2), 0)],
       128: [("pkr2s1bo", _bo(_rep(M[128], k1=_pk(8, 2, 2, 2, 1, _XS, 1), c1=1, k2=_pk(8, 2, 2, 2, 1, _XS + _CA, 1), c2=1)), 0),
             ("pkr2s1", _rep(M[128], k1=_pk(8, 2, 2, 2, 1, _XS, 1), c1=1, k2=_pk(8, 2, 2, 2, 1, _XS + _CA, 1), c2=1), 0)],
       256: [("pkr2s1", _rep(M[256], k1=_pk(8, 2, 2, 2, 1, _XS, 1), c1=1, k2=_pk(8, 2, 2, 2, 1, _XS + _CA, 1), c2=1), 0)]}
for _b, _l in _LX.items():
    AB[_b] = AB[_b] + _l
_k1, _k2 = set(_K1_SHAPES), set(_K2_SHAPES)
for _l in _LX.values():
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
