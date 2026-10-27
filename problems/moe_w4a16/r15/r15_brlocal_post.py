
# ---- local-only: BR (R-interleaved task order) entries on M and PT kernels
_BRU = 8388608


def _brk(k, br):
    return k[:4] + (k[4] + _BRU * br,) + k[5:]


def _br(e, br, k1=True, k2=True):
    return ((_brk(e[0], br) if k1 else e[0]), e[1], (_brk(e[2], br) if k2 else e[2]), e[3], e[4])


AB = {b: [("M", M[b], 0)] + [(f"br{r}", _br(M[b], r), 0) for r in (1, 2, 3)] for b in (16, 32, 8, 1, 128, 256)}
AB[16] += [("ptbr1", _br(_rep(M[16], k1=_pk(8, 2, 1, 1, 3, _XS, 2), c1=2, k2=_pk(8, 1, 1, 1, 5, _X4 + _CA, 1), c2=1), 1), 0)]
AB[32] += [("ptbr2", _br(_rep(M[32], k1=_pk(8, 2, 1, 1, 3, _XS, 2), c1=2, k2=_pk(8, 1, 1, 1, 4, _X4 + _CA, 2), c2=2), 2), 0)]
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
