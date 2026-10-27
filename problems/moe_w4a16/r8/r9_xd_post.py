# ---- r9 XD lab (check file): explicit x-prefetch depth (XD 1/2/4) on the best register-ring and cp.async-ring
# shapes per bs; lean kernels (all optional features compiled out). dss + 64 -> XD 2, + 128 -> XD 4, + 192 -> XD 1.
FEATURES = {"PF": 0, "EVF": 0, "W2PF": 0, "XPF": 0, "FUSE": 0}
KN_COARSE = ((0, 0, 0),)
KN_FINE = ((0, 0, 0),)
W2_OPTS = ((0, 0),)


def _xd3(k, cps, sels=(0, 64, 128)):
    """(variant (nw,ks,rb,nt8,dss,adapt,minb), cps) -> the same shape at XD 1 / 2 / 4 (register ring: dss = XD 1)."""
    nw, ks, rb, nt8, dss, ad, minb = k
    out = []
    for s in sels:
        d = dss + s if s else dss
        out.append(((nw, ks, rb, nt8, d, ad, minb), cps))
    return out


_REG = lambda k, c: _xd3(k, c, (0, 64, 128))                 # register ring: auto = XD 1
_CPA = lambda k, c: _xd3(k, c, (192, 0, 128))                # cp.async ring: auto = XD 2 at nt8 >= 2
XD_CANDS = {   # per bs: the top-2 register-ring shapes of A's sweep (a4e2cc35372e4944) per kernel, + the CPA winner at 128/256
    1: (_REG((8, 4, 1, 1, 2, 0, 2), 2) + _REG((8, 8, 1, 1, 1, 0, 3), 3),
        _REG((8, 8, 1, 1, 1, 0, 3), 3) + _REG((8, 4, 1, 1, 1, 0, 3), 3)),
    8: (_REG((4, 4, 1, 1, 1, 0, 6), 6) + _REG((8, 4, 1, 1, 1, 0, 3), 3),
        _REG((4, 4, 1, 1, 1, 0, 6), 6) + _REG((8, 4, 1, 1, 1, 0, 3), 3)),
    16: (_REG((8, 4, 1, 1, 1, 0, 3), 3) + _REG((8, 2, 1, 1, 2, 0, 2), 2),
         _REG((8, 1, 1, 1, 2, 0, 2), 2) + _REG((8, 4, 1, 1, 1, 0, 3), 3)),
    32: (_REG((8, 2, 1, 1, 1, 0, 3), 3) + _REG((8, 1, 1, 1, 2, 0, 2), 2),
         _REG((8, 1, 1, 1, 2, 0, 2), 2) + _REG((8, 4, 1, 1, 1, 0, 3), 3)),
    128: (_CPA((8, 2, 2, 2, 18, 0, 2), 2) + _REG((8, 1, 1, 4, 1, 1, 2), 2),
          _CPA((8, 2, 2, 2, 18, 0, 2), 2) + _REG((8, 2, 1, 4, 1, 1, 2), 2)),
    256: (_CPA((8, 2, 2, 2, 18, 0, 2), 2) + _REG((8, 2, 2, 2, 1, 0, 2), 2),
          _CPA((8, 2, 2, 2, 18, 0, 2), 2) + _REG((8, 2, 2, 2, 1, 0, 2), 2)),
}
_k1, _k2 = {(8, 4, 1, 1, 1, 3, 0)}, {(8, 4, 1, 1, 1, 3, 0)}   # + fallback3
for _b, (_l1, _l2) in XD_CANDS.items():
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
    VARIANTS.append((8, 2, 1, 2, 2, _gated, 2, 1, 0))   # generic-scale fallback variant
for _b in XD_CANDS:
    C3_TOP[_b] = (list(XD_CANDS[_b][0]), list(XD_CANDS[_b][1]))
