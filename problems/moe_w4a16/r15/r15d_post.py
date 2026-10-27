
# ---- r15d lab (overrides the A/B): timed = table R1 (C3 per-kernel RB2 winners combined); in prepare FULL / K-alone
# A/B of M vs R1 vs alternative RB2 combinations per bucket, + compute-only probes of R1's bs16/32 kernels
_PW = 16384
K = {
    "k1k8rb2": (8, 8, 2, 1, 1 + _XS, 0, 2),
    "k1k4rb2": (8, 4, 2, 1, 1 + _XS, 0, 2),
    "k1rb2xs": (8, 2, 2, 1, 1 + _XS, 0, 2),
    "k2k4rb2": (8, 4, 2, 1, 1 + _XS + _CA + _PW, 0, 2),
    "k2rb2k2xs": (8, 2, 2, 1, 1 + _XS + _CA + _PW, 0, 2),
    "k2rb2k2": (8, 2, 2, 1, 1 + _X4 + _CA + _PW, 0, 2),
    "k2rb2k1": (8, 1, 2, 1, 1 + _X4 + _CA + _PW, 0, 2),
    "k2n16k8": (16, 8, 1, 1, 1 + _XS + _CA + _PW, 0, 1),
}
_CPS = {k: (1 if v[0] == 16 else v[6]) for k, v in K.items()}


def _mk(b, k1=None, k2=None):
    e = M[b]
    return ((K[k1] if k1 else e[0]), (_CPS[k1] if k1 else e[1]), (K[k2] if k2 else e[2]), (_CPS[k2] if k2 else e[3]), 1)


R1 = {1: _mk(1, "k1k8rb2"), 8: _mk(8, "k1k4rb2", "k2k4rb2"), 16: _mk(16, "k1k4rb2", "k2rb2k2xs"), 32: _mk(32, "k1rb2xs", "k2rb2k2xs")}
AB = {
    16: [("M", M[16], 0), ("R1", R1[16], 0), ("k1rb2+k2xs", _mk(16, "k1rb2xs", "k2rb2k2xs"), 0),
         ("k1k4+k2x4", _mk(16, "k1k4rb2", "k2rb2k2"), 0), ("k1k4+k2k4", _mk(16, "k1k4rb2", "k2k4rb2"), 0),
         ("k1k4+M", _mk(16, "k1k4rb2"), 0), ("M+k2xs", _mk(16, None, "k2rb2k2xs"), 0)],
    32: [("M", M[32], 0), ("R1", R1[32], 0), ("k1rb2+k2k1", _mk(32, "k1rb2xs", "k2rb2k1"), 0),
         ("k1rb2+k2x4", _mk(32, "k1rb2xs", "k2rb2k2"), 0), ("k1rb2+k2k4", _mk(32, "k1rb2xs", "k2k4rb2"), 0),
         ("k1rb2+M", _mk(32, "k1rb2xs"), 0), ("M+k2xs", _mk(32, None, "k2rb2k2xs"), 0)],
    8: [("M", M[8], 0), ("R1", R1[8], 0), ("k1k4+M", _mk(8, "k1k4rb2"), 0), ("k1k4+k2xs", _mk(8, "k1k4rb2", "k2rb2k2xs"), 0),
        ("M+k2k4", _mk(8, None, "k2k4rb2"), 0)],
    1: [("M", M[1], 0), ("R1", R1[1], 0), ("k1k8+k2n16", _mk(1, "k1k8rb2", "k2n16k8"), 0), ("k1k4+M", _mk(1, "k1k4rb2"), 0),
        ("M+k2n16", _mk(1, None, "k2n16k8"), 0)],
}
AB_BUCKETS = (16, 32, 8, 1)
_PRC = 131072   # compute only (no weight loads after the prologue)


def _pc(k):
    return k[:4] + (k[4] + _PRC,) + k[5:]


PROBES = {b: [(1, R1[b][0], R1[b][1], _pc(R1[b][0]), "comp"), (0, R1[b][2], R1[b][3], _pc(R1[b][2]), "comp"),
              (1, M[b][0], M[b][1], _pc(M[b][0]), "comp"), (0, M[b][2], M[b][3], _pc(M[b][2]), "comp")] for b in (16, 32)}
DEFAULTS = dict(B)
DEFAULTS.update(R1)   # timed = R1
BUCKETS = tuple(sorted(DEFAULTS))
_k1, _k2 = {(8, 4, 1, 1, 1, 3, 0)}, {(8, 4, 1, 1, 1 + 256 * XLD2, 3, 0)}   # + fallback3
for _e in list(DEFAULTS.values()) + [x[1] for l in AB.values() for x in l]:
    for _k, _dst in ((_e[0], _k1), (_e[2], _k2)):
        nw, ks, rb, nt8, dss, ad, minb = _k
        _dst.add((nw, ks, rb, nt8, dss, minb, ad))
for _b in PROBES:
    for _g, _k, _c, _kp, _tag in PROBES[_b]:
        for _kk in (_k, _kp):
            nw, ks, rb, nt8, dss, ad, minb = _kk
            (_k1 if _g else _k2).add((nw, ks, rb, nt8, dss, minb, ad))
_K1_SHAPES, _K2_SHAPES = tuple(sorted(_k1)), tuple(sorted(_k2))
VARIANTS = []
for _gated, _shapes in ((1, _K1_SHAPES), (0, _K2_SHAPES)):
    for _nw, _ks, _rb, _nt8, _dss, _minb, _ad in _shapes:
        VARIANTS.append((_nw, _ks, _rb, _nt8, _dss, _gated, _minb, 0, _ad))
    VARIANTS.append((8, 2, 1, 2, 2 + (0 if _gated else 256 * XLD2), _gated, 2, 1, 0))   # generic-scale fallback variant
