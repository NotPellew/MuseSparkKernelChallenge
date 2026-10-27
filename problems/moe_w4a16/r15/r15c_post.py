
# ---- r15c lab (overrides the r15b A/B): cut the x-path cost (C2: x adds 9-14 us = 15-20% on top of the weight stream at
# bs16/32) by serving more row blocks per x chunk: RB=2 (each warp's x loads / LDS serve 2 row blocks) and 16-warp CTAs
# (KS2 x RBG8: one x chunk shared by 8 warps / 8 row blocks, 2x finer K2 waves at 1 CTA/SM). Timed = M.
_U2, _PW = 8192, 16384
_C = {   # (nw, ks, rb, nt8, dss, adapt, minb), cps
    # K1 (bs16/32): M = (8,2,1,1) 4 rb per k-slice group
    "k1rb2xs": ((8, 2, 2, 1, 1 + _XS, 0, 2), 2),        # RBG4 x RB2: 8 rb per task (T / 2), x chunk per 8 rb
    "k1rb2x2": ((8, 2, 2, 1, 1 + _X2, 0, 2), 2),
    "k1k4rb2": ((8, 4, 2, 1, 1 + _XS, 0, 2), 2),        # RBG2 x RB2: 4 rb per task (= M's T), 2 warps per x chunk
    "k1k4rb2m3": ((8, 4, 2, 1, 1 + _XS, 0, 3), 3),
    "k1n16xs": ((16, 2, 1, 1, 1 + _XS, 0, 1), 1),       # 16 warps: RBG8 (x chunk per 8 rb), T / 2, 1 CTA/SM
    "k1n16u2": ((16, 2, 1, 1, 2 + _XS + _U2, 0, 1), 1),
    "k1n16k4": ((16, 4, 1, 1, 1 + _XS, 0, 1), 1),       # 16 warps: KS4 x RBG4 (M's task size), 1 CTA/SM
    # K2 (bs16/32): M = (8,1,1,1) 8 rb per task, every warp loads its own x (XD4)
    "k2rb2k2": ((8, 2, 2, 1, 1 + _X4 + _CA + _PW, 0, 2), 2),   # KS2 x RBG4 x RB2: 8 rb per task (= M's T), x per 2 rb
    "k2rb2k2xs": ((8, 2, 2, 1, 1 + _XS + _CA + _PW, 0, 2), 2),
    "k2rb2k1": ((8, 1, 2, 1, 1 + _X4 + _CA + _PW, 0, 2), 2),   # (r14 C2) 16 rb per task, T / 2
    "k2n16x4": ((16, 2, 1, 1, 1 + _X4 + _CA + _PW, 0, 1), 1),  # 16 warps KS2 x RBG8: M's task, 2 k-slices, 1 CTA/SM
    "k2n16d2": ((16, 2, 1, 1, 2 + _X4 + _CA + _PW + _U2, 0, 1), 1),
    "k2n16xs": ((16, 2, 1, 1, 1 + _XS + _CA + _PW, 0, 1), 1),
}
AB = {}
for _b in (16, 32):
    AB[_b] = [("M", M[_b], 0)]
    for _n, (_k, _c) in _C.items():
        AB[_b].append((_n, _rep(M[_b], k1=_k, c1=_c) if _n.startswith("k1") else _rep(M[_b], k2=_k, c2=_c), 0))
# bs8 / bs1 (M: K1 (8,4,1,1) xs d1 m3 / d2 m2, K2 (8,4,1,1) caxs pw): RB2 at KS4 (T / 2) and KS8 (= M's T)
_C8 = {"k1k4rb2": ((8, 4, 2, 1, 1 + _XS, 0, 2), 2), "k1k8rb2": ((8, 8, 2, 1, 1 + _XS, 0, 2), 2),
       "k2k4rb2": ((8, 4, 2, 1, 1 + _XS + _CA + _PW, 0, 2), 2), "k2k8rb2": ((8, 8, 2, 1, 1 + _XS + _CA + _PW, 0, 2), 2),
       "k1n16k8": ((16, 8, 1, 1, 1 + _XS, 0, 1), 1), "k2n16k8": ((16, 8, 1, 1, 1 + _XS + _CA + _PW, 0, 1), 1)}
for _b in (8, 1):
    AB[_b] = [("M", M[_b], 0)]
    for _n, (_k, _c) in _C8.items():
        AB[_b].append((_n, _rep(M[_b], k1=_k, c1=_c) if _n.startswith("k1") else _rep(M[_b], k2=_k, c2=_c), 0))
# bs128 / bs256 (M: (8,2,2,2) xs d1 m2 both): 16-warp CTAs sharing one x chunk over 8 warps
_CB = {"k1n16": ((16, 2, 2, 2, 1 + _XS, 0, 1), 1), "k2n16": ((16, 2, 2, 2, 1 + _XS + _CA + _PW, 0, 1), 1)}
for _b in (128, 256):
    AB[_b] = [("M", M[_b], 0)]
    for _n, (_k, _c) in _CB.items():
        AB[_b].append((_n, _rep(M[_b], k1=_k, c1=_c) if _n.startswith("k1") else _rep(M[_b], k2=_k, c2=_c), 0))
AB_BUCKETS = (16, 32, 8, 1, 128, 256)
PROBES = {}
for _b in (16, 32):
    PROBES[_b] = []
    for _g, _k, _c in ((1, M[_b][0], M[_b][1]), (1, _C["k1rb2xs"][0], 2), (1, _C["k1n16xs"][0], 1),
                       (0, M[_b][2], M[_b][3]), (0, _C["k2rb2k2"][0], 2), (0, _C["k2n16x4"][0], 1)):
        PROBES[_b] += [(_g, _k, _c, _pr(_k), "loads"), (_g, _k, _c, _pw(_k), "wonly")]
PROBES[256] = [(1, M[256][0], M[256][1], _pw(M[256][0]), "wonly"), (1, _CB["k1n16"][0], 1, _pw(_CB["k1n16"][0]), "wonly")]
DEFAULTS = dict(B)   # timed = M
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
_fmt_v_r15b = _fmt_v


def _fmt_v(i):
    return ("w16" if VARIANTS[i][0] == 16 else "") + _fmt_v_r15b(i)
