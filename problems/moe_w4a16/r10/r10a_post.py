# ---- r10a lab (check file). Timed DEFAULTS = the board table (cand_r8_f1cpa: F1 bs1-32 + cp.async k2r2n2s2m2c2 at
# bs128/256, x prefetch 1 chunk = r8 code) with the hardened K2 inter loads (ld.global.cg, XLD2 = 1).
# In prepare (printed only): XD 1/2/4 sweep (K2 candidates in the cg flavor), 32-warp/SM occupancy shapes (minb 4 /
# 4-warp minb 8) at bs8-32, then LAB: K2 inter-load flavor nc/cg/ca A/B, per-CTA tail timing (MOE_TIM build), nearby bs.
FEATURES = {"PF": 0, "EVF": 0, "W2PF": 0, "XPF": 0, "FUSE": 0, "TIM": 0}
KN_COARSE = ((0, 0, 0),)
KN_FINE = ((0, 0, 0),)
W2_OPTS = ((0, 0),)
XLD2 = 2
_CG = 256 * XLD2


def _xdv(k, cps, sels, k2=False):
    nw, ks, rb, nt8, dss, ad, minb = k
    return [((nw, ks, rb, nt8, dss + s + (_CG if k2 else 0), ad, minb), cps) for s in sels]


_R1 = lambda k, c, k2=False: _xdv(k, c, (0,), k2)                 # register ring, XD 1
_RX = lambda k, c, k2=False: _xdv(k, c, (0, 64, 128), k2)         # register ring, XD 1/2/4
_CX = lambda k, c, k2=False: _xdv(k, c, (192, 0, 128), k2)        # cp.async ring, XD 1/2(auto)/4
XD_CANDS = {
    1: (_RX((8, 4, 1, 1, 2, 0, 2), 2) + _RX((8, 8, 1, 1, 1, 0, 3), 3),
        _RX((8, 4, 1, 1, 1, 0, 3), 3, True) + _RX((8, 8, 1, 1, 1, 0, 3), 3, True)),
    8: (_RX((8, 4, 1, 1, 1, 0, 3), 3) + _RX((4, 4, 1, 1, 1, 0, 6), 6) + _R1((8, 4, 1, 1, 1, 0, 4), 4)
        + _R1((4, 4, 1, 1, 1, 0, 8), 8),
        _RX((8, 4, 1, 1, 1, 0, 3), 3, True) + _RX((4, 4, 1, 1, 1, 0, 6), 6, True) + _R1((8, 4, 1, 1, 1, 0, 4), 4, True)),
    16: (_RX((8, 2, 1, 1, 2, 0, 2), 2) + _RX((8, 4, 1, 1, 1, 0, 3), 3) + _R1((8, 4, 1, 1, 1, 0, 4), 4)
         + _R1((8, 2, 1, 1, 1, 0, 4), 4),
         _RX((8, 1, 1, 1, 2, 0, 2), 2, True) + _RX((8, 4, 1, 1, 1, 0, 3), 3, True) + _R1((8, 4, 1, 1, 1, 0, 4), 4, True)),
    32: (_RX((8, 2, 1, 1, 1, 0, 3), 3) + _RX((8, 1, 1, 1, 2, 0, 2), 2) + _R1((8, 2, 1, 1, 1, 0, 4), 4)
         + _R1((4, 2, 1, 1, 1, 0, 8), 8),
         _RX((8, 1, 1, 1, 2, 0, 2), 2, True) + _RX((8, 4, 1, 1, 1, 0, 3), 3, True) + _R1((8, 2, 1, 1, 1, 0, 4), 4, True)),
    128: (_CX((8, 2, 2, 2, 18, 0, 2), 2) + _R1((8, 1, 1, 4, 1, 1, 2), 2),
          _CX((8, 2, 2, 2, 18, 0, 2), 2, True) + _R1((8, 2, 1, 4, 1, 1, 2), 2, True)),
    256: (_CX((8, 2, 2, 2, 18, 0, 2), 2) + _R1((8, 2, 2, 2, 1, 0, 2), 2),
          _CX((8, 2, 2, 2, 18, 0, 2), 2, True) + _R1((8, 2, 2, 2, 1, 0, 2), 2, True)),
}
# board table (r8 f1cpa) in r10 encoding; K2 inter loads cg
DEFAULTS = {
    1: ((8, 4, 1, 1, 2, 0, 2), 2, (8, 4, 1, 1, 1 + _CG, 0, 3), 3, 1),
    8: ((8, 4, 1, 1, 1, 0, 3), 3, (8, 4, 1, 1, 1 + _CG, 0, 3), 3, 1),
    16: ((8, 2, 1, 1, 2, 0, 2), 2, (8, 1, 1, 1, 2 + _CG, 0, 2), 2, 1),
    32: ((8, 2, 1, 1, 1, 0, 3), 3, (8, 1, 1, 1, 2 + _CG, 0, 2), 2, 1),
    128: ((8, 2, 2, 2, 18 + 192, 0, 2), 2, (8, 2, 2, 2, 18 + 192 + _CG, 0, 2), 2, 1),
    256: ((8, 2, 2, 2, 18 + 192, 0, 2), 2, (8, 2, 2, 2, 18 + 192 + _CG, 0, 2), 2, 1),
}
BUCKETS = tuple(sorted(DEFAULTS))
# extra shapes for the LAB experiments: K2 flavors nc / ca of the table's K2 shapes; nearby big-bs configs
LAB_K2_FLAVORS = [(8, 4, 1, 1, 1, 0, 3), (8, 1, 1, 1, 2, 0, 2), (8, 2, 2, 2, 210, 0, 2)]
LAB_BIG = [   # (name, k1, c1, k2, c2) for bs >= 384 (bf16nw's bucket-256 shapes, register-ring r2n2, cp.async S2)
    ("cpaX1", (8, 2, 2, 2, 210, 0, 2), 2, (8, 2, 2, 2, 210 + _CG, 0, 2), 2),
    ("cpaX2", (8, 2, 2, 2, 18, 0, 2), 2, (8, 2, 2, 2, 18 + _CG, 0, 2), 2),
    ("reg22", (8, 2, 2, 2, 1, 0, 2), 2, (8, 2, 2, 2, 1 + _CG, 0, 2), 2),
    ("nw256", (8, 1, 2, 4, 1, 1, 1), 1, (8, 2, 2, 2, 1 + _CG, 0, 2), 2),
    ("a4", (8, 1, 1, 4, 1, 1, 2), 2, (8, 2, 1, 4, 1 + _CG, 1, 2), 2),
]
_k1, _k2 = {(8, 4, 1, 1, 1, 3, 0)}, {(8, 4, 1, 1, 1 + _CG, 3, 0)}   # + fallback3
for _b, (_l1, _l2) in XD_CANDS.items():
    for _l, _dst in ((_l1, _k1), (_l2, _k2)):
        for (nw, ks, rb, nt8, dss, ad, minb), _c in _l:
            _dst.add((nw, ks, rb, nt8, dss, minb, ad))
for _b, _e in DEFAULTS.items():
    for _k, _dst in ((_e[0], _k1), (_e[2], _k2)):
        nw, ks, rb, nt8, dss, ad, minb = _k
        _dst.add((nw, ks, rb, nt8, dss, minb, ad))
for nw, ks, rb, nt8, dss, ad, minb in LAB_K2_FLAVORS:
    for f in (0, 1, 2):
        _k2.add((nw, ks, rb, nt8, dss + 256 * f, minb, ad))
for _n, a1, _c1, a2, _c2 in LAB_BIG:
    for (nw, ks, rb, nt8, dss, ad, minb), _dst in ((a1, _k1), (a2, _k2)):
        _dst.add((nw, ks, rb, nt8, dss, minb, ad))
_K1_SHAPES, _K2_SHAPES = tuple(sorted(_k1)), tuple(sorted(_k2))
VARIANTS = []
for _gated, _shapes in ((1, _K1_SHAPES), (0, _K2_SHAPES)):
    for _nw, _ks, _rb, _nt8, _dss, _minb, _ad in _shapes:
        VARIANTS.append((_nw, _ks, _rb, _nt8, _dss, _gated, _minb, 0, _ad))
    VARIANTS.append((8, 2, 1, 2, 2 + (0 if _gated else _CG), _gated, 2, 1, 0))   # generic-scale fallback variant
for _b in XD_CANDS:
    C3_TOP[_b] = (list(XD_CANDS[_b][0]), list(XD_CANDS[_b][1]))
TUNE = True
TUNE_KEEP_DEFAULTS = True
