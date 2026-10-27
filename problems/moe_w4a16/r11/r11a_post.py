# ---- r11a lab (check file). In prepare (printed only): x super-step smem ring per warp (xr1) and shared per k-slice
# group (xr2, also at 32 warps/SM = minb 4) vs the register x prefetch, on the bs1-32 table shapes + runner-ups
# (K2 in the ca flavor; xr2 also with cg), and xr2 on register-ring shapes at bs128/256 vs the board cp.async shape.
FEATURES = {"PF": 0, "EVF": 0, "W2PF": 0, "XPF": 0, "FUSE": 0, "TIM": 0}
KN_COARSE = ((0, 0, 0),)
KN_FINE = ((0, 0, 0),)
W2_OPTS = ((0, 0),)
XLD2 = 2
_CA, _CG, _X1, _X2 = 512, 256, 1024, 2048


def _v(k, cps, xr=0, k2=False, cg=False, minb=None, c=None):
    nw, ks, rb, nt8, dss, ad, mb = k
    d = dss + xr + ((_CG if cg else _CA) if k2 else 0)
    return ((nw, ks, rb, nt8, d, ad, mb if minb is None else minb), cps if c is None else c)


_X3 = 3072


def _set(k, cps, k2=False, m4=False):
    out = [_v(k, cps, 0, k2), _v(k, cps, 64, k2), _v(k, cps, 128, k2), _v(k, cps, _X1, k2), _v(k, cps, _X2, k2),
           _v(k, cps, _X3, k2)]
    if k2:
        out.append(_v(k, cps, _X3, k2, cg=True))
    if m4:
        out.append(_v(k, cps, _X3, k2, minb=4, c=4))
    return out


XR_CANDS = {
    1: (_set((8, 4, 1, 1, 2, 0, 2), 2) + _set((8, 8, 1, 1, 1, 0, 3), 3),
        _set((8, 4, 1, 1, 1, 0, 3), 3, True) + _set((8, 8, 1, 1, 1, 0, 3), 3, True)),
    8: (_set((8, 4, 1, 1, 1, 0, 3), 3) + _set((4, 4, 1, 1, 1, 0, 6), 6),
        _set((8, 4, 1, 1, 1, 0, 3), 3, True) + _set((4, 4, 1, 1, 1, 0, 6), 6, True)),
    16: (_set((8, 2, 1, 1, 2, 0, 2), 2) + _set((8, 4, 1, 1, 1, 0, 3), 3),
         _set((8, 1, 1, 1, 2, 0, 2), 2, True) + _set((8, 4, 1, 1, 1, 0, 3), 3, True)),
    32: (_set((8, 2, 1, 1, 1, 0, 3), 3) + _set((8, 1, 1, 1, 2, 0, 2), 2),
         _set((8, 1, 1, 1, 2, 0, 2), 2, True) + _set((8, 4, 1, 1, 1, 0, 3), 3, True)),
    128: ([_v((8, 2, 2, 2, 210, 0, 2), 2), _v((8, 2, 2, 2, 1, 0, 2), 2, _X2), _v((8, 2, 2, 2, 1, 0, 2), 2, _X3),
           _v((8, 1, 1, 4, 1, 1, 2), 2, _X3)],
          [_v((8, 2, 2, 2, 210, 0, 2), 2, k2=True), _v((8, 2, 2, 2, 1, 0, 2), 2, _X2, True),
           _v((8, 2, 2, 2, 1, 0, 2), 2, _X3, True), _v((8, 2, 1, 4, 1, 1, 2), 2, _X3, True)]),
    256: ([_v((8, 2, 2, 2, 210, 0, 2), 2), _v((8, 2, 2, 2, 1, 0, 2), 2, _X2), _v((8, 2, 2, 2, 1, 0, 2), 2, _X3),
           _v((8, 1, 1, 4, 1, 1, 2), 2, _X3)],
          [_v((8, 2, 2, 2, 210, 0, 2), 2, k2=True), _v((8, 2, 2, 2, 1, 0, 2), 2, _X2, True),
           _v((8, 2, 2, 2, 1, 0, 2), 2, _X3, True), _v((8, 2, 1, 4, 1, 1, 2), 2, _X3, True)]),
}
# timed table: x super-step ring shared per k-slice group, 3 slots (xs3) on C1's best register-ring shapes at bs1-32;
# C1's cp.async x4 at 128/256; a 1024 bucket (bf16nw's shapes, 2 CTAs/SM at any bs) for bs > 512; K2 inter loads ca
DEFAULTS = {
    1: ((8, 4, 1, 1, 2 + _X3, 0, 2), 2, (8, 4, 1, 1, 1 + _CA + _X3, 0, 3), 3, 1),
    8: ((8, 4, 1, 1, 1 + _X3, 0, 3), 3, (8, 4, 1, 1, 1 + _CA + _X3, 0, 3), 3, 1),
    16: ((8, 4, 1, 1, 1 + _X3, 0, 3), 3, (8, 1, 1, 1, 2 + _CA + _X3, 0, 2), 2, 1),
    32: ((8, 2, 1, 1, 1 + _X3, 0, 3), 3, (8, 1, 1, 1, 2 + _CA + _X3, 0, 2), 2, 1),
    128: ((8, 2, 2, 2, 18 + 128, 0, 2), 2, (8, 2, 2, 2, 18 + 128 + _CA, 0, 2), 2, 1),
    256: ((8, 2, 2, 2, 18 + 128, 0, 2), 2, (8, 2, 2, 2, 18 + 128 + _CA, 0, 2), 2, 1),
    1024: ((8, 1, 2, 4, 1, 1, 1), 1, (8, 2, 2, 2, 1 + _CA, 0, 2), 2, 1),
}
BUCKETS = tuple(sorted(DEFAULTS))
LAB_K2_FLAVORS = []
LAB_BIG = [("cpaX4", (8, 2, 2, 2, 146, 0, 2), 2, (8, 2, 2, 2, 146 + _CA, 0, 2), 2),
           ("nw256", (8, 1, 2, 4, 1, 1, 1), 1, (8, 2, 2, 2, 1 + _CA, 0, 2), 2)]
_k1, _k2 = {(8, 4, 1, 1, 1, 3, 0)}, {(8, 4, 1, 1, 1 + 256 * XLD2, 3, 0)}   # + fallback3
for _b, (_l1, _l2) in XR_CANDS.items():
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
    VARIANTS.append((8, 2, 1, 2, 2 + (0 if _gated else 256 * XLD2), _gated, 2, 1, 0))   # generic-scale fallback variant
C3_TOP = {b: (list(XR_CANDS[b][0]), list(XR_CANDS[b][1])) for b in XR_CANDS}
C3_TOP[1024] = ([(DEFAULTS[1024][0], DEFAULTS[1024][1])], [(DEFAULTS[1024][2], DEFAULTS[1024][3])])
for _b in (128, 256):   # + C1's cp.async x4 winner
    C3_TOP[_b][0].append(_v((8, 2, 2, 2, 146, 0, 2), 2))
    C3_TOP[_b][1].append(_v((8, 2, 2, 2, 146, 0, 2), 2, k2=True))
TUNE = True
TUNE_KEEP_DEFAULTS = True
