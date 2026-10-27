# ---- r12a lab (check file). In prepare (printed only): stream-K K2 (sk: equal contiguous super-step share per CTA,
# fp32 RED into y zeroed by K1) vs F1's K2 per bucket, incl. the 1-super-step (d1) non-SK twins to separate the
# effect; K1 = F1's K1 + C2 runner-up. LAB tail on the tuned table (busy fraction with SK) and nearby small bs.
FEATURES = {"PF": 0, "EVF": 0, "W2PF": 0, "XPF": 0, "FUSE": 0, "TIM": 0}
KN_COARSE = ((0, 0, 0),)
KN_FINE = ((0, 0, 0),)
W2_OPTS = ((0, 0),)
XLD2 = 2
_CA, _X2, _SK = 512, 2048, 4096


def _v(k, cps, add=0):
    nw, ks, rb, nt8, dss, ad, mb = k
    return ((nw, ks, rb, nt8, dss + add, ad, mb), cps)


F1 = {
    1: ((8, 4, 1, 1, 2050, 0, 2), 2, (8, 4, 1, 1, 2561, 0, 3), 3, 1),
    8: ((8, 4, 1, 1, 2049, 0, 3), 3, (8, 4, 1, 1, 2561, 0, 3), 3, 1),
    16: ((8, 2, 1, 1, 2050, 0, 2), 2, (8, 1, 1, 1, 642, 0, 2), 2, 1),
    32: ((8, 2, 1, 1, 65, 0, 3), 3, (8, 1, 1, 1, 642, 0, 2), 2, 1),
    128: ((8, 2, 2, 2, 2049, 0, 2), 2, (8, 2, 2, 2, 2561, 0, 2), 2, 1),
    256: ((8, 2, 2, 2, 2049, 0, 2), 2, (8, 2, 2, 2, 2561, 0, 2), 2, 1),
    512: ((8, 2, 2, 2, 146, 0, 2), 2, (8, 2, 2, 2, 658, 0, 2), 2, 1),
    1024: ((8, 1, 2, 4, 1, 1, 1), 1, (8, 2, 2, 2, 513, 0, 2), 2, 1),
}
K1_RUNNER = {1: _v((8, 4, 1, 1, 2, 0, 2), 2), 8: _v((8, 4, 1, 1, 65, 0, 3), 3), 16: _v((8, 2, 1, 1, 2, 0, 2), 2),
             32: _v((8, 2, 1, 1, 2049, 0, 3), 3), 128: _v((8, 2, 2, 2, 1, 0, 2), 2), 256: _v((8, 2, 2, 2, 146, 0, 2), 2)}
_m3 = (8, 4, 1, 1, 1 + _CA, 0, 3)
SK_K2 = {
    1: [_v(_m3, 3, _X2 + _SK), _v(_m3, 3, 64 + _SK), _v(_m3, 3, _SK), _v((8, 8, 1, 1, 1 + _CA, 0, 3), 3, _X2 + _SK)],
    8: [_v(_m3, 3, _X2 + _SK), _v(_m3, 3, 64 + _SK), _v((4, 4, 1, 1, 1 + _CA, 0, 6), 6, _X2 + _SK)],
    16: [_v((8, 1, 1, 1, 1 + _CA, 0, 2), 2, 128 + _SK), _v((8, 1, 1, 1, 1 + _CA, 0, 2), 2, _X2 + _SK),
         _v((8, 1, 1, 1, 1 + _CA, 0, 3), 3, 128 + _SK), _v((8, 1, 1, 1, 1 + _CA, 0, 3), 3, _X2 + _SK),
         _v((8, 2, 1, 1, 1 + _CA, 0, 3), 3, _X2 + _SK), _v((8, 1, 1, 1, 20 + _CA, 0, 2), 2, _SK),
         _v((8, 1, 1, 1, 1 + _CA, 0, 2), 2, 128)],
    32: [_v((8, 1, 1, 1, 1 + _CA, 0, 2), 2, 128 + _SK), _v((8, 1, 1, 1, 1 + _CA, 0, 2), 2, _X2 + _SK),
         _v((8, 1, 1, 1, 1 + _CA, 0, 3), 3, 128 + _SK), _v((8, 1, 1, 1, 1 + _CA, 0, 3), 3, _X2 + _SK),
         _v((8, 2, 1, 1, 1 + _CA, 0, 3), 3, _X2 + _SK), _v((8, 1, 1, 1, 20 + _CA, 0, 2), 2, _SK),
         _v((8, 1, 1, 1, 1 + _CA, 0, 2), 2, 128)],
    128: [_v((8, 2, 2, 2, 1 + _CA, 0, 2), 2, _X2 + _SK), _v((8, 2, 2, 2, 1 + _CA, 0, 2), 2, 64 + _SK)],
    256: [_v((8, 2, 2, 2, 1 + _CA, 0, 2), 2, _X2 + _SK), _v((8, 2, 2, 2, 1 + _CA, 0, 2), 2, 64 + _SK)],
}
# timed table: F1 with a stream-K K2 guess at bs1-256 (x ring xs2 / XD4 kept)
DEFAULTS = dict(F1)
DEFAULTS[1] = (F1[1][0], 2, (8, 4, 1, 1, 1 + _CA + _X2 + _SK, 0, 3), 3, 1)
DEFAULTS[8] = (F1[8][0], 3, (8, 4, 1, 1, 1 + _CA + _X2 + _SK, 0, 3), 3, 1)
DEFAULTS[16] = (F1[16][0], 2, (8, 1, 1, 1, 1 + _CA + 128 + _SK, 0, 2), 2, 1)
DEFAULTS[32] = (F1[32][0], 3, (8, 1, 1, 1, 1 + _CA + 128 + _SK, 0, 2), 2, 1)
DEFAULTS[128] = (F1[128][0], 2, (8, 2, 2, 2, 1 + _CA + _X2 + _SK, 0, 2), 2, 1)
DEFAULTS[256] = (F1[256][0], 2, (8, 2, 2, 2, 1 + _CA + _X2 + _SK, 0, 2), 2, 1)
BUCKETS = tuple(sorted(DEFAULTS))
LAB_K2_FLAVORS = []
LAB_BIG = []
C3_TOP = {}
for _b in BUCKETS:
    k1 = [(F1[_b][0], F1[_b][1])] + ([K1_RUNNER[_b]] if _b in K1_RUNNER else [])
    k2 = [(F1[_b][2], F1[_b][3])] + SK_K2.get(_b, [])
    C3_TOP[_b] = (k1, k2)
_k1, _k2 = {(8, 4, 1, 1, 1, 3, 0)}, {(8, 4, 1, 1, 1 + 256 * XLD2, 3, 0)}   # + fallback3
for _b, (_l1, _l2) in C3_TOP.items():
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
TUNE = True
TUNE_KEEP_DEFAULTS = True
