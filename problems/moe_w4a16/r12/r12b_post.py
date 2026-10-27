# ---- r12b lab (check file). Timed = F1 (C2-tuned table) on the r12 build. In prepare (printed only): refinements
# around F1 per bucket -- K2 one-stage register ring at 128 regs (d1m2) with XD4 / xs2 (local best at bs16/32),
# hybrid stream-K K2 (full waves round robin, last partial wave split in equal super-step shares, fp32 RED), K1
# runner-ups; LAB tail on the tuned table; nearby small bs.
FEATURES = {"PF": 0, "EVF": 0, "W2PF": 0, "XPF": 0, "FUSE": 0, "TIM": 0}
KN_COARSE = ((0, 0, 0),)
KN_FINE = ((0, 0, 0),)
W2_OPTS = ((0, 0),)
XLD2 = 2
_CA, _X2, _SK = 512, 2048, 4096


def _v(k, cps):
    return (k, cps)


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
_k2s = [((8, 1, 1, 1, 642, 0, 2), 2), ((8, 1, 1, 1, 1 + _CA + 128, 0, 2), 2), ((8, 1, 1, 1, 1 + _CA + _X2, 0, 2), 2),
        ((8, 1, 1, 1, 1 + _CA + 128 + _SK, 0, 2), 2), ((8, 1, 1, 1, 1 + _CA + _X2 + _SK, 0, 2), 2),
        ((8, 4, 1, 1, 2561, 0, 3), 3)]
CANDS = {
    1: ([((8, 4, 1, 1, 2050, 0, 2), 2), ((8, 4, 1, 1, 66, 0, 2), 2), ((8, 4, 1, 1, 2049, 0, 3), 3)],
        [((8, 4, 1, 1, 2561, 0, 3), 3), ((8, 4, 1, 1, 2561 + _SK, 0, 3), 3), ((8, 4, 1, 1, 1 + _CA + 128, 0, 3), 3),
         ((8, 4, 1, 1, 1 + _CA + 128, 0, 2), 2)]),
    8: ([((8, 4, 1, 1, 2049, 0, 3), 3), ((8, 4, 1, 1, 65, 0, 3), 3), ((8, 4, 1, 1, 2050, 0, 2), 2)],
        [((8, 4, 1, 1, 2561, 0, 3), 3), ((8, 4, 1, 1, 2561 + _SK, 0, 3), 3), ((4, 4, 1, 1, 1 + _CA + _X2, 0, 6), 6),
         ((8, 4, 1, 1, 1 + _CA + 128, 0, 2), 2)]),
    16: ([((8, 2, 1, 1, 2050, 0, 2), 2), ((8, 4, 1, 1, 2049, 0, 3), 3), ((8, 2, 1, 1, 66, 0, 2), 2)], _k2s),
    32: ([((8, 2, 1, 1, 65, 0, 3), 3), ((8, 2, 1, 1, 2050, 0, 2), 2), ((8, 2, 1, 1, 2049, 0, 3), 3),
          ((8, 2, 1, 2, 2050, 1, 2), 2), ((8, 2, 1, 2, 66, 1, 2), 2)],
         _k2s + [((8, 1, 1, 2, 2 + _CA + _X2, 1, 2), 2), ((8, 1, 1, 2, 2 + _CA + 128, 1, 2), 2)]),
    128: ([((8, 2, 2, 2, 2049, 0, 2), 2), ((8, 2, 2, 2, 146, 0, 2), 2)],
          [((8, 2, 2, 2, 2561, 0, 2), 2), ((8, 2, 2, 2, 2561 + _SK, 0, 2), 2)]),
    256: ([((8, 2, 2, 2, 2049, 0, 2), 2), ((8, 2, 2, 2, 146, 0, 2), 2)],
          [((8, 2, 2, 2, 2561, 0, 2), 2), ((8, 2, 2, 2, 2561 + _SK, 0, 2), 2)]),
    512: ([(F1[512][0], 2)], [(F1[512][2], 2)]),
    1024: ([(F1[1024][0], 1)], [(F1[1024][2], 2)]),
}
DEFAULTS = dict(F1)
BUCKETS = tuple(sorted(DEFAULTS))
LAB_K2_FLAVORS = []
LAB_BIG = []
C3_TOP = {b: (list(CANDS[b][0]), list(CANDS[b][1])) for b in CANDS}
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
