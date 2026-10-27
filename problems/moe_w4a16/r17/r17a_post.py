
# ---- r17a lab (stage A, 10-25): r16c DFz lab + FA folded in. FA = board + K2 KS8 x RB2 at bs1 (labs C5 + LA:
# FULL -0.77 mean / -1.65 median). Timed = FA at bs1 (no DF: LA showed DF only costs at bs1) + DFz2 at every other
# bucket (judge tests at bs 4/33/257/128-skewed exercise DFz). In prepare per bucket (paired, order-alternated, graph,
# cold L2): R1 / DFk (DF-capable build, DF off = codegen cost) / DFg / DFz1 / DFz2 / DFz3, plus at bs1 k2k8 (FA) and
# k2k8 + DFz2; nearby R1 / DFz2 / DFz3.
FA1 = _mk16(R1F[1], k2="k2k8rb2")
AB[1] += [("k2k8", FA1, 0), ("k2k8z2", _df(FA1, _dz(2)), 0)]
NEAR = {4: 8, 12: 16, 24: 32, 48: 32, 96: 128, 192: 256, 384: 512, 600: 512}
DEFAULTS = {b: _df(R1F[b], _dz(2)) for b in R1F}
DEFAULTS[1] = FA1
BUCKETS = tuple(sorted(DEFAULTS))
AB_ROUNDS = 5
TUNE_BUDGET_S = 140.0
_k1, _k2 = {(8, 4, 1, 1, 1, 3, 0)}, {(8, 4, 1, 1, 1 + 256 * XLD2, 3, 0)}   # + fallback3
for _e in list(DEFAULTS.values()) + [x[1] for l in AB.values() for x in l]:
    for _k, _dst in ((_e[0], _k1), (_e[2], _k2)):
        nw, ks, rb, nt8, dss, ad, minb = _k
        _dst.add((nw, ks, rb, nt8, dss, minb, ad))
_K1_SHAPES, _K2_SHAPES = tuple(sorted(_k1)), tuple(sorted(_k2))
VARIANTS = []
for _gated, _shapes in ((1, _K1_SHAPES), (0, _K2_SHAPES)):
    for _nw, _ks, _rb, _nt8, _dss, _minb, _ad in _shapes:
        VARIANTS.append((_nw, _ks, _rb, _nt8, _dss, _gated, _minb, 0, _ad))
    VARIANTS.append((8, 2, 1, 2, 2 + (0 if _gated else 256 * XLD2), _gated, 2, 1, 0))   # generic-scale fallback variant
