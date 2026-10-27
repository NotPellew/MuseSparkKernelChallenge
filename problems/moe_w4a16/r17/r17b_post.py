
# ---- r17b lab: DFL = lean DFz build (moe_cuda_src_r17, dss + 2 * 33554432, template DF == 2): no REL2 test in the
# K1 loop, no per-task K1 code outside the CTA's last FL tasks (flush = named barrier + warp 0 counts its tasks per
# expert from the task list + one fence.acq_rel.gpu + relaxed adds). pdl = _dz(FL) as in r16c.
def _dl(e, fl):
    return (_dfk(_dfk(e[0])), e[1], _dfk(_dfk(e[2])), e[3], _dz(fl))


FA1 = _mk16(R1F[1], k2="k2k8rb2")
AB = {}
for _b in (256, 128, 8, 16, 32, 1):
    AB[_b] = [("R1", R1F[_b], 0), ("DFz2", _df(R1F[_b], _dz(2)), 0),
              ("DFL1", _dl(R1F[_b], 1), 0), ("DFL2", _dl(R1F[_b], 2), 0), ("DFL3", _dl(R1F[_b], 3), 0)]
AB[1] = [("R1", R1F[1], 0), ("k2k8", FA1, 0), ("DFL2", _dl(R1F[1], 2), 0), ("k2k8L2", _dl(FA1, 2), 0)]
NEAR = {4: 8, 12: 16, 24: 32, 48: 32, 96: 128, 192: 256, 384: 512, 600: 512}
for _n, _b in NEAR.items():
    AB[_n] = [("R1", R1F[_b], 0), ("DFL2", _dl(R1F[_b], 2), 0), ("DFL3", _dl(R1F[_b], 3), 0)]
AB_BUCKETS = (256, 128, 8, 16, 32, 1, 192, 96, 24, 12, 384, 48, 4, 600)
PROBES = {}
LABSTREAM_BS = ()
DEFAULTS = {b: _dl(R1F[b], 2) for b in R1F}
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
