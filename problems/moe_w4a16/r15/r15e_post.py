
# ---- r15e lab (overrides the A/B): timed = R1 (2nd judge sample; C4 1.754x). In prepare FULL / K-alone A/B around R1:
# bs16/32 KS8 x RB2 (2 rb per task, 4x M's tasks), RB4 at 1 CTA/SM (230 regs: 4 independent accumulator chains per
# warp), RB2 d2 U2 at 1 CTA/SM; bs8/1 KS8 x RB2 K2; bs128 KS4 x RB2 x NT2 (2x tasks); bs128/256 32-token tiles with
# RB2 at 1 CTA/SM (dequant shared by up to 32 tokens)
K.update({
    "k1k8rb2": (8, 8, 2, 1, 1 + _XS, 0, 2),
    "k1rb4m1": (8, 2, 4, 1, 1 + _XS, 0, 1),
    "k1rb2u2m1": (8, 2, 2, 1, 2 + _XS + _U2, 0, 1),
    "k2k8rb2": (8, 8, 2, 1, 1 + _XS + _CA + _PW, 0, 2),
    "k2rb4m1": (8, 2, 4, 1, 1 + _XS + _CA + _PW, 0, 1),
    "k2rb2u2m1": (8, 2, 2, 1, 2 + _X4 + _CA + _PW + _U2, 0, 1),
    "k1k4n2": (8, 4, 2, 2, 1 + _XS, 0, 2),
    "k2k4n2": (8, 4, 2, 2, 1 + _XS + _CA + _PW, 0, 2),
    "k1n4m1": (8, 2, 2, 4, 1 + _XS, 0, 1),
    "k1a4m1": (8, 2, 2, 4, 1 + _XS, 1, 1),
    "k2a4m1": (8, 2, 2, 4, 1 + _XS + _CA + _PW, 1, 1),
})
_CPS = {k: (1 if v[0] == 16 else v[6]) for k, v in K.items()}


def _mkr(b, k1=None, k2=None, base=None):
    e = (base or R1)[b]
    return ((K[k1] if k1 else e[0]), (_CPS[k1] if k1 else e[1]), (K[k2] if k2 else e[2]), (_CPS[k2] if k2 else e[3]), 1)


AB = {}
for _b in (16, 32):
    AB[_b] = [("R1", R1[_b], 0), ("M", M[_b], 0)] + [(n, _mkr(_b, k1=n), 0) for n in ("k1k8rb2", "k1rb4m1", "k1rb2u2m1")] \
        + [(n, _mkr(_b, k2=n), 0) for n in ("k2k8rb2", "k2rb4m1", "k2rb2u2m1")]
AB[32].append(("k2x4", _mkr(32, k2="k2rb2k2"), 0))
AB[8] = [("R1", R1[8], 0), ("k1k8rb2", _mkr(8, k1="k1k8rb2"), 0), ("k2k8rb2", _mkr(8, k2="k2k8rb2"), 0),
         ("k2M", _mk(8, "k1k4rb2"), 0)]
AB[1] = [("R1", R1[1], 0), ("k2k8rb2", _mkr(1, k2="k2k8rb2"), 0), ("k2n16", _mkr(1, k2="k2n16k8"), 0)]
_MB = {b: M[b] for b in (128, 256)}
AB[128] = [("M", M[128], 0)] + [(n, _mkr(128, **{("k1" if n.startswith("k1") else "k2"): n}, base=_MB), 0)
                                for n in ("k1k4n2", "k2k4n2", "k1n4m1")]
AB[256] = [("M", M[256], 0)] + [(n, _mkr(256, **{("k1" if n.startswith("k1") else "k2"): n}, base=_MB), 0)
                                for n in ("k1n4m1", "k1a4m1", "k2a4m1")] \
    + [("a4both", _mkr(256, k1="k1a4m1", k2="k2a4m1", base=_MB), 0)]
AB_BUCKETS = (16, 32, 8, 1, 128, 256)
PROBES = {}
DEFAULTS = dict(B)
DEFAULTS.update(R1)   # timed = R1
BUCKETS = tuple(sorted(DEFAULTS))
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
