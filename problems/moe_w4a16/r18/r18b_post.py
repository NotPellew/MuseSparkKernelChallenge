
# ---- r18b lab (round 11): (1) instruction-cost probes of the decode GEMMs (moe_cuda_src_r18p: dss + 134217728 * p; p 1 =
# DQL cheap dequant, 2 = HS half the scale HMUL2s; + 131072 = compute only): K-alone full vs probe at bs16 (FA's K1 k4r2n1,
# K2 k2r2n1) and bs32 (FA's a2 K1 / K2) -> how much of the co-bound time the dequant ALU work and the scale multiplies cost;
# (2) DFL flush window FL1 / FL3 at bs16 / 32; (3) the a2 K2 behind the dequant-once K1 at 192 / 256 / 384 / 512
# (a2 at bucket 128: K2-alone -6.8 us); (4) the bucket-4 / bucket-8 split at bs4 / bs11. Timed = FA (2nd FA sample).
_DQL, _HS, _CO = 134217728, 2 * 134217728, 131072
FA_DEF = dict(R18_DEF)
FA_DEF[4] = FE_DEF[8]
FA_DEF[8] = (_K1N1K2, 2, _K2N1K4, 2, 163)
FA_DEF[32] = _E32["a2L2"]
BUCKETS = tuple(sorted(FA_DEF))


def _pk(k, add):
    return k[:4] + (k[4] + add,) + k[5:]


def _fl(e, fl):
    return tuple(e[:4]) + (1 + 2 * 17 + 64 * fl,)


_A4A2 = (FA_DEF[256][0], FA_DEF[256][1], _K2_A2K2, 2, 227)
AB = {}
AB[16] = [("FA", FA_DEF[16], 0), ("FL1", _fl(FA_DEF[16], 1), 0), ("FL3", _fl(FA_DEF[16], 3), 0)]
AB[32] = [("FA", FA_DEF[32], 0), ("FL1", _fl(FA_DEF[32], 1), 0), ("FL3", _fl(FA_DEF[32], 3), 0)]
AB[256] = [("FA", FA_DEF[256], 0), ("a4a2L3", _A4A2, 0)]
AB[192] = [("FA", FA_DEF[256], 0), ("a4a2L3", _A4A2, 0)]
AB[384] = [("FA", FA_DEF[512], 0), ("a4a2L3", _A4A2, 0)]
AB[512] = [("FA", FA_DEF[512], 0), ("a4a2L3", _A4A2, 0)]
AB[4] = [("FA", FA_DEF[4], 0), ("b8new", FA_DEF[8], 0)]
AB[11] = [("FA", FA_DEF[8], 0), ("b8old", FA_DEF[4], 0)]
AB_BUCKETS = (16, 32, 256, 192, 384, 512, 4, 11)
_K1P16, _K2P16 = FA_DEF[16][0], FA_DEF[16][2]
_K1P32, _K2P32 = FA_DEF[32][0], FA_DEF[32][2]
PROBES = {
    16: [(1, _K1P16, 2, _pk(_K1P16, _DQL), "dql"), (1, _K1P16, 2, _pk(_K1P16, _HS), "hs"),
         (1, _K1P16, 2, _pk(_K1P16, _CO), "comp"), (1, _K1P16, 2, _pk(_K1P16, _CO + _DQL), "compdql"),
         (0, _K2P16, 2, _pk(_K2P16, _DQL), "dql"), (0, _K2P16, 2, _pk(_K2P16, _HS), "hs"),
         (0, _K2P16, 2, _pk(_K2P16, _CO), "comp")],
    32: [(1, _K1P32, 2, _pk(_K1P32, _DQL), "dql"), (1, _K1P32, 2, _pk(_K1P32, _HS), "hs"),
         (1, _K1P32, 2, _pk(_K1P32, _CO), "comp"),
         (0, _K2P32, 2, _pk(_K2P32, _DQL), "dql"), (0, _K2P32, 2, _pk(_K2P32, _HS), "hs")],
}
EXP_BYTES = {"w13": 8192 * 4096 // 2 + 8192 * 256, "w2": 4096 * 4096 // 2 + 4096 * 256}
DEFAULTS = dict(FA_DEF)
AB_ROUNDS = 3
TUNE_SEEDS = (11, 22, 33, 44, 55, 66, 77)
TUNE_BUDGET_S = 150.0
_k1, _k2 = {(8, 4, 1, 1, 1, 3, 0)}, {(8, 4, 1, 1, 1 + 256 * XLD2, 3, 0)}   # + fallback3
for _e in list(DEFAULTS.values()) + [x[1] for l in AB.values() for x in l]:
    for _k, _dst in ((_e[0], _k1), (_e[2], _k2)):
        nw, ks, rb, nt8, dss, ad, minb = _k
        _dst.add((nw, ks, rb, nt8, dss, minb, ad))
for _l in PROBES.values():
    for g, k, c, kp, tag in _l:
        for _kk in (k, kp):
            nw, ks, rb, nt8, dss, ad, minb = _kk
            (_k1 if g else _k2).add((nw, ks, rb, nt8, dss, minb, ad))
_K1_SHAPES, _K2_SHAPES = tuple(sorted(_k1)), tuple(sorted(_k2))
VARIANTS = []
for _gated, _shapes in ((1, _K1_SHAPES), (0, _K2_SHAPES)):
    for _nw, _ks, _rb, _nt8, _dss, _minb, _ad in _shapes:
        VARIANTS.append((_nw, _ks, _rb, _nt8, _dss, _gated, _minb, 0, _ad))
    VARIANTS.append((8, 2, 1, 2, 2 + (0 if _gated else 256 * XLD2), _gated, 2, 1, 0))   # generic-scale fallback variant
