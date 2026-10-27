
# ---- r18a lab (round 11, 10-26): adaptive 16-token tiles (a2: experts with > 8 tokens run one 16-token tile instead
# of two 8-token tiles, i.e. one dequant of their weights per 16 tokens; experts with <= 8 tokens keep 8-token tiles) at
# the decode buckets 16 / 32 and their nearby sizes, under DFL2. r17f 84a9fa50: a2L3 at bucket 128 -16.9 us (-6.6%),
# bs96 -17.7 us. bs32 routings: 74% have an expert with > 8 tokens (tiles per expert 1.096 -> 1.022 with a2); bs32 is
# compute-bound (K1 comp-only 84.4 > weights-only 80.4 us). Timed = the r18 candidate table: FE + bucket 128 = a2L3 +
# bucket 1024 = a4k1L3 (FE's 256 / 512 kernels; r17f bs800 -58.6, bs1024 -60.4 us).
_DFL = 2 * 33554432
_K1_A2K2 = (8, 2, 2, 2, 2049 + _DFL, 1, 2)      # K1 KS2 RB2 adaptive <= 16 tokens (bucket 128 a2L3 K1)
_K2_A2K2 = (8, 2, 2, 2, 18945 + _DFL, 1, 2)     # K2 KS2 RB2 adaptive (bucket 128 a2L3 K2)
_K1_A2K4 = (8, 4, 2, 2, 2049 + _DFL, 1, 2)      # K1 KS4 RB2 adaptive (bs16 shape of FE's K1, new)
_K1N1K2 = (8, 2, 2, 1, 2049 + _DFL, 0, 2)       # FE bs32 K1
_K1N1K4 = (8, 4, 2, 1, 2049 + _DFL, 0, 2)       # FE bs8 / bs16 K1
_K2N1K2 = (8, 2, 2, 1, 18945 + _DFL, 0, 2)      # FE bs16 / bs32 K2
_K2N1K4 = (8, 4, 2, 1, 18945 + _DFL, 0, 2)      # FE bs8 K2
R18_DEF = dict(FE_DEF)
R18_DEF[128] = ((8, 2, 2, 2, 2049 + _DFL, 1, 2), 2, (8, 2, 2, 2, 18945 + _DFL, 1, 2), 2, 227)   # a2L3
R18_DEF[1024] = tuple(FE_DEF[256])                                                            # a4k1L3
assert R18_DEF[16] == (_K1N1K4, 2, _K2N1K2, 2, 163) and R18_DEF[32] == (_K1N1K2, 2, _K2N1K2, 2, 163), (R18_DEF[16], R18_DEF[32])
assert R18_DEF[8] == (_K1N1K4, 2, _K2N1K4, 2, 163), R18_DEF[8]
AB = {}
_E32 = {"a2L2": (_K1_A2K2, 2, _K2_A2K2, 2, 163), "a2k1L2": (_K1_A2K2, 2, _K2N1K2, 2, 163),
        "a2k2L2": (_K1N1K2, 2, _K2_A2K2, 2, 163)}
_E16 = {"a2L2": (_K1_A2K4, 2, _K2_A2K2, 2, 163), "a2k1L2": (_K1_A2K4, 2, _K2N1K2, 2, 163),
        "a2k2L2": (_K1N1K4, 2, _K2_A2K2, 2, 163), "k2c1": (_K1N1K4, 2, _K2N1K2, 1, 163),
        "a2kk2L2": (_K1_A2K2, 2, _K2_A2K2, 2, 163)}
AB[32] = [("FE", R18_DEF[32], 0)] + [(n, e, 0) for n, e in _E32.items()]
AB[16] = [("FE", R18_DEF[16], 0)] + [(n, e, 0) for n, e in _E16.items()]
AB[8] = [("FE", R18_DEF[8], 0), ("k1k2k2k4L2", (_K1N1K2, 2, _K2N1K4, 2, 163), 0),
         ("k1k2k2k2L2", (_K1N1K2, 2, _K2N1K2, 2, 163), 0)]
for _n in (24, 48, 64):
    AB[_n] = [("FE", R18_DEF[32], 0), ("a2L2", _E32["a2L2"], 0), ("a2k1L2", _E32["a2k1L2"], 0)]
AB[12] = [("FE", R18_DEF[16], 0), ("a2L2", _E16["a2L2"], 0)]
AB[128] = [("FE", FE_DEF[128], 0), ("a2L3", R18_DEF[128], 0)]
AB[160] = [("FE", FE_DEF[128], 0), ("a2L3", R18_DEF[128], 0)]
AB[1024] = [("R1024", FE_DEF[1024], 0), ("a4k1L3", R18_DEF[1024], 0)]
AB_BUCKETS = (32, 16, 128, 8, 24, 48, 64, 12, 160, 1024)
PROBES = {}
DEFAULTS = dict(R18_DEF)
BUCKETS = tuple(sorted(DEFAULTS))
AB_ROUNDS = 3
TUNE_SEEDS = (11, 22, 33, 44, 55, 66, 77)
TUNE_BUDGET_S = 150.0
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
