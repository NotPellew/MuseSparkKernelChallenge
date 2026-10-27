
# ---- r18d lab (round 11): every kernel in the L13 code layout (source moe_cuda_src_r18d = r17x + L13 everywhere; the
# repack uses POS13), i.e. FB's kernels; timed = FB's table (2nd FB sample). Re-tune under L13 (r18c: the dequant is ~2
# FMA-pipe ops per q-word cheaper, so configs that traded compute for memory behaviour may now win): bs16 K1 KS2 / a2 /
# K2 KS4 / K1 RB1 at 3 CTAs/SM; bs32 FL3 / K2 n1 / K1 RB1 m3; bs8 K2 KS2 / K1 RB1 m3; bs128 / 256 the a2 K2 behind the
# dequant-once K1; nearby 12 / 24 / 48 / 192.
for _h in range(2):
    for _b in range(4):
        _t = _TGT[_b] + 16 * _h
        POS[0][_h][_b] = _t - 2
        POS[1][_h][_b] = _t - 6
        POS[2][_h][_b] = (_t - 12) % 32
        POS[3][_h][_b] = (_t - 8) % 32 if _b == 0 else _t
assert sorted(p for o in POS for h in o for p in h) == list(range(32))
_K1R1M3 = (8, 4, 1, 1, 2049 + _DFL, 0, 3)          # K1 KS4 RB1 at 3 CTAs/SM (80 regs), DFL build
_K1R1M3K2 = (8, 2, 1, 1, 2049 + _DFL, 0, 3)        # K1 KS2 RB1 at 3 CTAs/SM, DFL build
FB_DEF = dict(FA_DEF)
AB = {}
AB[16] = [("FB", FB_DEF[16], 0), ("k1k2", (_K1N1K2, 2, _K2N1K2, 2, 163), 0), ("a2kk2", _E16["a2kk2L2"], 0),
          ("k2k4", (_K1N1K4, 2, _K2N1K4, 2, 163), 0), ("k1r1m3", (_K1R1M3, 3, _K2N1K2, 2, 163), 0)]
AB[32] = [("FB", FB_DEF[32], 0), ("FL3", _fl(FB_DEF[32], 3), 0), ("a2k1", _E32["a2k1L2"], 0),
          ("k1r1m3", (_K1R1M3K2, 3, _K2_A2K2, 2, 163), 0)]
AB[8] = [("FB", FB_DEF[8], 0), ("k2k2", (_K1N1K2, 2, _K2N1K2, 2, 163), 0), ("k1r1m3", (_K1R1M3, 3, _K2N1K4, 2, 163), 0)]
AB[128] = [("FB", FB_DEF[128], 0), ("a4a2", (FB_DEF[256][0], 1, _K2_A2K2, 2, 227), 0)]
AB[256] = [("FB", FB_DEF[256], 0), ("a4a2", _A4A2, 0)]
AB[12] = [("FB", FB_DEF[16], 0), ("k1k2", (_K1N1K2, 2, _K2N1K2, 2, 163), 0), ("k1r1m3", (_K1R1M3, 3, _K2N1K2, 2, 163), 0)]
AB[24] = [("FB", FB_DEF[32], 0), ("a2k1", _E32["a2k1L2"], 0)]
AB[48] = [("FB", FB_DEF[32], 0), ("FL3", _fl(FB_DEF[32], 3), 0)]
AB[192] = [("FB", FB_DEF[256], 0), ("a4a2", _A4A2, 0)]
AB_BUCKETS = (16, 32, 8, 256, 128, 12, 24, 48, 192)
PROBES = {}
DEFAULTS = dict(FB_DEF)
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
