
# ---- r17f lab (prepared in stage A for stage B / rental): re-tune the decode K1 x K2 pairs under DFL2 (the board's
# pairs were tuned without dataflow; K2 now fills K1's tail, which may favour other split-K / grid shapes), bs1 pairs
# over 7 routings (FA won in-prepare 4 times but lost twice on the judge), bucket 1024 = a4k1L3 at bs 800 / 1024, and
# DFX (DF == 3 builds: DFL + K2 poll elision once rdy[32] says every K1 CTA released its last task; source
# moe_cuda_src_r17x.py = r17 + r17/dfx_patches.py) at every DFL bucket and with the a4 K2 at 256. Timed = FE's table.
FE_DEF = dict(FD_DEF)
FE_DEF[512] = _dl(_A4K1, 3)
_K1D = {"k1k8": K["k1k8rb2"], "k1k4": K["k1k4rb2"], "k1k2": K["k1rb2xs"]}
_K2D = {"k2k8": _K["k2k8rb2"] if "k2k8rb2" in _K else (8, 8, 2, 1, 1 + _XS + _CA + _PW, 0, 2), "k2k4": K["k2k4rb2"],
        "k2k2": K["k2rb2k2xs"]}
AB = {}
for _b in (8, 16, 32):
    AB[_b] = [("FE", FE_DEF[_b], 0)]
    for _n1, _k1 in _K1D.items():
        for _n2, _k2 in _K2D.items():
            _e = (_k1, 2, _k2, 2, 1)
            if _e[0] == R1F[_b][0] and _e[2] == R1F[_b][2]:
                continue
            AB[_b].append((f"{_n1}{_n2}L2", _dl(_e, 2), 0))
for _b in (8, 16, 32):
    AB[_b].insert(1, ("XL2", _dx(R1F[_b], 2), 0))   # r17 DFX: DFL2 + K2 poll elision once every K1 CTA is done
# (no DFX at 128 / with the k2r2n2 K2: its DF == 3 build spills in the HMMA loop on sm_90; the a4 K2 does not)
# bucket 128: adaptive 16-token tiles (K1 / K2 k2r2n2 with ADAPT: experts with <= 8 tokens run 8-token tiles, half the
# MMA and x work of the padded 16-token tile; the judge's bs128 routings have 19-27 experts, most with <= 8 tokens)
def _ad(k):
    return k[:5] + (1,) + k[6:]


_A2 = (_ad(R1F[128][0]), R1F[128][1], _ad(R1F[128][2]), R1F[128][3], 1)
_A2K1 = (_ad(R1F[128][0]), R1F[128][1], R1F[128][2], R1F[128][3], 1)
AB[128] = [("FE", FE_DEF[128], 0), ("a2L3", _dl(_A2, 3), 0), ("a2k1L3", _dl(_A2K1, 3), 0)]
AB[96] = [("FE", FE_DEF[128], 0), ("a2L3", _dl(_A2, 3), 0)]
AB[256] = [("FE", FE_DEF[256], 0), ("a4k1L5", _dl(_A4K1, 5), 0), ("a4XL3", _dx(_A4, 3), 0), ("a4L3", _dl(_A4, 3), 0)]
AB[512] = [("FE", FE_DEF[512], 0), ("a4k1L5", _dl(_A4K1, 5), 0), ("a4k1L8", _dl(_A4K1, 8), 0)]   # 1 CTA/SM K1: more tasks per CTA
AB[1] = [("FE", FE_DEF[1], 0), ("FA", FA1, 0), ("k1k4m3", (K["k1k4rb2"], 2, R1F[1][2], R1F[1][3], 1), 0),
         ("k2k4", (R1F[1][0], R1F[1][1], K["k2k4rb2"], 2, 1), 0)]
for _n in (800, 1024):
    AB[_n] = [("R1024", R1F[1024], 0), ("a4k1L3", _dl(_A4K1, 3), 0), ("a4XL3", _dx(_A4, 3), 0)]
AB[12] = [("FE", FE_DEF[16], 0), ("XL2", _dx(R1F[16], 2), 0)]
AB[24] = [("FE", FE_DEF[32], 0), ("XL2", _dx(R1F[32], 2), 0)]
AB_BUCKETS = (16, 8, 32, 128, 256, 1, 12, 24, 96, 512, 800, 1024)
PROBES = {}
LABSTREAM_BS = ()
DEFAULTS = dict(FE_DEF)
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
