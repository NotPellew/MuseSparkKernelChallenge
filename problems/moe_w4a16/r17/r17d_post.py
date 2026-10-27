
# ---- r17d lab (stage A): CR = co-resident pipelined K1/K2 at decode sizes. K1 at 1 CTA/SM (grid = #SMs) leaves one
# CTA slot per SM free, so the PDL-launched K2 (DFL build: acquire-poll per expert, no griddepcontrol.wait) runs
# beside K1 from the start; K1 releases every task (DFE build, flush window 64 >= its tasks per CTA) so K2
# streams W2 of finished experts while K1 still streams W13 (one continuous weight stream instead of K1 tail + K2
# ramp). Entries per decode bucket: R1 / DFL2 (r17c) / CR (c1 1, c2 1, FL 8) / CR2 (c1 1, c2 2, FL 8) / RL8 (board
# grids, DFE every task = eager flush cost) / CRs2 (CR flushing every 2nd task) / M1 (c1 1, no DF: K1's own
# 1-CTA/SM cost). DFE = DF == 3 build; flush window 255 (= every task), stride in a.dfl >> 8.
def _de(k):   # DFE build: dss + 3 * 33554432 (template DF == 3)
    return _dfk(_dfk(_dfk(k)))


def _cr(e, c1, c2, fl):
    k1, _c1, k2, _c2, _p = e
    return (_de(k1), c1 or _c1, _de(k2), c2 or _c2, _dz(fl))


def _m1(e):
    k1, _c1, k2, c2, p = e
    return (k1, 1, k2, c2, p)


AB = {}
for _b in (16, 8, 32, 1):
    _e = R1F[_b]
    AB[_b] = [("R1", _e, 0), ("DFL2", _dl(_e, 2), 0), ("CR", _cr(_e, 1, 1, 255), 0), ("CR2", _cr(_e, 1, 2, 255), 0),
              ("CRs2", _cr(_e, 1, 1, 255 + 256 * 2), 0), ("RE", _cr(_e, 0, 0, 255), 0), ("M1", _m1(_e), 0)]
for _n, _b in ((12, 16), (24, 32), (4, 8), (48, 32)):
    AB[_n] = [("R1", R1F[_b], 0), ("DFL2", _dl(R1F[_b], 2), 0), ("CR", _cr(R1F[_b], 1, 1, 255), 0), ("CR2", _cr(R1F[_b], 1, 2, 255), 0)]
AB_BUCKETS = (16, 8, 32, 1, 12, 24, 4, 48)
U2_BS = (384,)   # last bucket: a crash in the new stream kernel cannot cost the A/B results before it
AB[1] += [("FA", FA1, 0)]   # 4th FA sample, now over 5 routings (judge: FA slower at bs1 in 2 of 2 runs)
FB_DEF = {1: R1F[1], 8: _dl(R1F[8], 2), 16: _dl(R1F[16], 2), 32: _dl(R1F[32], 2), 128: _dl(R1F[128], 3),
          256: _dl(R1F[256], 3), 512: R1F[512], 1024: R1F[1024]}
# bs256: 4th a4 sample with DFL (a4L3) next to the FB entry (DFL3), and the U rider
_A4K1 = _mk16(R1F[256], "k1a4m1")   # dequant-once K1 only (a4both K2 at 1 CTA/SM pays the poll: a4L2 K2 +0.9 vs -4.4)
AB[256] = [("R1", R1F[256], 0), ("DFL3", _dl(R1F[256], 3), 0), ("a4L3", _dl(_A4, 3), 0), ("a4k1", _A4K1, 0),
           ("a4k1L3", _dl(_A4K1, 3), 0)]
AB[192] = [("R1", R1F[256], 0), ("DFL3", _dl(R1F[256], 3), 0), ("a4k1", _A4K1, 0), ("a4k1L3", _dl(_A4K1, 3), 0)]
AB[384] = [("R1", R1F[512], 0), ("R256", R1F[256], 0), ("R256L3", _dl(R1F[256], 3), 0), ("a4k1L3", _dl(_A4K1, 3), 0)]
AB_BUCKETS = (16, 8, 32, 1, 12, 24, 4, 48, 256, 192, 384)
PROBES = {}
LABSTREAM_BS = U2_BS
_lab_stream_lines = _lab_stream2_lines
DEFAULTS = dict(FB_DEF)   # timed = the FC table (FB with the board's bs1 entry): a 2nd sample of FC's kernels
BUCKETS = tuple(sorted(DEFAULTS))
AB_ROUNDS = 3
TUNE_SEEDS = (11, 22, 33, 44, 55)   # 5 routings per bucket (bs1 expert count varies 2-4)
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
