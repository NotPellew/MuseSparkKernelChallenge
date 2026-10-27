# local test table (r19b): hybrid entries incl. the edge cases (thr 0: every local expert hot, the board kernels get no
# task; thr 100000: no hot expert, the mkw kernels get no task), plain W128 / Wm64 / W4c, one pass above 1024
MKW_VARIANTS = []
for _k in [(2, 1, 128, 8, 1), (4, 1, 64, 6, 1), (2, 1, 64, 6, 2)]:
    for _g in (1, 0):
        MKW_VARIANTS.append(_k[:4] + (_g, _k[4]))
def _hb(b, thr):
    t = DEFAULTS[b]
    return ("H", thr, ("b", t[0], t[1]), ("b", t[2], t[3]), (2, 1, 128, 8, 1), (2, 1, 128, 8, 1))
KW_TABLE = {
    8: _hb(8, 0), 16: _hb(16, 100000), 32: _hb(32, 4), 128: _hb(128, 16),
    256: (("w", (2, 1, 128, 8, 1)), ("w", (2, 1, 128, 8, 1))),
    512: (("w", (2, 1, 64, 6, 2)), ("w", (2, 1, 64, 6, 2))),
    1024: (("w", (4, 1, 64, 6, 1)), ("w", (4, 1, 64, 6, 1))),
}
