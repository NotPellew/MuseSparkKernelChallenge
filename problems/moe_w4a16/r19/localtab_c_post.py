# local test table (r19c): hybrid with the cold pair's DFL dataflow (HD) at locally fitting buckets, incl. thr 0 (cold
# side empty: no release, no poll) and thr 100000 (hot side empty), plus a one-pass KW_BIG on a locally fitting variant
MKW_VARIANTS = []
for _k in [(2, 1, 128, 8, 1), (2, 1, 64, 6, 2)]:
    for _g in (1, 0):
        MKW_VARIANTS.append(_k[:4] + (_g, _k[4]))
def _hd(b, thr):
    t = DEFAULTS[b]
    return ("H", thr, ("b", t[0], t[1]), ("b", t[2], t[3]), (2, 1, 128, 8, 1), (2, 1, 128, 8, 1), t[4])
KW_TABLE = {8: _hd(8, 0), 16: _hd(16, 100000), 32: _hd(32, 4), 128: _hd(128, 16),
            KW_BIG: (("w", (2, 1, 64, 6, 2)), ("w", (2, 1, 64, 6, 2)))}
