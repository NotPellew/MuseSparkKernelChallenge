# ---- r19 FC table = FB with bucket 256's cold side on the bucket-128 a2 DFL3 kernels (HD32a). r19d 3233545940dc4b8d,
# paired in prepare vs the board path, FULL mean / median us: bs192 -14.8 / -13.8 (FB's HD32: +2.4 / -1.2), bs256
# -33.7 / -35.0 (HD32: -21.0 / -16.1), bs300 -25.3 / -22.4 (-16.9 / -20.4). Buckets 512 / 1024 keep FB's HD32 (a4 cold:
# bs512 a2 cold -70.5 vs -68.7 mean = < 1%; bs1024 tie); bs 1025..max one pass on W128; buckets 1-128 = the board path.
def _hd32(b, cold=None):
    t = DEFAULTS[b]
    c = DEFAULTS[cold if cold is not None else b]
    return ("H", 32, ("b", c[0], c[1]), ("b", c[2], c[3]), (2, 1, 128, 8, 1), (2, 1, 128, 8, 1), c[4])


KW_TABLE = {256: _hd32(256, cold=128), 512: _hd32(512), 1024: _hd32(1024),
            KW_BIG: (("w", (2, 1, 128, 8, 1)), ("w", (2, 1, 128, 8, 1)))}
