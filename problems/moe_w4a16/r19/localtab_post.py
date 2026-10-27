# local test table: every mkw variant shape in some bucket, plus both mixed (board + mkw) orders
MKW_VARIANTS = []
for _k in [(2, 1, 64, 8, 1), (2, 1, 128, 8, 1), (2, 2, 64, 6, 1), (2, 1, 64, 12, 1), (2, 1, 32, 8, 2)]:
    for _g in (1, 0):
        MKW_VARIANTS.append(_k[:4] + (_g, _k[4]))
KW_TABLE = {
    32: (("b", DEFAULTS[32][0], DEFAULTS[32][1]), ("w", (2, 1, 64, 8, 1))),
    128: (("w", (2, 1, 64, 8, 1)), ("w", (2, 1, 64, 8, 1))),
    256: (("w", (2, 1, 128, 8, 1)), ("w", (2, 1, 128, 8, 1))),
    512: (("w", (2, 2, 64, 6, 1)), ("w", (2, 1, 32, 8, 2))),
    1024: (("w", (2, 1, 32, 8, 2)), ("b", DEFAULTS[1024][2], DEFAULTS[1024][3])),
}
