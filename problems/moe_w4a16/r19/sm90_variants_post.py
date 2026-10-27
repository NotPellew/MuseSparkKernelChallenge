# compile probe: a spread of mkw variants
MKW_VARIANTS = []
for _k in [(2, 1, 64, 8, 1), (2, 1, 128, 8, 1), (2, 2, 64, 6, 1), (2, 1, 64, 12, 1), (2, 1, 32, 8, 2)]:
    for _g in (1, 0):
        MKW_VARIANTS.append(_k[:4] + (_g, _k[4]))
