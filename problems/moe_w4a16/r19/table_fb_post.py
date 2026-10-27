# ---- r19 FB table = FA with the cold pair's DFL dataflow (HD32). r19c 33ff24e0f1c4491b, paired in prepare vs the
# board path, FULL mean / median us: bs192 +2.1 / -1.7 (tie), bs256 -21.2 / -15.4 (H32 = FA: -13.4 / -10.9), bs300
# -17.4 / -20.3, bs384 -32.2 / -37.8, bs512 -69.0 / -52.5, bs800 -130.0 / -130.5, bs1024 -280.5 / -283.5; bs128 HD32
# +10.1 (bucket 128 stays on the board path). bs 1025..max in one pass on W128 (r19b: bs1100 -304.7, bs1536 -520.7).
def _hd32(b):
    t = DEFAULTS[b]
    return ("H", 32, ("b", t[0], t[1]), ("b", t[2], t[3]), (2, 1, 128, 8, 1), (2, 1, 128, 8, 1), t[4])


KW_TABLE = {256: _hd32(256), 512: _hd32(512), 1024: _hd32(1024),
            KW_BIG: (("w", (2, 1, 128, 8, 1)), ("w", (2, 1, 128, 8, 1)))}
