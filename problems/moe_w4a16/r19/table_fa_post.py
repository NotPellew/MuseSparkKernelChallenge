# ---- r19 FA table (r19b 9584e67bcb84489b, paired in prepare vs the board path, FULL mean / median us):
# hybrid H32 (board kernels for experts with <= 32 pairs, mkw W128 for the rest) at buckets 256 (bs256 -13.3 / -11.1,
# bs384 -21.3 / -25.4), 512 (bs512 -54.7 / -39.2, bs600 -99.6 / -64.9, bs700 -96.6 / -90.2) and 1024 (-272.9 / -270.1);
# bs 1025..max in one pass on W128 (bs1100 -304.7 / -294.2, bs1536 -520.7 / -529.2 vs two / more 1024-chunks).
# Every other bucket (1 .. 128) stays on the board path; any entry that fails its prepare self-test does too.
def _h32(b):
    t = DEFAULTS[b]
    return ("H", 32, ("b", t[0], t[1]), ("b", t[2], t[3]), (2, 1, 128, 8, 1), (2, 1, 128, 8, 1))


KW_TABLE = {256: _h32(256), 512: _h32(512), 1024: _h32(1024),
            KW_BIG: (("w", (2, 1, 128, 8, 1)), ("w", (2, 1, 128, 8, 1)))}
