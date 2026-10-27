# ================================================================ r2 FROZEN table: per-shape best of checks 126c2749871c45e4 (A, lsk),
# 6139a01c36284bd0 (B, Triton TMA) and b157635cb08b4108 (C: qkv32 one-kernel split-K, poo32 lsk), by in-run sweeps / judge times.
FIN_TUNE = False
LSK_TABLE = {
    ('o', 1): ('lsk', (0, 1, 1, 0)),
    ('pooler', 1): ('lsk', (0, 2, 1, 0)),
    ('pooler', 8): ('lsk', (1, 1, 1, 0)),
    ('pooler', 16): ('lsk', (4, 2, 1, 0)),
    ('pooler', 32): ('lsk', (5, 1, 1, 0)),
    ('qkv_gate', 1): ('lsk', (0, 2, 0, 0)),
    ('qkv_gate', 8): ('lsk', (0, 2, 1, 0)),
    ('qkv_gate', 16): ('lsk', (4, 2, 0, 0)),
    ('router', 1): ('lsk', (10, 8, 0, 0)),
    ('router', 8): ('lsk', (10, 8, 1, 0)),
    ('router', 16): ('lsk', (12, 8, 1, 0)),
    ('unpooler', 1): ('lsk', (0, 4, 0, 0)),
    ('unpooler', 8): ('lsk', (0, 4, 1, 0)),
}
TMA_TABLE = {
    ('o', 8): ('tma', (16, 64, 256, 1, 4, 4, 1, 0)),
    ('o', 16): ('tma', (16, 64, 256, 1, 4, 4, 1, 0)),
    ('o', 32): ('tma', (32, 64, 256, 1, 4, 4, 1, 0)),
    ('o', 64): ('tma', (64, 64, 128, 1, 4, 4, 0, 0)),
    ('router', 32): ('tma', (32, 64, 128, 16, 4, 5, 1, 1)),
    ('router', 64): ('tma', (64, 64, 64, 33, 4, 4, 0, 1)),
    ('router', 256): ('tma', (128, 64, 64, 16, 4, 4, 0, 1)),
}
SK_TABLE = {
    ('qkv_gate', 32): ('sk', (64, 32, 256, 3, 4, 4, 1, 0, 0)),
}
