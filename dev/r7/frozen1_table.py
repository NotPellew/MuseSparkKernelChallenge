

# ======== appended: r7 FROZEN lzk table (in-prepare A/B winners of check 72efb7ce0d5b43e7, >= 0.3 us vs the r3f1 entry)
# in-run cold-L2 graph replay us (incl. ~4.8 us graph overhead): poo1 18.14 vs 21.31, poo8 18.82 vs 21.34, poo16 19.39 vs
# 22.11, qkv1 14.21 vs 15.10, qkv8 14.66 vs 15.30, unp16 19.78 vs 21.06 (cuBLAS). Not adopted (lzk slower): o all m,
# unp1/unp8, qkv16/32, poo32, unp32.
LZK_TUNE = False
LZK_TABLE = {
    ('pooler', 1): ('lzk', (2, 1, 1, 0)),
    ('pooler', 8): ('lzk', (2, 1, 1, 0)),
    ('pooler', 16): ('lzk', (5, 1, 0, 0)),
    ('qkv_gate', 1): ('lzk', (0, 2, 1, 0)),
    ('qkv_gate', 8): ('lzk', (0, 2, 1, 0)),
    ('unpooler', 16): ('lzk', (6, 1, 1, 0)),
}
