# ================================================================ cz7 check B: F1 frozen + round-2 sweep (more variants / splits)
LSKC_TABLE = {
    ('pooler', 1): ('lskc', (102, 2, 0, 0)),
    ('pooler', 8): ('lskc', (102, 2, 1, 0)),
    ('pooler', 16): ('lskc', (104, 2, 1, 0)),
    ('pooler', 32): ('lskc', (108, 2, 0, 0)),
    ('qkv_gate', 1): ('lskc', (100, 2, 1, 0)),
    ('qkv_gate', 8): ('lskc', (100, 2, 0, 0)),
    ('unpooler', 16): ('lskc', (104, 1, 1, 0)),
}
LSKC_TUNE = True
LSKC_SHAPES = [("qkv_gate", 1), ("qkv_gate", 8), ("pooler", 1), ("pooler", 8), ("qkv_gate", 16), ("pooler", 16),
               ("unpooler", 16), ("qkv_gate", 32), ("pooler", 32), ("unpooler", 32), ("o", 1), ("unpooler", 1),
               ("unpooler", 8)]
