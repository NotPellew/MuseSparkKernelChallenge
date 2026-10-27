# ================================================================ r2: router Triton re-tiles adopted in check 126c2749871c45e4 (in-run sweep)
# rou128 T64/64/128/s16 11.87 vs 12.26 (T64/128/64/s33); rou256 T64/64/128/s8 13.70 vs 14.24 (T64/128/64/s16): us ev, same run.
TUNED_V2.update({
    ('router', 128): ('skinny', (64, 64, 128, 16, 4, 4, 1, 1)),
    ('router', 256): ('skinny', (64, 64, 128, 8, 4, 4, 1, 1)),
})
