# bf16_proj round 9 pins

- 10_r9_a_UNCHECKED.py = dev/r9/cand_r9_a.py (md5 958026bc): r7 frozen2b (lzk 12-bit lossless planes, exception
  values stored as BF16 bits, lean; 8 entries) + qkv16 = lzk var 19 (NB2 RBW2 D1 MINB3, cluster S4, the geometry of
  cz7's qkv16 winner) + window-position guard (-100 <= 2Q-127 <= 0 else plain BF16 per layer). Local: test_lzk,
  Opus exact_check (3 seeds, every element + one-hot every column through all 9 entries), adv_check (incl. window
  too high / edges), replay 100x judge-like, gate 9+260+graph, sanitizers 0 on var 19. Exact-file check: pending
  (bf16 checks resume 00:00 UTC). Expected ~1.35x (frozen2 checked 1.349x; qkv16 ~-0.8 us if var 19 matches cz7's C138).

- (2026-10-25 morning report) 10_r9_a_UNCHECKED.py IS NOW CHECKED: de61ee2a533d4445 = **1.3457x [1.326, 1.366]**, 9/9
  (board cz7_f3 1.342x: within noise). qkv16 on lzk var19 S4 = 13.43 us vs cz7's lskc C138 11.60 us (+1.8 us:
  hypothesis refuted); the other r7 lzk entries ran at or below cz7_f3 (poo32 17.94 vs 18.93, unp32 17.29 vs 18.22).
  Next bf16 file: r9_a with qkv16 back on C138 (~1.35x expected) - needs a freeze + one check.
- _sweep_r9_s1.py = dev/r9/cand_r9_s1.py (byte-identical, md5 ed37d76c): bf16 check 2 (lzx sweep), never launched;
  rental entry bf16.nx.r9.sweep_s1. Never submit as is (sweep file).
