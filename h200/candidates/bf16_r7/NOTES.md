# bf16_r7 candidates (lossless BF16 weight compression, "lzk")

- 10_r7_frozen1.py = dev/r7/cand_r7_frozen1.py (md5 8eb18fe3; content hash MATCH job 1375220ef8d54d10): r3f1 frozen
  (board 1.289x) + lzk (12-bit lossless planes decoded into mma A fragments inside the lsk structure; exceptions patched
  exactly; prepare-time bit-exact verification + plain-BF16 fallback per layer). Frozen lzk entries: poo1/poo8/poo16,
  qkv1/qkv8, unp16. Check 1375220ef8d54d10: **1.329x [1.309, 1.349]**, 9/9 (sweep run 72efb7ce with the same table
  1.339x). Judge deltas vs board run: poo1 -2.4, poo8 -3.2, poo16 -2.1, unp16 -1.3, qkv1 -0.8, qkv8 -0.4 us.
  Details and review material: dev/r7/NOTES.md.
- **20_r7_frozen2.py** = dev/r7/cand_r7_frozen2.py (md5 b45cdd52; content hash MATCH job 16bd05c5e6154ac0): r3f1 frozen +
  lzk v4 core trimmed to the 6 used variants (GM1 = output CTA gathers x at exception columns via 4-B cp.async; GM2 =
  in-loop exact patch from the B-fragment registers via shuffles) + frozen table of 8 entries (poo1/8/16/32,
  qkv1/8, unp16/32). Check 16bd05c5e6154ac0: **1.349x [1.329, 1.370]**, 9/9 (sweep runs with the same entries 1.350 /
  1.358). Judge deltas vs board run b8f8c3c2: poo8 -3.18, poo1 -2.97, poo16 -2.89, unp16 -2.74, unp32 -1.36,
  qkv1 -1.01, poo32 -0.99, qkv8 -0.57 us. **Current best r7 candidate (supersedes 10_r7_frozen1).**
- **21_r7_frozen2b_UNCHECKED.py** = dev/r7/cand_r7_frozen2b.py (md5 97cfebaa): same 8 frozen entries and the same
  measured kernels as frozen2, but (a) the ~0.014% out-of-window exception values are stored as their **BF16 bit
  patterns** (frozen2 stores them as FP32 numbers equal to the BF16 values -- lossless, but lesson 1 says never store a
  BF16 weight wider) and widened in-kernel by a 16-bit shift; (b) lean: only the two measured patch modes (GM1 output-CTA
  cp.async gather, GM2 in-loop shuffle patch) and the 6 used variants, no sweep code. 157 lines shorter. Local: full
  test_lzk (all variants x S x m, probes on exception columns bit-exact), gate --mock, replay 100x (+ forced lzk on all
  16 shapes), compute-sanitizer memcheck/racecheck/synccheck 0, sm_90a no spills/local memory. **NOT checked on the
  judge (team quota exhausted 2026-10-24)**: needs one exact-file check (expect ~1.35x like frozen2) before submitting.
- 90_next_sweep_r7f.py = dev/r7/cand_r7f.py (md5 9ff690f6): next experiment, not a candidate: frozen2's table as
  incumbents + GM4b (batched epilogue patch) and GM5 (prepare-built per-warp event lists) variants, in-prepare A/B +
  LAB. If a variant wins >= 0.3 us, freeze with dev/r7/mkfrozen.py (--lean needs the variants ported to
  lzk_core_final.py) and check the exact file.
