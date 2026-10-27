# bf16_proj round 10 candidates

- **10_r10_a.py** = dev/r10/cand_r10_a.py (md5 fcfba3bb, sha256 60d5700e...): r9_a's lzk entries (r7 frozen2 table, BF16-bit
  exception records, window guard) + qkv16 on dev/cz7's lskc C138 S4 (the board's qkv16 kernel, + the same window-position
  guard -100 <= 2Q-127 <= 0). Exact-file check 451957cbe03240b2: **1.354x [1.334, 1.375]**, 9/9, prepare 72.6 s, content
  hash MATCH. Board cz7_f3 1.342 (9f74265e). Local gate ALL OK (dev/r10/NOTES.md). Pre-submit reviews: lskc = board code
  (reviewed for cz7_f3) + guard; lzk = r7 frozen2b/r9_a code (reviewed in dev/r7/opus_review); composition order = lskc
  before lzk (dev/r10/mk_r10.py docstring).
- **20_r10_b.py** = dev/r10/cand_r10_b.py (md5 72807704): r10_a + three frozen cuBLASLt algorithms at exactly m=128/256
  (pooler 128 / 256, qkv 128; dev/r10/lt_r10_lean.py: dlsym'd cuBLASLt, algorithm rebuilt from its config attributes,
  AlgoCheck, precision <= 1.25x F.linear + probe rows exact, else the incumbent). Exact-file check 29e9ef0447794eaa
  **1.355x [1.335, 1.376]**, hash MATCH, prepare 102.6 s; in-run (L2 68a48925) gains poo256 -1.85, qkv128 -0.44, poo128
  -0.45 us. Local gate: see dev/r10/NOTES.md.
- **30_r10_c.py** = dev/r10/cand_r10_c.py (md5 ded9848d): r10_b with qkv1 and qkv8 on lzk Z17 at cluster S3 (paired
  in-prepare A/B in lab 956b71f9: qkv8 14.69 -> 14.37, qkv1 14.30 -> 13.98 us; L1 sweep agreed). Exact-file check
  1adda86368324533 **1.350x [1.330, 1.370]**, hash MATCH, prepare 83.6 s. Recommended bf16 candidate by paired
  evidence (single checks of the r10 family: 1.350-1.361, mean 1.354; board 1.342).
- 30_r10_c.py second sample: inside lab L4 9cc7a9e3b84648b0 (zg v3 not adopted -> the timed path = r10_c) **1.364x**.
- Not a candidate: dev/r10/cand_r10_zg4.py (zg v4 lab, unchecked) -- compressed swap-AB wgmma for m 65..128; correct on
  the H200 (labs 956b71f9 / 9cc7a9e3) but 1.6-1.8x slower than cuBLAS so far.
