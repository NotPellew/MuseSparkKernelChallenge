# cz7: lossless 12-bit BF16 weights inside lsk (muse_bf16_proj, round 7, 2026-10-24 from 17:35 UTC)

**20:14 UTC — bf16 scored run 9f74265e3cf84621 (cand_cz7_f3.py, lossless 12-bit weights): 1.342× [1.322, 1.362], passed → KEEP; bf16 rank 57 (was 99); overall 107. Watcher disabled.**

**cz7 SUMMARY (18:55 UTC): submit candidate dev/cz7/cand_cz7_f3.py = check 346fc3eba6b64ebb 1.336x [1.315, 1.356]
(F1 6e0a17a6 1.335, F2 f1b6b046 1.336; sweeps A 7e228a97 1.330, B 658e13a4 1.339; board 1.289). No checks pending.
The parallel dev/r7 lzk track is ahead (sweep 71b9c9e0 1.358x); cz7's qkv16 entry is worth porting into it.**


Approved by Yannic 16:45 UTC (build + submit if good after Opus + Kimi pre-submit reviews; the orchestrator submits).
Base: board lead dev/r5/cand_r3f1_frozen.py (1.289x, b8f8c3c2). Files here: lskc.py (appended section), mk_cz7.py
(lead + lskc.py + tail), test_cz7.py (unit tests), san_cz7.py (sanitizer driver), gate via dev/r5/gate_r5.py --mock.

## Format / kernel (lskc = lsk + COMP template flag)
- Per (16-row block, 64-k chunk, lane): s plane 32 B (exact low byte of each BF16 = exp bit 0 | mantissa) + c plane 16 B
  (nibble = sign << 3 | (exp >> 1) - Q, window exps [2Q, 2Q+16), Q per matrix; generator weights: Q = 54, window
  2^-19..2^-4). 1536 B per warp-chunk vs 2048 B plain (-25% W bytes). Same lsk fragment order / K permutation, so x
  stays in its natural layout. Decode of a lane's k16 A fragment (8 weights): 2 masks, 2 adds, 2 shift/or, 4 prmt.
- Exceptions (exp outside the window, incl. +-0, subnormals; non-finite -> whole layer stays plain): code 0 / low
  byte 0 -> decodes to Wa = 2^(2Q-127); per (row tile, K split) list (col, exact FP32 value) with per-row offsets,
  padded to cap = max count of the geometry (<= 256, else that geometry is not used). Entries/offsets prefetched into
  registers at kernel start (consumed only in the epilogue); epilogue loads x[tok][col] (L1-hot) into smem and the
  thread that owns output (tok, row) adds x*(-Wa) then x*W in fixed order (both products exact in FP32): probe rows
  bit-exact, deterministic. Exception rates on the generator weights: qkv 0.0140%, o 0.0115%, pooler 0.0138%,
  unpooler 0.0095%; caps per geometry ~10-60.
- Guard (prepare, weights only): non-finite weight, > 1e-3 exceptions, decode-mirror mismatch -> layer stays plain BF16;
  every adopted config re-checked on device (random rows < 5e-3 vs FP64, probe rows exact, single-nonzero rows on
  exception columns bit-exact).

## Local verification (RTX 5070 Ti, sm_120a)
- test_cz7.py: guard (inf / nan / 80% exceptions -> plain); 1288 (layer x variant x S x m in 1,3,8,9,16,17,32)
  configs vs FP64 + probe rows + exception-column probes all OK; vs plain lsk at the same geometry only outputs with
  an exception term differ, <= 1 BF16 ulp (FP32 summation order); identity sweeps (every weight of qkv/o/pooler/
  unpooler-slice through the kernel as 8*e_col rows) 0 mismatches; adversarial 2048x2048 matrix with every in-window
  pattern + every finite out-of-window pattern (+-0, subnormals, tiny/huge normals) at 1.5% exceptions: identity 0
  mismatches, rel err = plain lsk (1.7e-3); CUDA graph replay == eager.
- compute-sanitizer (san_cz7.py, 96 launches, S = 1 and cluster S > 1, every NB, exceptions present): memcheck 0
  errors, racecheck 0 hazards, synccheck 0 errors.
- gate_r5 --mock --quick with the sweep on: 9 tests + 70 nearby + graph ALL OK. sm_90a ptxas: COMP variants 66-206
  regs, no spills except 107 (NB2 D4, 88 B; its plain twin spills 240 B).

## Check log
- **Check A (cand_cz7a.py, md5 e31afe8c = lead + lskc.py, LSKC_TUNE on, budget 235 s): in-prepare A/B per shape**
  (lead's entry vs compressed lsk configs incl. the lead's lsk geometry twin; cold-L2 graph replay, 7-rep screen, top 4
  + incumbent re-timed at 25 reps, adopt only >= 0.3 us wins; same-geometry plain-BF16 control printed for the best
  compressed config). Shapes: poo/qkv m1/8/16, unp16, poo32, unp32, qkv32, o1, unp1/8 (1024 rows), o8/16/32.
  Hypothesis: on the H200 lsk is DRAM-bound at m <= 16, so the 25% smaller W stream saves ~0.6-0.9 x 0.25 x (t - 2.3)
  us at equal geometry: pooler m1/8/16 -2.5..-3.5 us, qkv m1/8/16 -1.3..-2 us, o1 -0.5..-0.8, unp-1024 -0.2..-0.5;
  unp16/32 (cublas_t 17.7/18.3 us judge) become lskc wins (~-2 us); m=32 smaller (x traffic). Refute: compressed
  within 0.3 us of the same-geometry plain control on pooler m1 (then decode/latency, not bytes, limits lsk on H200).
- **Check A RESULT 7e228a9760f44bfc: 1.330x [1.310, 1.350]** (9/9, prepare 55.5 s, lsk+lskc build 21.7 s; lead
  1.289x board / 1.277 exact-file check). Judge exceptions Q=54 (qkv 0.0133%, o 0.0116%, pooler 0.0137%, unp 0.0096%).
  In-run ev us (incl. ~4.8 base), inc -> best compressed (same-geometry plain control):
  poo1 21.34 -> 19.01 C102 32x2d2 (plain 22.21, d -3.20) | poo8 21.70 -> 19.46 C102 32x2d2e (d -2.05) |
  poo16 22.05 -> 20.51 C104 (d -1.60) | poo32 23.23 -> 22.62 C108 32x2d1 (d -1.18) | qkv1 15.26 -> 14.69 C100 16x2d2e
  (d -0.48) | qkv8 15.33 -> 14.91 (d -0.45) | unp16 cublas_t 21.06 -> 19.62 C104 32x1d2e (d -1.70) | unp32 cublas_t
  21.50 vs 21.41 C108 (not adopted, < 0.3) | qkv16 L4 15.97 vs C116 17.12 (compressed twin C104 17.34: +1.4 SLOWER) |
  qkv32 sk 16.86 vs 19.36 | o1 tie 9.57 | o8/16/32 TMA 9.57/9.57/9.66 vs 9.63/10.30/11.36 | unp1/8 (1024 rows) plain
  lsk 8.48/8.54 vs 8.77/8.70.
  Reading: compression pays where lsk streams enough bytes per SM (pooler 67 MB, unp16); qkv (37.7 MB, 144 row tiles)
  gains only 0.5 us at m1/8 and loses at m16: with the same D the compressed warp has 25% fewer bytes in flight, so
  where lsk is round-trip (latency) bound the time stays and the decode adds latency. Next: more chunks in flight for
  compressed variants (higher D / RBW 2 with D 3-4, 3 CTAs/SM), then re-sweep qkv/o/unp-slice/m16-32.
  Adopted (-> frozen F1): poo1 C102 (2,0), poo8 C102 (2,1), poo16 C104 (2,1), poo32 C108 (2,0), qkv1 C100 (2,1),
  qkv8 C100 (2,0), unp16 C104 (1,1)  [cfg = (var, S, evict, minsmem)].
- Local F1 (cand_cz7_f1.py = lead + lskc.py + tail_f1.py; gate copy with the co-residency filter off so every frozen
  entry runs on the 70-SM GPU): gate_r5 --mock 9 tests + 260 nearby + graph ALL OK; stress_cz7.py (graph captured
  once, fresh inputs + flush + reference check per replay) 17 shapes (7 lskc entries + nearby m 2/4/5/9/12/17/24)
  x 100 replays 0 bad.
- **Check F1 (cand_cz7_f1.py, md5 6fb5047c, FROZEN: LSKC_TUNE off, LSKC_TABLE = check A's 7 adoptions):** exact-file
  verification of the round's first submit candidate. Expect ~1.32-1.33x (check A 1.330x ran the same kernels after
  its sweep; per-shape: pooler -0.6..-2.3 us, qkv1/8 -0.5, unp16 -1.4).
- **Check F1 RESULT 6e0a17a64b274caf: 1.335x [1.315, 1.355]**, 9/9, prepare 64.4 s (lsk+lskc build 26 s), run 114 s,
  server content_hash 1260f834413dac08... -> **SUBMIT CANDIDATE dev/cz7/cand_cz7_f1.py** (sha256 of the file below;
  board 1.289x b8f8c3c2). Judge us (board run -> F1): poo1 17.62 -> 15.64, poo8 17.97 -> 15.29, poo16 18.36 -> 16.93,
  poo32 19.09 -> 19.10, qkv1 11.70 -> 11.03, qkv8 11.67 -> 11.13, unp16 17.73 -> 15.94; everything else = lead.
- Round-2 variants (lskc.py): 130 (1,1,3) MINB3 (80 regs, 16 B spill), 132 (1,1,2) MINB4 (63 regs), 133 (2,1,2) MINB3
  (8 B spill), 135 (4,1,1) MINB3, 137 (1,2,3) MINB2 (124 regs), 138 (2,2,1) MINB3; cluster splits S in {1,2,3,4,6,8}.
  (dropped: (1,1,4) MINB3 172 B spill, (1,2,2) MINB3 72 B.) Local: test_cz7 full (2720 configs incl. S 3/6) ALL OK,
  gate --quick with the sweep ALL OK, memcheck 0 errors (132 launches incl. the new variants, S 3/6).
- **Check B (cand_cz7b.py, md5 2fde9547) = F1 table applied first + round-2 sweep** on qkv1/8/16/32, poo1/8/16/32,
  unp16/32, o1, unp1/8. Hypothesis: qkv1/8 (144 row tiles) are bytes-in-flight bound per SM: 3-4 CTAs/SM (MINB 3/4)
  or S=3 add >= 0.3 us wins there; pooler m1/8 gains from RBW2 D3 (C137); m16/32 unchanged unless a MINB3 variant
  fits more CTAs. Refute: no adoption (then F1 stays the candidate).
- **Check B RESULT 658e13a4f03e41cb: 1.339x [1.319, 1.359]**, 9/9, prepare 56.5 s (build 22.5 s). In-run ev us
  (inc = F1 entry -> best): qkv1 14.91 -> 14.53 C132 16x3d2 (MINB4, S3) | qkv8 15.20 -> 14.72 C132 S3 | poo1 19.39 ->
  19.04 C132 16x2d2e | poo8 keeps C102 (C132 -0.13) | qkv16 plain L4 16.26 -> 15.20 C138 32x4d1 (NB2 RBW2 D1 MINB3,
  S4: the compressed twin C104 lost by 1.4 in A; 3 CTAs/SM fixes it) | poo16 20.64 -> 20.26 C138 S2 | unp16 keeps C104
  (C138 -0.23) | qkv32 sk 16.86 vs 18.05 (comp) / plain lsk 17.25 | poo32 keeps C108 | unp32 cublas_t 21.66 vs C108
  21.57 | o1 L0 9.86 vs C132 9.60 (-0.26, < 0.3) | unp1/unp8 plain lsk wins (8.42/8.51 vs 8.80/8.67).
  Reading: more CTAs per SM (MINB 3/4 -> 3-4 CTAs, S=3/4 clusters) is what the compressed kernel needs; m=32 stays
  L2->SM bound by x re-reads (x 64 MB vs W 50 MB through L2 at poo32), compression cannot fix that.
  Adopted -> frozen F2 = F1 + qkv1/qkv8 C132 (3,0), poo1 C132 (2,1), poo16 C138 (2,1), qkv16 C138 (4,0).
- Local F2 (cand_cz7_f2.py md5 6f9fec47; gate copy with the co-residency filter off): gate_r5 --mock 9 tests + 260
  nearby + graph ALL OK; stress_cz7 18 shapes (8 lskc entries + nearby m) x 100 judge-like replays 0 bad; racecheck
  0 hazards / memcheck 0 errors on the round-2 variants (san_cz7, 132 launches incl. S 3/6, MINB 3/4).
- **Check F2 (cand_cz7_f2.py, md5 6f9fec47, FROZEN)**: exact-file verification. Expect ~1.34x (B 1.339x ran this table).
- **Check F2 RESULT f1b6b046737240e8: 1.336x [1.316, 1.356]**, 9/9 (F1 1.335, B 1.339: same within noise). Judge us
  per lskc shape (board -> A / F1 / B / F2): poo1 17.62 -> 15.44/15.64/15.40/15.17 | poo8 17.97 -> 15.27/15.29/15.43/15.58
  (same kernel C102 throughout: +-0.3 us run noise) | poo16 18.36 -> 16.80/16.93/16.79/16.66 | poo32 19.09 ->
  18.60/19.10/18.51/18.76 | qkv1 11.70 -> 11.08/11.03/10.94/10.95 | qkv8 11.67 -> 11.20/11.13/11.16/10.79 | qkv16 12.54
  -> 12.27(plain)/12.58(plain)/11.79/11.82 | unp16 17.73 -> 15.94/15.94/15.93/15.94. F2's round-2 entries: -1.6 us summed
  vs F1 (qkv16 -0.76 confirmed twice).
- **Pre-submit fix (Lesson 1): F1/F2 store each exception's exact value as FP32 bits (lossless, but a BF16 weight in a
  wider container).** F3 = F2 table with the exception list stored as one int32 per entry = col << 16 | the weight's
  own BF16 bits (4 B/entry instead of 8; widened to FP32 only in registers for the exact patch FMA); guard K <= 32768
  (col << 16 fits). Local: test_cz7 full ALL OK (2720 configs, identity sweeps 0 mismatches on all 4 layers and on the
  every-finite-pattern adversarial matrix), gate_r5 --mock 9 + 260 nearby + graph ALL OK, stress 18 shapes x 100 0 bad.
- **Check F3 346fc3eba6b64ebb (cand_cz7_f3.py, md5 342c4588, FROZEN = F2 table, BF16 exception storage)**: exact-file verification of
  the proposed submit candidate. Expect = F2 (~1.335-1.34x; the epilogue reads 4 B instead of 8 B per exception).
- **Check F3 RESULT 346fc3eba6b64ebb: 1.336x [1.315, 1.356]**, 9/9, prepare 54.5 s (build 22.6 s), run 106 s, server
  content_hash 72e56cef2576d313... = F2 within noise (per lskc shape F2 -> F3 judge us: poo1 15.17/15.41, poo8
  15.58/15.72, poo16 16.66/16.82, poo32 18.76/18.77, qkv1 10.95/10.71, qkv8 10.79/11.28, qkv16 11.82/11.62, unp16
  15.94/15.57). Sanitizers on F3 (san_cz7, 132 launches): memcheck 0, racecheck 0 hazards, synccheck 0.
  **=> cz7 SUBMIT CANDIDATE: dev/cz7/cand_cz7_f3.py** (F1 1.335 / F2 1.336 / F3 1.336 exact-file checks; board 1.289).
- **Parallel track (dev/r7, "lzk", other agent) is ahead on most shapes:** its GM3 sweep 71b9c9e0f83941eb = 1.358x
  (judge vs cz7 F2: poo8 -0.58, poo16 -1.15, poo32 -0.84, qkv1 -0.46, unp16 -0.51, unp32 -1.02; in-loop exception
  patch wins the m=32 shapes). cz7 is ahead on **qkv16: compressed NB2 RBW2 D1 at MINB3 (3 CTAs/SM), cluster S=4 =
  11.62-11.82 us judge in three runs (B, F2, F3) vs plain lsk L4 12.54-12.65** (dev/r7 keeps L4 for qkv16; its Z5/Z6
  qkv16 candidates lost in-run). Worth porting into the lzk table (needs an NB2 RBW2 D1 MINB3 variant and S=4).
- bf16 check quota 18:45 UTC: 18/20 used (both tracks); cz7 launches no more bf16 checks today (the other track wants
  one for its final frozen file).
