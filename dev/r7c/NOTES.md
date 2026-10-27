# r7c NOTES — lossless 12-bit BF16 weights in lsk ("clsk"), muse_bf16_proj (round 7, Opus agent)

**STATUS 18:28 UTC: clsk STOPPED (slower than lzk/cz7 on the H200 at the same structure; check a06cd96e 1.294x, adopted only poo8). No pending checks. Compression candidate = dev/r7 (lzk) / dev/cz7 (lskc).**

Score-first log. Lead = dev/r5/cand_r3f1_frozen.py (board 1.289x, md5 47529d92). Parallel agents in this round:
dev/r7 (lzk, even window Q, check 72efb7ce 1.339x) and dev/cz7 (lskc). Kept separate (own dir) to avoid collisions.

## Format (clsk.py)
- Per matrix E0 = start of the best 16-wide exponent window (any E0, not even-aligned: exceptions 7.0e-5 qkv / 9.8e-5 o /
  7.0e-5 pooler / 9.5e-5 unpooler = 1322 / 823 / 2350 / 3195, half of the even-window format).
- s-plane byte = (r&1)<<7 | mant7, nibble = sign | r>>1 (r = e - E0); per lane per 64-k chunk 2x16 B s + 16 B c (3 LDG.128
  vs 4). Decode per 8 weights: and, shf+and, 4 prmt, 4 iadd ((sign<<15 | r>>1<<8 | sbyte) + E0<<7 = original bits).
- Exceptions decode to Wa = 2^(E0-127); per-CTA (tile, rank) list (row<<16|k, FP32 W), entries hoisted to kernel start
  (2 pairs/thread), x gathered after the main loop (own K range, L1/L2), patch on the warp-reduced partial in smem:
  atomicAdd(x*(-Wa)) then atomicAdd(x*W) (same thread, same word, in order) -> probe rows bit-exact; then store / DSMEM.
- Guard: non-finite weight or > 1e-3 exceptions -> layer stays plain BF16; every adopted entry passes an in-prepare
  self-test (random rows vs FP64 < 5e-3, probe rows incl. exception columns bit-exact) at the bucket's m and lowest m.

## Local (5070 Ti, sm_120)
- test_clsk.py --quick: real weights every column probed bit-exact (4 layers, 0 mismatches); GEMM err == F.linear's for
  all 13 variants x S 1/2/4/8 x m 1..32; adversarial 2% specials (+-0, subnormals, 1e-30, 2^60, 3e38): 0 mismatches,
  overflow-loop path (capl 1295); all 65536 bf16 patterns (inf/nan->0) at E0 = 1/120/239: 0 mismatches; guards
  (inf, nan, 2.1e-3 exceptions) refuse.
- gate_r5 --mock on cand_gate_all.py (all 16 BF16 m<=32 shapes forced to clsk, S 1..8): 9 tests + 260 nearby + graph
  ALL OK. gate on the sweep file (cand_r7c_a.py, quick): ALL OK.

## Checks
| job | file | hypothesis | result |
|---|---|---|---|
| a06cd96e31414110 | cand_r7c_a.py (md5 ab75a8fd; lead + clsk.py 16 variants, CLSK_TUNE sweep of all 16 BF16 m<=32 shapes vs the lead's entry, margin 0.3 us) | clsk beats the incumbent by >= 0.3 us on pooler/qkv m1/m8/m16 (-2..-3.5 / -1..-2 us), unpooler m16/m32 vs cuBLAS (-2 us), maybe o and unp-1024 small; lzk's 72efb7ce numbers as the reference (poo1 -3.2, qkv1 -0.9, o/unp1024 lose). Launched 18:05 UTC. NOTE: the local gate run right before launch showed 1 graph replay != eager at pooler m32 (1-ulp flips: the patch used smem atomics, so two exceptions of one output row in one CTA add in either order) -> fixed after launch (deterministic run-owner patch, below); timing of this check unaffected | pending |
| (result) a06cd96e31414110 | | | **1.294x [1.274, 1.313]** (9/9; prepare 88.9 s, clsk build 24.2 s). clsk adopted only poo8 (Z2 21.41 vs L1 21.73 in-run). **clsk is ~2.5-5.5 us slower than lzk (dev/r7) at the SAME structure on the H200**: judge kernel time pooler m8 clsk<1,1,4,2> 18.0 us vs lzk<1,1,4,2> 15.2 us (check 72efb7ce); in-run poo1 21.15 vs 18.14, poo16 23.23 vs 19.39, unp16 Z6 25.44 vs 19.78, qkv16 19.90 vs 16.83. Locally (5070 Ti, bandwidth-bound at 0.9 TB/s) clsk == lzk == 0.79x lsk at every config tried (bench_ab.py). Main loops are the same SASS shape (365 vs 381 instr, same LDG/HMMA/PRMT counts, no spills, 114 regs); differences are only the exception path (clsk: entries hoisted into registers at kernel start, x gathered with plain loads in the epilogue + 2 extra block barriers; lzk: records at start, x gathered by cp.async into smem in the prologue) and the window (any E0 vs even Q). Cause on the H200 not identified. **Decision: stop clsk; lzk (dev/r7) is the compression kernel.** |

## Cross-check of the lzk submit candidate (dev/r7/cand_r7_frozen1.py, read-only) — xval_guard.py, local 18:19 UTC
prepare() + kernel_fn on 6 adversarial weight sets, every layer x m in {1,2,4,8,12,16,24,32,33,64,128,256} x
{normal, outliers} (eager) + graph replay with fresh inputs at m 1/8/16/32, all vs reference.check_implementation:
- fresh generator weights (seed 777): lzk entries poo1/8/16, unp16 (qkv S2 entries not co-resident on the 70-SM local
  GPU -> incumbent kept, by design) -> 0 failures.
- pooler with 0.5% tiny (1e-30) weights -> guard: pooler PLAIN (171862 exceptions), its frozen entries fall back to the
  incumbents -> 0 failures.
- qkv with 1312 exact zeros in one 16-row block -> guard: qkv PLAIN (> CAP per block) -> 0 failures.
- all BF16 layers x 2^-40 (window q34) and x 2^20 (q64) -> still compressed, 0 failures (window follows the weights).
- o[5,7] = 3e38 + one subnormal in unpooler: the 23 failures are all "output contains Inf" on o (plain path, x*3e38
  overflows BF16 for any implementation incl. the reference) -> test artifact; unpooler (subnormal exception) passes.
=> the guard/fallback logic of the lzk candidate behaves as designed on weights that do not compress.

## Suggestion for lzk (from the clsk format): any-E0 window halves the exceptions
A 16-wide window starting at ANY exponent E0 (not only even 2Q) covers the generator's top-16 exponents exactly:
exceptions 7.0e-5 / 9.8e-5 / 7.0e-5 / 9.5e-5 (qkv / o / pooler / unpooler) vs 1.4e-4 / 1.15e-4 / 1.38e-4 / 0.96e-4 for
the even window (judge weights: qkv 1379 vs 2597, pooler 2367 vs 4579). Decode cost: the s-plane byte holds
(e - E0) & 1 | mantissa, the nibble sign | (e - E0) >> 1 and E0 << 7 is added to each assembled 16-bit half AFTER the
prmt (4 IADD per 8 weights instead of 2; bit-exact, tested on all 65536 patterns at E0 = 1/107/120/239). Worth it
where lzk's patch is expensive (its LZKLAB: +2..4 us at m32): ~half the patch work at poo32/unp32/qkv32.
lzk check 3 (8362d8f6, 1.348x) LZKLAB measured the patch at m <= 16 on the judge (patch vs nopatch, us): poo1 +0.70,
poo8 +0.64, poo16 +0.44, qkv1 +0.35, qkv8 +0.51, unp16 +1.86, o8 +0.83, o16 +1.09. Halving the exceptions with the any-E0
window should recover roughly half of that (unp16 ~-0.9, poo1/8 ~-0.3) at +2 IADD per 8 weights (decode measured free).
Parallel tracks at 18:25 UTC: lzk check 3 1.348x [1.328, 1.368]; cz7 (lskc) 1.330x / frozen f1 1.335x (cz7 also wins
poo32: C108 22.62 vs L5 23.23 in-run, which lzk does not).
