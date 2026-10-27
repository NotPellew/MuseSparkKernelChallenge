# bf16_r7 NOTES — lossless BF16 weight compression in lsk ("lzk")

## SCORE FIRST (19:10 UTC)
- **Submit candidate: dev/r7/cand_r7_frozen2.py** (md5 b45cdd52; pinned h200/candidates/bf16_r7/20_r7_frozen2.py):
  check 16bd05c5e6154ac0 on the exact file (content hash MATCH) **1.349x [1.329, 1.370]**, 9/9, prepare 84 s, vs board
  1.289x (+4.7%). Same entries in sweep runs: 1.350 (9637710a), 1.358 (71b9c9e0), 1.352 (72f156f5).
  Fallback: cand_r7_frozen1.py 1.329x (1375220e, hash MATCH; 6 lzk entries, v1 kernel).
- Gains (judge, vs board run b8f8c3c2): poo8 -3.18, poo1 -2.97, poo16 -2.89, unp16 -2.74, unp32 -1.36, qkv1 -1.01,
  poo32 -0.99, qkv8 -0.57 us. Not compressed (lzk loses there): o all m, unp-1024 slice m1/m8, qkv16, qkv32.
- Checks used: 7 (72efb7ce, 1375220e, 8362d8f6, 9637710a, 71b9c9e0, 16bd05c5, 72f156f5); none pending. **The team's bf16
  check quota for 2026-10-24 is exhausted (20/20)** -- the parallel dev/cz7 compression track used the rest.
- **Review flag (lesson 1):** frozen2 stores the ~0.014% out-of-window exception values in its records as FP32 numbers
  equal to the BF16 values (lossless, 12.01 b/w overall). If that counts as "stored wider", use
  **dev/r7/cand_r7_frozen2b.py** (md5 97cfebaa, pinned 21_r7_frozen2b_UNCHECKED.py): same entries/kernels, records hold
  the BF16 bit patterns, lean file (GM1 + GM2 only, no sweep code); all local checks pass, but it still needs ONE
  exact-file judge check (quota exhausted today) -- expected ~1.35x.
- Ready for tomorrow's quota (not run): dev/r7/cand_r7f.py (GM4b batched epilogue patch + GM5 prepare-built per-warp
  event lists, frozen2's table as incumbents, sweep + LAB) -> then freeze with mkfrozen.py + one exact-file check.
- Refuted today (H200): GM2-everywhere (in-loop ballots lose to GM1 at m<=8), GM3 event keys (more registers, slower),
  GM4 epilogue reload (sequential round trips). Remaining patch cost vs no patch: 0.3-1.6 us per shape (~2% score).
- Pre-submit review pointers: format/guard in lzk_core.py `_lzk_encode` / `_lzk_verify` (bit-exact decode of the planes
  on the GPU vs the original BF16 bits, records rebuild W exactly, per-layer plain-BF16 fallback decided from the
  weights only); exactness argument for probe rows in the GM1/GM2 comments; local evidence below (all 65536 patterns x
  all windows, real + adversarial weights, sanitizers 0, judge-like replays).

Start 2026-10-24 17:34 UTC. Base/lead: dev/r5/cand_r3f1_frozen.py (board 1.289x, b8f8c3c2). Yannic approved (16:45 UTC)
building lossless compression for bf16_proj; orchestrator submits after reviews. Never okc submit from here.

## Format and kernel (dev/r7/lzk_core.py; integration dev/r7/lzk_int.py)
- 12 bits/weight: low byte (exp bit 0 | 7 mantissa bits) exact + 4-bit code sign<<3 | (exp>>1) - Q, window exp in
  [2Q, 2Q+16), Q per matrix (argmax coverage). Per (16-row block, 64-k chunk) a lane loads 3 x 16 B (2 low-byte uint4 +
  1 code uint4) instead of lsk's 4 x 16 B. Decode 6 int ops / 4 weights (and, add, shl, lop3, 2 prmt) straight into the
  mma.m16n8k16 A registers (same fragment permutation as lsk, so x loads are unchanged).
- Exceptions (outside window: zeros, tiny/huge exponents): stored as code 0 / low byte 0 = Wa = 2^(2Q-127); records per
  16-row block (CAP 64: col | row<<16, exact FP32 value, CSR row starts). The output-writing CTA (S == 1, or cluster
  rank 0) loads its records + gathers x at those columns in the prologue (latency hidden behind the main loop) and after
  the K reduction adds x*(-Wa) then x*W (exact products) -> one-hot probe rows bit-exact.
- Guard (prepare, weights only): non-finite weights, > 64 exceptions in a 16-row block, rate > 1e-3, or window too low ->
  that layer stays plain BF16. Encoding verified bit for bit on the GPU (decode kernel vs lsk pack with Wa at exceptions;
  records rebuild W exactly) before use.
- Real weights (reference generator, seed 5151): Q=54 (exp 108..123) all layers; exceptions qkv 2641 (0.0140%, max 30 /
  block), o 964 (max 7), pooler 4640 (0.0138%, max 33), unpooler 3195 (max 16). Bytes qkv 36 -> 27 MB, pooler/unpooler
  64 -> 48 MB, o 16 -> 12 MB.
- sm_90a build: 67-128 regs (NB4 RBW2 D2 MINB1: 191), no local memory.

## Local (5070 Ti) correctness
- test_lzk.py: all 65536 bf16 patterns x all 120 windows decode bit-exact; real weights verify OK; GEMM rel err < 4e-3
  and one-hot probe rows ON EXCEPTION COLUMNS bit-exact for every variant x S {1,2,4,8} x evict x m in
  {1,2,3,5,7,8,9,12,15,16,17,24,31,32}; adversarial matrix with up to 59 exceptions/block (+-0, subnormal, 1e-39,
  -3e-20, 4096, -1.5e5) exact; guards fire on >CAP block / inf / nan / wide spread.
- gate_r5 --mock on cand_r7a.py: 9 tests + 260 nearby + graph replay ALL OK (local sweep adopted lzk on 15/16 shapes).

## Checks (log at launch, result on return)
- **Check 1: 72efb7ce0d5b43e7** (launched 17:46 UTC; cand_r7a.py md5 353cc076 = cand_r3f1_frozen + lzk_core + lzk_int,
  LZK_TUNE on: in-prepare A/B, 16 BF16 m<=32 shapes, lzk candidates vs the r3f1 incumbent, adopt >= 0.3 us).
  Hypothesis: the 25% byte cut shows up in lsk's structure (decode free, as czk measured): lzk beats the incumbent by
  >= 0.3 us on pooler m1/m8 (~-3 us), qkv m1/m8 (~-2), pooler16/qkv16 (~-2), o1 (~-0.7), unp1/unp8 (~-0.4); m32
  maybe. Refute: lzk within 0.3 us of the plain lsk incumbents at m1/m8 -> decode/patch eats the saving (then
  profile which: prologue gather vs decode ALU).
- **Check 1 RESULT 72efb7ce0d5b43e7: 1.339x [1.319, 1.359]** (9/9, prepare 71.3 s, lzk build 18.8 s; vs board r3f1
  1.289). Adopted 6: in-run us poo1 18.14 vs 21.31 (L0), poo8 18.82 vs 21.34, poo16 19.39 vs 22.11, qkv1 14.21 vs 15.10,
  qkv8 14.66 vs 15.30, unp16 19.78 vs 21.06 (cuBLAS). Judge deltas vs b8f8c3c2: poo1 -3.01, poo8 -2.50, poo16 -2.36,
  unp16 -2.10, qkv1 -0.94, qkv8 -0.28 (other shapes +-0.6 noise). Lost (not adopted): o all m (+0.4..+3), unp1/unp8
  (+0.4), qkv16 (+0.5: Z5 16.83 vs L4 16.32), poo32 (Z9 23.26 vs L5 22.75; Z7 = same structure as L5 25.9!), qkv32
  (+5), unp32 (+1). Real-weights exceptions on the judge's weights: qkv 2597 (max 29/blk), o 946, poo 4579 (max 32),
  unp 3216. Bug found: Z9/Z10 'P' (minsmem) -> cuda error 1: the occupancy query lowered the kernel's max-smem
  attribute below the launch's cached value (same latent pattern in lsk; frozen lsk table never hits it) -> fixed
  (attribute only grows, shared by launch + occupancy).
  Reading: compression pays where the stream is long (pooler/unpooler 48 MB: 76% of the byte saving); short streams
  (o: K=1024, 2 chunks/warp; unp-1024 slice; qkv 144 tiles) lose to the fixed costs (record + gathered-x prologue,
  patch epilogue, bigger smem). m32: lzk slower than lsk at the same structure -> not adopted.
- Sanitizers (san_lzk.py, 128x2048 with up to 60 exceptions/blk, every variant x S x evict, m 1..32): memcheck 0
  errors, racecheck 0 hazards, synccheck 0 errors.
- **Check 2: 1375220ef8d54d10** (launched 18:08 UTC; cand_r7_frozen1.py md5 8eb18fe3 = r3f1 frozen + lzk_core (smem-attr
  fix) + lzk_int + frozen table of check 1's 6 winners, LZK_TUNE off). Purpose: exact-file verification of the first
  compression candidate. Expected 1.33-1.34x (check 1 1.339 had the same table). Local gate --mock ALL OK (qkv S2
  entries not co-resident on the 70-SM local GPU -> incumbent there; covered by test_lzk).
- **Check 2 RESULT 1375220ef8d54d10 (cand_r7_frozen1.py, exact file, hash MATCH): 1.329x [1.309, 1.349]**, 9/9, prepare
  85.3 s (lzk build 23.0 s). All 6 frozen lzk entries adopted on the judge. Judge deltas vs b8f8c3c2 (board):
  poo1 -2.40, poo8 -3.18, poo16 -2.05, unp16 -1.33, qkv1 -0.79, qkv8 -0.40 us. Judge weights differ per run
  (exceptions qkv 2496, poo 4615 max 28/blk) -> encoder/guard exercised on fresh weights each run.
  Pinned: h200/candidates/bf16_r7/10_r7_frozen1.py. SUBMIT CANDIDATE #1 (> board 1.289 by 3.1%).
- v2 kernel (lzk_core.py; v1 kept as lzk_core_v1.py / lzk_int_v1.py = what frozen1 runs): template GM gather mode
  (1 = x at exception columns via 4-byte cp.async straight into smem, records written to smem right in the prologue:
  no register scoreboard held across the main loop; 0 = v1 register gather) + variants 11-17 (D6, RBW2 D3, NB4 RBW4,
  NB2 RBW2 D3, NB2 RBW4, D3 MINB3, D2 MINB4 = 64 regs -> 4 CTAs/SM like lsk L0: lzk Z0 has 67 regs -> 3/SM -> o1's
  512 CTAs needed 2 waves) + GM0 twins 20-23 of Z0/Z2/Z5/Z6 for an in-run A/B. sm_90a: 64-188 regs, no local memory.
  Local: test_lzk full ALL OK (var 13 = NB4 RBW4 exceeds the 5070 Ti per-block smem, untestable locally);
  san_lzk memcheck 0 errors (excluding var 13, whose oversized launches are API errors), racecheck 0 hazards,
  synccheck 0; gate_r5 --mock cand_r7b ALL OK. Local LAB (nopatch probe): patch ~free at m<=16, +2..4 us at m32 (NB4).
- **Check 3: 8362d8f66d064569** (launched 18:14 UTC; cand_r7b.py md5 018ccf28 = r3f1 frozen + lzk v2 + sweep with
  LZKLAB probes, LZK_TABLE empty -> A/B vs the plain r3f1 entries). Hypothesis: GM1 >= GM0 twins (by >= 0.2 us on
  short streams: o, unp-1024, qkv); Z17 (4 CTAs/SM) makes o1 a win (>= 0.3 us vs L0); LZKLAB patch cost <= 0.3 us at
  m <= 16. Refute: GM1 == GM0 and o1 still loses -> the fixed cost is elsewhere (cluster/epilogue).
- replay_test.py (judge-like: prepare on fresh weights seed 1234, kernel_fn captured once per shape, 100 replays at
  m 1/8/16/32 and 20 at m 2/4/12/24 with fresh inputs (normal/outliers) + cold L2 + check_implementation each):
  cand_r7_frozen1 ALL OK; with --force-lzk (every BF16 m<=32 entry forced to an lzk config) ALL OK for frozen1 (v1)
  and cand_r7b (v2).
- **Check 3 RESULT 8362d8f66d064569 (cand_r7b, v2 sweep + LAB): 1.348x [1.328, 1.368]**, 9/9, prepare 91.2 s (lzk build 25.6 s). Table adopted = frozen1's
  6 shapes (qkv8 now Z17 = 4 CTAs/SM variant, 14.30 vs Z0 14.50). In-run us:
  GM1 (cp.async gather) vs GM0 twins: poo1 18.53 vs 18.56, qkv1 14.21 vs 14.30, unp16 19.78 vs 19.84, **poo16 19.20 vs
  20.4** -> GM1 >= GM0 everywhere. o1: Z17 9.70 vs L0 9.86 (below margin).
  **LZKLAB patch cost (same config, patch off; output wrong, timing only)**: m<=8 +0.2..0.7 us; m16 +0.4..1.9
  (unp16 20.10 vs 18.24); **m32 +2.0..4.9** (unp32 24.67 vs 19.74, qkv32 23.04 vs 19.62, poo32 24.22 vs 21.66, o32
  15.20 vs 13.18). Without the patch lzk would beat the incumbents on unp32 (19.74 vs cuBLAS 21.79), poo32 (21.66 vs
  23.10), unp16 (-1.5 more), o1 (9.28 vs 9.86). => the gathered-x patch (2*NB*RBW scattered 4-B gathers per thread,
  records -> dependent gather) is THE cost at m >= 16, growing with tokens.
  Next: GM2 = in-loop patch, no gather: every warp keeps its row block's records in registers (2 slots/lane); after the
  MMAs of chunk c a ballot finds the exceptions in chunk c (warp-uniform, ~2 per warp per K pass); x at that column is
  already in the B-fragment registers of lane (token, t = col%64/16) -> 2 shuffles per n8 block bring it to the lanes
  holding the accumulators of (row, token) -> acc += x*(-Wa); acc += x*W right after that chunk's MMA (one-hot probe
  rows stay bit-exact: the chunk's MMA gave exactly x*Wa). No smem patch area, no epilogue fix, every rank patches its own
  chunks.
- v3 kernel (lzk_core.py; v2 kept as lzk_core_v2.py): GM2 in-loop patch variants 30-45 (same shapes as 0-17). First
  build put acc[] in local memory (the compiler turned the predicated row-half update into a data-dependent index:
  LDL/STL.128 of acc around every MMA chunk) -> rewritten as compute-both + select: no stack/spill on any GM2 variant
  except 44 (MINB4: 24 B spill) and 38 (NB4 D2: 28 B). trim.py builds a candidate with a subset of variant ids.
  Local: test_lzk --quick ALL OK (GM2 probe rows on exception columns bit-exact, adversarial 59/blk exact).
- **Check 4: 9637710ae52d441a** (launched 18:23 UTC; cand_r7c.py md5 5db5ad1a (r3f1 + lzk v3 trimmed to GM1 {0,2,5,6,8,9,17} + GM2 30-45,
  LZK_TABLE empty, LAB on). Hypothesis: GM2 removes most of the patch cost (LZKLAB patch - nopatch <= 0.3 us at m<=16,
  <= 1 us at m32) -> new wins unp32 (~-1.5 vs cuBLAS), poo32 (~-1 vs L5), o1 (-0.4), unp16/poo16 another -0.5..-1.5.
  Refute: GM2 patch cost ~= GM1's -> the cost is the record loads / extra smem, not the gather.
- **Check 4 RESULT 9637710ae52d441a (cand_r7c, GM2 sweep): 1.350x [1.330, 1.370]**, 9/9, prepare 91.6 s. Adopted 8:
  poo1 Z2 (GM1) 18.46 vs 21.38, poo8 Z2 18.62 vs 21.41, poo16 Z5 (GM1) 18.66 vs 21.98, qkv1 Z0 (GM1) 14.11 vs 15.14,
  qkv8 Z17 (GM1, 4/SM) 14.50 vs 15.20, unp16 **Z36 (GM2)** 18.78 vs cuBLAS 21.06 (GM1 Z6 19.71), **poo32 Z39 (GM2 NB4
  RBW2 D1 S2)** 21.92 vs L5 22.88, **unp32 Z39 S1** 20.61 vs cuBLAS 21.50. Judge vs frozen1: unp16 -1.06, unp32 -1.25,
  poo32 -0.83. Lost: qkv16 (Z5 16.86 vs L4 15.84), o all (o1 Z17 9.34 vs 9.54 < margin), unp1/unp8 (+0.25..0.35),
  qkv32 (+3.8), o32 (+1.4).
  LZKLAB (GM2 patch - nopatch): m32 still +0.7..1.7 (poo32 22.11/20.42, unp32 20.67/19.30, qkv32 20.51/18.85), unp16
  +0.8. GM2 LOSES to GM1 at m<=8 (qkv1 Z30 15.4-15.7 vs Z0 14.11; poo1 Z32 not in top 8): per-chunk ballots + the
  main loop gated on the record loads (every CTA, every warp) vs GM1 (only the output CTA, gather async).
  Next GM3: event list -- the warp's own exceptions (chunk in its K slice, chunk % 8 == warp) become keys, the next
  exception chunk is a warp-uniform scalar (warp min), per chunk only `c == nextc`; keys built lazily after the first
  chunk's MMAs (records not gating the loop start).
- **QUOTA (18:39 UTC): team bf16 checks left today = 5** (20/day; the parallel dev/cz7 compression track + others used
  them). My plan from here: at most 2 more (GM3 sweep, then the final frozen file), leaving the rest to the team.
- v4 kernel (lzk_core.py; v3 = lzk_core_v3.py): GM3 = event list (keys packed chunk<<16 | row<<6 | col%64; warp min ->
  nextc; per chunk one compare; keys built after the first chunk's MMAs). Packed keys also used by GM2 (fewer live regs).
  sm_90a: GM3 64-202 regs, spills only at the register caps (52: 68 B, 54: 24 B). v3 full test ALL OK, racecheck 0,
  synccheck 0 (memcheck 42 = API errors of var 45's S8 launches above the 5070 Ti smem limit; excluded now). v4 quick
  test ALL OK; gate cand_r7d ALL OK.
- **Check 5: 71b9c9e0f83941eb** (launched 18:40 UTC; cand_r7d.py md5 4a0c7ba1 = r3f1 + lzk v4 trimmed to GM1
  {0,2,5,6,17} + GM2 {36,39} + GM3 50-59, LZK_TABLE = check-4 winners as incumbents, sweep + LAB over all 16 shapes).
  Hypothesis: GM3 cuts the remaining patch cost (LAB patch-nopatch <= 0.3 us at m<=16, <= 0.7 at m32) and beats the
  check-4 entries by >= 0.3 us on poo32/unp32/unp16 and possibly qkv1/qkv8; maybe o1. Refute: GM3 ~ GM2 -> the
  remaining cost is the record loads themselves (then: records via cp.async into smem, keys read from smem).
- **Check 5 RESULT 71b9c9e0f83941eb (cand_r7d, GM3 sweep): 1.358x [1.338, 1.379]**, 9/9, prepare 90.0 s. **GM3 refuted:
  slower than GM2/GM1 everywhere** (poo32 Z55 23.04 vs Z39 21.82; unp32 21.82 vs 20.48; qkv1 Z50 15.1 vs Z0 13.89):
  more live registers + a branchy loop cost more than the per-chunk ballots. Check-4 entries re-confirmed in-run
  (incumbents re-timed: poo32 21.82, unp32 20.48, unp16 19.01, qkv1 14.05, qkv8 14.34, poo1 18.34, poo16 18.98);
  poo8 moved Z2 -> Z0 S1 (18.30 vs 18.62). Remaining patch cost (LAB): poo32 1.6, unp32 1.2, unp16/poo16 1.0,
  qkv8 0.6, qkv1/poo1 0.4 us.
- Sanitizers v4 on the candidate variants {0,2,5,6,17,36,39,50-59}: memcheck 0 errors, racecheck 0 hazards, synccheck 0.
- **cand_r7_frozen2.py** (md5 b45cdd52) = r3f1 + lzk core trimmed to the 6 used variants {0,2,5,17 (GM1), 36,39 (GM2)}
  + lzk_int (TUNE/LAB off) + frozen table of check 5 (8 entries: poo1 Z2 S1, poo8 Z0 S1, poo16 Z5 S1, poo32 Z39 S2 e,
  qkv1 Z0 S2, qkv8 Z17 S2 e, unp16 Z36 S1 e, unp32 Z39 S1 e) + a docstring bullet. Local: gate --mock ALL OK;
  replay_test 100x (fresh weights seed 1234) ALL OK, with --force-lzk on all 16 BF16 m<=32 shapes ALL OK.
- **Check 6: 16bd05c5e6154ac0** (launched 18:47 UTC; cand_r7_frozen2.py md5 b45cdd52, exact file). Expected ~1.35x (sweep runs with the same
  entries: 1.350 / 1.358).
- **Check 6 RESULT 16bd05c5e6154ac0 (cand_r7_frozen2.py, exact file, hash MATCH): 1.349x [1.329, 1.370]**, 9/9, prepare
  84.3 s (lzk build 22.0 s), all 8 frozen lzk entries adopted on the judge's fresh weights (exceptions qkv 2466, poo
  4638 max 30/blk, unp 3334). Judge vs board run b8f8c3c2: poo8 -3.18, poo1 -2.97, poo16 -2.89, unp16 -2.74, unp32
  -1.36, qkv1 -1.01, poo32 -0.99, qkv8 -0.57 us. Pinned h200/candidates/bf16_r7/20_r7_frozen2.py. **SUBMIT CANDIDATE
  (best r7): 1.349x vs board 1.289x (+4.7%).** Team bf16 checks left today after this: 2.
- v5 kernel (lzk_core.py; v4 = lzk_core_v4.py): GM4 = epilogue patch per warp, main loop untouched: each warp patches
  the exceptions in its own chunks on its own partial accumulators, re-reading x at the exception column (L1-hot: the
  warp streamed that chunk) -> one-hot probe rows bit-exact (the partial is exactly x*Wa before, x*W after). Records
  loaded at kernel start (consumed only in the epilogue). sm_90a regs = GM1's (67-179), no spills except MINB4 (8 B).
  Local: test_lzk --quick ALL OK, gate cand_r7e ALL OK.
- **Check 7: 72f156f575df4be0** (launched 18:52 UTC; cand_r7e.py md5 25910a1f = r3f1 + lzk v5 trimmed to GM1 {0,2,5,17}
  + GM2 {36,39} + GM4 60-70, LZK_TABLE = frozen2's 8 entries as incumbents, sweep + LAB on 16 shapes). NOTE: quota
  showed 1 team check left at launch (someone used one in between) -> **this used the team's LAST bf16 check today**.
  Hypothesis: GM4 removes most of the LAB patch cost (GM4 patch-nopatch <= 0.3 us), beats frozen2's entries by >= 0.3
  us on poo32/unp32/unp16/poo16 and turns o1/o8 into wins. Refute: GM4 ~ GM1/GM2 -> the cost is the record loads.
- **Check 7 RESULT 72f156f575df4be0 (cand_r7e, GM4 sweep): 1.352x [1.332, 1.373]**, 9/9, prepare 88.4 s. **GM4 refuted:
  slower than GM1/GM2 everywhere** (poo32 Z65 23.68 vs Z39 21.70; unp16 Z64 19.68 vs Z36 18.98; qkv1 Z60 15.7 vs Z0
  14.08; o1 Z60 9.98 vs Z17 9.50). Likely cause: the epilogue loop re-loads x per exception sequentially (one L1/L2
  round trip per exception, 2-5 per warp, not batched) on the critical path. Table re-confirmed = frozen2's (poo8 back
  to Z2 e: Z2 18.62 / Z0 18.69 -- a tie). frozen2 stays the candidate.
- Patch-cost tally (LAB, H200 in-run, best config each): GM1 0.3-0.8 us at m<=16; GM2 1.0-1.6 at m16/32; GM3/GM4 worse.
  Ideas left (for tomorrow's quota): GM4b = batch the epilogue x loads of all the warp's exceptions (one round trip);
  per-(row block, rank, warp) event lists built in prepare for the frozen S (no ballots, 2 live registers).
- Exception value storage changed to **BF16 bit patterns** (rec value slots and GM5 events hold the 16-bit pattern;
  kernel widens with `<< 16`; _lzk_verify checks the slots hold <= 16 bits and rebuild W exactly). frozen2 (checked)
  still stores those ~0.014% values as FP32 numbers equal to the BF16 values (lossless; 12.01 b/w total) -- flagged
  for the reviewers against lesson 1.
- **cand_r7_frozen2b.py** (md5 97cfebaa; pinned 21_r7_frozen2b_UNCHECKED.py) = frozen2's table on lzk_core_final.py
  (GM1 + GM2 only, 6 variants, BF16-bit records) + lzk_int_final.py (frozen apply only, no sweep). Local: full
  test_lzk ALL OK, gate ALL OK, replay 100x ALL OK (+forced), memcheck/racecheck/synccheck 0, sm_90a 64-128 regs no
  local memory. Needs one exact-file check (quota tomorrow).
- cand_r7f.py (md5 9ff690f6; pinned 90_next_sweep_r7f.py): tomorrow's sweep (GM4b + GM5 vs frozen2's entries).
  GM4b/GM5 local: test ALL OK, sanitizers 0 (san_v7.log), forced replay ALL OK.
