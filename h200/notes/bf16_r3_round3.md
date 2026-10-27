# bf16_proj round 3 (track bf16_r3) -- candidates for the H200 rental

Source: dev/r3/ (NOTES.md has the check log). Lead before round 3: dev/r2/cand_r2g.py (= h200/candidates/bf16_proj/10_r2g.py),
check 90e57196 1.270x [1.251, 1.289].

## Files in candidates/bf16_r3/round3/ (provenance + sha256 in SOURCES.json)

**10_r3f1_tmap.py -- FROZEN, the round-3 submit candidate.** G plus one change for router m 32/64/128/256: G's Triton TMA
router kernel (hi + lo BF16 split, FP32 atomics) now runs after a tiny CUDA zero-fill kernel that triggers programmatic
dependent launch at its first instruction; the TMA kernel is launched with `launch_pdl=True` and waits
(`gdc_wait` = griddepcontrol.wait) only right before its atomics, so the fill node's launch + run overlap the GEMM's
main loop (router m128 also switches from G's Triton skinny s16 to TMA s33, which became the in-run winner). Same-run
A/B in check aa95f4ea (cold-L2 graph replay, 25 reps, ev us): rou32 9.82 vs 10.30, rou64 10.02 vs 10.50, rou128 11.62
vs 12.26, rou256 12.77 vs 13.28. That check (cand_r3a.py, which adopted exactly these entries in prepare) scored
**1.289x [1.270, 1.308]**, 9/9 tests (G: 1.270x). Local: full gate (260 nearby cases, graph replay) ALL OK, tmap configs
37/37 incl. graph capture with fresh inputs. Becomes the next submit candidate if: the replica shows it >= G
(expected +0.3..0.6% geo-mean: router shapes -0.5 us each) with every test passing; a gross router regression
(any router shape > 0.3 us slower than G in the paired duel) -> keep G.

**_lab_r3c_sweep.py -- lab (= check d3b6bc26: 1.290x [1.271, 1.310], 9/9; adopted no rk entry):** the tmap table above frozen + `rk` BF16 in-prepare
A/B (adopts wins >= 0.3 us). `rk` (dev/r3/rk.py) = register-direct mma.sync GEMM: W in the lsk fragment pack (lossless
permutation) global -> registers D chunks deep; x chunks (64 k, all MT tokens of the CTA) through cp.async into smem,
shared by 8 warps that split TN = 128/256 W rows (x re-read from L2 N/TN times instead of N/16..32 as in lsk); split-K
over a thread-block cluster reduced over DSMEM in fixed rank order (one cluster per tile: no atomics, deterministic);
XALL variants keep the CTA's whole x range resident (4 cp.async groups -> 4 barriers). Shapes: BF16 m16/m32 for
pooler/unpooler/qkv first, then m8/m1, o, m128 (one 128-token tile per CTA). Its RK lines answer "does smem-shared x
beat lsk / cuBLAS on the 64 MB m16/m32 shapes" (unp16/unp32/poo32/qkv32 are 2-4 us above floor + 1 us).

**_lab_r3d_sweep.py -- lab v2 (not checked):** r3c plus deep-D variants (MB=1: up to 255 registers, D = 4..8 W chunks
in flight per warp, 1 CTA/SM with cluster sizes the judge die co-schedules at 1 CTA/SM: 15 x 8, 30 x 4, ~66 x 2) and
router rk variants with all 4 chunks in flight (D = 4). Run it if r3c shows rk close to (within ~1 us of) the incumbent.

## Measured on the judge so far (check aa95f4ea)
- rk for the router (TN 32..128 x MT 32..256, SC 4..16 x SA 1..8) lost everywhere by 2-25 us: rou128 17.8-20.5 vs 12.3.
  Likely causes: D=2 < 4 chunks per CTA (2 DRAM round trips per warp where Triton's 4-5 stage TMA pipeline needs 1),
  DSMEM pull-reduce with serialized remote loads (fixed in r3c/r3d), 16 clusters of 8 > 15 co-resident at 1 CTA/SM.
- RKOCC: every MB=2 rk variant fits 2 CTAs/SM on the judge (clusters of 8: 30, of 16: 14).
- PDL fill hiding (tmap) saves 0.48-0.64 us per router shape in-run.

## Check d3b6bc26 (r3c) result
rk BF16 lost every shape in-run on the H200 (ev us): poo16 24.9 vs lsk 21.9, unp16 25.0 vs cuBLAS 21.5, qkv16 19.4 vs
16.2, poo32 28.3 vs 22.6, unp32 28.0 vs 21.5, qkv32 20.9 vs 16.5, qkv8 18.7 vs 15.3, m1 +2..3, o +2.5..4, m128 2x cuBLAS.
So the smem-shared-x / warps-split-N structure streams W worse than lsk on the H200 (the local qkv trend below was wrong).
The run re-confirmed the tmap router table (judge rou128 7.24, rou256 8.70, rou32 5.61 us). Low priority on the rental:
_lab_r3d_sweep.py (deep D) only if there is spare time; an ncu of one rk config vs lsk would explain the gap.

## Local hints (5070 Ti, graph of 5 calls, cold L2 -- trends only, timings do not transfer)
- rk with deep W prefetch (MB=1, D=8, XALL, cluster 6) streams the 36 MB qkv weight far better than lsk here:
  qkv8 41.0 us vs lsk 54.5 vs F.linear 48.3; qkv16 42.6 vs 47.1; qkv32 52.0 vs F.linear 52.8. On the 64 MB pooler /
  unpooler shapes lsk / cuBLAS stay ahead by 3-5%. rk router variants lose to Triton TMA(+PDL) by 8-15 us (dead end).

## What to run on the rental
1. Tournament: 10_r3f1_tmap.py vs the board file / G, paired; tests must pass.
2. (r3c adopted no rk entry, so no further frozen build.) Optional: _lab_r3d_sweep.py once (prepare ~3-4 min), RK lines.
3. ncu on one rk BF16 config (e.g. pooler m16 R50 c3) vs lsk: DRAM throughput, stall_long_scoreboard vs barrier.
