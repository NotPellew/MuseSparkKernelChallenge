# bf16_r3 NOTES (score-first; muse_bf16_proj round 3)

Start 2026-10-24 04:50 UTC. Lead: dev/r2/cand_r2g.py (= cand_best.py), check 90e57196 **1.270x [1.251, 1.289]**.
Check budget this round: 3 (until 07:15 UTC launch cut-off; return by 07:45). Used: 2 of 3 (check 3 not launched: check 2 was in flight past 07:15).

## Lever chosen: router m>=32 without atomics-heavy split-K / visible fill node
G judge: rou32 5.91 (TMA 4.0 + fill 0.7), rou128 7.97 (Triton skinny 5.5 + fill 0.9), rou256 9.06 (TMA 6.7 + fill 0.8);
floor 1.9 / 2.2 / 2.7. Split 16-33 FP32 atomics (0.5-1M per call) + a zero-fill node.
New CUDA kernel `rk` (dev/r3/rk.py): W hi/lo as lsk-packed mma A fragments (global -> registers), x chunks (64 k)
through a cp.async smem ring (swizzled, shared by the warps that split N), mma.sync m16n8k16 hi+lo into one FP32
accumulator; split-K over a thread-block cluster reduced over DSMEM in fixed rank order (each rank reduces 1/S of the
tile); remaining splits (SA > 1) use vector red.add into an output zeroed by a tiny kernel that triggers PDL at its
start (GEMM waits with griddepcontrol.wait only before its atomics). SA == 1: no atomics, no fill, deterministic.
Also: G's TMA router kernel + the PDL zero kernel (isolates the fill-hiding lever).
Adoption: per (router, bucket) in-prepare A/B vs G's entry (cold-L2 graph replay, 25 reps), win >= 0.3 us.

## Check log
- **Check 1: aa95f4eaa22e46ab** (launched 05:07 UTC; my check 1 of 3), file cand_r3a.py = G (cand_r2g.py, md5 6e6b9c1b) + rk.py + rk_sweep.py (RK_TUNE: in-prepare
  A/B on router m128/256/32/64: rk variants (TN 32/64/128 x MT 32..256, cluster SC 4/8/16 x atomic SA 1..8, PDL zero fill)
  + "tmap" = G's TMA kernel with the PDL-hidden zero fill; adopt >= 0.3 us; prints RKOCC (max co-resident clusters per
  variant) and RK lines). Local: rk_test 83 configs ok (SC=16 and 128 KB-smem variants not runnable on sm_120), graph
  replay with PDL ok; gate --mock --quick ALL OK.
  Hypothesis: rk (DSMEM split-K, few/no atomics) cuts rou128/rou256 by >= 1.5 us each (judge 7.97/9.06), rou32 by >= 0.3;
  tmap alone (fill hidden) saves 0.3-0.7 us. Decides which router kernel goes into the frozen r3 candidate.
- 05:10 UTC: rk extended to BF16 (FR=1: BF16 out, one cluster per tile, no atomics): WN=8 warps split TN=128/256 W rows,
  MT 8/16/32 tokens, x chunk shared through smem (x L2 re-reads N/TN instead of N/16..32 as in lsk). cand_r3b.py =
  G + rk + rk_sweep (BF16 m1/8/16/32 for all 4 layers + router 128/256/32/64). Local: rk_test 428 cases ok, graph ok;
  gate --mock --quick ALL OK (cand_r3b). Local timings (5070 Ti, 2 us quantized, not transferable): rk wins qkv m1/8/16/32
  by 8-12 us vs local Triton, unp16/32 small wins; poo32 loses to lsk.
  Plan: check 2 = cand_r3b-style sweep (BF16 + refined router), router winners of check 1 frozen in RK_TABLE;
  check 3 = frozen (mkfinal_r3.py) of everything that won >= 0.3 us.
- **Check 1 RESULT aa95f4eaa22e46ab: 1.289x [1.270, 1.308]**, 9/9, 3747.5 us (G 1.270, 3804). prepare 52.6 s (rk build 18 s).
  - **tmap (G's TMA router kernel + PDL-hidden zero fill) wins every router m>=32 in-run**: rou128 11.62 (PD s33) vs 12.26
    (T64 skinny s16) / 12.00 (PD s16); rou256 12.77 vs 13.28; rou32 9.82 vs 10.30; rou64 10.02 vs 10.50 (ev us, 25 reps).
    Judge: rou128 7.97 -> 6.80, rou32 5.91 -> 5.62, rou256 9.06 -> 9.06. (Other shapes unchanged code; judge noise ~+-0.5 us.)
  - **rk router loses badly** (rou128 17.8-20.5 vs 12.3; rou256 23-38 vs 13.3; rou32 12.5 vs 10.3; rou64 14.2 vs 10.5).
    Suspects: DSMEM pull-reduce with serialized remote loads (volatile asm, each load waits), per-chunk __syncthreads,
    float4 atomics. RKOCC (judge): 2 CTAs/SM for every MB=2 variant; clusters of 8: 30, of 16: 14 (var5: 15 / 7).
  - Decision: freeze the 4 tmap router entries; check 2 = BF16 rk sweep with (a) batched DSMEM loads, (b) XALL variants
    (whole x range of the CTA resident in smem, 4 cp.async groups -> 4 barriers instead of one per 64-k chunk).
- **Check 2: d3b6bc2600c34b54** (launched 05:45 UTC; my check 2 of 3), file cand_r3c.py (md5 84cc4bb2) = G + rk.py + rk_sweep.py
  + RK_TABLE = check 1's 4 tmap router entries (frozen; applied after a run + correctness check) + RK_TUNE sweep on BF16 only:
  m16/m32 (pooler, unpooler, qkv first), m8/m1, o m1..32, and m128 (MB=1 one-tile-per-CTA variants), rk ring (NSTG 6-8)
  and XALL variants, cluster SC 1-16, adopt >= 0.3 us. Fixes since check 1: DSMEM pull-reduce issues all SC remote loads
  before summing; per-instantiation monotonic smem attribute (the occupancy query had lowered it locally -> launch error 1).
  Local: rk_test 507 ok (only >99 KB smem configs not runnable here), graph ok, gate --mock --quick ALL OK.
  Hypothesis: rk with x shared through smem (L2 x re-reads N/128 instead of N/16..32) beats lsk / cuBLAS by >= 0.3 us on
  some of unp16/unp32/poo32/qkv32/qkv16 (each ~2-4 us above floor+1); if rk's slowness in check 1 was structural (not the
  reduce), it loses everywhere and check 2 = re-verification of the tmap router table (expected ~1.28-1.29x).
  Queue at launch: ~7 team jobs ahead -> result expected ~07:10-07:20 UTC.
- 05:50 UTC frozen candidate **cand_r3f1.py** (md5 below) = G + RK_TABLE (check 1's 4 tmap router entries), RK_TUNE off, lean
  rk module (only rk_zero; no rk variants instantiated). Local: full gate (260 nearby cases + graph) ALL OK; tmap configs
  37/37 incl. graph capture (m32 entry exercised at 3 stages locally). Pinned: h200/candidates/bf16_r3/round3/10_r3f1_tmap.py.
- cand_r3d.py (lab v2, not checked; pinned as _lab_r3d_sweep.py): + MB=1 deep-D variants (D=8 BF16, D=4 router) with
  cluster sizes the judge die co-schedules at 1 CTA/SM. Local precise bench (5070 Ti, graph of 5 calls, cold L2, us):
  qkv8 R52 c6 41.0 vs lsk L0 54.5 vs F.linear 48.3; qkv16 R50 c6 42.6 vs lsk 47.1; qkv32 R51 c6 52.0 vs F.linear 52.8;
  pooler16/32/8: lsk 88.9-89.5 beats rk 92-96; unp16 rk 93.4 vs F.linear 95.0; unp32 F.linear 91.8 vs rk 94.2.
  -> deep D (8 W chunks in flight per warp) is what makes rk stream; r3c (check 2) only has D <= 6.
47529d92565511631a5ce18ee3c3e7e5  cand_r3f1.py
726e858854b0ae14b40612bc6d496d54  cand_r3d.py
- Local router bench (5070 Ti, graph of 5 calls, cold L2; not transferable, trend only): rk router D=4 (MB=1) variants still
  lose to Triton TMA(+PDL) by 8-15 us at m128/256 (rou128 PD s16 21.3 vs best rk 29.5). rk router = dead end; tmap stays.
- 07:13 UTC: check 2 still queued (team FIFO; 1 job ahead). Check 3 NOT launched (check 2 in flight past the 07:15 cut-off).
- **Check 2 RESULT d3b6bc2600c34b54: 1.290x [1.271, 1.310]**, 9/9, 3743.5 us, prepare 57.4 s (rk build 21.7 s).
  Table = check 1's tmap router table (frozen entries applied); the rk BF16 sweep adopted NOTHING: rk loses every shape
  in-run (ev us): poo16 24.9 vs lsk 21.9, unp16 25.0 vs cuBLAS 21.5, qkv16 19.4 vs 16.2, poo32 28.3 vs 22.6, unp32 28.0
  vs 21.5, qkv32 20.9 vs 16.5, qkv8 18.7 vs 15.3, m1 +2..3 us, o +2.5..4 us, m128 2x slower than cuBLAS.
  RKOCC (judge, MB=2 BF16 variants): clusters of 2: 132, 4: 62, 7: 32, 8: 30, 14/16: 14.
  => rk (smem-shared x, 8 warps split N, 1 CTA per tile-split) streams W far worse than lsk on the H200 despite the lower
  x traffic; the lsk structure (8 warps split K, many CTAs, x straight to registers) stays. Local 5070 Ti trends were the
  opposite for qkv (do not trust local streaming numbers). rk = dead end as built; r3d deep-D variants untested on H200.
  The tmap router entries are confirmed twice on the judge (rou128 6.80 / 7.24, rou32 5.62 / 5.61, rou256 9.06 / 8.70 us
  vs G 7.97 / 5.91 / 9.06). Final frozen candidate: cand_r3f1.py (= G + tmap router table; same kernels as both checks).
