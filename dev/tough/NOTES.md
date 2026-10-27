# bf16_tough NOTES (score-first)

Checks used: 3 (2 implement + 1 fix-stage). check 1 = e6a4b264dca64f90 (cand_wstream_tune_check1.py), check 2 = b45fa91cfced4a00 (cand_wstream_v2_check2.py). Incumbent: dev/cand_v2_fixed.py, 92531b5f681446e7, 1.189x [1.171, 1.207].

## 2026-10-23 IMPLEMENT stage

### wstream kernel (dev/tough/ws_kernel.py = single source; candidates embed it via sync_ws.py)
- CUDA via load_inline, 7 instantiations (MT 8/16/32 x {bf16, router hi+lo}, MT 64 hi+lo), torch-free .cu; build 12 s locally.
- W prepacked once (lossless permutation) in mma.m16n8k16 A-fragment order [rb][kb][lane][8]; router hi/lo fragments
  interleaved. Layout is tile-size independent, so one copy per layer serves every config.
- 1 producer warp: cp.async.bulk (TMA 1D) per row block per stage into an NSTAGE full/empty mbarrier ring (L2
  evict_first optional); x by one bulk copy per row per stage (flag 0/1), cp.async LDGSTS per stage (flag 8) or
  preloaded once per CTA (flag 2). RB*WK consumer warps: ld.shared.v4 A fragments, ldmatrix B, mma.sync, software
  pipelined.
- Split-K across a cluster of S CTAs; epilogue: phase sum in smem, DSMEM push (st.shared::cluster.v4) to the owner
  rank, one cluster barrier, rank-ordered sum (deterministic), single bf16/fp32 store. 1 launch, no workspace/memset/atomics.

### Local verification (sm_120, 70 SMs, 99 KB smem; correctness only)
- ws_test.py: 269 configs x m cases (m 1..32 + router MT64 m 33..256, all flags) vs fp64, probe rows exact; graph == eager.
- WAR stress: consumers sleep 1-3 us per stage (flag 4) with 1-2 ring slots: correct. compute-sanitizer memcheck and
  synccheck: 0 errors. racecheck reports WAR on TMA refill after ldmatrix reads even with per-lane empty waits plus
  fence.proxy.async; judged a tool false positive (mbarrier-ordered async-proxy writes), backed by the stress test.
- local_gate.py: the 9 judge tests + 260 nearby cases (m 1..300 x 5 layers x normal/outliers) + graph replay:
  ALL OK in TUNE mode (in-sweep check of every locally runnable config: 0 BAD) and with wstream forced on every
  m<=32 bucket (router up to 256) for 5 different config draws.
- Mechanism (local, not for ranking): per-stage x bulk copies are TMA-request bound (~35-50 ns per request): m=32
  KBS=4 47 us vs m=1 23 us; cp.async x drops it to 36 (KBS=8: 29 vs 32). The rest is x re-read bytes through
  L2->SM (+25% bytes at m=32 / BN=128), so BN choice matters at m=32 on the H200 too.
- Bug found and fixed before any check: a failed wstream launch left CUDA's last-error set, so the next torch launch
  raised; the launcher now clears it on every failure path.

### Check 1 plan: cand_wstream_tune.py (TUNE=True)
- Sweep per (layer, m-bucket): incumbent (TUNED_V2 Triton/cuBLAS) + cuBLAS + ~1080 wstream configs (all (BN,S) with
  96-132 CTAs + 2/SM S=1 variants; KBS 4/8; WK x1/x2; flags 1/0 (+9, 3 for m>8); deepest ring that fits);
  router m64-256 wstream MT64 (W2); BF16 m>=64: cublas, cublas on W^T (cublas_t), addmm with zero bias (cuBLASLt path).
- Configs needing more co-resident clusters than the die offers are skipped (cudaOccupancyMaxActiveClusters).
- Log: [dev]/[imports]/[cal]/[occ] diagnostics, per shape inc= + top-4 after 25-replay re-time, best per (BN,S) pair.

## Check 1: e6a4b264dca64f90 (cand_wstream_tune.py, TUNE=True) -> 1.198x [1.180, 1.216], 9/9, 4031 us
- **wstream lost on every m<=32 shape** (none in the timed table). Same-run sweep, graph us (empty graph 4.90):
  o m1 Triton 9.89 vs ws S=1 128 CTAs 12.67 (+2.8 us on a 4.1 us kernel); unpooler m1 9.92 vs 11.46; qkv m1 16.99 vs
  17.54 (144x6); pooler m1 23.04 vs 25.12 (128x3); router m1 10.05 (atomics+memset) vs 13.54 (16x6).
  Fit t = A + bytes_per_CTA / B over qkv/pooler: B ~ 40 GB/s/SM, A ~ 3 us (Triton A ~ 0.9 us). Not the cluster or DSMEM
  epilogue (S=1 configs are just as slow); suspect the TMA 1D bulk producer -> check 2 tests an LDGSTS producer.
- Judge die: max co-resident clusters at 118 KB smem: S2 66, S4 30, S6 17, S7 15, **S8 15**, S16 7 (64 KB: S8 45, S16 21).
  So every 16x8-cluster grid (128 CTAs) was rejected; only S<=6 grids ran. Reviewers' dies may differ: keep the guard.
- W2 (router MT64 at m64-256): 17.8 / 20.2 / 28.2 vs Triton atomics 10.75 / 12.22 / 14.43 -> dead (x re-read traffic).
- **W5-lite won** (cuBLAS on the transposed weight / addmm with zero bias = cuBLASLt path; same BF16 math):
  judge: pooler m128 26.11 -> 22.95 us (0.979x -> 1.096x; nvjet 128x64 splitK NNT), unpooler m128 19.97 -> 19.12,
  qkv m128 17.31 -> 16.91 (addmm: one nvjet ..._bias kernel, no splitKreduce), pooler m256 1.004x -> 1.022x.
  Load speedups: v16 1.110 -> 1.152; others within noise of 92531b5f.
- Imports on the judge: deep_gemm 0.2.1.post1+muse, flashinfer 0.7.0.post1, cutlass (DSL) 4.8.0, sgl_kernel 0.4.9,
  hpc.gemm / group_gemm*. ws build 23.5 s on the judge; whole prepare 35 s.
- Frozen: cand_frozen_c1.py (TUNE=False, check-1 winners at margin 0.15 us; no wstream).

### Check 2 plan: cand_wstream_v2.py (TUNE=False frozen check-1 table + HARVEST=True narrow sweep)
- Base = check-1 winners (7 W5-lite shapes at margin 0.15 us; Triton/cuBLAS incumbents elsewhere).
- Harvest on the 20 m<=32 shapes: incumbent vs wstream with the new LDGSTS producer (8 or 4 producer warps; tests the
  TMA-bulk hypothesis) and the TMA producer, all (BN,S) one-wave pairs on this die, KBS 4/8; router: atomic Triton
  kernel zeroed by a cudaMemsetAsync graph node instead of the fill kernel. Winner needs >= 0.15 us in-sweep.
- Local: 290 kernel cases incl. LDGSTS producers + stress; gate ALL OK (forced wstream entries pass the 9 tests).

## H200 hour agenda (dev/tough/h200_battery.py; all items standalone, reference.generate_* inputs)
1. `diag` under ncu (`ncu --set full -k regex:'wstream|_skinny' -c 9 python dev/tough/h200_battery.py diag`): o m1 same
   64-row tile, no cluster: Triton 4.1 us kernel vs wstream TMA ~6.9 us. Find the ~3 us fixed cost (TMA issue/latency? smem
   carveout? prologue?) -> decides whether wstream is salvageable (then qkv/unpooler-1024/router gains of 1-2 us each remain).
2. `stream`: bytes/time vs #CTAs, ring depth, TMA vs 2/4/8 LDGSTS producer warps (separates the per-SM rate B from A).
3. `topo`: cluster capacity per S x smem and CTA->SM placement on that die (judge die: S8 = 15 clusters at 118 KB).
4. `sweep` (check-2 replica) / `fullsweep` (check-1 sweep) for a free extra tuning pass.
5. W4 (not implemented; needs wgmma/TMA debugging): BF16 m128/256 weight-stationary GEMM; cuBLAS numbers to beat after
   W5-lite: pooler m128 20.6+3.0 us (nvjet splitK NNT + reduce), unpooler m128 20.0, qkv m128 15.9, pooler m256 25.1.
   Design: CTA tile 128(n) x 128/256(m on wgmma-N) x 64(k), TMA 2D + x multicast across a 2-4 CTA cluster along n,
   split-K 2-4 reduced in-cluster (DSMEM), 1 producer + 2 consumer warpgroups. Expected v16 load 1.15 -> ~1.25.

## Check 2: b45fa91cfced4a00 (cand_wstream_v2.py, frozen c1 table + HARVEST) -> 1.202x [1.184, 1.220], 9/9, 4019 us
- Harvest found no winner: timed table == check 1's (35/35 entries). Two runs of the same table: 1.198x and 1.202x.
- Loads: d1 1.173, d16 1.195, d32 1.183, v1 1.476, v16 1.143, v32 1.079 (92531b5f: 1.154/1.175/1.166/1.485/1.110/1.085).
- **LDGSTS-producer hypothesis refuted**: o m1 S=1 64-row tile: Triton 10.02, wstream TMA 12.42, 8 LDGSTS warps 14.05,
  4 warps 15+. g8 only helps at m=32 (x-heavy), still >= 4.9 us behind Triton everywhere. So the ~3 us fixed cost is not
  the TMA path. Leading untested hypothesis: cold L2 also means cold instruction fetch; wstream's large branchy SASS
  (runtime divisions, 64-bit div subroutines, several producer/epilogue paths) pays DRAM-latency icache misses that compact
  Triton/cuBLAS kernels avoid. Battery `diag` now has a 2-launch graph (2nd launch on a different cold weight = warm
  icache) plus ncu stall_no_instruction to test it.
- Router memset-node zeroing (cudaMemsetAsync instead of the fill kernel): +0.1..0.5 us at m1/8/16, -0.07 at m32 -> no gain.
- deep_gemm on the judge exposes bf16_gemm_nt/nn/tn/tt (+ m_grouped); flashinfer.gemm has mm_bf16, tinygemm_bf16,
  mm_M1_16_K7168_* -> next candidates for BF16 m>=64 (JIT cost unknown, so not tried blind in a scored check).

## FINAL: dev/tough/cand_best.py (TUNE=False, HARVEST=False; table identical to the checked one; no CUDA build needed)
- = cand_v2_fixed Triton/cuBLAS table + W5-lite for BF16 m64/128/256 (pooler 64 addmm, 128/256 cublas on W^T; qkv 64
  cublas_t, 128 addmm (cublas_t fallback); unpooler 64/128 cublas_t). Verified 1.198x / 1.202x (vs incumbent 1.189x).
- Local gate ALL OK (9 tests, 260 nearby cases, graph replay). Root submission.py and dev/cand_v2_fixed.py untouched.
- Lossless BF16 compression (10.46 bits/weight, top-16 exponents 99.99%) NOT implemented (user decision); it remains the
  largest lever for m<=32 (~25% fewer bytes).

## 2026-10-23 FIX stage (review findings)
- **F1 confirmed (minor, upstream hazard): shared split-K ws/cnt.** Own two-stream stress (/tmp/fix_tough/stress.py,
  8 calls per stream, 60 iters): pooler1||qkv1 29/960 bad, pooler16||unpooler1 722/960 bad on the old cand_best.
  Judge unaffected (one stream, sequential). Fix: `_split_slots` gives each (layer, bucket, choice) split-K entry a
  disjoint 256 B-aligned ws/cnt range (12 MB of the 64 MB ws; Triton kernel and specialization unchanged, only
  pointers); `fork_state(state)` = fresh ws/cnt per concurrent stream for same-(layer, bucket) overlap. After: 0/960
  bad on all 4 cross-layer pairs and 4 same-shape pairs with fork_state, counters always back to 0.
- **F2 confirmed locally, H200 open: addmm (and mm on W^T) may pick a BF16 split-K reduction.** sm_120: addmm is
  Memset + CUTLASS serial split-K at every m in 33..256 (3.7e-3..5.1e-3 vs BF16-rounded fp64 ref; FP32-accumulate
  is 1.5e-4..2.6e-4). But F.linear (= SGLang's own call) does the same at many m locally (qkv m33-128 all, pooler
  m129-256 half), so the right bar is parity with F.linear, not a fixed bound. Fix: PREC_GUARD in prepare: every m of
  an addmm/cublas_t bucket is measured on synthetic x vs F.linear; m with err > max(5e-4, 1.25 x F.linear) go to the
  next non-guarded choice (TUNED_V2 Triton/cuBLAS) via state['prec_alt'] (per-m, so an unscored m cannot demote a
  scored one); all-m-bad buckets drop the choice. Local result: poo64 addmm -> Triton T64/64/128/s2 (all 32 m bad);
  poo128 cublas_t -> cublas at 13 m (65..77); poo256 cublas_t -> cublas at 64 m (193..256); qkv/unp entries kept.
- Rejected: flipping torch's allow_bf16_reduced_precision_reduction (global, would also change the baseline in the
  same process; the static checker may read it as tampering).
- Local: gate ALL OK (9 tests, 260 nearby, graph replay now also at m 5/24/40/70/100/200), reviewer dense grid
  840/840, stress above. Battery: new `prec` item (error + kernel names per path, m 33..256).
- Check 3: 7978f7dc13d147c7 (cand_fix_check3.py == cand_best.py) -> 1.198× [1.180, 1.216], passed (recorded by orchestrator)
