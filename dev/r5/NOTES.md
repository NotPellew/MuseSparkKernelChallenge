# bf16_r5 NOTES (muse_bf16_proj round 5)

**16:38 UTC — bf16 scored run b8f8c3c2d06e474e (dev/r5/cand_r3f1_frozen.py): 1.289× [1.270, 1.309], passed → KEEP; bf16 rank 90 (was 115). Board: attention 90 (1.852), decode 93 (1.632), bf16 90 (1.289), prefill 144 (1.284), MoE 179 (1.711); overall 93. Round-5 submit pipeline ALL DONE; watcher disabled.**

Start 2026-10-24 13:50 UTC. Lead on the board: dev/r2/cand_r2g.py (1.270x). Base here: dev/r3/cand_r3f1.py (r2g + tmap
router; never checked frozen; its exact table won in checks aa95f4ea 1.289x / d3b6bc26 1.290x) = base_r3f1.py.
Budget: 6 checks until 19:00 UTC, return 19:30. No compression (parked).

## Lever: H2, BF16 m=128/256 (qkv, pooler, unpooler, o) on a hand-written Hopper GEMM ("wg")
Judge times (d3b6bc26): qkv128 16.83, poo128 23.31, unp128 19.22, o128 7.20; qkv256 20.01, poo256 30.19, unp256 24.25,
o256 9.49 us (all cuBLAS, ~at SGLang parity). Floors (2.3 us + bytes/4.3 TB/s, FLOPs/790 TF): qkv128 ~11.1, poo128 ~17.9,
qkv256 ~14.5, poo256 ~24.
wg = swap-AB wgmma GEMM: W rows on wgmma M (64 per consumer warpgroup, RW row blocks each), all m tokens on wgmma N
(NT = 128 or 256) so W is read once from DRAM; W and x tiles via TMA (2-D tensor maps, 128B swizzle) into an
mbarrier ring (1 producer thread, 1-2 consumer warpgroups); split-K over S CTAs per row tile, reduced through FP32 slots
in a global workspace: every CTA writes its partial tile, a per-tile monotonic arrival counter (all CTAs co-resident:
grid <= SMs x occupancy, checked by the launcher) releases all S CTAs, each sums a 1/S slice of the tile over the S
slots in fixed order (deterministic) and writes BF16. S = 1: BF16 straight from the accumulators. No memset, one kernel.
Local GPU (sm_120) has no wgmma: the same kernel compiles an mma.sync + ldmatrix emulation of the consumer step
(same swizzled smem tiles, same accumulator layout), so TMA/mbarrier ring, split-K reduce, masking and graph
capture are tested locally; only the wgmma descriptors/instructions are judge-only (guarded: bounded mbarrier waits
set an error flag instead of hanging; in-prepare correctness check before any timing).
Adoption: in-prepare A/B per (layer, bucket) vs r3f1's entry (cold-L2 graph replay, 7 reps screen, 25 reps final),
>= 0.3 us win, precision <= max(5e-4, 1.25 x F.linear's error) at the bucket's m and a smaller m of the bucket.

## Check log
- Local (sm_120 emulation): wg_test 17 configs x m in {1, 7, 65, nt/2+1, nt-3, nt} ok (rel 1.66e-3 = BF16 output
  rounding vs unrounded FP64, probes exact); gate_r5 --mock --force-wg (every BF16 m128/256 entry forced to a local-fit wg
  config): 9 tests + 260 nearby + graph replay ALL OK; compute-sanitizer racecheck 0 hazards, synccheck 0, memcheck 0.
  sm_90a build: HGMMA.64x{128,256}x16 in the main loop, 91-154 regs, no spills except variant 1 (BM 256: 196 B spill in
  the epilogue only).
- **Check 1: 882df7453d6e4534** (launched 14:03 UTC; cand_r5a.py md5 b19bdf78 = base_r3f1 + wg.py + wg_sweep.py, WG_TUNE on). Hypothesis: the wgmma descriptors are right
  (no 'err'/'timeout' in WG lines) and wg beats cuBLAS in-run by >= 2 us on qkv128/poo128 and >= 3 us on qkv256/poo256
  (W read once, split-K without a reduce kernel), ~0-1 us on unp/o. Refute: all wg candidates lose -> look at which
  part (S=1 entries vs split-K ones) to split pipeline vs reduce cost.
- **Check 1 RESULT 882df7453d6e4534: 1.282x** (9/9; adopted nothing, so = r3f1 table; prepare 70 s, wg build 18.6 s).
  **wgmma path correct on the H200** (every candidate passed the precision check: bad=0). But wg loses every m128/256
  shape in-run (ev us incl. ~4.8 base): qkv128 21.31 (W0 S6) vs cuBLAS addmm 20.03; poo128 27.68 (W3 BM64 S2) vs 26.18;
  unp128 25.02 (W3 S1) vs 22.50; o128 11.81 vs 10.94; qkv256 27.68 vs 22.82; poo256 34.88 (W4 S2) vs 32.80; unp256
  30.50 (W4 S1) vs 28.10; o256 14.75 vs 12.74. BM256 (W1) is far worse (26.6-32.5), BM128 2-WG worse than BM64 1-WG.
  Diagnosis: W streaming efficiency. unp128 W3 S1 (no reduce, 128 CTAs) = 67 MB in 20.2 us net = 3.3 TB/s vs cuBLAS
  3.8 TB/s: the TMA W tile = 64-128 rows x 128 B, each row a separate 128-B DRAM segment 8-16 KB apart (poor DRAM
  locality); lsk wins m<=16 with a prepacked contiguous W stream. m256 is compute+L2+DRAM co-bound (~9 us each) -> cuBLAS
  is near what this structure can do there.
  Next (check 2): W prepacked in prepare() into 64-row x 64-k blocks (8 KB, already 128B-swizzled, contiguous per
  (row block, k range)) loaded with 1-D cp.async.bulk (wmode bit 4; A/B vs TMA-tile W in the same run) + router hi/lo
  (HL variants) + BF16 m<=32 variants (NT 8/16/32).
- **Check 2: 29b06066e4d64426** (launched 14:15 UTC; cand_r5b.py md5 e39fe62e = base_r3f1 + wg.py (+ prepacked-W bulk
  copies, router hi/lo HL variants, NT 8/16/32 variants) + wg_sweep.py over 28 shapes: router 128/256/32/16, BF16
  m128/256 (packed vs TMA A/B), BF16 m<=32 (packed NT 8/16/32 vs lsk / cuBLAS / Triton)). Local: wg_test packed+TMA all
  variants ok; gate_r5 --force-wg (all 28 wg entries forced, packed and TMA) 9 tests + 260 nearby + graph ALL OK.
  Hypothesis: prepacked W lifts wg's stream to >= cuBLAS's 3.8 TB/s -> wins qkv128 >= 1.5 us, poo128 >= 1 us; router
  m128/256 >= 1.5 us vs tmap (atomics + fill gone, deterministic); router m16/32 and some BF16 m<=32 shapes >= 0.3 us.
  Refute: packed == TMA-tile times -> DRAM locality is not the limiter; then per-stage pipeline cost (1 k-block of 64
  per barrier round trip) is the next suspect (2 k-blocks per stage).
- **Check 2 RESULT 29b06066e4d64426: 1.288x [1.268, 1.307]** (9/9; adopted nothing; prepare 72.5 s, build 20.6 s).
  Packed W helps (same config, ev us): unp128 W3 S1 24.13 vs TMA 24.90, poo256 34.85 vs 35.46, qkv256 27.17 vs 27.81,
  rou128 W7 S32 13.54 vs 14.9, rou32 11.74 vs 12.9 -- but wg still loses EVERY shape by 0.7-2.5 us (m128/256 BF16
  +0.8..+2.4 except qkv256 +4.7; router m16/32/128/256 +1.9/+1.8/+1.6/+3.5 vs lsk / tmap; BF16 m<=32 +0.7..+2.5 vs
  lsk / cuBLAS / Triton, even unp1/unp8 (8.4 MB) +2.2 us). A ~2 us gap that does not scale with bytes = fixed cost.
  Suspects: (1) split-K reduce: each CTA sums S slots with only 4 loads in flight (S = 16-33 for the router / unp1:
  4-8 L2 round trips) -- router S16 st6 beats S32/S33; (2) start latency (x tensormap fetch + cold x via TMA);
  (3) 2-consumer-WG tiles (BM128) are consistently slower than 1-WG BM64 tiles.
- Racecheck finding (local): with the prepacked-W path (1-D cp.async.bulk) and empty-barrier arrivals by lane 0 only
  (after __syncwarp), racecheck reports WAR hazards (consumer ldmatrix reads vs the producer's later bulk write into the
  same stage); the tool does not see other lanes' reads ordered before lane 0's arrive. Changed to the conservative
  protocol: every consumer thread arrives on the empty barrier (count 128 x NCW). racecheck then 0 hazards on packed /
  TMA / fast-reduce configs (BF16 NT 32/128/256, BM 64/128); synccheck/memcheck 0.
- **Check 3: daadb73d9f4b4be2** (launched 14:41 UTC; cand_r5c.py md5 5b3221d2): + fast split-K reduce (F: every CTA loads its S x
  slice partials 8 per thread per round into smem, then sums in fixed slot order; old: 4 loads in flight per thread),
  per-thread empty arrivals, 1-WG BM128 variants (18-23), smem fallback when the staged reduce does not fit; sweep
  router first, then m128, m<=32, m256; WGLAB null-mode probes (no loads/MMA) to split the fixed cost into launch +
  prologue vs reduce. Hypothesis: the ~2 us gap is mostly the S-slot reduce: F cuts router S16/S32 by >= 1 us and wins
  rou128/rou256 vs tmap; null-mode S1 ~ lsk's launch cost (if null S1 is >= 1.5 us above an lsk launch, the gap is
  launch/prologue: big dynamic smem carve-out or tensormap fetch).
- **Check 3 RESULT daadb73d9f4b4be2: 1.282x [1.263, 1.302]** (9/9; adopted nothing; prepare 92.8 s, build 28.9 s).
  Fast reduce (F) is SLOWER than the plain one (rou128 W7 S16: 14.40 vs 12.93; qkv128 W0 S6: 22.30 vs 20.54).
  Per-thread empty arrivals cost ~nothing (P configs within +-0.4 us of check 2). 1-WG BM128 (W18-23) loses to 2-WG.
  **WGLAB (null mode = no loads/MMA; ev us, empty graph ~4.8):** null S1 = 5.25 (unp1, st12 == st2: big smem costs 0),
  6.05 (rou128), 6.43-7.52 (qkv128 BM64/BM128) -> launch + prologue + epilogue ~0.5-2.7 us. **null with split-K
  S16: +2.2..2.7 us over null S1 (unp1, rou128), S6 BM128: +4.5 us (qkv128)** -> the global-slot split-K machinery
  (partial stores + threadfence + counter atomic/spin + slot reads) is the fixed cost that makes wg lose.
  Next (check 4): split-K reduced over DSMEM inside a thread-block cluster of S CTAs (as lsk does): partial tile into
  own smem, cluster barrier, each rank sums its 1/S slice from the S peers' smem in fixed rank order, cluster barrier.
  No global partials, no atomics, no co-residency assumption.
- Cluster split-K (C, evict bit 128) local: first version raced (a consumer warp wrote its partial into ring smem while
  another warp still read its last stage) -> named consumer barrier before the partial write; then wg_test --cluster
  ok (only local smem-limit launch errors), gate_r5 with forced cluster entries ALL OK, racecheck 0 hazards / synccheck 0
  on cluster + packed configs once the sanitizer run uses a long mbarrier timeout (the 0.27 s production timeout fires
  under racecheck's slowdown and the timeout path then races by design).
- **Check 4: d57f8bfdafe34d62** (launched 15:02 UTC; cand_r5d.py md5 ef1e5289): sweep of cluster-split-K wg (C) vs the
  global-slot version (P) and the incumbents on router 128/256/32/16, BF16 m128, m<=32, m256. Hypothesis: C removes
  most of the ~2.5 us split-K fixed cost -> wins rou128 (>= 0.5 us vs tmap), qkv128 / poo128 (>= 0.5 us vs cuBLAS) and
  some m<=32 shapes; refute: C within 0.5 us of P -> the reduce is not the fixed cost (then stop wg, freeze r3f1).
- **Check 4 RESULT d57f8bfdafe34d62: 1.284x [1.265, 1.304]** (9/9; adopted nothing; prepare 78 s). Cluster split-K (C)
  is not the fix: rou128 C 13.41 vs P 13.06 vs tmap 11.52; rou256 17.15 / 17.57 vs 12.64; rou32 11.04 / 11.52 vs 9.86;
  rou16 10.43 / 11.14 vs lsk 9.28; qkv128 best wg still P W0 S6 20.96 vs addmm 20.16; C with clusters >= 4 at 1 CTA/SM
  or 16-CTA clusters is far worse (co-scheduling: 28-55 us). Pre-registered refutation met -> **stop wg; the round-5
  candidate stays r3f1.** wg is correct on the H200 (4 checks, every candidate passed the precision check) but ~1-2 us
  slower than lsk / cuBLAS / tmap on every shape; the fixed cost is not the slot reduce alone (C removes the global
  round trips but not the gap) -- needs ncu on the rental (see h200/notes/bf16_r5_round5.md).
- **Check 5: b5810d1e483e47f4** (launched 15:16 UTC; cand_r3f1_frozen.py = byte-identical copy of dev/r3/cand_r3f1.py,
  md5 47529d92; frozen, no sweeps). Purpose: the first check of the exact r3f1 file (r2g + tmap router), the round-5
  submit candidate. Expected ~1.28-1.29x (same kernels/table ran inside checks aa95f4ea 1.289, d3b6bc26 1.290 and my
  checks 1-4 1.282-1.288). Local gate --mock: 9 tests + 260 nearby + graph ALL OK.
- **Check 5 RESULT b5810d1e483e47f4 (frozen r3f1, exact file): 1.277x [1.258, 1.296]**, 9/9, prepare 50.6 s, score
  3782.5 us. Router: m128 7.45, m256 8.67, m32 5.36, m16 5.41 us (judge). Within noise of the six sweep runs of the same
  table (1.282-1.290) and of the board r2g (1.270).

## Round-5 summary (15:25 UTC; 5 of 6 checks used, none pending; check 6 deliberately not spent)
- Submit candidate: **dev/r5/cand_r3f1_frozen.py** (byte-identical to dev/r3/cand_r3f1.py, md5 47529d92, sha256
  c5f0b751...), checked as is: b5810d1e 1.277x [1.258, 1.296]. Pinned: h200/candidates/bf16_r5/round5/10_r3f1_frozen.py.
- H2/H3 via the new wg kernel (wgmma swap-AB, TMA / prepacked bulk ring, split-K via global slots or cluster DSMEM,
  router hi+lo in one accumulator): correct on the H200 but slower than the incumbent on every one of the 28 shapes it
  covered (0.7-2.5 us; qkv256 +4.7). Diagnosis and the rental's ncu questions: h200/notes/bf16_r5_round5.md; judge facts
  appended to dev/h200_lab/RESULTS.md.
- Files: wg.py / wg_sweep.py (module sources; wg_v1-v3 = earlier versions as checked), cand_r5a-d.py (checks 1-4),
  mk_r5a.py (sweep build), mkfinal_r5.py (frozen build from a [wg-table] line or a dict), wg_test.py / wg_san*.py /
  wg_bench.py (local emulation tests), gate_r5.py (+ --force-wg), dump_src.py (CUDA source for nvcc/cuobjdump).
