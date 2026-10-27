# bf16_proj r10 NOTES

## HANDOFF (stage A, 2026-10-25, updated 05:25 UTC)
- **Candidate: dev/r10/cand_r10_c.py** (md5 ded9848d, pinned h200/candidates/bf16_proj/round10/30_r10_c.py):
  exact-file check 1adda863 **1.350x** [1.330, 1.370], hash MATCH, prepare 83.6 s; a second sample of the same kernels
  inside lab L4 (9cc7a9e3, zg not adopted) **1.364x**. Local gate ALL OK (section "Local gate of cand_r10_c").
  Fallbacks (same code family): cand_r10_b.py (29e9ef04 1.355x, 20_r10_b.py), cand_r10_a.py (451957cb 1.354x,
  10_r10_a.py). r10 family samples 1.350-1.364 (mean 1.356) vs the board file cz7_f3 1.336 / 1.342 -> about +1.3%.
  Order by paired in-prepare evidence: r10_c >= r10_b >= r10_a.
  * r10_a = r9_a's lzk entries + qkv16 back on cz7's lskc C138 S4 (11.58 us judge vs var19 13.43).
  * r10_b = + three frozen cuBLASLt algorithms at exactly m 128/256 (poo256 -1.85, qkv128 -0.44, poo128 -0.45 us in-run).
  * r10_c = + qkv1/qkv8 on lzk Z17 S3 (paired A/B -0.32 / -0.32 us).
- Checks used today by this track: 7 of 8 (L1 5c9c00ec, A1 451957cb, L2 68a48925, B1 29e9ef04, L3 956b71f9,
  C1 1adda863, L4 9cc7a9e3). 1 left for stage B.
- Refuted today: lzx (x-in-smem mma.sync; 2-8 us slower everywhere). zg (compressed swap-AB wgmma, register-A from the
  12-bit planes) is correct on the H200 but 1.6-1.8x slower than cuBLAS: (a) exception gather + patch cost 5-14 us
  (smem bank conflicts, fixed in zg v4, untested on the judge), (b) even without exceptions 20-25% slower (L2->SM x
  traffic; the multicast variants meant to halve it were filtered out by a co-residency check and never ran).
- Ready, not launched: dev/r10/cand_r10_zg4.py (md5 7a1df0ef) = r10_c + zg v4 lab (conflict-free patch, multicast not
  filtered, prints why candidates are not timed). Worth the last check only if stage B has nothing better; expected:
  patch cost <= 2 us, multicast (G4-G6) measured; a win needs >= 1 us vs cuBLAS / LT on unp128 or poo128.
- If a zg config wins: freeze with `bash dev/r10/mk_r10d.sh "<ZG_TABLE>"` (r10_c + LT + zg kernels + lean dispatch),
  then local gate (test_zg, lt_local with the table, replay, gate) before its exact-file check.

# bf16_proj r10 NOTES (stage A, 2026-10-25 from 03:15 UTC)

## SCORE FIRST
- Board: dev/cz7/cand_cz7_f3.py 1.342x (9f74265e), rank 78/870; leader 1.610, #50 1.404.
- r10 plan: (1) cand_r10_a = r9_a with qkv16 back on cz7's lskc C138 S4 (projection ~1.35); (2) r9_s1 lzx sweep as
  a dense lab check; (3) next lever at m >= 128 (cuBLAS today, loads v16 1.19x / v32 1.12x are the weakest).

## Build
- dev/r10/mk_r10.py: r3f1 frozen (47529d92) + lskc_r10.py (= dev/cz7/lskc.py, the board's lskc, + window-position
  guard -100 <= 2Q-127 <= 0 -> plain BF16, same bound as lzk) + lzk_core_final.py + lzk_int_final.py (= dev/r9, lean)
  + tails. lskc is appended BEFORE lzk so lskc's post-prepare prunes plain lsk packs while lsk entries still exist
  (lzk's fallback = its incumbent, an lsk config, keeps its pack).
- cand_r10_a.py (md5 fcfba3bb): LZK_TABLE = r9_a's 8 r7-frozen2 entries (qkv16 removed), LSKC_TABLE = {qkv16: C138
  (NB2 RBW2 D1 MINB3) S4 e0}. 3 load_inline builds as r9_a (lsk+lskc one module, rk, lzk): expected prepare ~85 s.

## Checks (hypothesis at launch, result on return)
- **Check L1 (lab): dev/r9/cand_r9_s1.py exact file (md5 ed37d76c, R9_TUNE sweep, budget 240 s)**, job 5c9c00ec84624579 launched 03:22 UTC
  while r10_a is verified locally. Hypothesis (r9 NOTES): lzx (x staged once per CTA in smem, W planes global->regs,
  cluster split-K, per-rank exact patch) beats the lzk/lsk entries at m=32 by >= 1 us (poo32, unp32, qkv32: x L2
  traffic 8x lower) and at m=16 by >= 0.3 us; o1-o32 -0.3..-1 us; NB8 m=128 lab (if the budget reaches it) >= 1.5x
  slower than cuBLAS. Refute: lzx loses at m >= 16 by > 1 us everywhere (per-CTA lockstep / occupancy costs more than
  the x traffic saves). Read: R9 lines (inc, plain, top 6, LAB patch/nopatch), [r9-table], prepare_s.
- **Check L1 RESULT 5c9c00ec84624579: 1.355x [1.335, 1.376]**, passed, prepare 114.9 s (4 builds: lsk 23.7-ish, rk
  20.5, lzk 21.9, lzx 26.7). **lzx REFUTED on the H200: it loses every shape by 2-8 us in-run** (ev us, inc -> best lzx):
  poo32 21.60 -> 29.09 (nopatch 26.30), unp32 20.70 -> 28.99, qkv32 16.80 -> 21.18, o32 9.79 -> 14.18, poo16 19.10 ->
  23.52, unp16 19.04 -> 23.65, qkv16 (plain L4 16.13) -> 18.91, o16 9.63 -> 11.94, poo8 18.66 -> 22.40, qkv8 14.43 ->
  18.02, o8 9.66 -> 12.10, qkv1 14.08 -> 17.66, unp8 8.48 -> 11.14, o1 9.60 -> 11.94. The patch is not the cost (LAB
  nopatch only 0.2-2.8 us faster). NB8 m=128 lab: qkv128 54.4 vs addmm 19.7, poo128 87.7 vs 27.1, o128 21.2 vs 10.8,
  unp128 86.9 vs 22.7 (2.0-3.8x slower): an mma.sync x-in-smem tile is no m>=128 path. Kill lzx.
  Side results: qkv16 lzk var19 loses again (S4 17.70, S3 16.99, S2 19.23 vs plain L4 16.13) -> r10_a's C138 is right;
  qkv8 Z17 S3 14.08 vs Z17 S2e 14.43 (adopted, -0.35); qkv1 Z17 S3 13.82 vs Z0 S2 14.08 (-0.26, below margin).
  Judge per-shape of this run (table = r9_a with qkv16 on plain L4, qkv8 Z17 S3): see dev/r10/pershape.py output.
- **Check A1: cand_r10_a.py exact file (md5 fcfba3bb)**, job 451957cbe03240b2 launched 03:31 UTC in parallel with the local gate (judge
  tests guard correctness; the file is only recommended once the local gate is ALL OK). Hypothesis: = r9_a's lzk
  entries (r9_a de61ee2a 1.346, r7f2 16bd05c5 1.349) with qkv16 back on cz7's lskc C138 S4 (11.60-11.82 us judge in 4
  runs vs lzk var19 13.43 / plain L4 12.3-12.6) -> ~1.35x (+0.5% on d16). Accept: 9/9, "[cz-table]" shows qkv16
  C138, "[lzk-table]" the 8 entries, prepare <= ~110 s, qkv16 <= 12.0 us. Refute: qkv16 >= 12.3 (C138's gain does
  not survive the composition, e.g. the lzk module's presence changes occupancy/launch) .
- **Check A1 RESULT 451957cbe03240b2 (cand_r10_a.py exact file, content_hash MATCH): 1.354x [1.334, 1.375]**, 9/9,
  prepare 72.6 s (lsk+lskc 22.6, rk 17.1, lzk 18.3). "[cz-table]" qkv16 C138 S4, "[lzk-table]" 8 entries. **qkv16 11.58
  us** (C138 survives the composition; r9_a's var19 13.43, L1's plain L4 12.32). Loads d1 1.480 / d16 1.418 / d32 1.286
  / v1 1.807 / v16 1.155 / v32 1.095: the m <= 32 loads are the best of any run; the cuBLAS-only m >= 128 loads drew
  slow this run (v16/v32 1.155/1.095 vs board 1.188/1.115 with identical kernels = node noise).
  => **r10_a is the bf16 submit candidate (1.354 vs board 1.342)**; pinned h200/candidates/bf16_proj/round10/10_r10_a.py.
- Local gate of cand_r10_a (dev/r10/verify_r10a.sh, logs *_r10a.log): guard_test (window position: 2^-120/-100/-90 and
  2^20/40/60 scalings -> plain for BOTH lskc and lzk, in-range packs) OK; exact_cz7 (independent decoder, every element
  of the 4 layers x 12 geometries bit-exact; identity sweeps through every frozen lskc entry incl. qkv16 C138 S4: 0
  non-bit-exact) OK; exact_check (lzk, one-hot sweeps over every column for the frozen lzk entries) OK; adv_check (lzk)
  + adv_cz7 (lskc: specials, every finite pattern, K max) OK; replay_r10 --force-frozen (all 9 compressed entries
  adopted through the module's own apply code with the co-residency filter bypassed; 100 judge-like replays at m
  1/8/16/32 + 20 at m 2/4/12/24/9/13/17/31, fresh inputs + cold L2 + check_implementation) ALL OK; gate_r5 --mock 9 tests
  + 260 nearby + graph ALL OK; compute-sanitizer racecheck 0 hazards + memcheck 0 errors on C138 S4 (m 1/9/16, 550
  adversarial exceptions incl. +-0 / subnormals / window edges); test_cz7 (all lskc variants x S x m) ALL OK.

## Lever (3): m = 128 (v16 load 1.155-1.188x, cuBLAS today) -- two labs in one check
- **LT** (dev/r10/lt_r10.py): cuBLASLt with an explicit algorithm (heuristic top-48 for W [N,K] op T and W^T [K,N] op N,
  + split-K 1/2/3/4/6/8 x FP32 reduction mutations of the first 6), at exactly the bucket's m (other m keep the
  incumbent), precision <= max(5e-4, 1.25 x F.linear) + probe rows exact; in-prepare cold-L2 graph A/B, adopt >= 0.3 us.
  Code from the decode track's O9-7 (dlsym, cpp_sources) + layout flag. Local (5070 Ti) smoke: sweep runs, adopted
  entries replay correctly incl. nearby m 65..256.
- **zg** (dev/r10/zg.py + zg_int.py): swap-AB wgmma GEMM on the lossless 12-bit planes for m 65..128: W rows on wgmma
  M (64 per consumer warpgroup), all tokens on N (NT 128); per chunk one 6 KB 1-D bulk copy of the 64-row tile's planes
  (natural m16n8k16 A-fragment order) + the x tile by TMA (128B swizzle) into an mbarrier ring; consumers decode the
  planes from smem into registers (dec8, the original BF16 bits) and issue wgmma with A from registers (RS); split-K over
  a cluster of S CTAs, DSMEM reduce in fixed rank order; exceptions: x at the chunk's exception columns copied from the
  ring into a small smem buffer, each rank adds x*(-Wa) then x*W to its own FP32 partial (one-hot probe rows exact).
  sm_90a ptxas: 121-193 regs, 0 spills, HGMMA.64x128x16 with register A. Off Hopper: mma.sync + ldmatrix emulation.
  Why it might beat cuBLAS where r5's wg lost: 25% fewer weight bytes (67 -> 50 MB for pooler/unpooler) on a DRAM-bound
  m=128 GEMM; why it might not: x L2->SM traffic (N/BM x 1-2 MB) and sync-per-chunk wgmma (ptxas inserts DEPBAR 0 at
  the loop back edge; NCW=2 interleaves two warpgroups).
- **Check L2 (lab): cand_r10_lt.py (md5 9c4b0011) = r10_a + LT sweep (LT_BUDGET 225 s)**, job 68a48925c9b84b19 launched 04:06 UTC (zg waits
  for its local emulation test; the GPU queue is 14 deep). Hypothesis: an explicit cuBLASLt algorithm beats the
  incumbent by >= 0.3 us on poo256 (decode lab: a3 31.9 vs mm(wT) 33.2 standalone, -1.3) and qkv128 (-0.5..-0.8; r2 lab
  lt#k 20.16 vs 20.61); o/unp at m128/256 tie. Refute: no LT adoption (cuBLAS's own heuristic is already the best Lt
  algorithm at every m>=128 shape) -> m>=128 needs a custom kernel (zg). Score ~= r10_a (+0.2-0.4% if 2 adoptions).
- **Check L2 RESULT 68a48925c9b84b19 (LT lab): 1.361x [1.340, 1.381]**, prepare 87.3 s ([lt] built 11.7 s). In-run (ev us,
  25 reps, inc -> best LT): **poo256 33.31 cublas_t -> 31.46 LT 66/135 k1 (-1.85; = the decode track's a3)**, **qkv128
  19.90 addmm -> 19.46 LTt 66/28 k4 r2 (-0.44)**, **poo128 27.04 cublas_t -> 26.59 LTt 66/21 k4 r2 (-0.45)**; qkv256 /
  unp128 / unp256 / o128 / o256 ties (<= 0.1). Judge vs A1: poo256 28.44 (A1 30.41, board 29.19), qkv128 15.85 (16.83 /
  16.32), poo128 23.31 (= A1). v32 load 1.135 (A1 1.095, board 1.115). Splits with K-split 8 need > 32 MB workspace
  (rejected, harmless). [lt-table] = {poo128: (W^T, (66,21,4,2,0,3,35,0,5)), poo256: (W, (66,135,1,0,0,2,35,0,7)),
  qkv128: (W^T, (66,28,4,2,0,0,35,0,4))} (attrs: id, tile, splitK, reduction 2 = FP32 compute type, swizzle, custom,
  stages, inner, cluster). Reading: +0.3-0.5% geo from three m >= 128 entries; the rest of m >= 128 is at cuBLAS's best.
- **Check B1: cand_r10_b.py exact file (md5 72807704) = r10_a + lt_r10_lean.py (frozen cuBLASLt algorithms rebuilt by
  config attributes + AlgoCheck + precision/probe check, exact bucket m only; no heuristic query / sweep code) with
  LT_FROZEN = L2 3 winners**, job 29e9ef0447794eaa launched 04:12 UTC (local gate queued in parallel). Hypothesis: "[lt] poo128: lt ...;
  poo256: lt ...; qkv128: lt ..." (all three rebuilt and adopted on the H200, as the decode track's frozen-by-attributes
  route was in O9-8), poo256 ~28.5 us, qkv128 ~15.9 us, score ~1.36 (r10_a 1.354 + ~0.4%). Refute: an entry rejected
  ("rejected here") -> attribute rebuild not equivalent; then keep r10_a.
- **Check B1 RESULT 29e9ef0447794eaa (cand_r10_b.py exact file, content_hash MATCH): 1.355x [1.335, 1.376]**, 9/9,
  prepare 102.6 s (slow node: lsk 27.4, rk 20.8, lzk 22.3, lt 14.1). "[lt] poo128: lt (err 8.8e-05, F.linear 2.1e-04);
  poo256: lt (2.2e-04 / 2.2e-04); qkv128: lt (1.1e-04 / 1.5e-04)": all three rebuilt by attributes and adopted. Judge:
  poo256 28.34 (A1 30.41), qkv128 15.81 (A1 16.83), poo128 23.40 (= A1), v32 load 1.129 (A1 1.095); the m <= 32 loads
  drew slower than A1 (d1 1.447 vs 1.480) with identical kernels = run noise. r10 family samples: A1 1.354, L2 1.361,
  B1 1.355 (board 1.342). **r10_b = r10_a + 3 in-run-verified LT wins -> preferred candidate** (pinned 20_r10_b.py).
- CPU-only independent check of the zg packing (/tmp/r10cpu/cpu_zg_check.py: planes decoded per the documented
  m16n8k16 A-fragment mapping == W with Wa at exceptions, 0 mismatches on o and qkv; _zg_geo lists == the exception
  set for (64,1), (64,3), (128,2)) OK. The local GPU queue is ~19 jobs deep, so the zg kernel itself (pipeline, gather,
  patch, reduce, wgmma RS) runs first on the judge, inside the lab's per-candidate correctness checks.
- **Check L3 (lab): cand_r10_zg2.py (md5 329c9fa6) = r10_b + zg sweep (unp128, poo128, qkv128, o128; vars 0 BM64,
  1 BM128 2WG, 2 BM128 RW2, 3 = var 1 on the mma.sync path (EMU diagnostic); S 1-8, stages 4/6/8, evict 0/1; budget
  205 s) + AB_LAB (qkv8 Z17 S2e/S3/S3e, qkv1 Z0 S2 / Z17 S3)**, job 956b71f9d9ab44fe launched 04:22 UTC. Hypothesis: zg is correct on the
  H200 (wgmma RS with decoded register A) and beats the incumbents (cublas_t / LTt) on unp128 and poo128 by >= 1 us
  (50 instead of 67 MB of weights, W read once, x per 64-128-row tile), maybe qkv128; o128 ties. Refute: (a) every
  wgmma variant fails correctness while EMU passes -> RS fragment / async-register issue; (b) zg correct but slower
  -> x L2->SM traffic or sync/latency bound (compare BM64 vs BM128 and stages). AB: qkv8 S3 vs S2e confirms L1's -0.35.
- **Check L3 RESULT 956b71f9d9ab44fe (zg lab on r10_b): 1.350x [1.330, 1.370]**, prepare 105.5 s ([zg] built 18.7 s).
  **zg is CORRECT on the H200** (every candidate passed: rel err vs FP64, <= F.linear x 1.25, one-hot probe rows on
  exception columns bit-exact, no pipeline error flag; so wgmma with the decoded register A operand works) **but 1.7x
  SLOWER than cuBLAS / LT** (ev us, inc -> best zg): unp128 22.75 -> 37.34 (G1 BM128 2WG S2 st6), poo128 27.01 -> 46.59
  (G1 S3), qkv128 19.68 -> 38.53 (G0 BM64 S3 st8), o128 10.82 -> 18.94 (G0 S1). The mma.sync twin (G3, EMU) is only
  ~10% slower than the wgmma twin (o128 22.4 vs 20.2) -> the MMA is not the limiter; the pipeline is (unp128: ~1.5 TB/s
  of planes; x L2->SM 64-128 MB per call + 50 MB planes at ~3.5 TB/s effective; per-chunk consumer overhead of ~100-200
  instructions per thread x 32-64 chunks). r5's SS-mode wg at the same geometry (BM64 S1) reached 24.1 on unp128, so
  RS + decode + gather + smem-epilogue cost ~20 us here. Pre-registered refute (b) met: **stop zg for today**; it needs
  ncu (rental): stall reasons of G1 on unp128, L2 read throughput, and a TMA-multicast x (cluster along N) variant.
  AB (paired, 4 alternating rounds x 25 reps, median): **qkv8 Z17 S2e 14.69 / Z17 S3 14.37 / S3e 14.50; qkv1 Z0 S2
  14.30 / Z17 S3 13.98** -> S3 wins both by ~0.32 us, as L1's sweep (qkv8 -0.35, qkv1 -0.26). Adopt for r10_c.
- **Check C1: cand_r10_c.py exact file (md5 ded9848d) = r10_b with qkv1 and qkv8 on lzk Z17 S3**, job 1adda86368324533 launched 04:29 UTC
  (local gate dev/r10/verify_c.sh queued in parallel: exact one-hot sweeps of every frozen lzk entry incl. Z17 S3,
  forced-frozen replays, gate, m >= 65 smoke, racecheck/memcheck of lzk var 17 at S 1/2/3/4/6/8). Hypothesis:
  "[lzk-table]" shows qkv1/qkv8 (17, 3, 0, 0) (co-resident on the H200: 432 CTAs <= 4/SM x 132), qkv1 ~10.0-10.2 and
  qkv8 ~10.4-10.8 us judge (-0.3 each vs r10_b), LT lines as B1; score ~1.355-1.36 (= r10_b + ~0.25%; single-run noise
  +-0.5% hides it -> the paired evidence is L1 + L3 AB). Refute: an S3 entry not adopted, or qkv1/qkv8 slower than
  B1/A1 by > 0.3 us in the same run (then keep r10_b).
- **Check C1 RESULT 1adda86368324533 (cand_r10_c.py exact file, content_hash MATCH): 1.350x [1.330, 1.370]**, 9/9,
  prepare 83.6 s. "[lzk-table]" qkv1/qkv8 (17, 3, 0, 0) adopted, "[lt]" all three adopted, "[cz-table]" qkv16 C138.
  Judge qkv1 10.46 (A1/L2/B1/L3 10.29-10.76), qkv8 10.70 (10.72-11.11): the -0.3 us is below single-run noise, as
  expected; this run drew slow on several unchanged shapes (unp1 5.17, poo16 15.65, unp16 15.70).
  r10 family (identical code except the noted entries): A1 1.354, L2 1.361, B1 1.355, L3 1.350, C1 1.350 = mean 1.354
  vs the board file's samples 1.336 (346fc3eb check) / 1.342 (scored) -> **+1.2%**. Ranking by PAIRED evidence:
  r10_c (= r10_b + qkv1/8 S3: AB -0.32 / -0.32 us) >= r10_b (= r10_a + LT: in-run -1.85 / -0.44 / -0.45 us) >= r10_a.

## zg diagnosis after L3 (04:35 UTC) and the v3 lab (ready, NOT launched: checks reserved for stage B)
- Likely main cost in L3: the epilogue exception patch read its lists (prow / pptr / pslot / pbits) from GLOBAL memory
  per (row, token) item: ~3 dependent L2 round trips (~1.5k clk) x 7-26 items per thread = ~5-20 us per call, which
  matches the zg - cuBLAS gaps (o128 +8, unp128 G0 +22, G1 +14.6 us). The mma.sync twin being as slow as wgmma fits.
  Fix (zg.py now): the consumers copy the patch lists into smem in the prologue (coalesced, <= 4 x cap + 1 ints);
  the patch then touches smem only.
- Second cost: x L2->SM traffic = (N / BM) x |x| per call (unp128 BM64: 128 MB + 50 MB planes; H200 warm-L2 read
  ~6.4 TB/s -> ~28 us bound for G0, ~18 us for G1). cuBLAS shares W across a 1x2 cluster by multicast. **zg v3 adds
  CN = 2**: the two CTAs of an N-pair (adjacent row tiles, same K split) each load half of every x tile with
  cp.async.bulk.tensor ... .multicast::cluster into both CTAs; the empty barrier counts the consumers of both CTAs
  (every consumer thread arrives locally and remotely via mapa + mbarrier.arrive.release.cluster); cluster = CN x S;
  a cluster barrier after mbarrier init and two at the end (no CTA exits while a peer may still arrive / multicast).
  Variants 4-6 = 0-2 with CN 2. sm_90a ptxas 133-230 regs, 0 spills (sm_120a 144-240).
- LAB in the sweep: the best zg config is re-timed with empty exception lists (patch cost probe).
- Projection if the patch fix + multicast work: unp128 / poo128 ~17-20 us ev vs cuBLAS / LT 22.75 / 26.6 (-3..-7 us),
  qkv128 ~ -1..-3 us, o128 tie -> v16 load +8..+15% -> +1.3..2.5% geo. If v3 is still >= 1 us behind cuBLAS on every
  shape, park zg for the rental (ncu: stall reasons, L2 throughput, TMA multicast).
- File: dev/r10/cand_r10_zg3.py (md5 6cef1e26) = r10_c + LT frozen + zg v3 sweep (ZG_BUDGET 210 s). Local tests
  queued (GPU queue ~15 deep): test_zg --quick (all 7 variants vs FP64, probe rows, identity sweeps incl. CN 2,
  adversarial, graph) and lt_local on zg3 with forced zg entries incl. CN 2 (judge-like replays m 65..256).
- **Local gate of cand_r10_c (dev/r10/verify_c.sh, logs *_r10c.log): ALL OK.** exact_check (2 weight seeds): one-hot
  sweeps over all 8192 columns x 2304 rows through qkv1/qkv8 Z17 S3 (and every other frozen lzk entry): 0
  non-bit-exact; replay_r10 --force-frozen: 9/9 compressed entries adopted by the module's own apply code, 100
  judge-like replays at m 1/8/16/32 + 20 at m 2/4/12/24/9/13/17/31 (fresh inputs, cold L2, check_implementation) 0 bad;
  gate_r5 --mock 9 tests + 260 nearby + graph ALL OK; lt_local (m 65..256 incl. exact bucket m, 10 graph replays each):
  ALL OK, the LT algorithms are "rejected here" on sm_120 -> incumbent fallback exercised; compute-sanitizer racecheck
  0 hazards + memcheck 0 errors on lzk var 17 at S 1/2/3/4/6/8 (227 adversarial exceptions, max 60 / block).
- Local tests of zg v3 (05:00 UTC): **test_zg --quick ALL OK** (dev/r10/test_zg_quick.log): encode + verify of the 4
  layers, 104 GEMM configs (all 7 variants incl. the multicast ones x S 1/2 x stages x m 128/77) vs FP64 + probe rows on
  exception columns bit-exact, identity sweeps (every weight through the kernel) for 6 configs incl. three multicast
  ones (unp G4 S1, o G5 S2, qkv G4 S3: 0 non-bit-exact), adversarial 960 exceptions G1 S4 exact, graph replay == eager.
  **lt_local on cand_r10_zg3 with forced zg entries ALL OK** (o128 G5 = BM128 CN2 multicast and poo128 G1 adopted
  through the frozen-apply path; 10 graph replays with fresh inputs at m 65/100/127/128 + nearby 129..256 0 bad; the
  other two forced entries were rejected by the local 70-SM co-residency filter). Observation: the multicast variants run
  ~1000x slower than expected on the 5070 Ti (identity sweeps 90-120 s vs < 1 s) although exact -> likely sm_120's
  multicast path; the H200 runs CUTLASS's multicast at full speed. The v3 sweep therefore probes every variant once
  (second launch, wall clock) and skips it for the whole sweep if > 5 ms, so a slow path cannot eat the prepare budget.
- **Check L4 (lab): cand_r10_zg3.py (md5 ee372f2b) = r10_c + zg v3 sweep (budget 210 s)**, job 9cc7a9e3b84648b0 launched 05:12 UTC (check 7
  of 8; the last one stays for freezing a zg winner). Hypothesis: with the smem patch lists the CN 1 variants drop by
  5-20 us (LAB nopatch - patch <= 1 us) to about r5-wg level (unp128 ~24-26, o128 ~12-13 ev us), and the CN 2 multicast
  variants cut the x L2 traffic in half: unp128 / poo128 beat cuBLAS / LT (22.75 / 26.6) by >= 1 us. Refute: the patch
  fix closes < 5 us (then the patch was not the main cost) or CN 2 is not faster than CN 1 (x traffic is not the
  limiter) -> park zg for ncu on the rental.
- **Check L4 RESULT 9cc7a9e3b84648b0 (zg v3 lab on r10_c): 1.364x [1.344, 1.384]** (= an r10_c sample: no zg
  adopted), prepare 130.4 s (slow node: lsk 28.0, rk 21.2, lzk 22.4, lt 14.0, zg 24.5). zg correct again (bad=0), still
  far behind (ev us, inc -> best zg, LAB patch / nopatch of that config):
  unp128 22.37 cublas_t -> 36.22 G1 S2 (patch 36.26 / nopatch 27.01); poo128 26.85 LTt -> 45.25 G1 S3 (45.41 / 31.55);
  qkv128 19.68 LTt -> 34.24 G0 S3 (34.24 / 23.65); o128 10.72 cublas -> 18.37 G0 S1 (18.50 / 13.54).
  Readings: (1) the smem patch lists saved only ~1-4 us: gather + patch still cost 5-14 us -> the remaining cost is
  smem bank conflicts, not latency: the patch maps consecutive threads to consecutive tokens t of one row, so
  part[t * BM + row] (row stride BM = 64/128 floats) puts all 32 lanes on ONE bank (32-way) for both the read and the
  write; the accumulator -> part stores are 4-way. Fix: map consecutive threads to different patch rows (t slow, row
  fast), xe stored [token][slot] with an odd word stride. (2) even with no exceptions zg is 20-25% slower than cuBLAS
  (unp128 27.0 vs 22.4, qkv128 23.7 vs 19.7, o128 13.5 vs 10.7). (3) **no multicast variant (G4-G6) was timed at all**
  (absent from the lists, bad=0): they were filtered before the probe, most likely by the cluster co-residency check
  (cudaOccupancyMaxActiveClusters x CN x S < min(CTAs, 132) at 1 CTA/SM) -> the x-traffic hypothesis is untested.
  => zg parked for today (1 check left, reserved for stage B); next steps are local (bank conflicts, a debug print of
  rejected candidates) + ncu on the rental.

## zg v4 (05:25 UTC, local only; dev/r10/cand_r10_zg4.py md5 444a1f14, NOT launched)
- Patch without bank conflicts: lanes = different patch rows of one token; xe stored [token][slot] with a row stride of
  cap rounded up to 2 mod 4 halfwords (odd word stride) so both the gather (lanes = tokens) and the patch (lanes =
  slots) are conflict-free.
- Multicast variants no longer filtered by cluster co-residency (occ >= 1 only; timing decides) + a "ZG <shape> not
  timed:" diagnostics line (variant, S, stages, occupancy / CTAs) for anything still filtered.
- The same lab also A/B-tests lzk cluster sizes on the m <= 32 compressed entries (AB_LAB, paired, 4 alternating rounds):
  poo32 Z39 S1/2/3/4, unp32 Z39 S1/2/3, unp16 Z36 S1/2/3, poo16 Z5 S1/2/3, poo1 Z2 S1/2 + Z0 S2, poo8 Z0 S1/2 + Z2 S2.
  Budgets: zg sweep stops at 185 s, AB at 215 s since prepare start.
- Rental questions (ncu on the H200, zg G1 / G4 / G5 on unp128 vs cuBLAS nvjet): L2 -> SM throughput and lts__t_sectors
  per call; stall reasons of the consumer warps (mbarrier wait vs. wgmma vs. LDS); whether the multicast halves the L2
  reads; TMA / bulk-copy queue depth per SM.
- Local per-launch wall clock (dev/r10/zg_time_local.py, 5070 Ti, emulation path): CN 1 variants 0.05-0.18 ms; the CN 2
  (multicast) variants 450-2800 ms (exact results, no error flag) = one ~10-40 ms sleep per chunk: the waiters on
  barriers completed by REMOTE arrivals / multicast bytes slept for the default try_wait time limit instead of being
  woken. Fix (zg.py): mbarrier.try_wait.parity.acquire.cluster with an explicit 1 us suspend-time hint (CUTLASS passes
  a hint too). Re-timing queued (zg_time_local2.log); cand_r10_zg4.py rebuilt with it (md5 bb18139f).
- **test_zg --quick on zg v4 (conflict-free patch + new wait): ZG ALL OK** (dev/r10/test_zg4_quick.log; same coverage
  as v3: 104 GEMM configs, 6 identity sweeps incl. 3 multicast configs 0 non-bit-exact, adversarial, graph). The local
  multicast identity sweeps are still ~90-120 s, so the slowness is not the wait: most likely sm_120 runs TMA multicast
  (or remote mbarrier arrives) on a slow path (GeForce Blackwell; CUTLASS's sm_120 GEMMs are 1x1x1-cluster only). On the
  H200 the per-variant probe (> 5 ms -> skipped) keeps a slow path from eating the prepare budget.
- ~10:40 UTC (orchestrator): cand_r10_d.py (fallback fix) check cd6e4644f1784a9f 1.359x [1.338, 1.379], hash MATCH, prepare 86.5 s; Kimi delta review pending.
- 10:58 UTC (orchestrator): Sonnet (r10_c) + Kimi delta (r10_d) CLEAN -> cand_r10_d.py SUBMITTED d3d1b9aaa7cd4073 (check 1.359x, board 1.342).
- 11:02 UTC: scored d3d1b9aaa7cd4073 cand_r10_d.py 1.351x [1.331, 1.372] passed -> KEEP; bf16 rank 165.
