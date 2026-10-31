# Nathen Fernandes muse-bf16-proj v18 (MIT) vs stack10 — route audit (2026-10-31, Fable sub-agent, read-only)

Sources: `/home/yannic/okc_ext/muse-bf16-proj/submission.py` (N: = its line; CUDA strings are zlib blobs, expanded to
/tmp/nathen_exp/expanded.py with his tools/expand_source.py, E: = expanded line), `results/v18_shapes.csv` (his judge job
66d8b007, 1.5186x, 10-24; all his numbers CLAIMED/his), ours `problems/decode_layer/stack/stack10/cand_stack10.py` (S: = line),
our FT-1 nsys table `fable_scratch/tables.md` sec. B (MEASURED, in-layer exclusive us), alygg77 `RESULTS.md` (judge, bf16 board
1.5502x, A: = their us) + `docs/H200_MEASURED_FACTS.md` sec. 8 / `docs/NEGATIVE_RESULTS.md` bf16 sec. 4, decode sec. 10.
Caveat on every comparison: his/alygg77 numbers are standalone judge replays (cold L2, fixed overhead subtracted); ours are
in-layer kernel durations with PDL overlap credited. Gaps under ~0.3 us are inside that method difference (judge band bf16 1%).

## 1. His dispatch (final kernel_fn N:7189 -> run_v18 N:7166 -> run_bundle2 N:6493 -> run_bundle N:5707 -> candidate_v15..v8)

Kernel families. **SMG** = his small-m GEMV template (sm_gemv and renamed clones: v18d_native_gemv, v18s_gemv, smallm2_gemv,
smtrace_gemv, m32x_gemv, cpssm_gemv, qs_literal_owner5_decode5_gemv, wp_*_gemv): mma.sync m16n8k16 BF16->FP32, weights as the
A operand (16-row tiles RT), tokens as B (n8 tiles MT), WR row-warps x WK k-warps x KU 64-wide k-units per warp, grid
(N/rows, S) with S = cluster size = split-K factor; partials pushed into the leader CTA by `st.async.shared::cluster` +
mbarrier tx-count (E:88, E:425), fmt 1 = lossless "c12" 12-bit weights (low byte + 4-bit code -> 16-entry high-byte table per
tile, outliers in an escape list, E:41, E:153), fmt 0 = plain bf16; inst = (fmt,MT,RT,ST,RED,DIAG,NTMAX,CM,CN,CK,WR,WK,KU,S),
cfg = (WR,WK,KU,S). **WG** = his TMA + wgmma m64nNk16 kernels with x as the N operand and weights as the M=64 operand,
L2 hints (weights evict_first, x evict_last), epilogue via `stmatrix.trans` straight into the [m,n] BF16 output. **LT** =
pinned cuBLASLt algo 66 descriptor [algo, tile, splitK, red, swizzle, custom, stages, inner, cluster] (N:2255), BF16 out,
`-l:libcublasLt.so.13`, version-gated 130101. No PDL anywhere in his file (no griddepcontrol / programmatic attr in any blob).

| matrix | m | his route (name) | kernel / mechanism / key config | where | his us |
|---|---|---|---|---|---|
| qkv | 1 | v18 decodediet_qkv1 | SMG v18d, c12, inst (1,1,1,2,2,0,256) cfg (1,4,8,4): S=4 cluster split-K, 4 k-warps | N:7140,7151,6744 | 9.34 |
| qkv | 8 | bundle qkv8 owner5_decode5 | SMG, c12 pack decode=5, cfg (1,4,8,4), 1 CTA/row-tile | N:5697-5705,5728 | 9.69 |
| qkv | 16 | bundle2 qkv16 push_d9_cap6 | SMG m32x__q variant, cfg (1,4,8,4), occupancy-gated (>=144 clusters) | N:6465-6487,6498 | 10.25 |
| qkv | 32 | v10 m32x | SMG m32x_gemv (ldmatrix, red.global variants) | N:3758,3832,3741 | 12.16 |
| qkv | 128 | v14 qkvbig | WG qb_kernel cfg (NR 64,G 36,TM 128,S 3,ST 8,PIPE 539,RED 5): 36 row-groups x 3-CTA cluster split-K = 108 CTAs x 256 thr, DSMEM reduce | N:4617,4664; E:4088 | 13.99 |
| qkv | 256 | v9 lt | LT [66,124,1,0,0,0,35,0,2] layout 0 | N:2255,2658 | 17.09 |
| o | 1 | v12 smallm2_o1 | SMG inst (1,1,1,2,0,0,1024,..,4,8,2,1): 1024 thr, S=1, in-CTA reduce | N:2939,4189,4208 | 5.10 |
| o | 8 | v18 warps_finalist_o8 | SMG v18s inst (1,1,1,2,0,0,256,..,1,8,2,1) cfg (1,8,2,1) | N:7140-7148 | 5.50 |
| o | 16 | bundle o16 m16trace_early | SMG mt_wp0 cfg (2,4,4,1) variant next_early | N:5629,5680,5727 | 5.48 |
| o | 32 | bundle2 o32 direct | WG ol_projection clone, cfg (BN 32 tokens, BK 128, 8 stages, PIPE 1, packed w, hints) grid 128 | N:6489,6505,6439 | 5.81 |
| o | 128 | v8 olayer (65..224) | WG ol_projection (128,128,4,3,1,1): 128 CTAs (8192/64 rows) x 1 token tile | N:1595-1598,1633 | 6.89 |
| o | 256 | v10 m256tune | WG rl_early_projection (256,64,5,7,1,1,1): 128 CTAs, 5 stages | N:3763-3784; E:2593 | 8.98 |
| pooler | 1 | v18 p32_s1_o6 | SMG v18s inst (1,1,1,1,0,0,1024,0,4096,8192,2,16,8,1) cfg (2,16,8,1), S=1 | N:7140-7148 | 13.29 |
| pooler | 8 | v10 smallm2 | SMG inst (1,1,1,1,0,0,1024,..,2,16,8,1) | N:2939,2979,3832 | 13.61 |
| pooler | 16 | bundle pooler16 decodediet | SMG dd cpssm_gemv (cps family, buckets (2,)) | N:5353,5355,5712 | 13.98 |
| pooler | 32 | bundle2 pooler32 d9_cap2 | SMG r3_pool32 m32x (+ m32w WG twin, picked at prepare) | N:6129,6159,6503 | 16.13 |
| pooler | 128 | v9 lt | LT [66,15,1,0,0,4,35,0,2] layout 2 (w.t() packed) | N:2255,2658 | 20.49 |
| pooler | 256 | v9 lt | LT [66,18,1,0,0,0,35,0,2] layout 3 | N:2255,2658 | 24.19 |
| unpooler | 1 (n=1024) | v12 smtrace1 | SMG inst (1,1,1,2,2,0,256,1,1024,4096,1,8,2,4) cfg (1,8,2,4) S=4 | N:4144,4208 | 3.72 |
| unpooler | 8 (n=1024) | v13 smtrace8 | SMG inst (..,512,8,1024,4096,1,16,2,2) S=2 | N:4524,4558 | 4.28 |
| unpooler | 16 | bundle unpooler16 | SMG dd cpssm_gemv | N:5353,5712 | 13.74 |
| unpooler | 32 | bundle2 unpooler32 decodediet | WG m32w_gemm (TMA weights, c12, cfg (32,64,4,2,2,True,1) split 1, cluster gather ld.shared::cluster) | N:5218,6490,6507; E:1955 | 15.60 |
| unpooler | 128 | v9 lt | LT [66,18,1,0,0,3,35,0,5] layout 2 | N:2255,2658 | 19.37 |
| unpooler | 256 | v15 ltsearch_transposed | LT [66,20,1,0,0,4,35,0,2] layout 3 | N:4672,4690 | 23.32 |
| router | 1 | v8 run_router(-1) | rr_scalar_kernel: FP32 weights, scalar bf16x2 FMA GEMV, fp32 out | N:924-937; E:741 | 3.94 |
| router | 8, 16 | bundle routertail_local4 | routertail_small_kernel: mma.sync hi/lo packed, cluster S, grid 16*S x WK*32 | N:5427-5468,5725 | 4.34 / 4.23 |
| router | 32 | v8 run_router(0) | rr_kernel ROUTER_CONFIGS[0] (32,16,4,1,2,1): TMA + wgmma, cluster, hi/lo | N:905,938; E:676 | 5.04 |
| router | 128 / 256 | bundle routerwide | rwdl_128 / rwdl_256: TMA + wgmma, cluster S, hi+lo planes interleaved in one packed tensor | N:5377-5397,5716-5721 | 6.19 / 8.44 |

## 2. stack10: have / different / lacking (verified against S: lines)

| our regime | matrix | ours (kernel, S:) | vs his | note |
|---|---|---|---|---|
| T<=32 (PDL on, S:302) | qkv, o, pooler(+router fused bfpf at T<=16), unpooler, router | vjeux bfp `sk2<...>` swapped-operand skinny kernels, S:10443ff, picks S:324-332 | **different** (none of his 20 small-m routes) | alygg77 vs their own sk2 paths: his o m8 +0.379, pooler m8 +0.601, pooler m16 +0.468 won; unpooler m8, router m1, o m16 lost |
| T=128 | qkv | his qb_kernel cfg 0 (S:16650-16652, 16670; nsys 108x256) | **have** (same cfg) | ours 13.81 vs his 13.99 |
| T=128 | o | his ol_projection via run_olayer (S:16775) | **have** | ours 6.53 vs 6.89 |
| T=128 | pooler+router | fused N=4608 GEMM, gld_lt FP32-out LT [66,134,..] (S:16692) else torch.mm (nsys nvjet tss_80x64) | **different** (his: pooler LT [66,15] BF16 + rwdl_128 separately) | ours 24.45 vs his 20.49 + 6.19 = 26.68 |
| T=128 | unpooler | his LT [66,18,..,3,35,0,5] (S:16682 keeps (128,'unpooler')) | **have** (nominally) | ours 20.83 vs his 19.37, A: 19.07 -> see 3 |
| T=256 | qkv | his LT [66,124] (S:16682, 16770) | **have** (nominally) | ours 18.16 vs 17.09, A: 17.27 -> see 3 |
| T=256 | o | his rl_early_projection (S:16773) | **have** | ours 8.78 vs 8.98 |
| T=256 | pooler+router | fused, gld_lt [66,183,..] FP32 out (S:16692) | **different** | ours 30.93 vs his 24.19 + 8.44 = 32.63 |
| T=256 | unpooler | his LT [66,20] layout 3 (S:16682) | **have** (nominally) | ours 24.86 vs his 23.32, A: 23.20 -> see 3 |
| 65..256 non-scored | o 65..224 nearby cfgs, SGLang GEMM fallback (S:16758-16775) | have | | |
| any | router 128/256 standalone (rwdl), router 1..32 routes | — | **lacking** | not needed: our router rides in the fused pooler+router GEMM |

## 3. Where a port is plausibly worth >= 0.5 us per shape (ours MEASURED in-layer vs theirs CLAIMED judge)

| shape | matrix | ours | Nathen | alygg77 | gap us | decode % (gap x value) | verdict |
|---|---|---|---|---|---|---|---|
| d1 (m=1) | qkv | 9.82 (sk2<1,8,3,1,4,2>, 96x288) | 9.34 (v18d c12 S=4) | **8.83** (their `cgemv` c12 codec scalar GEMV family, e.g. <2 rows,256 thr,K 8192> = N/2 CTAs x 288 thr at A:2456; the m=1 qkv config is picked from `_IV_CG` variants at prepare, A:4354-4364, 4449-4470; Apache-2.0) | 0.48 / 0.99 | 0.11% / 0.23% (d1s 0.172 + d1f 0.060 per us) | the one real small-m lead; alygg77's cgemv beats his route too. Both standalone numbers; needs an in-layer A/B with PDL (their kernel has no PDL hooks) |
| v16 (m=128) | unpooler | 20.83 (nvjet tst_128x64_64x8_1x2_h_b) | 19.37 (same LT plan) | 19.07 | 1.46 / 1.76 | 0.09% / 0.11% (v16s 0.045 + v16f 0.016) | nominally the same route: verify on the judge build which kernel runs (LT plan restored vs torch.mm fallback: deadline NP2_V18_S 150 s S:13558, self-check S:13594, version gate 130101) |
| v32 (m=256) | unpooler | 24.86 (nvjet tst_128x128_64x6_1x1_v_) | 23.32 (same LT) | 23.20 | 1.54 / 1.66 | 0.07% / 0.075% | same check as above |
| v32 (m=256) | qkv | 18.16 (nvjet tst_72x64_64x12_1x1_v_b) | 17.09 (same LT [66,124]) | 17.27 | 1.07 / 0.89 | 0.05% / 0.04% | same check; alygg77 sec. 8: this nvjet is L2-transfer-bound (66 B/clk/SM), their 128x256 split-K-7 attempt lost 3.3-4.6 us |
| d16 / d32 | qkv | 10.26 / 11.31 | 10.25 / 12.16 | 9.65 / 10.78 | 0 / 0 (N), 0.61 / 0.53 (A) | 0.07% / 0.045% (A only) | not Nathen: alygg77's tuned sk2 token-row variants (qkv16t_r200, qkv32_r208, A:3078-3087) |
| all T<=32 | o, pooler(+router), unpooler, router | ours <= both at every m except qkv m1 and un m1 (3.87 vs 3.72 / 3.58, 0.15-0.29 us) | | | | | no port: our fused pooler+router (16.96 at d1) already beats his pooler + router sum (17.23) and alygg77's (17.05) |
| v16 / v32 | pooler+router (idea, SPECULATIVE) | 24.45 / 30.93 fused, floor 18.19 / 18.46 | pooler alone 20.49 / 24.19 | 19.94 / 24.36 | — | up to ~2 us (v16) / ~4 us (v32) IF a router kernel ran in <= 2.5 us | the router's 512 hi/lo rows cost us 4.0 / 6.7 us inside the fused GEMM vs a 1.75 us bandwidth floor; his rwdl router (6.19 / 8.44) is too slow to realise it, so this is a new-kernel idea, not a port |

Not worth porting (measured): his o m8 (5.50) / o m16 (5.48) / o m32 (5.81) vs ours 5.28 / 4.03 / 4.74; his pooler m8/16/32 vs our
fused 17.31 / 18.19 and separate 14.40; his unpooler m8 4.28 vs 3.58, m16 13.74 vs 13.60, m32 15.60 vs 13.60; router m32 5.04 vs 4.85.
alygg77 decode sec. 10: appending his T=128 QKV block to the decode layer lost 0.09-0.16% on the board (d32f +1.8 us, d16 +0.2-0.7)
although v16 gained 0.3-1.5 us — a module-size/layout effect they did not pin down; stack10 already carries that block (S:16560ff).

## 4. Kernel gluing / launch-merging techniques in his file (all within one GEMM call; no cross-op fusion, no PDL)

| technique | what it saves | where |
|---|---|---|
| In-cluster split-K: partials `st.async.shared::cluster` into the leader CTA's smem with mbarrier tx-count; leader sums and stores | no reduce kernel, no fp32 global partials, no semaphore | SMG E:88,94,425; qb_kernel RED modes E:4088+16..196; m32w gather `ld.shared::cluster` E:1955+102-119; rr/rwdl/routertail |
| Lossless c12 / hl / hlc weight codecs decoded in the load path (table + escape list, `mad.lo` unpack) | 25% fewer weight bytes at small m, no decode pass | E:41,123-153,332; packers N:104-178 |
| hi + lo router planes interleaved in one packed tensor, one x pass, fp32 sum in registers | one kernel for the FP32-router rule instead of two GEMMs + add | rw__prepare N:5386; rt__pack N:5427; cg hi/lo stack |
| Swapped-operand wgmma (weights = M=64 operand) + `stmatrix.trans` epilogue writing BF16 [m,n] directly | no transpose / convert kernel; 128 CTAs at any m <= 256 | ol_projection E:1227+17,97; rl E:2593+100; qb E:4088+182 |
| Ragged 2304/36 row groups zero-filled in smem (LR < NR) instead of padded weight copies | no extra weight bytes / copy | qb_kernel E:4088+41-46; qbig_pack N:4592 |
| L2 policies: weights evict_first, activations evict_last on TMA and ld.global | x stays L2-resident across the 108-128 CTAs | E:767+46, ol E:1227+28, m32w E:1954+13 |
| Prepare: 4-thread build pool, per-route onehot + random self-verify, occupancy / regs queries (query 1/2) gating each route | robustness, 54 s cold prepare | N:6531-6592, 6465-6487, 488 (E) |
| cuBLASLt: offline-pinned algo descriptors restored + `cublasLtMatmulAlgoCheck`, NUMERICAL_IMPL_FLAGS filter (no TF32) | deterministic kernel choice, no heuristic drift | E:1875+127-160; N:2343-2363 |
