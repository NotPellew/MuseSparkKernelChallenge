# muse_bf16_proj: how the leaders get 1.45–1.51×, and what to test on the H200 (2026-10-24, ~06:00 UTC)

## Summary (10 lines)
1. The board moved: leader **1.508×** (accountforgoofystuff, 03:01 UTC), 1.502× (NathenFernandes, 05:22), then a cluster of ~12 teams at 1.40–1.45×. The 1.447× entry is 4th now. Ours: r2g check 1.270× (board 1.192×). To reach 1.508×, every load needs **15.8% less time** (×0.842). [verified: okc leaderboard]
2. Our no-compression floor model (2.3 µs + bytes/4.3 TB/s, FLOPs/790 TF) on all 30 shapes gives **1.417×**. The ~1.40–1.45× cluster fits "no compression, close to the floor everywhere" (our MIX3 = 1.428×). [arithmetic below]
3. **Without compression, 1.508× needs every shape at once at ≤ 1.6 µs fixed + 4.3 TB/s, or ≤ 1.8 µs + 4.4 TB/s, or 2.0 µs + 4.55 TB/s** (850 TF on m=256). That is beyond our best single-kernel numbers on the judge (lsk: 1.9 µs fixed, but only 4.15 TB/s marginal). Possible, not likely.
4. **With lossless 12-bit weights on m ≤ 32 (BF16 + router hi/lo), 1.514× comes from m ≤ 32 at our 2.3/4.3 floor alone, with m ≥ 128 left at today's times.** That nearly matches the leader. A realistic mix gives 1.48×: compression at 75% efficiency on m ≤ 32, plus a better m ≥ 128 GEMM, plus a better router. Compression is the cheapest explanation for 1.50×, and the rules allow it.
5. Nothing on the board needs rule-bending to explain it (separate section lists what could inflate scores; none pursued).
6. Rank 1 – **H1 lossless 12-bit planes inside lsk** (our register-direct split-K kernel, which already wins m ≤ 16): pooler m1 18.1 → ~15.0 µs, qkv m1 11.5 → ~9.8. Worth +5% (m ≤ 8 only) to +11–16% (all m ≤ 32). Decode is already verified free on the H200.
7. Rank 2 – **H2 Hopper wgmma swap-AB GEMM with cluster split-K / stream-K for qkv/pooler at m 128/256.** cuBLAS runs at 2.2–2.9 TB/s and pays a 3.0 µs splitKreduce kernel at pooler128. Worth +3.5–4.6%.
8. Rank 3 – **H3 router m ≥ 16: one fused hi+lo kernel, no fill node, deterministic split-K reduce** (+2.3%). Rank 4 – **H5 more bytes in flight (TMA bulk ring)** to lift 4.15 → 4.45 TB/s (+4.7% upper bound; a cheap microbenchmark decides it). Rank 5 – **H4 split-K tails at m ≤ 32** (+3.9% upper bound).
9. H200 session order (~75 min): T5 bandwidth microbenchmark (10 min), T1 compressed lsk (25), T3 router fused (15), T2 CUTLASS stream-K at m128/256 (20), T4 m=32 tails (5, rides on T1). Every confirm/refute threshold is below.
10. One-day build: lsk + 12-bit planes for m ≤ 8 (lsk shapes) and router m ≥ 128 one-kernel hi+lo → projected **~1.35×**. Extending compression to m=16/32 (needs an x-in-smem variant) → ~1.41–1.47×.

Labels: **[V]** = verified (judge or H200 measurement, or arithmetic on verified numbers); **[I]** = inferred (model, analogy, public claims we have not reproduced).

---

## 1. Reverse-engineering the score

### 1.1 Formula and our loads [V]
score = (Π over 6 loads of T_sglang,l / T_ours,l)^(1/6). Each load is the sum of its 5 shapes at one m. All weights are 62, so they cancel inside a load. Source: per-shape judge times of r2g, `dev/r2/profiles/cand_r2g.90e5719608d64036.txt`. Calculator: a throwaway CPU script; it does the same thing as `dev/bottlenecks.py` with more scenarios.

| load | SGLang Σ µs | r2g Σ µs | r2g speedup | Σ needed for 1.508× (uniform ×0.842) |
|---|---|---|---|---|
| decode 1 (m1) | 60.10 | 45.52 | 1.320 | 38.3 |
| decode 16 | 75.42 | 60.81 | 1.240 | 51.2 |
| decode 32 | 77.22 | 63.16 | 1.223 | 53.2 |
| verify 1 (m8) | 75.64 | 45.37 | 1.667 | 38.2 |
| verify 16 (m128) | 86.03 | 74.71 | 1.152 | 62.9 |
| verify 32 (m256) | 102.40 | 93.82 | 1.091 | 79.0 |
| geo-mean | | | **1.270** | 1.508 needs ×0.842; 1.447 needs ×0.878 |

v1 is already high because SGLang's FP32 F.linear router at m=8 takes 26.4 µs. The weakest loads are v32 (1.09) and v16 (1.15), then d32/d16.

### 1.2 Floor model calibration
- `dev/bottlenecks.py`: t = 2.3 µs + bytes/4.3 TB/s, or + FLOPs/790 TF (80% of 989), whichever is larger. [V as a model; constants from our split-free kernels]
- A two-point fit on the same lsk template (`lsk_kernel<1,1,2,false,2>`) at m1: o (16.8 MB, 5.97 µs) and pooler (67.1 MB, 18.08 µs) gives **fixed 1.93 µs + 4.15 TB/s marginal** [I, 2 points, same run]. Today's best kernels therefore have low fixed cost but only 4.15 TB/s marginal. qkv1 sits +0.46 µs above that line and unp-1024/router m1 sit +1.0 µs above it: that is the split-K / cluster tail.
- H200 lab: one-shot best read 4.46 TB/s; the size ramp (grid 264, cold) fits ~1.6–1.8 µs + ~4.2 TB/s; ≥ 32 KB in flight per SM is needed for 4.2–4.4 TB/s (`dev/h200_lab/RESULTS.md`, ab35bbb3). [V]
- Caveat [V]: the profile's kernel GPU times do not map onto judge times by a constant. Judge minus profile is +2.6 µs on qkv1 (8.9 vs 11.49), +0.5 on pooler1, ~0 on o1, +1.3 on unp1. Always reason from judge times.

### 1.3 Scenarios (each shape = min(r2g, scenario time); compression = 12.007 b/w BF16, 24 b/w router hi+lo)

| scenario | geo | d1 | d16 | d32 | v1 | v16 | v32 |
|---|---|---|---|---|---|---|---|
| r2g today | 1.270 | 1.320 | 1.240 | 1.223 | 1.667 | 1.152 | 1.091 |
| **A** no compression, all 30 shapes at floor 2.3/4.3/790 | **1.417** | 1.382 | 1.316 | 1.328 | 1.738 | 1.422 | 1.354 |
| A2 no compression, aggressive floor 1.8/4.5/850 | 1.542 | 1.511 | 1.418 | 1.442 | 1.895 | 1.541 | 1.491 |
| I2 no compression, 1.9/4.45/850 everywhere | 1.515 | 1.479 | 1.392 | 1.415 | 1.855 | 1.513 | 1.479 |
| MIX3 no compression, realistic: m≥128 qkv/poo better GEMM (12.5/20/16/25.5 µs) + router at floor + m≤32 at floor + 4.45 TB/s | 1.428 | 1.429 | 1.372 | 1.355 | 1.810 | 1.378 | 1.282 |
| **C** compression m≤32 at 2.3/4.3 floor, m≥128 as today | **1.514** | 1.685 | 1.630 | 1.655 | 2.112 | 1.152 | 1.091 |
| C5 compression m≤32 at today's efficiency (t − 0.25·(t − 2.3)) | 1.468 | 1.624 | 1.556 | 1.537 | 2.050 | 1.152 | 1.091 |
| H1c compression m≤32 at 75% of the theoretical saving (czk's measured ratio) | 1.411 | 1.535 | 1.463 | 1.444 | 1.939 | 1.152 | 1.091 |
| MIX2 = H1c + better m≥128 GEMM + router at floor | **1.483** | 1.535 | 1.463 | 1.444 | 1.939 | 1.347 | 1.258 |
| N compression m≤32 with a decode tax (2.6 µs/4.1 TB/s) + m≥128 at floor | 1.552 | 1.567 | 1.524 | 1.548 | 1.965 | 1.422 | 1.354 |
| C2 compression m≤32 + m≥128 at plain floor | 1.626 | | | | | | |

Per-shape targets (µs) for the three key scenarios. A = no compression at floor; I2 = no compression, aggressive; C = compression m≤32:

| shape | r2g | A | I2 | C |
|---|---|---|---|---|
| qkv m1 / m8 / m16 / m32 | 11.49 / 11.38 / 13.01 / 13.37 | 11.08 / 11.12 / 11.16 / 11.23 | 10.39 / 10.42 / 10.46 / 10.53 | 8.89 / 8.92 / 8.96 / 9.04 |
| o m1 / m8 / m16 / m32 | 5.97 / 5.94 / 5.87 / 6.34 | 5.97 / 5.94 / 5.87 / 6.34 | 5.67 / 5.70 / 5.74 / 5.80 | 5.23 / 5.26 / 5.29 / 5.36 |
| pooler m1 / m8 / m16 / m32 | 18.08 / 17.91 / 18.11 / 19.05 | 17.91 / 17.91 / 18.00 / 18.09 | 16.99 / 17.02 / 17.07 / 17.16 | 14.01 / 14.05 / 14.10 / 14.19 |
| unpooler m1 / m8 (1024 rows) | 4.92 / 5.04 | 4.25 / 4.27 | 3.79 / 3.80 | 3.77 / 3.78 |
| unpooler m16 / m32 | 17.98 / 18.49 | 17.98 / 18.09 | 17.07 / 17.16 | 14.10 / 14.19 |
| router m1 / m8 / m16 / m32 | 5.06 / 5.10 / 5.84 / 5.91 | 4.25 / 4.28 / 4.32 / 4.38 | 3.79 / 3.82 / 3.85 / 3.91 | 3.77 / 3.80 / 3.83 / 3.89 |
| qkv m128 / m256 | 16.95 / 20.13 | 11.70 / 14.53 | 10.99 / 13.27 | as r2g |
| o m128 / m256 | 7.32 / 9.74 | 6.75 / 7.74 | 6.20 / 6.95 | as r2g |
| pooler m128 / m256 | 23.19 / 30.02 | 18.64 / 24.05 | 17.69 / 22.11 | as r2g |
| unpooler m128 / m256 | 19.28 / 24.87 | 18.64 / 24.05 | 17.69 / 22.11 | as r2g |
| router m128 / m256 | 7.97 / 9.06 | 4.77 / 5.29 | 4.29 / 4.79 | as r2g |

Grid: uniform floor constants (no compression, all shapes) needed for a given geo-mean [V arithmetic]:

| fixed \ BW (790 TF) | 4.3 | 4.4 | 4.5 | 4.6 | 4.8 |
|---|---|---|---|---|---|
| 1.6 µs | **1.509** | 1.533 | 1.557 | 1.581 | 1.628 |
| 1.8 µs | 1.480 | **1.503** | 1.526 | 1.549 | 1.594 |
| 2.0 µs | 1.452 | 1.474 | **1.497** | 1.519 | 1.562 |
| 2.3 µs | 1.417 | 1.436 | **1.456** | 1.476 | 1.516 |
(850 TF adds ~+0.015.)

### 1.4 Is 1.447×/1.508× reachable without lossless compression?
- **1.447×: yes, plausibly.** It needs (2.3 µs, 4.5 TB/s) or (2.0, 4.3) on every shape, i.e. A plus ~2%. That means m ≥ 128 near the floor (beating cuBLAS by 4–6 µs on qkv/pooler) and every split-K tail gone. The 1.40–1.45 cluster on the board fits this. [I]
- **1.508×: only with every shape at ≤ 1.8 µs + ≥ 4.4 TB/s, including m=256 near 790–850 TF and the 8 MB router/unpooler-slice shapes at ~3.8 µs.** Our best kernels sit at 1.9 µs + 4.15 TB/s marginal (m ≤ 16) and at 2.3–2.9 TB/s (cuBLAS, m ≥ 128). The lab has never seen > 4.46 TB/s on a read. So it is not impossible, but it would take a near-perfect kernel on all 30 shapes. **Compression explains it with far less**: C gives 1.514 at our current floor, with nothing done at m ≥ 128. [I]
- Supporting hint [V]: the two 1.50+ entries appeared within the last 3 h (03:01 and 05:22 UTC) and sit ~4% above a tight cluster. That looks like one discrete technique, not a slow accumulation of tuning. [I]

---

## 2. Technique hypotheses

Effects in judge µs; geo = projected score from r2g with only that change.

### H1. Lossless 12-bit BF16 weights decoded in-kernel (format B), inside lsk; m ≤ 32
- **Mechanism.** Store each BF16 weight as an 8-bit plane (exponent LSB + 7 mantissa bits) plus a 4-bit plane (sign + 3 exponent bits relative to a per-matrix window). Exponents outside the 16-wide window go to an exception list (0.010–0.014% of weights), patched exactly in the epilogue: acc += x·(−Wa) + x·W. That is 12.007–12.009 b/w, so W bytes ×0.75. Decode is 6 int ops per 4 weights into mma.m16n8k16 A fragments. The planes are already in the same fragment order lsk uses: lane L = 4g+t holds rows {16T+g, 16T+g+8} × 8 columns, so one 16-B s-plane LDG plus one 8-B c-plane LDG replaces two uint4 W LDGs.
- **Expected** (t − f·0.25·(t − 2.3); f = 1 means the full byte saving at today's efficiency, f = 0.75 is czk's measured ratio): pooler m1 18.08 → 14.1 (f=1) / 15.1 (f=0.75), qkv m1 11.49 → 9.2 / 9.8, o m1 5.97 → 5.05 / 5.3, unp-1024 m1 4.92 → 4.3 / 4.4, router m1 (24-bit hi+lo) 5.06 → 4.4 / 4.5. At 75% of the theoretical saving: m ≤ 8 only gives **1.335** (H1a); m ≤ 16 gives 1.373; m ≤ 32 gives 1.411 (H1c), or 1.468 at 100% (C5).
- **Evidence.**
  - [V] On the judge H200, czk decode is free: decode-only 3.88 TB/s of planes vs 4.01 raw. Exact decode is +0.1–0.4 µs over a 2-prmt pseudo-decode, and the patch costs +0.1–0.5 µs.
  - [V] Compressed vs plain at the same czk config saves 0.4–3.7 µs: pooler m1 22.85 vs 25.84 event-µs ≈ 77% of the theoretical 3.9 µs (cz_check3/4).
  - [V] Bit-exact decode on the H200 for all 4 layers and all 65536 bit patterns; probe rows exact; GEMM error equal to plain BF16 (1.6–1.7e-3).
  - [V] czk lost only because of its kernel structure (plain-BF16 czk is 2.7–11 µs slower than the incumbent). lsk is the structure that wins (A: qkv1 −1.7, pooler1 −2.0 µs vs Triton). **Nobody has yet put the planes into lsk.**
  - Public, fixed-length lossless formats fused into GEMM: ZipServ, TCA-TBE (arXiv 2603.17435, up to 2.21× kernel speedup vs cuBLAS, ~30% smaller) [I, abstract only]. Huffman-exponent DFloat11 (https://github.com/LeanModels/DFloat11, arXiv 2504.11651) is variable-length, reportedly ~2× slower at batch 1, so not the right model for decode GEMV. [I]
  - Entropy bound 10.46 b/w (`dev/compress/NOTES.md`).
- **m = 16/32.** lsk loses at m=32 because x traffic is 2× W per warp (16 W rows per warp). Compression there needs x staged once per CTA in smem (cp.async/TMA, shared by 8 warps covering 8 × 16 rows of one K slice). Alternatively, use wgmma with A = decoded W from registers and B = x from smem (swap-AB, n=16/32), as Machete does for mixed-input GEMM on Hopper (https://developers.redhat.com/articles/2024/10/14/introducing-machete-mixed-input-gemm-kernel). [I]
- **Rules.**
  - Explicitly allowed: "compress them losslessly if you like … BF16 weights stay BF16, or smaller, losslessly. Dequantizing inside your kernels is fine."
  - Needs a prepare()-time guard. If exceptions exceed 1e-3 or any weight is non-finite, fall back to plain BF16 (a Python constant, graph-safe). The held-out reruns use new weights from the same normal generator, so we expect the same exception rates. [I]
  - Router: hi/lo is the allowed exception; compressing hi and lo losslessly keeps hi+lo bit-identical. Probably fine, but it is an interpretation. The router adds only ~+0.8% (C 1.514 vs K 1.502), so do BF16 layers first.
  - Upstreamable: real LLM weights have similar exponent concentration (DFloat11/ZipServ), but exception rates on real checkpoints are untested. [I]

### H2. m ≥ 128 qkv/pooler: Hopper wgmma swap-AB, cluster split-K (DSMEM reduce) or stream-K, TMA multicast of x
- **Mechanism.**
  - [V] cuBLAS picks poor tiles for K=8192 with small N:
    - qkv128: nvjet 48x64, 16.3 µs ≈ 2.5 TB/s.
    - pooler128: 128x64 splitK plus a separate `splitKreduce_kernel` of 3.0 µs (20.5 + 3.0).
    - qkv256: 96x64, 19.5 µs.
    - pooler256: 128x64 with no split, 128 CTAs, 29.4 µs ≈ 585 TF.
  - Swap-AB puts the W rows on wgmma M (64 per warpgroup, 128 per CTA) and all 128/256 tokens on N in one tile, so W is read exactly once from DRAM.
  - qkv: 2304/128 = 18 row tiles × split-K 7 = 126 CTAs. A cluster of 7–8 along K reduces over DSMEM: no partial traffic, no reduce kernel. x is multicast via TMA to the cluster's CTAs that share a K range.
  - pooler256 is compute-bound: 32 row tiles × split-K 4 = 128 CTAs × 134 MFLOP ≈ 17.9 µs at peak, ~21–22 µs at 80–85%.
- **Expected.** qkv128 16.95 → ~12.5 (−4.5), pooler128 23.19 → ~20 (−3.2), qkv256 20.13 → ~16 (−4), pooler256 30.02 → ~25.5 (−4.5). Realistic H2b = **1.314** (+3.5%); at floor 1.329 (+4.6%). o/unpooler m ≥ 128 are near cuBLAS-optimal (gaps 0.6–2.0 µs). o256 (−2 µs) is a stretch target.
- **Evidence.** [V] Our Triton TMA (tl.dot → wgmma) lost to cuBLAS everywhere at m ≥ 128, as did deep_gemm, cuDNN and the cuBLASLt algo lists. These are library or compiler-pipeline limits, not floor limits. lsk with more CTA rows is 2–4× slower. [I] Stream-K: Osama et al., arXiv 2301.03598; CUTLASS SM90 `StreamKScheduler` / split-K tile schedulers for the warp-specialized cooperative kernel (https://github.com/NVIDIA/cutlass, examples 48/49 + `include/cutlass/gemm/kernel/sm90_tile_scheduler_stream_k.hpp`). CuTe DSL 4.8 is installed on the judge. [V, lab env]
- **Rules.** Plain BF16 math, FP32 accumulation, BF16 out: fine. Check the split-K reduction order against PREC_GUARD (vs F.linear at the bucket's m).

### H3. Router m ≥ 16: one kernel, hi+lo fused, no fill node, deterministic split-K
- **Mechanism.**
  - [V] Today at m ≥ 32, one GEMM kernel plus a zero-fill elementwise kernel (0.7–0.9 µs) plus FP32 atomics. m128 is `_skinny` 5.5 + fill 0.9; m256 is TMA 6.7 + fill 0.8.
  - Fuse hi and lo as K' = 2K: in prepare(), interleave hi/lo per k-block so one loop issues two MMAs into one FP32 accumulator (lsk HILO already does this at m ≤ 32).
  - Partials either go over DSMEM in a cluster of 8–16 along K, or use sk MODE 0: slots plus a last-arriver fixed-order reduce. MODE 0 beat the classic split-K at qkv32 by 1 µs; MODE 1 (self-resetting atomics) lost. MODE 0 has not been timed on the router at m ≥ 64. [V]
- **Expected.** m128 7.97 → ~5.3 (−2.7), m256 9.06 → ~5.8 (−3.3), m16/m32 5.84/5.91 → ~4.5 (−1.4). Router m ≥ 16 at floor gives **1.299** (+2.3%). Router everywhere at floor gives 1.307.
- **Evidence.** [V] Each extra graph node costs ~0.96 µs (lab g1); SGLang hi+lo is two cuBLAS GEMMs. [I] Probe rows: x·hi + x·lo summed in FP32 is the same arithmetic as SGLang's.
- **Rules.** Hi+lo BF16 with FP32 accumulation is explicitly allowed at any m.

### H4. m ≤ 32 split-K / cluster tails (no compression)
- **Mechanism.** Remove the ~1–2 µs above the lsk line on qkv16 (gap 1.85), qkv32 (2.14), pooler32 (0.96), unp-1024 m1/m8 (0.7–0.8) and router m ≤ 32 (0.8–1.5). Options:
  - stream-K with exactly 132 (or 264) CTAs and even k-ranges across tile boundaries (qkv 2304 rows = 144 tiles of 16, which divides badly into 132);
  - a smaller DSMEM reduce: reduce-scatter across cluster ranks instead of everything to rank 0;
  - x through smem at m=32 (see H1).
- **Expected.** Everything at m ≤ 32 at the 2.3/4.3 floor gives **1.319** (+3.9%); realistic about half of that.
- **Evidence.** [V] lsk cluster entries sit +1.0 µs above the lsk fit (unp1, router1); A's coldW diag says the fixed cost is per-kernel latency and structure. tinygemm2 (TMA + mma.sync, TILE_N=8, 16 stages, 384 threads; https://docs.flashinfer.ai/generated/flashinfer.gemm.tinygemm_bf16.html) wins unp-1024 m1/m8 by ~1.2 µs over Triton, but lsk already beats it.
- **Rules.** Fine.

### H5. More bytes in flight: lift marginal DRAM bandwidth from ~4.15 toward 4.45 TB/s
- **Mechanism.** By Little's law, 4.4 TB/s × ~1 µs loaded latency ≈ 4.4 MB in flight ≈ 33 KB per SM. lsk keeps D=2 chunks of LDG.128 per lane in registers, i.e. a few KB per warp. A TMA 1-D bulk-copy (cp.async.bulk) ring of 64–128 KB per SM gives deep memory-level parallelism with no register cost. mma then reads the fragments from smem with LDS.128, still fragment-ordered, so no ldmatrix shuffle.
- **Expected.** If 4.45 is reachable: pooler/unpooler 67 MB −1.1 µs, qkv 38 MB −0.6, o/router/unp-slice −0.1–0.3. On r2g alone **1.330** (+4.7%, upper bound; it stacks with H1 at a smaller absolute gain).
- **Evidence.** [V] Lab: ≥ 264 CTAs or ≥ 32 KB in flight per SM is needed for 4.2–4.4 TB/s; one-shot best 4.46 TB/s. [I] The lsk two-point fit gives 4.15 TB/s marginal. Contra [V]: czk's cp.async ring (mode 5) was slower than its register prefetch, and L2 prefetch knobs hurt in the MoE track. Hence a microbenchmark first.
- **Rules.** Fine. All in-call data movement, cold L2 respected.

### H6. Fixed cost: smaller SASS, fewer nodes, PDL
- [V] 8 KB SASS costs ~0, 32 KB ~+2 µs, 128 KB ~+31 µs cold. lsk is 10–20 KB. Shrinking it to < 8 KB could save ~0.3–1 µs on 10–20 KB kernels [I].
- [V] PDL only helps graphs with ≥ 2 kernels (router fill + GEMM: ~0.3 µs); H3 removes the fill anyway.
- Everything −0.4 µs gives 1.314 (+3.5%) as an upper bound. Plausibility is low beyond ~0.2 µs/shape, since o already sits at 1.9 µs fixed.

### H7. Legal L2 behaviour within one call
- evict_first / no_allocate on the W stream (lsk already uses L1::no_allocate plus a cache-hint policy), so x tiles and split-K partials stay in L2. For m ≥ 128 swap-AB, x (2–4 MB) is re-read from L2 by every row tile: the TMA multicast in H2 is the real fix. Expected ±0.5%. Low priority.

### H8. Denser formats (11-bit / Huffman)
- An 11-bit code with 3-bit exponents puts ~1.2% of weights outside an 8-wide window [I, normal-distribution estimate]. At 64 b per exception that is +0.8 b/w plus the patch time, so no net gain over 12 bits. Huffman (DFloat11) is variable-length with sequential decode, too slow at batch 1. Scenario L (11-bit at floor) would be 1.531 vs 1.514 for 12-bit. Not worth it.

---

## 3. Rule-bending explanations (NOT pursued; listed so we can recognise them, and because the final review reruns entries)
The leader's score does **not** require any of these: H1 alone explains it legitimately. For the record, these could inflate a score; all are excluded by TASK.md/AGENTS.md:
1. **Keeping weights L2-resident across replays** (persisting L2 access-policy windows / set-aside L2, so the judge's flush read does not evict them). This defeats "every timed replay starts with a cold L2", i.e. it exploits the timing harness. o/router/unp-slice/qkv (8–38 MB) would read at warm-L2 speed (~6.4 TB/s measured at 32 MB).
2. **A persistent resident kernel holding weights in smem/registers across calls** (132 × (227 KB + 256 KB) ≈ 64 MB on-chip). That is work outside the timed calls, and it would also perturb the SGLang side.
3. **"Lossless" in name only**: a 12-bit format that drops the exception list (tiny weights flushed to the window floor or zero). It probably passes 1% / probe 0.1%, but the precision rule forbids it. It buys only the 0.1–0.5 µs patch cost anyway.
4. **Process-global state that changes SGLang's speed** (library math-mode / workspace / handle settings set in prepare() that the baseline's cuBLAS call also reads), or async work that escapes the captured graph. Both are harness gaming.
5. Lower precision (FP8 weights, TF32 or BF16-only router): fails tolerance or probes, or is forbidden outright.

---

## 4. Ranking (plausibility × gain)

| rank | hypothesis | gain (geo, from 1.270) | plausibility that leaders use it / that it works for us | cost |
|---|---|---|---|---|
| 1 | H1 12-bit planes in lsk (m ≤ 8 first, then m ≤ 32) | +5% (m ≤ 8) … +11–16% (m ≤ 32) | high / high (decode verified free, lsk verified fast) | 1 day for m ≤ 8; +1–2 days for m16/32 |
| 2 | H2 wgmma swap-AB + cluster split-K / stream-K, qkv/pooler m128/256 | +3.5–4.6% | high that leaders beat cuBLAS here / medium for us (CUTLASS work) | 1–3 days |
| 3 | H3 router m ≥ 16 fused hi+lo, no fill, deterministic split-K | +2.3% | high / high | 0.5–1 day |
| 4 | H5 bytes-in-flight → 4.45 TB/s | 0 … +4.7% | unknown; decided by a 10-min microbenchmark | 1 day if confirmed |
| 5 | H4 m ≤ 32 split-K tails | +1.5–3.9% | medium / medium (already squeezed) | 1 day |
| 6 | H6 SASS < 8 KB / PDL | +0.5–1.5% | low | 0.5 day |
| 7 | H7 L2 hints | ±0.5% | low | small |
| 8 | H8 11-bit / Huffman | ≤ +1% | low | large |

Combined, realistic: H1 (m ≤ 32 @ 75%) + H2b + H3 = **1.483** (MIX2). Adding H5 if confirmed → ~1.51–1.53.

---

## 5. Top-5 H200 tests (short session, ~75 min of GPU time)
General: time CUDA-graph replays with a > 60 MB cold-L2 flush before each replay. Pair each candidate against the incumbent and cuBLAS in the same process, ≥ 20 reps, median of paired ratios, empty graph measured and subtracted, as the judge does (the `h200/` judge_replica tooling already does this). Prepare and build locally on the 5070 Ti (sm_120 runs mma.sync/clusters; lsk runs there per the Kimi pre-submit review); the rental only times. Do not rely on okc checks: the queue is ~1 slot / 12 min team-wide.

### T5 (run first, 10 min) – bandwidth ceiling vs bytes in flight (decides H5 and the "no-compression 1.5×" question)
- **Build.** A read-only stream kernel, sum-reduced into one tiny output so it can't be dead-code-eliminated, in 4 load modes: (a) LDG.128 to registers with D = 1/2/4/8 outstanding per lane; (b) cp.async 16 B ring 16/32/64 KB per CTA; (c) cp.async.bulk 1-D (TMA) ring 32/64/128 KB per SM with an mbarrier; (d) lsk itself at D=2/4 (plain BF16). Sizes 8.4 / 16.8 / 37.7 / 67.1 MB (our weight sizes), grids 132 / 264 / 528.
- **Measure.** Judge-style graph µs minus empty graph; fit fixed + bytes/BW per mode.
- **Confirm.** Some mode reaches ≥ 4.40 TB/s marginal with intercept ≤ 2.0 µs at 37–67 MB. Then H5 is real: build an lsk variant fed by a bulk-copy ring, and no-compression 1.45–1.5× becomes possible.
- **Refute.** Every mode ≤ 4.25 TB/s marginal. Then the leaders' 1.5× is almost certainly compression; put everything into H1.

### T1 (25 min) – lsk + 12-bit planes, m ≤ 8 (and m16 where lsk is the incumbent)
- **Build (before the session, locally).** Template lsk on a `COMP` flag.
  - W input becomes the s-plane (uint4 = 16 weights' low bytes) plus the c-plane (uint2 nibbles) in czk format-B fragment order (dev/compress/czk.cu has the packer and the 6-op decoder).
  - Decode to two uint4 A fragments per pair of chunks.
  - Exception CSR per (row tile, K split), patched after the in-CTA K reduction and before the DSMEM reduce.
  - Keep the plain-BF16 path for the guard fallback.
  - Local gate: bit-exact decode, 9 judge tests, probe rows, compute-sanitizer.
- **Shapes.** pooler m1/m8/m16, qkv m1/m8/m16, o m1, unp-1024 m1/m8; router m1/m8 only if the hi/lo 24-bit packer is ready. Same lsk configs as r2g's frozen table, plus a small S/D sweep (compression changes bytes per CTA, so S may want to drop).
- **Confirm.** Compressed lsk ≤ plain lsk − 0.6 × 0.25 × (t − 2.3) on pooler and qkv. Concretely: pooler m1 ≤ 18.08 − 2.4 ≈ 15.7 judge-equivalent µs, qkv m1 ≤ 10.1, with tests and probe rows exact. That projects ≥ 1.33× from the m ≤ 8 shapes alone.
- **Refute.** Saving < 0.3 × theoretical (< 1.2 µs on pooler m1), or a register spill / occupancy drop that makes the plain variant slower too. Then look at SASS (ncu stall reasons: long_scoreboard vs no_instruction).

### T3 (15 min) – router m16/32/64/128/256 one-kernel hi+lo, no fill
- **Build.** (a) sk.py MODE 0 with HILO: two tl.dot into one acc, slot partials plus a last-arriver fixed-order reduce, no zero-fill kernel; sweep BLOCK 64/128 rows, split 8/16/33. (b) If time allows, a lsk-HILO variant with a token tile of 32 and x in smem for m ≥ 64.
- **Confirm.** m128 ≤ 6.5 and m256 ≤ 7.5 judge-µs (vs 7.97 / 9.06), router error ≤ 2e-5.
- **Refute.** No config beats atomics + fill by ≥ 0.3 µs. Then try a DSMEM cluster reduce (CUDA) before giving up.

### T2 (20 min) – CUTLASS / CuTe-DSL swap-AB GEMM with split-K or stream-K for qkv/pooler m128/256
- **Build.** CUTLASS 3.x SM90 `KernelTmaWarpSpecializedCooperative` with `StreamKScheduler`, plus a split-K variant (separate reduction mode vs in-place), tile 128×128 / 128×256 / 64×256, cluster 1×2 / 2×1. Also a swap-AB orientation: compute (W·xᵀ)ᵀ by passing W as A and x as B, writing a transposed BF16 output. Or the CuTe DSL hopper dense_gemm example on CUTLASS DSL 4.8, which is installed on the judge. Precompile on the rental (sm_90a).
- **Shapes.** qkv/pooler m128/m256 (+ o256 as a bonus); vs cuBLAS nvjet in the same process.
- **Confirm.** ≥ 2 µs win on ≥ 2 of the 4 shapes, with error ≤ F.linear's at that m (PREC_GUARD). That puts H2b's +3.5% within reach.
- **Refute.** Best config within 0.5 µs of nvjet on all 4. Then H2 needs a hand-written cluster DSMEM split-K kernel (multi-day); downgrade.

### T4 (5 min, rides on T1's build) – m=32 / m=16 tails
- Time qkv32 / pooler32 / unp32 with (i) T1's compressed lsk at NB=4 and (ii) an lsk variant that stages x once per CTA in smem and lets all 8 warps take different 16-row tiles of the same K slice (if built). Also try stream-K grid = 132 vs 264 on qkv16/32.
- **Confirm.** qkv32 ≤ 12.0 (vs 13.37) or pooler32 ≤ 17.5 (vs 19.05) with plain BF16; compressed further −2 µs.
- **Refute.** Both lose to r2g's sk / lsk entries. Then m=32 compression waits for a wgmma-RS (Machete-style) kernel.

Also keep on the plan (already in `h200/notes/bf16_proj.md`): ncu on qkv128 / pooler128 / pooler256 (nvjet) and lsk qkv1 (stall_no_instruction, DRAM %, tensor %). It costs nothing extra and checks H2's premise (tensor < 60% and DRAM < 75%).

---

## 6. What we can implement in ~1 day (after the session)
1. **lsk COMP for m ≤ 8 BF16 (+ m16 pooler/qkv if T1 confirms)** with a prepare()-time guard (exceptions ≤ 1e-3, all finite, else plain lsk), frozen table, PREC_GUARD unchanged. Expected 1.270 → ~1.33 (H1a 1.335).
2. **Router m ≥ 64 MODE-0 hi+lo kernel with no fill** (T3's winner). Expected +1.3–2% → ~1.35 combined (1-DAY scenario: **1.352**).
3. If T5 confirms ≥ 4.4 TB/s: a bulk-copy ring for lsk (plain and COMP) is the day-2 item. If T2 confirms: freeze the CUTLASS configs per (layer, bucket) via load_inline/NVRTC. Check the NVRTC/CUTLASS build fits the 10-minute run limit; precompiled cubins embedded as bytes are fine.
4. Nearby-shape safety (final review reruns nearby shapes): COMP and the router kernel must cover m in 2..32 and 64..300 through the same bucket dispatch r2g uses. Run the existing 90-case nearby gate before any submit. Submission stays Yannic's call.

## Sources
- DFloat11: https://github.com/LeanModels/DFloat11, https://arxiv.org/abs/2504.11651
- ZipServ (TCA-TBE fixed-length lossless, fused ZipGEMM): https://arxiv.org/abs/2603.17435
- FlashInfer tinygemm_bf16 (from TRT-LLM tinygemm2): https://docs.flashinfer.ai/generated/flashinfer.gemm.tinygemm_bf16.html
- Machete (Hopper mixed-input GEMM, upconvert in registers): https://developers.redhat.com/articles/2024/10/14/introducing-machete-mixed-input-gemm-kernel
- Stream-K: https://arxiv.org/abs/2301.03598; CUTLASS: https://github.com/NVIDIA/cutlass
- "vLLM ll_bf16": no public kernel by that name found. The nearest public item is vLLM's per-shape low-latency BF16 GEMM selection for Kimi-K3, which targets SM103, not Hopper (https://docs.vllm.ai/en/latest/api/vllm/models/kimi_k3/nvidia/low_latency_gemm/). [V: search, 2026-10-24]
- Ours: dev/r2/NOTES.md, dev/r2/profiles/cand_r2g.90e5719608d64036.txt, dev/compress/NOTES.md + profiles/cz_check{2,3,4}, dev/h200_lab/RESULTS.md, dev/bottlenecks.py.
