# bf16 desk check: our judge µs vs Lee's floor, 2026-10-29

Written 2026-10-29 08:21 UTC. CPU only, read-only: no compile, no GPU, no okc, no git writes.
Labels: **MEASURED** = judge numbers from our profiles or numbers read from source. **CLAIMED** = Lee's docs. **ESTIMATED** = mine.

## 0. Findings first

1. **The board file is mostly Nathen Fernandes's v18 (MIT), not our r12 kernels.**
   - `dev/r13_hybrid/cand_r13_hybrid_frozen.py` adopts v18 on 27 of 30 shapes. The `[hyb-sum]` line in the judge logs says `n=27/30`.
   - Our r12 cuBLASLt freezes remain on only 3 shapes: pooler m128, pooler m256 and unpooler m128. `_HYB_SHAPES` is at `cand_r13_hybrid_frozen.py:4856`, the v18 blob at `:4880`, `kernel_fn` at `:8519`.
   - Every kernel gap below is therefore a gap in v18's dispatch table. v18 itself was judged 1.5186 (Nathen's README, CLAIMED), which is our 1.501 / 1.529 within noise.
   - MIT attribution already stands (KB row B-21).
2. **Closing every gap to Lee's floor, with no new compression at m128/m256, is worth +10.2 % (ESTIMATED).**
   - That takes the mean-of-two score from 1.515 to about 1.67. Closing half the gaps is +4.8 %, about 1.59.
   - The leader (1.6367) needs +8.0 % from the 2-run mean (+9.0 % from 1.5011).
   - Matching the leader therefore needs roughly 80 % closure on average. No single lever does that.
3. **The gaps are spread out. Counting each shape's positive gap at its own per-µs value (not the exact geometric mean):**

   | group | score % |
   |---|---|
   | d32 qkv / pooler / unpooler / router | 2.3 |
   | v16 + v32 non-router (qkv, o, pooler) | 2.5 |
   | routers at all m | 2.4 (1.4 at m128/m256) |
   | d1 / d16 / v1 c12 shapes | 3.3 |
   | o layer, all loads | 1.2 |

   KernelLab's ceiling of about 1.59 is only the d32 + v16 pooler/unpooler subset.
4. **KernelLab's v16 pooler/unpooler "~13.6 µs floor" is a floor for a compressed m128 GEMM that nobody has.**
   - Both our B6 and Lee's `wv` / `wgq` / `wgc` lost to cuBLAS (CLAIMED + KB).
   - On the bytes we actually move at m128 (bf16), the floor is 18.7 µs. Pooler m128 is 1.7 µs above it and unpooler m128 is at it (+0.3).
   - Credit the m128 pooler/unpooler gap only if a c12 m128 kernel appears. Until then it is not part of the recoverable total.
5. **Lee's 3.9 TB/s + 1.5 µs floor is too slack on the big c12 shapes.**
   - Pooler d1 / d16 / v1 and unpooler d16 already run *under* it (rows below).
   - Pooler d1 streams 50.3 MB in 13.25 µs, which is 4.28 TB/s even after subtracting his 1.5 µs fixed cost (MEASURED + arithmetic).
   - The "gap @4.45" column in §1 uses the 4.45 TB/s ceiling from `dev/r13_hybrid/HANDOFF.md`. It shows what a truly perfect stream would save.

## 1. Table, per scored shape and layer

Definitions:
- **Judge µs** is the median net of replay overhead, from the profile JSON `median_ns`, for 9217ec59 (board) / 3e6185f4 (same file).
- **W bytes** is the weight bytes our chosen kernel actually reads:
  - c12 (12-bit lossless, 0.75 × bf16) where the kernel template has fmt=1;
  - bf16 where it is a TMA/cuBLAS kernel;
  - the router is 8.39 MB (fp32 or bf16 hi+lo).
  - x and output bytes are excluded, as in Lee's formula. They add 0.2 µs at m32 and 1.4 µs at m256 (qkv). The CSV and my script carry a with-x column.
- **Lee floor** = max(W bytes / 3.9 TB/s, 2mnK / (0.75 × 989 TFLOP/s)) + 1.5 µs. The router's FLOPs are doubled for hi+lo.
- **gap** = mean of the two judge runs minus the floor. A negative gap means we are already under his floor.
- **%/µs** = 100 / (6 × load sum), recomputed from the two-run mean load sums: d1 35.34, d16 47.16, d32 54.65, v1 36.78, v16 66.27, v32 82.25 µs.
  - Values: d1 0.472, d16 0.353, d32 0.305, v1 0.453, v16 0.251, v32 0.203.
  - These match KernelLab's 0.48 / 0.36 / 0.31 / 0.46 / 0.25 / 0.20 to rounding.
- **score %** = gap × %/µs, only if gap > 0. Bold = gap ≥ 1 µs. Individual rows are linear approximations. Joint figures in §0 are exact geometric-mean recomputations.

Source: `/tmp/bf16_desk_scripts/gaps.py` and `md.py` (judge JSON → table). Raw rows are in `/tmp/bf16_desk_out/gaps.pkl`.

| load | layer | m | our kernel (route) | W bytes MB (fmt) | judge µs 9217 / 3e61 | Lee floor µs | gap µs (mean2) | gap @4.45 TB/s | %/µs | score% if gap closed |
|---|---|---|---|---|---|---|---|---|---|---|
| d1 | qkv_gate | 1 | v18d_native_gemv (v18 `decodediet_qkv1`) | 28.3 (c12) | 9.45 / 9.23 | 8.76 | +0.58 | +1.48 | 0.472 | 0.27 |
| d1 | o | 1 | smallm2_gemv (`smallm2_o1`) | 12.6 (c12) | 5.10 / 4.82 | 4.73 | +0.24 | +0.63 | 0.472 | 0.11 |
| d1 | pooler | 1 | v18s_gemv (v18 `p32_s1_o6`) | 50.3 (c12) | 13.25 / 13.24 | 14.41 | -1.16 | +0.44 | 0.472 | 0 (under floor) |
| d1 | unpooler | 1 | smtrace_gemv (`smtrace1`) | 6.3 (c12) | 3.94 / 3.92 | 3.11 | +0.82 | +1.02 | 0.472 | 0.38 |
| d1 | router | 1 | rr_scalar_kernel | 8.4 (fp32/hilo) | 3.66 / 4.08 | 3.65 | +0.22 | +0.48 | 0.472 | 0.10 |
| d16 | qkv_gate | 16 | m32x_q_gemv push_d9_cap6 (`qkv16`) | 28.3 (c12) | 10.03 / 9.83 | 8.76 | **+1.17** | +2.07 | 0.353 | **0.41** |
| d16 | o | 16 | m16trace gemv (`o16`) | 12.6 (c12) | 5.30 / 5.56 | 4.73 | +0.70 | +1.10 | 0.353 | 0.25 |
| d16 | pooler | 16 | dd_cap2_b_cpssm_gemv (`pooler16`) | 50.3 (c12) | 14.18 / 13.36 | 14.41 | -0.63 | +0.96 | 0.353 | 0 (under floor) |
| d16 | unpooler | 16 | dd_cap2_b_cpssm_gemv (`unpooler16`) | 50.3 (c12) | 13.44 / 13.82 | 14.41 | -0.78 | +0.82 | 0.353 | 0 (under floor) |
| d16 | router | 16 | routertail_small_kernel<2,16,8> | 8.4 (fp32/hilo) | 4.29 / 4.50 | 3.65 | +0.74 | +1.01 | 0.353 | 0.26 |
| d32 | qkv_gate | 32 | m32x_q_gemv (`m32x`) | 28.3 (c12) | 12.03 / 11.86 | 8.76 | **+3.18** | +4.08 | 0.305 | **0.97** |
| d32 | o | 32 | ol_projection<32,128,8..> bf16 TMA (`o32`) | 16.8 (bf16) | 5.85 / 5.94 | 5.80 | +0.09 | +0.62 | 0.305 | 0.03 |
| d32 | pooler | 32 | m32x_gemv d9_cap2 (`pooler32`) | 50.3 (c12) | 16.14 / 16.23 | 14.41 | **+1.78** | +3.37 | 0.305 | **0.54** |
| d32 | unpooler | 32 | m32w_gemm<32,64,4,2,2,c12,1> (`unpooler32`) | 50.3 (c12) | 15.64 / 15.61 | 14.41 | **+1.22** | +2.81 | 0.305 | **0.37** |
| d32 | router | 32 | rr_kernel<32,16,4,1,2,1> | 8.4 (fp32/hilo) | 5.17 / 4.85 | 3.65 | **+1.36** | +1.62 | 0.305 | **0.41** |
| v1 (m8) | qkv_gate | 8 | qs_literal_owner5_decode5_gemv (`qkv8`) | 28.3 (c12) | 9.54 / 9.58 | 8.76 | +0.80 | +1.70 | 0.453 | 0.36 |
| v1 (m8) | o | 8 | v18s_gemv (v18 `warps_finalist_o8`) | 12.6 (c12) | 5.28 / 5.00 | 4.73 | +0.41 | +0.81 | 0.453 | 0.19 |
| v1 (m8) | pooler | 8 | smallm2_gemv (`smallm2`) | 50.3 (c12) | 13.82 / 13.30 | 14.41 | -0.85 | +0.75 | 0.453 | 0 (under floor) |
| v1 (m8) | unpooler | 8 | smtrace_gemv (`smtrace8`) | 6.3 (c12) | 4.53 / 4.32 | 3.11 | **+1.31** | +1.51 | 0.453 | **0.59** |
| v1 (m8) | router | 8 | routertail_small_kernel<1,16,8> | 8.4 (fp32/hilo) | 3.79 / 4.40 | 3.65 | +0.45 | +0.71 | 0.453 | 0.20 |
| v16 (m128) | qkv_gate | 128 | qb_kernel<64,36,128,S=3,..> (`qkvbig`) | 37.7 (bf16) | 13.94 / 13.78 | 11.18 | **+2.68** | +3.88 | 0.251 | **0.67** |
| v16 (m128) | o | 128 | ol_projection<128,128,4,3,..> | 16.8 (bf16) | 6.76 / 6.98 | 5.80 | **+1.07** | +1.60 | 0.251 | **0.27** |
| v16 (m128) | pooler | 128 | nvjet_sm90_tst_64x64_64x13_1x2 (**r12 LT freeze**) | 67.1 (bf16) | 20.53 / 20.36 | 18.71 | **+1.74** | +3.86 | 0.251 | **0.44** |
| v16 (m128) | unpooler | 128 | nvjet_sm90_tst_128x64_64x8_1x2 (**r12 LT freeze**) | 67.1 (bf16) | 18.91 / 19.05 | 18.71 | +0.28 | +2.40 | 0.251 | 0.07 |
| v16 (m128) | router | 128 | rwdl_128_kernel<64,8,8,1,2,1> | 8.4 (fp32/hilo) | 6.10 / 6.13 | 3.65 | **+2.46** | +2.73 | 0.251 | **0.62** |
| v32 (m256) | qkv_gate | 256 | nvjet_sm90_tst_72x64_64x12 (v18 `lt`) | 37.7 (bf16) | 17.59 / 17.03 | 14.53 | **+2.78** | +2.78 | 0.203 | **0.56** |
| v32 (m256) | o | 256 | rl_early_projection<256,64,5,7,..> | 16.8 (bf16) | 8.51 / 9.14 | 7.29 | **+1.54** | +1.54 | 0.203 | **0.31** |
| v32 (m256) | pooler | 256 | nvjet_sm90_tst_64x128_64x8_1x2 (**r12 LT freeze**) | 67.1 (bf16) | 24.79 / 24.74 | 24.66 | +0.10 | +0.10 | 0.203 | 0.02 |
| v32 (m256) | unpooler | 256 | nvjet_sm90_tst_128x128_64x6 coopA (v18 `ltsearch_transposed`) | 67.1 (bf16) | 23.33 / 23.12 | 24.66 | -1.44 | -1.44 | 0.203 | 0 (under floor) |
| v32 (m256) | router | 256 | rwdl_256_kernel<64,4,8,0,2,3,1,0> | 8.4 (fp32/hilo) | 8.23 / 8.02 | 4.40 | **+3.73** | +3.73 | 0.203 | **0.76** |

Notes on reading the table:
- **m128/m256 tensor floors are optimistic.** The 75 % of 989 TFLOP/s term sets the v32 floors. cuBLAS reaches about 72 % at best (Lee, CLAIMED), so v32 qkv/o gaps of 2.8 / 1.5 µs are partly unreachable.
- **Pooler/unpooler m256 are at their floor.** The only open m256 gaps are qkv, o and the router.
- **Run-to-run spread is ±0.2–0.5 µs per shape between the two runs of the same file (MEASURED).** Gaps under about 0.5 µs are inside noise.
- **Judge µs ≈ profiled kernel µs.** The `profile` tables in the `.txt` give a kernel time within about ±0.5 µs of the judge number on every shape. The ~1.5 µs fixed cost in Lee's floor is therefore ramp and tail *inside* the kernel, not a separate launch.
- **Kernel names:** `mod` / `route` names are in the `SELECTED_ROUTES` chain of the expanded v18 source (see §4 for how to regenerate it).

## 2. Top gaps: kernel, dispatch path, probable cause

Ranked by score % at stake (excluding Grok's in-flight d32 qkv/pooler → m32w dispatch test). Line numbers refer to `/tmp/bf16_desk_out/v18_expanded.py`, produced from `/home/yannic/okc_ext/muse-bf16-proj/submission.py` with the repo's AST-only `tools/expand_source.py` (nothing executed). The embedded CUDA strings are in `/tmp/bf16_desk_out/*.cu`.

### 2.1 d32 qkv (+3.18 µs, 0.97 %) and d32 pooler (+1.78, 0.54 %): the x re-read wall
- **Path:** route `(32,'qkv_gate')` is `m32x` (`V10_ROUTES`, line 3298). Its config `Q_CFG = (WR,WK,KU,S) = (1,4,8,4)` is at line 3179. Route `(32,'pooler')` is `pooler32 / d9_cap2` (`V17_ROUTES`, line 5840) on the same `m32x_gemv` template, with `_CFG = (1,8,16,1)` at line 2875.
- **Mechanism (MEASURED from source):** a swap-AB `mma.sync` GEMV with register-decoded c12 weights. Each warp owns one 16-row tile and streams its k-units with `ST=1`, one weight unit in flight. x is loaded per unit straight from global/L2 (`m32x.cu` kernel body: `xv[...] = m32x_ldx(x0 + ... + s*64)`). Each CTA reads x with no cross-CTA sharing in smem.
- **Consequence (arithmetic from the config):**
  - qkv: 2304/16 = 144 row tiles × S=4 K-slices = 576 CTAs of 4 warps. x (32×8192×2 = 524 KB) is read 144 times = 75 MB L2→SM, 2.7× the 28 MB of weights.
  - pooler: 256 row tiles read x 256 times (L1 sharing between co-resident CTAs may halve this). That is at least 69 MB and up to 134 MB, against 50 MB of weights.
  - The whole kernel then moves about 100–185 MB through L2 in 12–16 µs, which is L2-bandwidth territory (about 7–11 TB/s needed; H200 L2 delivers roughly 5.5–7 TB/s, ESTIMATED).
  - This matches Lee's diagnosis (CLAIMED: "x re-read 144 times, 74 MB, 2.6× the weight bytes") and our KB E4 (64 MB L2 x-traffic).
- **Second contributor (ESTIMATED):** low bytes in flight. Little's law at about 0.9 µs DRAM latency needs about 27 KB in flight per SM. qkv has about 5 CTAs × 4 warps × 1.5 KB ≈ 30 KB, so there is no slack, and every L2 x load competes with the weight stream.
- **Does not apply:** wave quantization. `Q_CFG` is gated on `capacity >= 144` clusters (line 3239–3243), so one wave is forced. Not an escape-handling or register-decode limit either. d16 uses the same code at 10.03 µs.
- **Fix direction (in flight, not duplicated here):** the `m32w_gemm` path (TMA x tile shared per 64-row CTA, RS wgmma with c12 decoded into A registers) cuts x traffic about 4× to 33 MB. It also keeps `PF=2` units in flight per warp and has 4+ warps per CTA. `tt_mw_CONFIGS` (line 2079) already has `(32,'qkv_gate')` split 8 and `(32,'pooler')` split 8.

### 2.2 v16 qkv m128 (+2.68, 0.67 %): few CTAs, x bytes twice the W bytes
- **Path:** `(128,'qkv_gate')` is `qkvbig` (`V14_ROUTES`, line 4157) running `qb_kernel<NR=64,G=36,TM=128,S=3,ST=8,PIPE=53x,RED,...>` (`qkvbig.cu`, template at line 28). It is plain bf16 TMA + wgmma with a cluster-of-3 split-K and push reduction.
- **Grid (MEASURED from source):** `dim3(G*S, ceil(m/TM))` (`qkvbig.cu:248`) = 36 × 3 = 108 CTAs on 132 SMs (82 % of SMs) in a single token tile.
- **Per-CTA bytes:** W 64 rows × 2731 k × 2 B = 350 KB. x 128 tokens × 2731 × 2 B = 700 KB. So x is **2×** the weight bytes per CTA, which is about 1.05 MB per SM through TMA in about 12 µs (about 88 GB/s/SM). That is near a plausible per-SM TMA ceiling (ESTIMATED), so the kernel is limited by per-SM feed, not DRAM.
- **Why not more CTAs:** S=4 gives 144 CTAs, which at ST=8 (about 196 KB smem) is one CTA/SM, so 1.09 waves. The config list `QKV_LARGE_CONFIGS` (line 1106) and `EXPERIMENT_CONFIGS` (line 4129) only sweep S ∈ {3,4,5}, TM ∈ {128,256}, NR=64.
- **Not the m128 register-decode limit:** this kernel does not decode c12 at all.
- **Mismatch with Lee (CLAIMED):** his `wgd` BN=256 was the slowest, so he concludes that the TMA ring rate and not x traffic limits. That contradicts a pure x-traffic story for qkv m128; treat §3.3 as medium-low confidence.

### 2.3 Router m128 / m256 (+2.46 µs 0.62 %, +3.73 µs 0.76 %): only 64 CTAs
- **Path:** `rwdl_128_kernel<BN=64,S=8,ST=8,SW=1,RED=2,PIPE=1>` and `rwdl_256_kernel<64,4,8,0,2,3,1,0>` (`V16_ROUTES`, line 5117; sources at `rw_SOURCES`, line 4748).
- **Grid (MEASURED from source):** `cfg.gridDim = dim3(256/NR*S, (m+TM-1)/TM, 1)` (`rwdl_128.cu:194`, `rwdl_256.cu:198`).
  - m128: SW=1 gives NR=64, TM=BN=64, so 4×8 = 32 × 2 token blocks = **64 CTAs**.
  - m256: SW=0 gives NR=BN=64, TM=64, so 4×4 = 16 × 4 token blocks = **64 CTAs**.
  - 64 of 132 SMs are in use (48 %).
- **Per-CTA bytes (m256):** hi+lo W 64 rows × 2048 k × 2 B × 2 = 524 KB plus x 262 KB = 786 KB in about 6.2 µs, which is about 127 GB/s/SM. That is near the per-SM TMA rate, so half the SMs sit idle while the active ones are feed-bound (ESTIMATED reasoning).
- **Counter-evidence:** Lee's H100 router kernels with S=16 (m128, 6.98 µs) and m256 (9.12 µs) are *slower* than these (5.8 / 7.7 µs kernel). Larger S costs partial-reduction traffic. So 128 CTAs helps only if the reduction stays cheap; this is a hypothesis to test, not a proven lever.
- **Wave quantization:** none. 64 CTAs are one wave.

### 2.4 v16/v32 pooler, qkv and o at m≥128: cuBLAS/nvjet and TMA kernels near their bf16 floor
- **Pooler m128 (+1.74):** nvjet 64×64 tile with 1×2 cluster, 13 stages = 128 CTAs, 0.97 waves. Already tuned: B-10 / B-11 and the LT sweeps are on the do-not-retry list. Unpooler m128 is at the bf16 floor (+0.28).
- **Pooler m256 / unpooler m256:** at or under the 75 %-of-peak floor. Nothing to take.
- **qkv m256 (+2.78) and o m256 (+1.54):** the floor is the tensor term (13.0 / 5.8 µs at 100 %, 14.5 / 7.3 at 75 %). The kernels run at about 55 % of peak.
  - qkv m256 is nvjet 72×64 (not a power-of-two tile).
  - o m256 is the `rl_early_projection<256,64,5,7>` TMA kernel (`m256tune`, `V10_ROUTES`).
  - U2 stream-K for qkv m256 is on the do-not-retry list.
- **o m128 (+1.07):** `ol_projection<128,128,4,3,1,1,1>`. The m128 o route is not in my reconstructed `SELECTED_ROUTES` (it is not in the explicit route lists), so it comes from a fallback path I did not trace. K=1024 gives only 16 k-blocks, so ramp and tail dominate (ESTIMATED).
- **m128 register-decode limit (Lee's 1.6–1.7× slower than cuBLAS):** it only matters if someone builds the c12 m128 GEMM. We use none today, so it is not the cause of any gap in the table.

### 2.5 The small c12 shapes (d1, d16, v1): +0.2 to +1.3 µs each, 3.3 % in total
- **Escape handling:** v18's GEMV prologue loads the escape list before the first weight ring (`m32x.cu`: `my_e = m32x_lde(esc + gw*32 + lane)` runs before `stage_weights`). Lee (CLAIMED, v28diag) measured about 1980 cycles of exposed DRAM round trip there on H100.
  - That is up to about 1.2 µs at 1.7 GHz per kernel, a plausible share of the +0.6–1.3 µs gaps on unpooler d1/v1, qkv d1/v1, o d1/v1.
  - The refuted U1 (one-shot W issue in the prologue, 1.16×–3.06× slower) is a different change from deferring the escape load.
- **Unpooler m8 vs m1:** the same 6.29 MB weights take 4.42 µs at m8 and 3.93 µs at m1 (MEASURED). Route `(8,'unpooler')` is `smtrace8` (`V13_ROUTES`, line 4057). The m1 route is `smtrace1`.
- **Fixed cost:** Lee's 1.5 µs. Our best shapes sit near it (pooler d1 = 13.25 µs at 4.28 TB/s effective), so this is the small-shape floor, not a bug.

### 2.6 d32 unpooler (+1.22 µs) and d32 router (+1.36 µs)
- **Unpooler:** `m32w_gemm<BN=32,R=64,WK=4,PF=2,Q=2,C12,CAP=1>` with split=1 (`tt_mw_CONFIGS[(32,'unpooler')]`, line 2079; routed via `BUNDLE2_UNPOOL32 = 'decodediet'`, line 5778).
  - Grid is `(n/R)*split` = 128 CTAs of 512 threads, 1 CTA/SM and 4 SMs idle.
  - Same bytes as d16 unpooler, which runs 2.2 µs faster (13.44, `dd_cap2_b_cpssm`). So the 32-token wgmma path is about 2 µs slower than the 16-token mma.sync path on identical weights.
  - Each CTA serialises 4 warpgroups over a 4096-long K with a 4-way smem reduction (`m32w` epilogue loop over `split*WK` partials) and a `__syncthreads` pair.
  - I did not find a source-level reason for the full 2.2 µs; the 4 idle SMs are 3 %, about 0.5 µs.
- **Router:** `rr_kernel<32,16,4,1,2,1>` is again a 64-CTA grid (4×16 × 1), 5.01 µs vs 4.39 at m16 (`routertail_small_kernel<2,16,8>`, a 256-CTA grid).
  - The `rr_small` template already instantiates MT=4 for m ≤ 32 (`rr_small_t<4,S,W>`, in `ROUTER_SMALL`, line 742), so a dispatch A/B is possible. Nathen picked `rr_kernel` presumably on timing, so this is likely already lost.

## 3. Ranked changes (ESTIMATED), excluding the do-not-retry list and Grok's d32 qkv/pooler dispatch

Gain = Δ judge µs × %/µs. "New kernel" means new CUDA logic; "config" means existing code with different template or launch arguments, which still needs a recompile in `prepare()`.

| rank | change | type | ESTIMATED Δ µs | ESTIMATED score | confidence |
|---|---|---|---|---|---|
| 1 | Router m128/m256: raise to about 128 CTAs (m128 S=16 or a second token split; m256 S=8) | config + new launch cases | m128 6.10→~5.0, m256 8.23→~6.5 | **+0.6 %** (range 0 to +0.9) | medium-low |
| 2 | qkv m128: two-warpgroup 128-row tile so x is read half as often per row | new kernel variant | 13.94→~12.0 | **+0.45 %** (range 0 to +0.65) | medium-low |
| 3 | Unpooler d32: retune the `m32w` config (R=32 or split=2, 256 CTAs) | config | 15.64→~14.8 | **+0.25 %** | medium |
| 4 | Defer the escape-list load past the first weight issue (d1/v1/d16 c12 kernels) | small kernel edit | −0.3 to −0.6 µs on 6–8 shapes | **+0.4 %** (range 0 to +0.8) | low |
| 5 | Unpooler m8: sweep `smtrace` geometry toward the m1 one (same weights, 0.5 µs slower) | config | 4.42→~4.0 | +0.2 % | low |
| 6 | o m128/m256: a dedicated TMA kernel with deeper ring | new kernel | −0.5 µs each | +0.2 % | low |
| 7 | c12 GEMM at m128 for pooler/unpooler | new kernel | −5 and −3.5 µs | +2.1 % *if it lands* | **very low** (two failed designs) |

### 3.1 Router m128/m256 to about 128 CTAs (config, rank 1)
- **What:** the kernels only support BN=64 (`wgmma m64n64`), but `S` is a template argument and the host side already has a cluster-occupancy query (`query==1` → `cudaOccupancyMaxActiveClusters`, `rwdl_*.cu:197/201`) and `NonPortableClusterSizeAllowed`. Add instantiations to the `rwdl_launch` switch.
  - m128: S=16 → 128 CTAs, 8 k-blocks per CTA. Check that 8 clusters of 16 are resident on this H200.
  - m256: S=8 → 128 CTAs, 16 k-blocks each, clusters of 8.
- **Why +0.6 %:** the active SMs run at about 127 GB/s each, near the per-SM feed ceiling, so doubling the SM count should cut kernel time by 20–30 %, minus the larger DSMEM reduction. m128 saves about 1.1 µs × 0.251 = 0.28 %. m256 saves about 1.7 µs × 0.203 = 0.35 %.
- **Risk:** Lee's S=16 router (H100) was slower than ours, and cluster-16 may not pack (CLAIMED "cluster packing"). The `prepare()` screen (`_hyb_screen`, ratio ≤ 0.97 with poison/NaN/extreme-input checks) protects against a regression, because the hybrid keeps the incumbent route if the new one loses.
- **Not on the do-not-retry list:** KB B-14 refuted 16→132 CTAs for the r12 router `_tmap`, not for the `rwdl` kernels.

### 3.2 qkv m128 wider row tile (new kernel, rank 2)
- **What:** let `qb_kernel` use two consumer warpgroups for a 128-row W tile. Then G=18, S=6 keeps 108 CTAs, W per CTA stays 350 KB, x per CTA falls to 350 KB, and per-SM bytes drop from 1.05 MB to 0.70 MB (−33 %).
- **Estimate:** if time follows per-SM bytes, 13.94 → about 10.5–12 µs. I take 12.0 as central: 1.9 µs × 0.251 = 0.48 %.
- **Risk:** Lee's contradictory `wgd` BN=256 data, and `qb_kernel` is a 256-thread producer + consumer design (PIPE&2) with 255-register pressure at BN=128 in our own B6. B6's failure was a different kernel (BN=128, S=2, pooler) but the spill risk transfers.

### 3.3 Unpooler d32 config retune (rank 3)
- **What:** `tt_mw_CONFIGS` has one config per shape, chosen by Nathen's own sweep. A short grid over R ∈ {32,64}, WK ∈ {1,2,4}, split ∈ {1,2,4} costs one `prepare()` arm each and would sit beside the Grok lane's m32w dispatch work. The comparison point is d16's 13.44 µs.
- **Estimate:** −0.8 µs × 0.305 = +0.25 %. Deliberately modest.

### 3.4 Escape-load deferral (rank 4)
- **What:** Lee's v28 phase profile (CLAIMED, H100) put about 1980 cycles in the escape-list load plus shuffle before the ring loop. Deferring the shuffle until after the first chunk's wait is a few lines in `m32x` / `v18s` / `smtrace`, and reaches d1, d16 and v1 shapes (about 15 of 30).
- **Estimate:** −0.3 to −0.6 µs on each c12 small shape, weighted by the 0.35–0.47 %/µs values. Not measured on H200; his own follow-up (v29) is not reported with a number.
- **Caveat:** touches several kernels; each needs its own bit-exact escape test.

### 3.5 Why nothing here reaches the leader
- The ranked list, if every item landed at its central value, is about +1.9 % (items 1–5). The leader is +8.0 % away from the two-run mean.
- The remaining distance is the d32 qkv/pooler lane (+1.6 % if both reach floor, Grok's), the small-shape floor (+3.3 % across all c12 shapes, hard to extract), and m128 compression (+2.1 %, no working design).

## 4. Limits of this desk check

- **Source reading, not profiling.** CTA counts and bytes per CTA come from the launch formulas and template arguments. I mapped template argument order from the kernel signatures (`rwdl_*.cu`, `qkvbig.cu`, `m32x.cu`) and the judge names are truncated, so the mapping of the *last* template parameters to the judge names is inferred. The first parameters match (e.g. `rwdl_256_kernel<64,4,8,0,2,3,1,0>`).
- **L2 and per-SM feed numbers are ESTIMATED from H100-class public figures**, not measured on this H200.
- **`RED=5` in `m32x_q_gemv<1,4,1,1,5,...>`** is a push-reduction variant I did not trace; I did not verify its exact semantics.
- **Lee's docs are his H100 numbers (prepare-time) plus judge scores.** His README table in the repo is stale (shows v11 1.149); the live numbers are in `docs/bf16_gap_analysis.md`. I used only ideas, no code.
- **Floor choices.**
  - His fixed 1.5 µs is empirical (pooler m1).
  - The 3.9 TB/s term is conservative (we beat it on 4 shapes).
  - The 75 % tensor term is optimistic at m≥128.
  - Take rows with |gap| < 0.5 µs as noise.
- **Regenerating the expanded source:** `python3 -I /home/yannic/okc_ext/muse-bf16-proj/tools/expand_source.py /home/yannic/okc_ext/muse-bf16-proj/submission.py /tmp/bf16_desk_out/v18_expanded.py` (AST-only, no execution). The routes script is `/tmp/bf16_desk_scripts/routes.py`.
- **Existing CSV:** `dev/research/bf16_desk_check.csv` is an earlier model. My numbers agree with its c12 rows. Differences: I treat o d32 as bf16 bytes (the kernel is a bf16 TMA `ol_projection`), and I double the router's tensor FLOPs for hi+lo.
