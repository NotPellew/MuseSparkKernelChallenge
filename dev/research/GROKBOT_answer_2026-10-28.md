# KernelLab working doc: barriers, the math for each one, and next steps (verified 2026-10-28)

This is the 08:00 CET report after a full math audit. Every number below was recomputed by
`dev/research/verify_math_2026-10-28.py` (CPU only, ~5 s).

The script's inputs are:
- `reference.py` SOL formulas and the MoE `generate_input` (imported).
- okc profile JSONs (per-case `baseline_ns` / `median_ns` / `speed_of_light_ns` and kernel tables).
- Read-only `okc leaderboard --json`.

I read no notes or docs. I ran no GPU job and no submit or check.

Tags: **[V]** verified (within 2%). **[C]** corrected (old → new, with the reason). **[U]** unverifiable from code and okc output (an assumption, stated as such). The section numbers in brackets (§S1–S9) point to the matching section of the script output.

## 0. Constants and the scoring rule

- **H200 constants.** 132 SMs and 4.8 TB/s HBM. The okc SOL uses BF16 989 TFLOP/s, which reproduces every okc SOL to 3 digits. Ridge = 989/4.8 = 206 FLOP/B. Judge SM clock is 1980 MHz.
- **[U] Spec assumptions.** FP8 dense is 1979 TFLOP/s. MUFU.EX2 runs at 16/clk/SM, so 16·132·1.98 GHz = 4.18 T exp/s. Loaded DRAM latency is ~0.7 µs.
- **[V] Scoring** (recomputed for 11 profile JSONs, exact to 5 digits):
  - Per case: `yours = SGLang_median / paired_ratio` (this is `median_ns`).
  - Per load L: `ratio_L = Σ_w SGLang / Σ_w yours`.
  - `speedup = geomean_L ratio_L` and `score_us = baseline_us / speedup`.
  - Fixed baselines (µs): bf16 4830.8, attention 3766.3, MoE 13448.5, decode 22620.3, prefill 387403.9.
- **[V] Fixed graph cost.** okc removes it from both sides: `overhead = 2·one − two`. For example, decode d1 sliding: 2·5024 − 6208 = 3840 ns. Decode cases range 3.65–4.16 µs.
- **[V] Sensitivity.** `d ln score = −(1/n_loads)·Σ_L (Σ_{c∈L} w_c·dt_c)/(Σ_{c∈L} w_c·t_c)`. A 20% cut on any one load is worth the same; every load is 1/6 of the score.
- **[C] L2 is cold every replay** (TASK.md). The old "pooler < SOL hints L2 is not flushed" was wrong. Pooler m1 is 13.25 µs net against a 13.99 µs SOL, but raw is 17.58 µs (3.82 TB/s raw). "Net < SOL" is an artefact of subtracting the ~4 µs fixed cost, part of which overlaps the kernel.

## 1. State (live, read-only)

**[C] HEAD.** HEAD is now `7ccf69d` (08:06 CET, "Roofline MoE/attention…"); the report said `2cbbbec`. The working tree has uncommitted edits, and the bf16 profile 9217ec59 is untracked.

**[C] Budget.** Left today (submits/checks): bf16 10/20, attention 9/17, MoE 10/16, decode 9/16, prefill 10/18.

| Problem | Board (your rank / ranked) | Best passing check | #1 | Δ if submitted | Rank it would get [C] |
|---|---|---|---|---|---|
| bf16_proj | 3218.2 (#169/1216) | 3160.3 (3e6185f4, same file) | 2951.5 | −1.8% (noise-level) | ~#85 |
| attention_decode | 1468.6 (#67/918) | 1467.8 (hard4 5d600ee2) | 1242.3 | −0.05% | ~#66 |
| moe_w4a16 | 6968.0 (#282/964) | **5857.2 (hard3 56a1e76b)**; hard4 5884.0 | 5008.1 | **−15.9%** [V] | **~#99** (was "100–150") |
| decode_layer | 10868.4 (#89/838) | 10778.0 (np2b 11b90b2d) | 9430.8 | −0.8% (noise) [V] | ~#75 |
| prefill_layer | 258511.7 (#209/552) | **228142.6 (hard1 8ea3e7d8)**; base 216219.6 (fence-blocked) | 191287.2 | **−11.7%** [V] | **~#82** (base would be ~#44) |

**[C] MoE file choice.** Use hard3 (5857) rather than hard4 (5884). hard4's d16 went **96.22 → 105.81 µs (+10.0%)** against hard3. The old "94.3 → 105.8" compared against *base* (94.26).

## 2. MoE W4A16: HBM efficiency stuck at ~3.5 TB/s

**Formulas** (`reference.speed_of_light_ns`):
- `bytes = touched·3·4096²·(0.5 + 1/16) + bs·4096·4`, with `touched = max(1, 0.75·router_distinct)`.
- One expert = **28.31 MB** [V].
- Skinny ring: 4 × 36,864 B = **147,456 B** [V]. Each unit is 32,768 B of codes plus 4,096 B of scales. One expert = 512 w13 units + 256 w2 units.

**[V] Real distinct experts**, three ways:
- Exact inversion of the memory-branch SOL: 2.58 / 8.43 / 11.86 / 15.97 / 22.81 / 24.43 for bs 1/8/16/32/128/256.
- Monte Carlo of the reference `generate_input` (CPU RNG, 200 seeds): 2.65±.05 / 8.46±.14 / 11.94±.20 / 15.93±.19 / 22.68±.19 / 24.39±.19. These agree.
- [U] The CPU RNG differs from the judge's CUDA RNG; the agreement says the expectation matches.

**Per case** (real bytes = distinct·28.31 MB + act):

| case | real MB | base µs | hard3 µs | hard4 µs | hard3 TB/s | at 4.0 TB/s | hard3 gap |
|---|---|---|---|---|---|---|---|
| d1 | 73.1 | 24.81 | 26.17 | 25.88 | 2.79 | 18.3 | 7.9 |
| d16 | 336.0 | 94.26 | 96.22 | 105.81 | 3.49 | 84.0 | 12.2 |
| d32 | 452.7 | 131.27 | 128.12 | 128.39 | 3.53 | 113.2 | 15.0 |
| v1 | 238.8 | 67.63 | 69.40 | 64.52 | 3.44 | 59.7 | 9.7 |
| v16 | 647.9 | 180.53 | 184.24 | 186.54 | 3.52 | 162.0 | 22.3 |
| v32 | 695.8 | 218.52 | 218.07 | 219.08 | 3.19 | 174.0 | 44.1 |

- **[V] Base-file bandwidths** (2.95 TB/s at d1, ~3.5 TB/s mid, 3.18 TB/s at v32). These were computed on the base file; the hard3 column above is what you would submit.
- **[V] AI.** `AI = 2·M·50.3M / 28.31 MB = 3.56·M` FLOP/B, which is 28–71 for M = 8–20 rows per expert. That is far below the ridge of 206, so the kernel is purely bandwidth-bound.
- **[V] Little's law** [U latency]: 4.8 TB/s × 0.7 µs = 3.36 MB in flight = **25.5 KB/SM**. The 147.5 KB ring is 5.8× that (4.3× with 3 of 4 slots in flight), so ring depth is not the limiter.
- **[C] d1 unit quantization.** The old "9% / 20% waste" used the fractional mean of 2.58 experts. With an integer k experts there are 512k units over 132 SMs in phase A and 256k in phase B. Both phases waste **3.0%** for k = 1–4, if units are pooled across SMs. The d1 gap (7.9 µs) is therefore fixed cost and latency, not tile quantization.
- **[V] Fence cost, hard3 vs base:** bs1 +5.5%, bs8 +2.6%, bs16 +2.1%, bs128 +2.1%, bs32 −2.4%, bs256 −0.2%. In score terms that is 5776 → 5857 (+1.4%).
- **[U] Leader inference.** "The leader streams at ~4.1 TB/s" is 3.5·5857/5008 and assumes the leader moves the same bytes. "Marlin reaches ~3.5 TB/s" is not checkable here.

## 3. Attention decode

**Formula.** KV = 2 kv-heads × 64 × (K+V) × 1 B FP8 = **256 B/token** [V]. Real bytes = `B·attended·256 + B·q·36·64·2·2`. "attended" is 2048 for sliding and ctx for full. [C] For agentic loads the real mean length is ctx, because lengths are uniform in ctx·(1 ± 0.075). The SOL's 0.925 share is a lower bound, not the mean.

| case (w) | yours µs | SOL | real MB | TB/s | at 4.0 TB/s |
|---|---|---|---|---|---|
| d1 sliding (46) | 5.18 | 0.11 | 0.53 | 0.10 | 0.13 |
| d1 full (16) | 10.81 | 4.27 | 20.49 | 1.89 | 5.12 |
| d16 full (16) | 87.92 | 63.18 | **327.8** | **3.73** | 81.96 |
| d32 full (16) | 168.49 | 126.35 | **655.7** | **3.89** | 163.91 |
| v1 sliding (46) | 6.77 | 0.12 | **0.60** | 0.09 | 0.15 |
| v1 full (16) | 14.37 | 4.28 | 20.55 | 1.43 | 5.14 |
| v16 full (16) | 100.21 | 63.39 | 328.9 | **3.28** | 82.21 |
| v32 full (16) | 184.36 | 126.78 | 657.7 | 3.57 | 164.43 |

Corrections and checks:
- **[C] Full bs16/32 bandwidth.** It is 3.73 / 3.89 TB/s, not 3.45 / 3.60. The old figures used 303/606 MB, which applied the 0.925 lower-bound share.
- **[C] v1 sliding** reads 0.60 MB (0.53 for d1), not "~4 MB". It is purely latency-bound.
- **[V] Sliding share.** Sliding is 58% of the weighted time in loads d1 and v1 (238.3 of 411.3 µs, and 311.6 of 541.6 µs).
- **[V] Full bs1.** 20.5 MB / 132 SMs = 155 KB/SM, which is about 6 Little's-law rounds of 25.5 KB.
- **[C] "Don't bother with full bs16/32" no longer holds.** v16 full is at 3.28 TB/s. All full bs≥16 cases at 4.0 TB/s would give **−5.1%** (§S8).

## 4. Decode layer

**Formulas** (reference lines 681–697; prefill is identical):
- `dense = 2304·8192 + 8192·1024 + 4096·8192 + unpooled·4096`, where unpooled is 1024 if T ≤ 8, else 8192. This is **65.0 M params / 130.0 MB** at T ≤ 8 [V].
- Router hi+lo = 4·256·8192 = **8.39 MB** [V].
- `bytes = 2·dense + router + touched·28.31 MB + B·attended·share·256 + T·8192·12`.

| case | yours | SOL | distinct* | real MB | TB/s | at 4.0 | glue (b1+b2+route) | MoE row | attn row |
|---|---|---|---|---|---|---|---|---|---|
| d1 sliding | 77.04 | 40.02 | 2.50 | 209.8 | 2.72 | 52.5 | 13.2 | 30.9 | 5.0 |
| d1 full | 83.52 | 44.18 | 2.50 | 229.8 | 2.75 | 57.4 | 13.2 | 22.8 | 11.1 |
| d16 sliding | 134.50 | 76.72 | 7.62 | 422.8 | 3.14 | 105.7 | 12.5 | 61.7 | 7.8 |
| d16 full | 217.92 | 137.46 | 7.44 | 737.0 | 3.38 | 184.3 | 13.6 | 82.5 | 90.2 |
| d32 sliding | 159.47 | 84.51 | 8.94 | 470.2 | 2.95 | 117.5 | 13.2 | 91.9 | 9.1 |
| d32 full | 313.16 | 208.10 | 9.06 | 1112.1 | 3.55 | 278.0 | 14.0 | 94.2 | 171.6 |
| v1 sliding | 117.82 | 62.29 | 7.50 | 352.1 | 2.99 | 88.0 | 12.6 | 58.6 | 7.0 |
| v1 full | 122.43 | 66.44 | 7.50 | 372.0 | 3.04 | 93.0 | 12.7 | 58.7 | 14.5 |
| v16 sliding | 256.20 | 126.61 | 18.38 | 738.5 | 2.88 | 184.6 | 11.1 | 162.1 | 11.7 |
| v16 full | 342.69 | 188.68 | 18.50 | 1061.2 | 3.10 | 265.3 | 10.9 | 168.8 | 104.5 |
| v32 sliding | 317.68 | 143.81 | 21.31 | 842.4 | 2.65 | 210.6 | 17.0 | 205.1 | 15.1 |
| v32 full | 490.45 | 267.18 | 21.38 | 1483.0 | 3.02 | 370.7 | 17.1 | 208.0 | 186.2 |

*distinct = SOL-implied judge `router_distinct`. Profile rows are raw GPU kernel times (including PDL waits); "yours" is the net median.

- **[V] bs1 sliding.** 209.8 MB at 2.72 TB/s. The gap to 4.0 TB/s is 24.6 µs.
- **[V] Glue.** `_boundary1` 4.5 + `_boundary2` 4.4 + `_route_split` 4.3 = 13.2 µs at bs1, and 11–17 µs in every case.
- **[V] Sliding share.** Sliding is 59–73% of each load's weighted time.
- **[V] Large T.** At T ≥ 128 the MoE is 162–208 µs of each case. nvjet kernels (27.3/21.2 at v16, 33.9/25.3/20.4 at v32) are the cuBLAS pooler/unpooler path.
- **[V, inferred]** The `sk2<1,8,4,1,8,1,6>` 18.6 µs row is the fused pooler+router (75.5 MB → 4.06 TB/s). [U] The sk2 → layer mapping is inferred from sizes.
- **[C] The 4-sum RMSNorm trick is already implemented.** gluev2: `_gemm_o` (line 13010) accumulates q0 = Σa², q1 = Σ(αs)², q2 = Σ(αs)(βa), q3 = Σ(βa)². `_bnd1_apply` (line 13056) computes `r = rsqrt(q0/N + 1e-8)` and `r1 = rsqrt((q1 + 2r·q2 + r²·q3)/N + 1e-5)`, which is exactly the identity.
  - [V] Numerically safe: worst fp32 relative error is 1.9e-7 across 12 scale/T combinations, against 1.6e-7 for the direct path (BF16 ulp is 3.9e-3) (§S5).
  - The tuner tries v2 per T (`_graph_time`, lines 13690–13728), but the frozen `NP_GLUEV2` is all False and the judge profile shows `_boundary1`. v2 lost or was never selected.
  - Remaining ideas: re-measure v2 per T on the judge, and fold `_bnd1_apply` into the pooler prologue.
  - Caveat: the epilogue needs the full `a`, which is why `_gemm_o` has no K split (K = 1024), whereas `_boundary1` sums split-K partials.
- **[C] Decode MoE source.** It is np1b v216x (full WAR fence, MID 16), not hard5's read-only fence.

## 5. Prefill layer

- **[V] First-turn share.** 32K-sliding (w 138) is **67.6%** of the first-turn load.
- **[V] The whole hard1 regression is the MoE fence.** Swapping each case's `moe_fused*` row back to the base value gives **215,722 µs**, against a base actual of 216,220 µs (within 0.2%). The serial-path model holds. Per-case MoE Δ: turn1 +27/+16%, turn4 +11/+11%, ctx0 +26%, 32K sliding +6%, 32K full +18%, 64K +6%.
- **[V] Turn1 MoE is memory-bound.** About 1.36K routes on the busiest GPU means all 32 local experts are touched: 906 MB. That is 3.44 TB/s on base and 2.72 TB/s on hard1. AI is 2·1358·50.3M / 906 MB = 151, below the ridge.
- **[C] 16K MoE is close to the BF16 compute ceiling, not "≥540/≥680 with room".** The SOL compute branch gives router_load ≈ 28.9–30.5K routes (3.0 TFLOP). That puts hard1 at **676–773 TFLOP/s** and base at **788–908 TFLOP/s** (80–92% of 989). [U] This assumes the timed routing equals the per-case router_load. So only the fence delta is recoverable there.
- **[V] Dense 16K.** 3.16 TFLOP in nvjet at ~4.01 ms = 785–789 TFLOP/s (~80% of peak).
- **[C] Boundary bytes.** The 1.61 GB per boundary model (16K·8192·12 B) fits `boundary_kernel<…,2>` (460 µs → 3.50 TB/s). It cannot fit `boundary_kernel<…,1>`: 281 µs would mean 5.72 TB/s, above peak. That kernel moves at most ~1.35 GB at 4.8 TB/s, so the model over-counts it.
- **Attention exps** (16 heads × q × keys, causal in-block). [U] MUFU floor at 4.18 T/s. [V] FP8 feed is 1979T / 256 FLOP per exp = 7.73 T exp/s = 1.85 × MUFU, so exp is the attention limiter.

| case | exps | MUFU floor | FP8 floor | attn_fwd | MUFU util [C] |
|---|---|---|---|---|---|
| ctx0 full | 2.15 G | 514 µs | 278 | 825.5 | 62% (was 65) |
| 32K full | 10.74 G | 2568 | 1389 | 3844.8 | 67% (was 70) |
| 64K full | 19.33 G | 4622 | 2500 | 6716.6 | 69% (was 72) |
| 32K sliding | 0.54 G | 128 | 69 | 296.8 | 43% |

- **[C] Exp offload already exists.** `attn_fwd_kernel` EXPMODE 16 (degree-3 FA4-style `exp2_poly`, line 3987) and EXPMODE −1 (`ex2.approx.f16x2`, two exps per MUFU op, line 3974) are both in the file. The scored profile launches `attn_fwd_kernel<3, 0, …>` (NWG 3, EXPMODE 0, all exps on fp32 MUFU). The task is selection or tuning, not implementation.
- **[V] Dead fallbacks.** The cp.async fallbacks (lines 1495/2127/2645/5475, inside `#else` of the TMA path) are dead on sm_90. [C] The MoE file's line is 984, not 962.

## 6. bf16_proj

- **Formulas.** `bytes = n·k·2 + m·k·2 + m·n·2`, `flops = 2mnk`. The router is hi+lo, i.e. 2 × 256×8192. All of these reproduce the okc SOL exactly [V].
- **[V] Fixed cost over SOL.** qkv +1.58 µs (m1) to +7.82 (m256). o +1.6 to +4.03. Router 3.66 µs (m1) to 8.23 (m256) against a SOL of 1.75–2.68.
- **[V] m256 compute.** 50.5 GFLOP in total, which is 51 µs at 989. qkv AI is 224 and pooler/unpooler AI is 234, all compute-bound.
- **[C] Fixed-cost fit.** "1.6 µs + bytes/4.8" is a two-point fit (qkv and o at m1). A 5-layer least-squares fit gives 2.51 µs + bytes/6.07 TB/s, which is unphysical because the pooler net is below SOL. Treat the fixed cost as **1.6–2.5 µs** per kernel.
- **[V] Leader gap.** −8.3% from 3218 (−6.6% from 3160).

## 7. Ranked next steps

Every gain is computed by changing per-case times and recomputing `score_us` with the real formula (§S8). The targets themselves are assumptions.

| # | Action | Problem | Gain via formula | Change vs old ranking |
|---|---|---|---|---|
| 1 | Submit MoE hard3 (5857) — your call | MoE | 6968 → 5857, **−15.9%**, #282 → ~#99 | rank text corrected |
| 2 | Submit prefill hard1 (228.1K) — your call | prefill | 258.5K → 228.1K, **−11.7%**, #209 → ~#82 | rank added |
| 3 | MoE HBM efficiency 3.5 → 3.8 / 4.0 TB/s (diagnose first: globaltimer stamps, ncu dram%) | MoE (+decode) | **−12.7% / −17.1%** (4856 < leader 5008); decode MoE at T≥128 to 4.0: −2.5% | **up from #6** (old: "≤ −10% MoE, −4% decode") |
| 4 | Attention bs1 latency: sliding 5.18/6.77 → 3.0/3.5, full 10.81/14.37 → 7.0/9.0 | attention | **−16.4%** (half-way: −7.5%) | old −18% was a log-sum |
| 5 | Prefill: recover the MoE fence cost (cheaper legal fence or ring change) | prefill | −2.7% (half) to **−5.4%** (full); full recovery is validated at 215.7K | same |
| 6 | Prefill: benchmark/select EXPMODE 16 or −1 at the scored shapes | prefill | **−2.0% / −3.4%** if attn_fwd −15% / −25% [U] | **up from #9**; code exists, so cheap |
| 7 | Attention full bs≥16 to 4.0 TB/s (v16 full is at 3.28) | attention | −5.1% | **new** (was "don't bother") |
| 8 | Decode glue: re-measure gluev2 per T on the judge; fold `_bnd1_apply` into the pooler prologue; route_split into the MoE prologue | decode | −4 / −8 µs at T ≤ 32 → **−2.2% / −4.4%** | 4-sum is already done |
| 9 | bf16: router to 1.6 µs + SOL; custom m128/256 pooler/unpooler | bf16 | −2.5%; −4.0% (all cases at 1.6 + SOL caps at −12.1%) | same |
| 10 | Decode: in-call L2 prefetch of pooler weights during sliding attention | decode | −4 µs at bs1 sliding → **−1.1%** | was ~−1.5% |
| 11 | Prefill boundary fusion into GEMM epilogues | prefill | −400 µs per 16K case → **−1.3%**; removing both boundary kernels (741 µs) ≈ −2.4% (linear scaling) | **down from −3–5%** |

**Don't bother:**
- A second router stream: the router is already fused with the pooler.
- `attn_combine2`: its time is PDL wait.
- Prefill dense GEMMs: already at ~80% of peak.
- 16K MoE kernel tuning beyond the fence: already at 80–92% of BF16 peak on base.
- d1 MoE tile quantization: only 3%.

## 8. Still unverifiable from code and okc output

- The 0.7 µs DRAM latency, the MUFU 16/clk/SM rate, and FP8 at 1979 TFLOP/s (spec assumptions).
- The leader's 4.1 TB/s figure (it assumes the same bytes) and the Marlin 3.5 TB/s figure.
- Whether a cheaper fence is legal (that needs the reviewers who required the fence).
- The sk2 → layer mapping (inferred from sizes).
- Prefill MoE TFLOP/s depends on the per-case router_load equalling the timed routing.
- Whether EXPMODE 16 / −1 actually helps on the H200. It needs a judge check; the 5070 Ti is not the H200.
- All gain targets in §7 (3.0 µs sliding, 4.0 TB/s and so on) are design targets, not measurements.

## 9. How to reproduce

```bash
cd ~/Documents/Repos/MuseSparkKernelChallenge
export PATH=~/.okc/bin:$PATH
.venv/bin/python dev/research/verify_math_2026-10-28.py            # full run, 200 MC seeds, live leaderboards
.venv/bin/python dev/research/verify_math_2026-10-28.py --mc 1000  # tighter MoE distinct estimates
.venv/bin/python dev/research/verify_math_2026-10-28.py --no-okc   # offline (skips §S9 rank lookup)
```

- Sections: S1 scoring, S2 MoE, S3 attention, S4 decode, S5 the 4-sum identity, S6 bf16, S7 prefill, S8 gains via the formula, S9 board ranks.
- To evaluate a new candidate, add its profile JSON to `PROFILES`. To test a new idea, add a row in `sec_gains` with a lambda `(i, rec, profile_rows) → new µs`.
- Inputs: the profile JSONs listed in `PROFILES`, `problems/*/reference.py`, and `okc leaderboard <board> --json`. No GPU, no submit or check.
