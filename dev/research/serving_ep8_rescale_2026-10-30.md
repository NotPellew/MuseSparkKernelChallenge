# Serving rehearsal (window A, shard62): EP8-corrected per-step budget, 2026-10-30

Desk analysis, read-only. No box, no `okc`. Sources: `h200/results/serving_rehearsal/shard62/{report_shard62.md,summary_shard62.json,*/prof/*.trace.json.gz,*/server.log}`,
`problems/moe_w4a16/TASK.md`, `problems/moe_w4a16/unitready/profiles/cand_push_c1b.484c98915dbc4045.{txt,json}`, `serving/RECON_2026-10-27.md` §2.3.
Labels: **MEASURED** = read from a file; **DERIVED** = my arithmetic, formula given. Scratch scripts were in `/tmp/ep8scratch` (not kept).

## 0. Verdict first

| question | answer |
|---|---|
| Is MoE still the largest single bucket after correction? | **Yes at c >= 4 (both methods). At c = 1 NO for our arm: dense `target_gemm` (5.6 ms) is >= corrected MoE (3.4 A / 4.1 B ms).** |
| Does the "57-68 % MoE" figure survive? | **No.** Corrected MoE share of OUR step: A 27 / 44 / 63 / 70 %, B 31 / 41 / 47 / 46 % at c = 1 / 4 / 16 / 32. Stock: A 29 / 47 / 76 / 82 %, B 43 / 48 / 70 / 71 %. The two methods disagree on size at c >= 16 by a lot (A is not credible there, see §5). |
| Corrected ours/stock step ratio | B: 0.62 / 0.72 / 0.58 / 0.54 (vs measured-in-rehearsal 0.72 / 0.77 / 0.65 / 0.61). A: 0.73 / 0.77 / 0.66 / 0.60 (about unchanged). Our MoE win is not an artefact of the 8x routing; with Method B it is larger. |
| Next lever after MoE (ours, B, V0) | 1) `target_gemm` (dense q/kv/o/gate, pre/post_expert_proj, router): 5.6-7.4 ms = 25-42 % of the corrected step. 2) `target_other` (norms, casts, residual gates, routing): 1.9-3.1 ms. 3) attention 1.0-2.1 ms. lm_head/8 and drafter are < 1 % each (but see the second vocab GEMM, §6). |
| Remaining MoE headroom (ours) | to the problem's floor (TASK.md): 1.8 / 3.5 / 4.9 / 6.9 ms = 14 / 18 / 21 / 23 % of the corrected B step. So MoE stays the biggest *single-kernel* lever for c >= 4, but its ceiling is now ~1/5 of the step, not 2/3. |

## 1. Tokens per request the TARGET MoE sees per verify step: 8, not 9

- MEASURED, `ourswgs/server.log:126`: `Capture target verify CUDA graph begin ... num_tokens_per_req=8, bs=[1..32]`; flags `--speculative-num-draft-tokens 8` (`rehearse.py:58`).
- MEASURED in source, `serving/sglang/.../speculative/dflash_worker_v2.py:2622`: `global_num_token_non_padded_cpu = bs * block_size`; `spec_utils.py:98-120` `target_verify` -> `get_num_tokens_per_req_for_target_verify`. RECON §2.3 reaches the same ("T per GPU = 8 x concurrency, not 9"). The block = current token + 7 draft tokens, all 8 go through the target; there is no 9th row.
- So the target MoE sees **T = 8c** rows per step: c = 1 / 4 / 16 / 32 -> T = 8 / 32 / 128 / 256. (The drafter runs another 8c rows, in its own small bucket.)
- In the rehearsal each row has 8 routes into 32 local experts: R_reh = 8 * T = 64c. Real EP8: top-8 of 256, one rank holds 32 -> E[local routes per row] = 8*32/256 = 1, R_real = T = 8c (uniform routing).
- NOTE for the next reader: the TP8 attention keeps all c requests on every rank, so "per GPU" T is 8c for the whole batch (as in RECON), not 8c/8.

## 2. Inputs (all MEASURED)

Per-step buckets, median of 23 profiled steps (`summary_shard62.json` -> `decisions.D6.profiles`), in ms. "step" = profiled step; the sum of all buckets, including idle, equals it. `rest` = step - moe - lm_head.

| arm | c | step | moe | attention | lm_head | target_gemm | target_other | drafter | unattributed | idle | accept+select+memcpy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stock | 1 | 31.71 | 18.87 | 1.06 | 0.80 | 5.54 | 4.41 | 0.19 | 1.60 | 0.98 | 0.03 |
| stock | 16 | 52.29 | 39.18 | 1.43 | 0.85 | 5.64 | 2.84 | 0.22 | 1.85 | 0.74 | 0.07 |
| stock | 32 | 88.17 | 71.29 | 1.93 | 1.20 | 6.71 | 3.85 | 0.29 | 2.44 | 0.72 | 0.10 |
| ours | 1 | 22.82 | 12.99 | 1.02 | 0.81 | 5.56 | 1.88 | 0.19 | 1.61 | 0.51 | 0.03 |
| ours | 16 | 34.52 | 21.39 | 1.54 | 0.87 | 6.02 | 2.36 | 0.22 | 1.91 | 0.60 | 0.08 |
| ours | 32 | 53.65 | 36.68 | 2.11 | 1.20 | 7.36 | 3.10 | 0.30 | 2.57 | 0.59 | 0.11 |

- **c = 4 has no profile** (traces exist only for c = 1/16/32). For c = 4 I linearly interpolate every NON-MoE bucket between c = 1 and c = 16 (weight 3/15 on c = 16) and take MoE_reh = unprofiled rung step (33.52 / 25.70 ms) - interpolated non-MoE. **DERIVED, weak; treat c = 4 rows as a guide only.**
- 62 MoE layers (62 `moe_fused` calls/step in our trace, 124 Marlin calls = 2 GEMMs/layer in stock) -> rehearsal per layer: stock 304 / 632 / 1150 us, ours 210 / 345 / 592 us at c = 1 / 16 / 32 (DERIVED = bucket/62).
- Judge MoE board file `cand_push_c1b` (job 484c98915dbc4045), judge `median_ns` per shape, us (MEASURED):

| judge shape | T | sglang | ours c1b | floor (TASK.md) | kernel time in our profile txt |
|---|---|---|---|---|---|
| bs 8 (verify 1) | 8 = c1 | 147.04 | 66.24 | 37.32 | 84.7 |
| bs 32 (decode 32) | 32 = c4 | 206.26 | 126.90 | 70.76 | 135.7 |
| bs 128 (verify 16) | 128 = c16 | 460.26 | 179.53 | 101.34 | 153.0 |
| bs 256 (verify 32) | 256 = c32 | 623.95 | 220.61 | 108.94 | 200.7 |

**All four c map onto an exact judge bs (T = 8c in {8, 32, 128, 256}); no interpolation was needed.** The c = 4 point uses the bs = 32 *decode* shape (the shape is the same M; load label differs).

## 3. Method A: KernelLab's bytes ratio (DERIVED)

Formulas: `E(R) = 32 (1 - (31/32)^R)`; `s = E(8c) / E(64c)`; `MoE_A = MoE_reh * s`; `lm_head_A = lm_head / 8` (embed: gather cost does not scale with vocab; trace shows 3-7 us, ignored); `step_A = MoE_A + lm_head/8 + (step - moe - lm_head)`. Everything else unchanged.
This ignores compute scaling: the rehearsal has 8x more token-expert pairs, which matters once the kernel is no longer weight-bandwidth bound (c >= 16, see §5).

| arm | c | orig step ms | orig MoE ms (%) | E_reh -> E_real (s) | A: MoE ms | A: step ms | A: MoE share |
|---|---|---|---|---|---|---|---|
| stock | 1 | 31.71 | 18.87 (59.5 %) | 27.8 -> 7.2 (x0.258) | 4.87 | 17.01 | 28.6 % |
| ours | 1 | 22.82 | 12.99 (56.9 %) | 27.8 -> 7.2 (x0.258) | 3.35 | 12.47 | 26.9 % |
| stock | 4* | 33.52 | 19.09 (57.0 %) | 32.0 -> 20.4 (x0.638) | 12.18 | 25.90 | 47.0 % |
| ours | 4* | 25.70 | 13.69 (53.3 %) | 32.0 -> 20.4 (x0.638) | 8.74 | 20.03 | 43.6 % |
| stock | 16 | 52.29 | 39.18 (74.9 %) | 32.0 -> 31.5 (x0.983) | 38.51 | 50.87 | 75.7 % |
| ours | 16 | 34.52 | 21.39 (62.0 %) | 32.0 -> 31.5 (x0.983) | 21.02 | 33.39 | 63.0 % |
| stock | 32 | 88.17 | 71.29 (80.9 %) | 32.0 -> 32.0 (x1.000) | 71.27 | 87.10 | 81.8 % |
| ours | 32 | 53.65 | 36.68 (68.4 %) | 32.0 -> 32.0 (x1.000) | 36.66 | 52.59 | 69.7 % |

(*) c = 4 interpolated, see §2. Note: with width 8, at c >= 16 even the *real* EP8 load touches ~all 32 local experts (E_real = 31.5 at c = 16), so the bytes ratio predicts no MoE reduction. This is KernelLab's own 20261030-zj numbers re-done with the verify width included (their bs16 figure of 12.6 experts is for width 1).

## 4. Method B: measured MoE times at the real per-GPU load (DERIVED from MEASURED)

Formula: `MoE_B = judge_median_us(bs = 8c) * 62 / 1000` ms, stock <- "sglang" column, ours <- "yours" (c1b) column; `step_B = MoE_B + lm_head/8 + rest` (same rest as Method A).

| arm | c | T | judge bs | us/layer (judge) | rehearsal us/layer | B: MoE ms | B: step ms | B: MoE share |
|---|---|---|---|---|---|---|---|---|
| stock | 1 | 8 | 8 | 147.0 | 304 | 9.12 | 21.26 | 42.9 % |
| ours | 1 | 8 | 8 | 66.2 | 210 | 4.11 | 13.23 | 31.1 % |
| stock | 4* | 32 | 32 | 206.3 | 308 | 12.79 | 26.50 | 48.3 % |
| ours | 4* | 32 | 32 | 126.9 | 221 | 7.87 | 19.16 | 41.1 % |
| stock | 16 | 128 | 128 | 460.3 | 632 | 28.54 | 40.89 | 69.8 % |
| ours | 16 | 128 | 128 | 179.5 | 345 | 11.13 | 23.50 | 47.4 % |
| stock | 32 | 256 | 256 | 624.0 | 1150 | 38.69 | 54.51 | 71.0 % |
| ours | 32 | 256 | 256 | 220.6 | 592 | 13.68 | 29.60 | 46.2 % |

Sensitivity (DERIVED): using our profile-txt kernel times (84.7 / 135.7 / 153.0 / 200.7 us) instead of the judge medians for ours changes ours-MoE to 5.25 / 8.41 / 9.49 / 12.44 ms and the ours/stock ratio to 0.68 / 0.74 / 0.53 / 0.52. Judge-median vs profile-kernel differ by -15 % .. +25 % depending on the shape; treat B's ours-MoE as +-15 %.

### Corrected ours/stock step ratio

| c | rehearsal as measured (profiled step) | A | B (judge) | B (ours at profile-txt time) |
|---|---|---|---|---|
| 1 | 0.720 | 0.733 | 0.622 | 0.676 |
| 4* | 0.767 | 0.773 | 0.723 | 0.743 |
| 16 | 0.660 | 0.656 | 0.575 | 0.534 |
| 32 | 0.608 | 0.604 | 0.543 | 0.520 |

(The unprofiled rung ratios in the report are 0.723 / 0.767 / 0.654 / 0.609; the profiled ones agree within 0.007.)

## 5. A versus B: where they agree and where not

- **Agree (within 0.03 on the ratio, 2 pts on share) on the qualitative picture**: MoE is the biggest bucket at c >= 4; the ours/stock ratio stays in the 0.55-0.77 range; the 57-68 % share is too high for ours.
- **c = 1: B is 1.2x (ours) to 1.9x (stock) higher than A** (4.11 vs 3.35 ms; 9.12 vs 4.87 ms). A is the *average-expert-bytes* view; B uses the judge's busiest-GPU routing at bs = 8. Plausible: at 8 rows the busiest rank holds more distinct experts than the uniform mean (7.2), and Marlin pays per-expert block padding.
- **c >= 16: A is not credible.** It predicts the MoE does not shrink (x0.98-1.00), i.e. 8x the token-expert pairs cost nothing. Measured B says ours is 345 -> 180 us/layer (c = 16) and 592 -> 221 (c = 32), a 1.9-2.7x drop. The rehearsal kernel is compute/issue-bound there, not weight-bound. A is a floor on the reduction, not an estimate.
- Third cross-check, **"A+" (DERIVED, 2-point fit, weak)**: fit `us/layer = icpt + slope * routes` on the rehearsal's c = 16 and c = 32 points (routes 1024, 2048), then evaluate at the real route count (128, 256). Ours: icpt 98 us, slope 0.241 us/route -> 129 / 160 us/layer at c = 16 / 32 (B: 180 / 221; profile-txt: 153 / 201). Stock: icpt 114, slope 0.506 -> 179 / 244 us/layer (B: **460 / 624**). So for ours A+ and B agree to 20-30 % (B higher = skew, as expected); for **stock, B is 2.5x higher than A+**. This means the judge's SGLang baseline under skewed routing is much slower than the rehearsal's Marlin under uniform routing. Consequence: **B overstates stock's corrected MoE if real routing is closer to uniform** (or if the judge baseline recipe differs from the rehearsal's Marlin path), which would push the corrected ours/stock ratio *back toward* A (~0.60-0.66 at c = 16/32). The honest range for the corrected ratio at c = 16-32 is **0.54-0.66**.
- Skew direction: in EP8 every layer waits for the busiest rank, so "this GPU is the busiest" (TASK.md) is the correct *step-gating* load, not an optimistic one. It is an upper bound only for the average rank. I count B as roughly right for step time and A+ as the uniform-routing lower end.

## 6. Corrected budgets by bucket (ours, Method B, ms; DERIVED)

| c | MoE | target_gemm | target_other | attention | unattributed | idle | lm_head/8 | drafter | step | MoE share | biggest non-MoE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 4.11 | 5.56 | 1.88 | 1.02 | 1.61 | 0.51 | 0.10 | 0.19 | 13.23 | 31 % | target_gemm 42 % |
| 4* | 7.87 | 5.65 | 1.98 | 1.12 | 1.67 | 0.53 | 0.10 | 0.20 | 19.16 | 41 % | target_gemm 29 % |
| 16 | 11.13 | 6.02 | 2.35 | 1.54 | 1.91 | 0.60 | 0.11 | 0.22 | 23.50 | 47 % | target_gemm 26 % |
| 32 | 13.68 | 7.36 | 3.10 | 2.11 | 2.57 | 0.59 | 0.15 | 0.30 | 29.60 | 46 % | target_gemm 25 % |

Stock under B: target_gemm is 5.5-6.7 ms in both arms (unchanged, as it is not MoE), so the same ranking holds, with MoE 43-71 %.

- **Second vocab-sized GEMM (MEASURED in the traces, parsed with `analyze_trace.py`'s loaders):** each step also runs one more `nvjet_*` GEMM of the head's size in a non-target launch (801 / 825 / 1066 us per step at c = 1 / 16 / 32, ours), which the analyzer files under `unattributed`. It is almost certainly the drafter's logits GEMM over the same 202048 vocab. Also vocab-proportional per step: three post-logit kernels (softcap, copy, cast; 12 / 149 / 301 us) and the FlashInfer RadixTopK sampler (57 / 133 / 269 us). The task said to scale lm_head by 1/8; if all of these also shrink 8x (they would with a vocab-parallel head), the corrected step drops a further 0.8 / 1.0 / 1.4 ms (c = 1/16/32, ours) and the MoE shares become B 33 / 43 / 49 / 49 %, A 29 / 45 / 65 / 72 %; ratios move by <= 0.015. (Variant "V+", DERIVED; the 1/8 for these extra kernels is an assumption: real TP8 would also add an all-gather of logits.)
- **Not in any budget: communication.** Real TP8/EP8 adds per-layer all-reduce / all-to-all (not in the single-GPU rehearsal, not in the judge shapes). Adding it can only lower every compute share, MoE included.

## 7. Uncertainty, explicitly

1. **Uniform routing (A and the E formula).** Real routers are skewed; A under-counts distinct experts on the busiest rank. B is the only method that includes skew, and only for the judge's synthetic skew.
2. **Stock under B** may be inflated (§5): the judge's SGLang baseline at skewed routing is 2.5x the A+ extrapolation from the rehearsal's Marlin. Ranking of *levers inside our arm* is robust to this; the *stock-relative ratio* is not (0.54-0.66 at c >= 16).
3. **Judge median vs serving kernel time:** judge times are single-layer, graph-replayed; serving runs 62 distinct-weight layers back to back (HBM-cold, PDL/launch overlap differ). Judge-vs-profile spread for ours: -15 % .. +25 %.
4. **Verify width = 8** is firm (MEASURED), but acceptance in the rehearsal is ~1.0 token/verify (random drafter). With real acceptance (4.3/8, RECON) steps/token drop ~4x; the *budget per step* here is unaffected, per-token numbers are not computed.
5. **c = 4** is interpolated (§2).
6. The rehearsal's other buckets are real-rank shapes (TP8-sharded heads, replicated pooler), so I left them unchanged; "unattributed" and "target_other" are heuristic buckets (see `analyze_trace.py`), and some `target_gemm` kernels (a cutlass_80 s1688 TF32 GEMM at 1.4 ms/step at c = 1, probably router/pooler in fp32) have not been audited here. That 1.4 ms alone is 10 % of our corrected c = 1 step; worth one look before ranking the lever.
7. No profile exists for a real EP8 rank; the clean falsifier is the one KernelLab proposed (top-1 local routing shard variant), which would replace B with a direct measurement of the MoE time at ~1 route/token (uniform routing). Not run.

## 8. Bottom line

**MOE-FIRST still holds for c >= 4 but is much weaker than the rehearsal says**, and does **not** hold at c = 1 for our arm. After EP8 correction our MoE is ~45 % of the step at c = 16/32 (Method B; 63-70 % only if you trust A, which cannot be right at large c), ~41 % at c = 4 and ~27-31 % at c = 1, where dense `target_gemm` (5.6 ms, 42 %) is bigger. The corrected stock MoE share stays high (43-82 %), so the stock-vs-ours step win is real and, under B, bigger (0.54-0.62 vs 0.61-0.72) than measured; the credible range for c = 16-32 is 0.54-0.66.
Next lever, in order: **(1) dense `target_gemm`** (~6-7 ms, 25-42 % of the corrected ours step, same cost in both arms and nearly flat in c), **(2) `target_other`** (norms/casts/residuals, 1.9-3.1 ms, fusable), **(3) attention** (1.0-2.1 ms), then MoE headroom itself (1.8-6.9 ms to the floor). lm_head/8 and the drafter are noise, but the draft head's vocab GEMM + sampler tail (~0.8-1.4 ms before any 1/8) deserve a check on whether they really are vocab-sharded in the real EP8 build.
Rank-order recommendation: keep the MoE work going for the c >= 16 rungs, but a dense-GEMM / pooler audit is now at least as valuable as further MoE squeezing at c = 1-4, and no further serving lever should be sized from the rehearsal's raw shares.

## Addendum (T3, 2026-10-30 ~22:10 CET): KernelLab 30zk caveats, made explicit
- R = LOCAL routes per step: tokens × k × (32 / 256) = tokens under uniform EP8 routing (§ line 22). In general it's tokens × k / 8 only on average; skew moves it per rank.
- Two opposite skew effects on Method A's bytes: (i) a skewed router concentrates routes on fewer experts, so uniform E(R) OVER-counts distinct experts for a given R (KernelLab: "an upper bound on bytes at small / mid c"); (ii) the busiest rank receives MORE routes R than the average (this report §103: step time is gated by the busiest rank, so B's busiest-GPU load is the right step-gating load). The net sign for a real EP8 rank is unmeasured; the top-1-local-routing shard variant (window B "later") settles it.

## Addendum 2 (T3, 2026-10-30 ~22:20 CET): the "1.4 ms fp32/TF32 GEMM" identified (desk, existing traces; KernelLab 30zl ask)
- Kernel: `cutlass_80_tensorop_s1688gemm_64x64_32x6_tn_align4` (TF32 tensor-op), grid [1, 1, 52] (split-K 52), block 128, 90 regs, 96 KB smem. 1488 launches in the c = 1 trace = 24 steps × 62 layers, so **one per layer per step**, median 22.3 µs (ours 22.3, stock 22.2).
- **Identity: SGLang's MoE router-logits GEMM.** On its stream the sequence repeats per layer: s1688 GEMM → `cublasLt::splitKreduce_kernel<…float…>` → `sglang::muse_spark::routing_kernel<RoutingTrait<8,…>>` → the next layer's GEMM. Shape [T = 8, 8192] × [8192, 256] in fp32 math via TF32 (~8.4 MB fp32 weights per layer → 22.3 µs ≈ 0.38 TB/s, vs ~1.75 µs at 4.8 TB/s). CUDA-graph launched, so there's no parent cpu_op in the trace.
- **It runs on its own stream and is 100 % overlapped by kernels on the other streams at c = 1 (both arms, MEASURED from the trace intervals).** So it is NOT additive step time: its cost is at most contention (HBM / SMs) with what it overlaps. At c = 16 no s1688 kernel appears (another kernel takes the router GEMM).
- **Consequence for the budget:** the step-split buckets sum kernel durations over 3 streams, so side-stream work (this router GEMM, maybe more) is over-counted in the shares. Before ranking serving levers, re-bucket on the critical path (the main-stream union / per-stream busy), not on summed durations.
- Lever note (serving, CLAIMED): a bandwidth-bound true-FP32 router GEMV would be ~10× faster and MORE precise than TF32. But since it is fully overlapped, its value is only the contention it removes. Low priority unless the critical-path re-bucket says otherwise.
