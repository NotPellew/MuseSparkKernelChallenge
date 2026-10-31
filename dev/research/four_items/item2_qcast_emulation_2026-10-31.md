# Item 2: Q-cast numerics emulation (T3 part), 2026-10-31

Plan: `dev/research/plans/four_items_merged_plan_2026-10-31.md` (md5 9c29ba0c, item 2 + disagreement 2). Script: `item2_qcast_emulation.py` (modes `pin`, `run`), aggregation `item2_qcast_summarize.py`, raw per-cell data `item2_qcast_results.csv` (1632 rows), hardware pin result `item2_pin_result.json`. Run under `dev/gpurun` on the local RTX 5070 Ti, CPU/GPU torch only, no H200, no okc, no git. Labels: **MEASURED** = my run or file:line read; **CLAIMED** = from documentation/comments or not verified here.

## Result in one paragraph

**ITEM2 EMULATION: NO BOX NEEDED.** Our Q cast is the same operation as the spec's E4M3 reference (q_len 8, prefill) or finer than it (q_len 1: FP16, no E4M3 rounding at all). Over 1632 cells (3 problems x scored shapes x 17 input settings x 3 seeds) the gate gave 0 FAIL, 0 SPEC-LIMIT, 0 WATCH, 0 non-finite, 0 cells over tolerance. The largest error ratio of any of our variants against the spec's E4M3 reference, both measured against the FP32 gold, is 1.23 (gate threshold 2.0), and that maximum is the staged-FP16 double-rounding variant, which is within the same band as the SGLang-like cast (1.36). This holds for every candidate semantics I enumerated, so the verdict does not depend on one reading of the code.

## 1. The exact Q quantization code (MEASURED, file:line)

Common structure in all three problems and in the SGLang baseline: the query is **RMS-normalised per head row first** (eps 1e-5, `rsqrtf`), RoPE is applied on sliding layers, and only then is it cast. There is **no per-tensor, per-head or per-row scale** on the cast in any of them (no `q_descale`, no amax). The cast sees a unit-RMS row of 64 values: sum(x^2) = 64 * ms/(ms+eps) < 64, so **|q| < 8 always** (RoPE rotates pairs, preserving the norm). **Saturation at 448 can never fire**, and the heavy tail of the raw input cannot reach the cast. What an outlier does is shrink the other 63 dims toward E4M3's subnormals (step 2^-9), identically in ours and in the spec. Measured max |qn| over all cells: 7.9999 (MEASURED, `qmax` column).

### attention_decode board file `problems/attention_decode/rebase/cand_vj_hard3.py` (md5 8c222e43, `h200/BOARD.json` "attention")
- Scale/norm: `rsqrtf(ss * (1.f/64.f) + 1e-5f)`, per query row (head x token), `cand_vj_hard3.py:2591` (QP16 path), `:2632` (8-thread path). Then RoPE (`:2597-2604`, `:2636-2644`). No further scale: `qsc = (L == 8 && OKC_SM90 && OKC_Q8RAW) ? 1.f : sl2` at `:2650`; `OKC_Q8RAW 1` at `:418-419` ("keep it unit-RMS like SGLang does ... and scale the scores instead", comment `:2646-2649`). The score scale `ssc = sl2` is applied after QK^T (`:2978`).
- **q_len 8 (sm_90, scored verify shapes)**: rounded to E4M3.
  - QDIRECT path (per-request kernels; `QDIR` at `:2350`, `OKC_S2 = 0` at `:695` so S2 is off): `e4m3x4f` = `cvt.rn.satfinite.e4m3x2.f32` (RNE, saturating), straight from the fp32 value, `:1270-1287`, used at `:2607-2608` (QP16) and `:2657`.
  - Staged path (flat/WS kernels, `QDIR` false): `pack_h2(x * qsc)` = `__floats2half2_rn` (fp32 -> f16, RN) at `:2746`, then `pack_e4m3x4` = `__nv_cvt_halfraw2_to_fp8x2(..., __NV_SATFINITE, __NV_E4M3)` (f16 -> E4M3, RN, saturating) at `:1307-1313`, called at `:2953-2956`. This is a **double rounding** (fp32 -> f16 -> e4m3).
  - I could not tell from the code alone which shapes take the staged path (kernel selection is in the launcher plan), so both are gated, worst case.
- **q_len 1 (scored decode shapes)**: **not rounded to E4M3.** The query is pre-scaled to log2 units and stored as f16 (`pack_h2(x * sl2)`, `qsc = sl2`, `:2650`, `:2746`), loaded as f16 A fragments (`qa[4][2]`, `:2783-2790`) into `mma.sync ... f16.f16.f32` (`mma_f16`, `:2835-2836`). K E4M3 -> f16 is exact (`cvt2`, `:925`). `mma_fp8` (`:986`) is defined and never called (grep, MEASURED). The f16 L=8 fallback at `:3728-3788` is the non-PV8 path.
- Saturation/clamping: only the PTX `satfinite` (448). Nothing else.

### decode_layer stack10 `problems/decode_layer/stack/stack10/cand_stack10.py` (md5 1c7a451e)
- Scored path: `kernel_fn` uses the **same fused CUDA attention kernel** (`agent_attn` for `q_len in (1, 8)`, `_supported7` `:14850`, dispatch `:15109-15130`); its Q pass is textually identical to hard3's (diff of the Q-pass region and `e4m3x4f` / `pack_e4m3x4`, MEASURED; line numbers = hard3's + 85, approx.): norm `~:2676/:2717`, `qsc` `:2735`, `e4m3x4f` `:1356-1372`, `pack_e4m3x4` `:1392-1398`, QDIR `:2435`, staged `:3040-3041`. Same semantics as above: q_len 1 f16, q_len 8 E4M3 direct or staged.
- Fallback (only when `att_ok` is false or `_att_fits7` fails, not a scored path): Triton `_qk_prep` (`:13687-13739`) writes `q8 = _f32_to_e4m3(rq-normalised, RoPE'd q)` (saturating, RNE normals, **round-half-up subnormals**, `:13664-13682`), passed to FA3 `state["fa3"]` at `:15158-15171`. MEASURED: this port differs from RNE in 11 of 4.2M test values, all in the subnormal range (ties), i.e. nothing.

### prefill board file `problems/prefill_layer/rebase/cand_vj_hard2b.py` (md5 ee8a93c7)
- Triton `_qk_prep_kernel` (`:301-342`): `rq = tl.rsqrt(mean(q^2) + 1e-5)`, RoPE, `_to_e4m3(qe)` (`:279-289`, RNE, saturating at 448, code <= 126). CUDA twin `qk_prep_kernel` (`:3378-3440`): `qk_norm_rope8` (`rsqrtf(ss/64 + 1e-5)`), `qk_e4m3x2` = `cvt.rn.satfinite.e4m3x2.f32` (`:3383-3387`). No scale on the cast; the 5.473 factor is folded into the softmax scale (as SGLang does). MEASURED: the Triton port equals torch RNE+sat bit for bit on 4.2M values (0 mismatches).

### Spec / reference / SGLang path
- Reference: `problems/{attention_decode,decode_layer,prefill_layer}/reference.py`. The E4M3 reference rounds the **normalised query before the 5.473 factor**: attention `ref_kernel` `(q / qk_scale_factor).to(float8_e4m3fn).float() * qk_scale_factor` (`attention_decode/reference.py:312`); decode/prefill `_attention`: `q.to(query_dtype).float() * qk_scale_factor` (`reference.py:371-372`). torch's cast is RNE and not saturating (1e4 -> NaN, MEASURED), irrelevant here as |q| < 8. The judge's own reference query is bf16.
- Bound: `checks.query_precision_bound`: `min(0.15, max(0.03, 2.5 * e4m3_err + slack))`, slack 0.015 for attention (`attention_decode/reference.py:34-36`), none for the layer problems (`decode_layer/reference.py:656`); err = rel-L2 of the E4M3 reference vs the bf16 reference.
- SGLang baseline: `problems/attention_decode/baseline.py:112` `q=q.view(tokens, hq, d).to(FP8)` on the FusedQKNorm output (normalised, RoPE'd, no q_descale passed `:107-124`). So also a plain unscaled RNE cast of the unit-RMS query. Whether FusedQKNorm outputs bf16 (a bf16 -> e4m3 double rounding) is **CLAIMED**, not verified (the SGLang source is not in this checkout); I emulate it as `sgl_like`.
- Hardware pin (MEASURED, `item2_pin_result.json`, 4,195,072 values incl. every E4M3 midpoint +-1 fp32 ulp and values beyond 448): the exact PTX `cvt.rn.satfinite.e4m3x2.f32` (the kernels' operand form, Triton inline asm on the 5070 Ti) equals torch's RNE cast with a +-448 clamp: **0 mismatches**; `cvt.rn.f16.f32` + `cvt.rn.satfinite.e4m3x2.f16x2` equals `e4m3(f16(x))`: 0 mismatches; it differs from the direct cast on 0.27% of values (the double-rounding cost), saturates at 448. sm_120 here, sm_90 in the kernels: same PTX instruction semantics (CLAIMED across architectures, PTX ISA defines them identically).

All semantics are pinned from the code (no defaulting to FAIL needed), plus the verdict is checked against every alternative reading (below).

## 2. Method

Emulated, per request, in FP32 (reference semantics): `q` rows -> RMSNorm -> RoPE (sliding) -> variant cast -> `softmax(q.K^T * sm_scale)` -> `.V` -> `rmsnorm(.) * sigmoid(gate)`. K/V = the real FP8 cache dequantised in FP32 (attention/decode: the real `reference.generate_input` at the scored geometry, 16 q heads / 2 KV heads / head_dim 64, ctx 80000, B in {1,16,32}, q_len in {1,8}, page 1, `soft` sliding / `coherent` full for attention_decode, `soft` for decode_layer; new tokens' K/V built as the reference does). Prefill: `_fill_cache(dist="soft")` keys at the 8 scored (B, q_len, ctx, layer) geometries, 48 query rows per request sampled evenly over the block (each attends its full causal/windowed key set; the per-row Q error is independent of other rows).

Variants (all vs the same `qn`): gold (fp32 q), ref_bf16 (judge reference), ref_e4m3 (spec), sgl_like (bf16 then e4m3), ours_f16, ours_q8_dir, ours_q8_dbl, fa3fb_triton. The `ours_*` and fa3fb variants get a random +-2^-22 relative error on the norm factor (rsqrtf).

Inputs (activation/Q rows of 64 dims per head, rescaled to exactly the generator's row RMS 2.0, cast to bf16 as the generator does): normal, uniform, laplace, exponential (non-negative, skewed), lognormal (sigma 1, signed); outliers k in {1, 4} per row at {100, 300, 1000} x the row RMS (value = +-mult * 2.0) on a normal and on a laplace base. 17 settings x 3 seeds {0,1,2}. Q is scale-invariant (RMS-normalised first), so the generator's RMS only matters through eps.

Gate (plan disagreement 2, verbatim, per (problem, shape, seed, setting), worst of the applicable ours variants: q_len 1 -> ours_f16; q_len 8 -> ours_q8_dir and ours_q8_dbl; prefill -> ours_q8_dir): FAIL iff non-finite, OR [ours_judge_err > tol AND err(ours vs gold) > 2 x err(ref_e4m3 vs gold)], OR ours_judge_err > max(tol, 2 x err(sgl_like)) (baseline term: SGLang cannot run locally, so `sgl_like` stands in, emulated). SPEC-LIMIT = over tol but not FAIL. WATCH = err(ours vs gold) > 4 x our own normal-input error at that shape and seed. `tol` = `query_precision_bound` from this cell's own E4M3-reference error (slack 0.015 for attention_decode, 0 for the layer problems).

### What is and isn't emulated
- Emulated: the Q cast (norm, RoPE, rounding), QK^T, softmax, PV, final rmsnorm*gate, in fp32.
- NOT emulated: ours' P rounding (f16 at q_len 1, E4M3 at q_len 8 with the lazy-max offset), `ex2.approx`, split-KV merge, the FP8 wgmma accumulator width, bf16 output rounding, kv_scale = 1/64 tests (qsc/sl2 path; not scored), the real qkv / o-proj GEMMs, the residual stream, MoE. Consequences: (a) for decode_layer and prefill the real check is on the residual stream and the next attention input, in which this attention output is diluted, so my attention-output surrogate bound and errors are the harsher (conservative) side; (b) ours' P-rounding error and SGLang/FA3's are separate, additive, and present on both sides of every comparison, so they do not change the Q-cast ratio; (c) the layer problems' `dist outliers` (1% stream channels x10) was not injected as such: after the qkv projection and the per-head RMSNorm a stream outlier is just another per-row shape, covered by the Q-row distributions here.

## 3. Results (MEASURED)

#### verdict counts (cells = shape x seed x setting)

| problem | cells | FAIL | SPEC-LIMIT | WATCH | ok | non-finite | max ours/ref_e4m3 (vs gold) |
|---|---|---|---|---|---|---|---|
| attention_decode | 612 | 0 | 0 | 0 | 612 | 0 | 1.140 |
| decode_layer | 612 | 0 | 0 | 0 | 612 | 0 | 1.074 |
| prefill_layer | 408 | 0 | 0 | 0 | 408 | 0 | 1.001 |

##### attention_decode, q_len 1: err vs FP32 gold (median over shapes x seeds) and ours/ref_e4m3 ratio (min..max)

| setting | ref_e4m3 | sgl_like | ours worst | ratio ours/ref med | ratio min..max | ours_j > tol cells | verdicts |
|---|---|---|---|---|---|---|---|
| normal | 3.78e-02 | 3.88e-02 | 3.07e-04 (ours_f16) | 0.008 | 0.006..0.011 | 0/18 | {'ok': 18} |
| uniform | 4.10e-02 | 3.93e-02 | 3.29e-04 (ours_f16) | 0.008 | 0.006..0.010 | 0/18 | {'ok': 18} |
| laplace | 3.96e-02 | 4.09e-02 | 3.25e-04 (ours_f16) | 0.008 | 0.006..0.010 | 0/18 | {'ok': 18} |
| exponential | 4.39e-02 | 4.37e-02 | 3.37e-04 (ours_f16) | 0.008 | 0.006..0.012 | 0/18 | {'ok': 18} |
| lognormal | 3.76e-02 | 3.95e-02 | 3.39e-04 (ours_f16) | 0.008 | 0.007..0.011 | 0/18 | {'ok': 18} |
| normal+1x100 | 8.43e-03 | 8.40e-03 | 1.12e-04 (ours_f16) | 0.011 | 0.006..0.036 | 0/18 | {'ok': 18} |
| normal+1x300 | 1.31e-02 | 1.32e-02 | 1.88e-04 (ours_f16) | 0.092 | 0.007..0.231 | 0/18 | {'ok': 18} |
| normal+1x1000 | 7.42e-03 | 7.13e-03 | 1.57e-04 (ours_f16) | 0.128 | 0.007..0.334 | 0/18 | {'ok': 18} |
| normal+4x100 | 2.15e-02 | 2.38e-02 | 2.40e-04 (ours_f16) | 0.038 | 0.007..0.110 | 0/18 | {'ok': 18} |
| normal+4x300 | 1.84e-02 | 1.64e-02 | 2.05e-04 (ours_f16) | 0.079 | 0.007..0.192 | 0/18 | {'ok': 18} |
| normal+4x1000 | 1.92e-02 | 1.92e-02 | 2.17e-04 (ours_f16) | 0.150 | 0.006..0.335 | 0/18 | {'ok': 18} |
| laplace+1x100 | 1.22e-02 | 1.19e-02 | 1.39e-04 (ours_f16) | 0.010 | 0.007..0.019 | 0/18 | {'ok': 18} |
| laplace+1x300 | 9.92e-03 | 9.93e-03 | 1.75e-04 (ours_f16) | 0.091 | 0.008..0.253 | 0/18 | {'ok': 18} |
| laplace+1x1000 | 8.54e-03 | 8.53e-03 | 1.21e-04 (ours_f16) | 0.099 | 0.007..0.346 | 0/18 | {'ok': 18} |
| laplace+4x100 | 1.31e-02 | 1.16e-02 | 1.85e-04 (ours_f16) | 0.038 | 0.006..0.093 | 0/18 | {'ok': 18} |
| laplace+4x300 | 2.20e-02 | 2.20e-02 | 2.18e-04 (ours_f16) | 0.072 | 0.008..0.187 | 0/18 | {'ok': 18} |
| laplace+4x1000 | 1.30e-02 | 1.50e-02 | 2.38e-04 (ours_f16) | 0.148 | 0.007..0.440 | 0/18 | {'ok': 18} |

##### attention_decode, q_len 8: err vs FP32 gold (median over shapes x seeds) and ours/ref_e4m3 ratio (min..max)

| setting | ref_e4m3 | sgl_like | ours worst | ratio ours/ref med | ratio min..max | ours_j > tol cells | verdicts |
|---|---|---|---|---|---|---|---|
| normal | 4.35e-02 | 4.54e-02 | 4.42e-02 (ours_q8_dir) | 1.000 | 1.000..1.049 | 0/18 | {'ok': 18} |
| uniform | 4.27e-02 | 4.16e-02 | 4.27e-02 (ours_q8_dir) | 1.000 | 1.000..1.013 | 0/18 | {'ok': 18} |
| laplace | 4.19e-02 | 4.14e-02 | 4.20e-02 (ours_q8_dbl) | 1.001 | 1.000..1.140 | 0/18 | {'ok': 18} |
| exponential | 4.49e-02 | 4.63e-02 | 4.61e-02 (ours_q8_dbl) | 1.003 | 1.000..1.080 | 0/18 | {'ok': 18} |
| lognormal | 4.29e-02 | 4.16e-02 | 4.29e-02 (ours_q8_dbl) | 1.001 | 1.000..1.025 | 0/18 | {'ok': 18} |
| normal+1x100 | 1.75e-02 | 1.74e-02 | 1.75e-02 (ours_q8_dbl) | 1.000 | 1.000..1.060 | 0/18 | {'ok': 18} |
| normal+1x300 | 1.59e-02 | 1.58e-02 | 1.59e-02 (ours_q8_dir) | 1.000 | 1.000..1.062 | 0/18 | {'ok': 18} |
| normal+1x1000 | 1.56e-02 | 1.62e-02 | 1.58e-02 (ours_q8_dir) | 1.000 | 1.000..1.017 | 0/18 | {'ok': 18} |
| normal+4x100 | 2.41e-02 | 2.46e-02 | 2.41e-02 (ours_q8_dir) | 1.000 | 1.000..1.006 | 0/18 | {'ok': 18} |
| normal+4x300 | 2.46e-02 | 2.47e-02 | 2.46e-02 (ours_q8_dir) | 1.000 | 1.000..1.011 | 0/18 | {'ok': 18} |
| normal+4x1000 | 2.55e-02 | 2.53e-02 | 2.55e-02 (ours_q8_dir) | 1.000 | 1.000..1.012 | 0/18 | {'ok': 18} |
| laplace+1x100 | 1.68e-02 | 1.77e-02 | 1.68e-02 (ours_q8_dbl) | 1.000 | 1.000..1.005 | 0/18 | {'ok': 18} |
| laplace+1x300 | 1.62e-02 | 1.67e-02 | 1.62e-02 (ours_q8_dir) | 1.000 | 1.000..1.043 | 0/18 | {'ok': 18} |
| laplace+1x1000 | 1.64e-02 | 1.64e-02 | 1.65e-02 (ours_q8_dir) | 1.000 | 1.000..1.009 | 0/18 | {'ok': 18} |
| laplace+4x100 | 2.55e-02 | 2.51e-02 | 2.55e-02 (ours_q8_dir) | 1.000 | 1.000..1.006 | 0/18 | {'ok': 18} |
| laplace+4x300 | 2.45e-02 | 2.43e-02 | 2.45e-02 (ours_q8_dir) | 1.001 | 1.000..1.010 | 0/18 | {'ok': 18} |
| laplace+4x1000 | 2.42e-02 | 2.48e-02 | 2.42e-02 (ours_q8_dir) | 1.000 | 1.000..1.002 | 0/18 | {'ok': 18} |

##### decode_layer, q_len 1: err vs FP32 gold (median over shapes x seeds) and ours/ref_e4m3 ratio (min..max)

| setting | ref_e4m3 | sgl_like | ours worst | ratio ours/ref med | ratio min..max | ours_j > tol cells | verdicts |
|---|---|---|---|---|---|---|---|
| normal | 7.11e-02 | 7.07e-02 | 5.63e-04 (ours_f16) | 0.008 | 0.007..0.011 | 0/18 | {'ok': 18} |
| uniform | 6.96e-02 | 6.96e-02 | 5.51e-04 (ours_f16) | 0.008 | 0.007..0.010 | 0/18 | {'ok': 18} |
| laplace | 7.05e-02 | 6.97e-02 | 5.63e-04 (ours_f16) | 0.008 | 0.006..0.010 | 0/18 | {'ok': 18} |
| exponential | 7.06e-02 | 7.15e-02 | 5.42e-04 (ours_f16) | 0.008 | 0.006..0.010 | 0/18 | {'ok': 18} |
| lognormal | 6.65e-02 | 6.70e-02 | 5.11e-04 (ours_f16) | 0.008 | 0.007..0.011 | 0/18 | {'ok': 18} |
| normal+1x100 | 1.02e-02 | 1.03e-02 | 1.09e-04 (ours_f16) | 0.010 | 0.006..0.013 | 0/18 | {'ok': 18} |
| normal+1x300 | 1.39e-02 | 1.42e-02 | 1.95e-04 (ours_f16) | 0.037 | 0.007..0.078 | 0/18 | {'ok': 18} |
| normal+1x1000 | 8.10e-03 | 7.86e-03 | 1.51e-04 (ours_f16) | 0.038 | 0.007..0.080 | 0/18 | {'ok': 18} |
| normal+4x100 | 2.27e-02 | 2.49e-02 | 2.43e-04 (ours_f16) | 0.017 | 0.007..0.034 | 0/18 | {'ok': 18} |
| normal+4x300 | 1.90e-02 | 1.70e-02 | 2.13e-04 (ours_f16) | 0.026 | 0.007..0.056 | 0/18 | {'ok': 18} |
| normal+4x1000 | 1.98e-02 | 1.98e-02 | 2.21e-04 (ours_f16) | 0.046 | 0.006..0.090 | 0/18 | {'ok': 18} |
| laplace+1x100 | 1.40e-02 | 1.38e-02 | 1.47e-04 (ours_f16) | 0.009 | 0.007..0.015 | 0/18 | {'ok': 18} |
| laplace+1x300 | 1.10e-02 | 1.09e-02 | 1.82e-04 (ours_f16) | 0.031 | 0.008..0.068 | 0/18 | {'ok': 18} |
| laplace+1x1000 | 9.35e-03 | 9.35e-03 | 1.32e-04 (ours_f16) | 0.036 | 0.007..0.105 | 0/18 | {'ok': 18} |
| laplace+4x100 | 1.42e-02 | 1.27e-02 | 1.85e-04 (ours_f16) | 0.017 | 0.006..0.028 | 0/18 | {'ok': 18} |
| laplace+4x300 | 2.27e-02 | 2.27e-02 | 2.19e-04 (ours_f16) | 0.025 | 0.008..0.047 | 0/18 | {'ok': 18} |
| laplace+4x1000 | 1.36e-02 | 1.56e-02 | 2.14e-04 (ours_f16) | 0.046 | 0.007..0.092 | 0/18 | {'ok': 18} |

##### decode_layer, q_len 8: err vs FP32 gold (median over shapes x seeds) and ours/ref_e4m3 ratio (min..max)

| setting | ref_e4m3 | sgl_like | ours worst | ratio ours/ref med | ratio min..max | ours_j > tol cells | verdicts |
|---|---|---|---|---|---|---|---|
| normal | 7.17e-02 | 7.15e-02 | 7.17e-02 (ours_q8_dir) | 1.000 | 1.000..1.009 | 0/18 | {'ok': 18} |
| uniform | 7.05e-02 | 7.04e-02 | 7.08e-02 (ours_q8_dbl) | 1.001 | 1.000..1.013 | 0/18 | {'ok': 18} |
| laplace | 6.93e-02 | 7.06e-02 | 6.98e-02 (ours_q8_dbl) | 1.001 | 1.000..1.063 | 0/18 | {'ok': 18} |
| exponential | 7.04e-02 | 7.09e-02 | 7.06e-02 (ours_q8_dbl) | 1.001 | 1.000..1.074 | 0/18 | {'ok': 18} |
| lognormal | 6.72e-02 | 6.81e-02 | 6.77e-02 (ours_q8_dbl) | 1.002 | 1.000..1.025 | 0/18 | {'ok': 18} |
| normal+1x100 | 1.93e-02 | 1.93e-02 | 1.93e-02 (ours_q8_dbl) | 1.000 | 1.000..1.060 | 0/18 | {'ok': 18} |
| normal+1x300 | 1.68e-02 | 1.66e-02 | 1.68e-02 (ours_q8_dir) | 1.000 | 1.000..1.044 | 0/18 | {'ok': 18} |
| normal+1x1000 | 1.63e-02 | 1.68e-02 | 1.64e-02 (ours_q8_dir) | 1.000 | 1.000..1.017 | 0/18 | {'ok': 18} |
| normal+4x100 | 2.50e-02 | 2.55e-02 | 2.50e-02 (ours_q8_dir) | 1.000 | 1.000..1.006 | 0/18 | {'ok': 18} |
| normal+4x300 | 2.52e-02 | 2.53e-02 | 2.52e-02 (ours_q8_dir) | 1.000 | 1.000..1.008 | 0/18 | {'ok': 18} |
| normal+4x1000 | 2.59e-02 | 2.58e-02 | 2.60e-02 (ours_q8_dir) | 1.000 | 1.000..1.012 | 0/18 | {'ok': 18} |
| laplace+1x100 | 1.87e-02 | 1.95e-02 | 1.87e-02 (ours_q8_dbl) | 1.000 | 1.000..1.005 | 0/18 | {'ok': 18} |
| laplace+1x300 | 1.70e-02 | 1.75e-02 | 1.70e-02 (ours_q8_dir) | 1.000 | 1.000..1.017 | 0/18 | {'ok': 18} |
| laplace+1x1000 | 1.71e-02 | 1.71e-02 | 1.71e-02 (ours_q8_dir) | 1.000 | 1.000..1.009 | 0/18 | {'ok': 18} |
| laplace+4x100 | 2.66e-02 | 2.62e-02 | 2.66e-02 (ours_q8_dir) | 1.000 | 1.000..1.006 | 0/18 | {'ok': 18} |
| laplace+4x300 | 2.50e-02 | 2.48e-02 | 2.50e-02 (ours_q8_dir) | 1.000 | 1.000..1.008 | 0/18 | {'ok': 18} |
| laplace+4x1000 | 2.47e-02 | 2.53e-02 | 2.48e-02 (ours_q8_dir) | 1.000 | 1.000..1.002 | 0/18 | {'ok': 18} |

##### prefill_layer, q_len 753/16384: err vs FP32 gold (median over shapes x seeds) and ours/ref_e4m3 ratio (min..max)

| setting | ref_e4m3 | sgl_like | ours worst | ratio ours/ref med | ratio min..max | ours_j > tol cells | verdicts |
|---|---|---|---|---|---|---|---|
| normal | 7.06e-02 | 7.17e-02 | 7.06e-02 (ours_q8_dir) | 1.000 | 1.000..1.000 | 0/24 | {'ok': 24} |
| uniform | 6.98e-02 | 6.96e-02 | 6.98e-02 (ours_q8_dir) | 1.000 | 1.000..1.001 | 0/24 | {'ok': 24} |
| laplace | 6.92e-02 | 6.95e-02 | 6.92e-02 (ours_q8_dir) | 1.000 | 0.999..1.000 | 0/24 | {'ok': 24} |
| exponential | 6.90e-02 | 6.97e-02 | 6.90e-02 (ours_q8_dir) | 1.000 | 1.000..1.000 | 0/24 | {'ok': 24} |
| lognormal | 6.70e-02 | 6.79e-02 | 6.70e-02 (ours_q8_dir) | 1.000 | 1.000..1.000 | 0/24 | {'ok': 24} |
| normal+1x100 | 6.52e-03 | 6.58e-03 | 6.52e-03 (ours_q8_dir) | 1.000 | 1.000..1.000 | 0/24 | {'ok': 24} |
| normal+1x300 | 2.24e-03 | 2.24e-03 | 2.24e-03 (ours_q8_dir) | 1.000 | 1.000..1.000 | 0/24 | {'ok': 24} |
| normal+1x1000 | 1.59e-03 | 1.59e-03 | 1.59e-03 (ours_q8_dir) | 1.000 | 1.000..1.000 | 0/24 | {'ok': 24} |
| normal+4x100 | 3.04e-03 | 3.04e-03 | 3.04e-03 (ours_q8_dir) | 1.000 | 1.000..1.000 | 0/24 | {'ok': 24} |
| normal+4x300 | 1.60e-03 | 1.58e-03 | 1.60e-03 (ours_q8_dir) | 1.000 | 1.000..1.000 | 0/24 | {'ok': 24} |
| normal+4x1000 | 1.53e-03 | 1.53e-03 | 1.53e-03 (ours_q8_dir) | 1.000 | 1.000..1.000 | 0/24 | {'ok': 24} |
| laplace+1x100 | 6.50e-03 | 6.54e-03 | 6.50e-03 (ours_q8_dir) | 1.000 | 1.000..1.000 | 0/24 | {'ok': 24} |
| laplace+1x300 | 2.32e-03 | 2.31e-03 | 2.32e-03 (ours_q8_dir) | 1.000 | 1.000..1.000 | 0/24 | {'ok': 24} |
| laplace+1x1000 | 1.61e-03 | 1.60e-03 | 1.61e-03 (ours_q8_dir) | 1.000 | 1.000..1.000 | 0/24 | {'ok': 24} |
| laplace+4x100 | 3.10e-03 | 3.11e-03 | 3.10e-03 (ours_q8_dir) | 1.000 | 1.000..1.000 | 0/24 | {'ok': 24} |
| laplace+4x300 | 1.64e-03 | 1.65e-03 | 1.64e-03 (ours_q8_dir) | 1.000 | 1.000..1.000 | 0/24 | {'ok': 24} |
| laplace+4x1000 | 1.54e-03 | 1.54e-03 | 1.54e-03 (ours_q8_dir) | 1.000 | 1.000..1.000 | 0/24 | {'ok': 24} |

#### all variants, max over cells of err_vs_gold / err(ref_e4m3 vs gold)

| problem | q_len | sgl_like | ours_f16 | ours_q8_dir | ours_q8_dbl | fa3fb_triton |
|---|---|---|---|---|---|---|
| attention_decode | 1 | 1.360 | 0.440 | 1.000 | 1.226 | 1.000 |
| attention_decode | 8 | 1.218 | 0.338 | 1.001 | 1.140 | 1.001 |
| decode_layer | 1 | 1.200 | 0.105 | 1.000 | 1.226 | 1.000 |
| decode_layer | 8 | 1.141 | 0.088 | 1.001 | 1.074 | 1.001 |
| prefill_layer | prefill | 1.053 | 0.090 | 1.000 | 1.023 | 1.000 |
| prefill_layer | prefill | 1.040 | 0.090 | 1.001 | 1.022 | 1.001 |

#### max |qn| seen (the saturation bound is 8 < 448): 7.999873161315918

#### WATCH / own-normal growth: max ours/own-normal vs max ref_e4m3/ref-normal, per setting

| setting | max ours/own normal | max ref_e4m3/ref normal |
|---|---|---|
| normal | 1.00 | 1.00 |
| uniform | 1.41 | 1.23 |
| laplace | 1.47 | 1.32 |
| exponential | 1.82 | 1.42 |
| lognormal | 1.97 | 1.53 |
| normal+1x100 | 0.61 | 0.59 |
| normal+1x300 | 1.16 | 0.61 |
| normal+1x1000 | 1.21 | 0.56 |
| normal+4x100 | 0.87 | 0.94 |
| normal+4x300 | 0.93 | 0.89 |
| normal+4x1000 | 1.25 | 0.99 |
| laplace+1x100 | 0.54 | 0.56 |
| laplace+1x300 | 1.09 | 0.60 |
| laplace+1x1000 | 0.80 | 0.56 |
| laplace+4x100 | 0.85 | 1.18 |
| laplace+4x300 | 1.01 | 0.87 |
| laplace+4x1000 | 1.57 | 0.85 |

#### cells over tolerance / FAIL / WATCH examples

FAIL: 0 cells

SPEC-LIMIT: 0 cells

WATCH: 0 cells

## 4. Gate verdict per problem

| problem | verdict | why |
|---|---|---|
| attention_decode (hard3) | **PASS (no FAIL / SPEC-LIMIT / WATCH in 612 cells)** | q_len 1 uses an FP16 query: err 0.006-0.44 x the spec's E4M3 error (up to 0.44 when the E4M3 error itself is tiny, 1e-4..1e-3). q_len 8 is the same RNE cast as the spec: ratio 1.000-1.14 (direct <= 1.001, staged double rounding <= 1.14). |
| decode_layer (stack10) | **PASS (0 / 612)** | same kernel code as hard3. ratios: q_len 1 <= 0.105, q_len 8 <= 1.07. |
| prefill_layer (hard2b) | **PASS (0 / 408)** | pure RNE satfinite cast of the unit-RMS query, ratio 0.999-1.001. |

Robustness of the verdict to my code reading (MEASURED, "all variants" table): even if q_len 1 were an E4M3 cast (direct 1.001, staged 1.226), if the baseline were a bf16 -> E4M3 double rounding (1.36), or if the FA3 Triton fallback were used (1.001), the worst ratio stays far below the 2.0 gate, and no cell is over tolerance. The ratio above 1 in any cell is rounding-flip noise on cells with small absolute error (1e-3), the same size as the `sgl_like` baseline's own deviation from the spec.

Why heavy tails do not matter here: normalisation precedes the cast, so a 1000x outlier is just a row with one entry near +-8 and the rest near 0; the cast loses the same dims in ours and the spec (flush to E4M3 subnormals), producing the spec-inherent error that actually *drops* in absolute terms (ref_e4m3 error 1.5e-3..2.5e-2 vs 4-7% on normal inputs, see the tables). WATCH never fired; the largest growth over our own normal error is 1.97x (lognormal), and the spec's own reference grows 1.53x on the same cells.

## 5. Caveats / what would change the verdict
- The Q-cast semantics were read from the board files; I could not execute the sm_90 kernels here. The `pin` run executes the same PTX conversions on sm_120, not on sm_90 (CLAIMED identical).
- The staged-vs-direct choice per shape and the SGLang FusedQKNorm output dtype are unverified; both were bracketed.
- Nothing here tests the P8 (E4M3 P) or wgmma-accumulator numerics at heavy-tailed inputs: those are not Q-cast effects and were out of this item's scope. If they are to be tested, that is a different question, not answered by this emulation.
- Inputs are the plan's per-row distributions injected on Q only; keys/values are the generators' (soft/coherent), not heavy-tailed. Heavy-tailed K/V would hit the FP8 cache write (both sides identical: `to_e4m3` satfinite in ours, `.to(FP8)` in SGLang), a separate item.

ITEM2 EMULATION: NO BOX NEEDED
