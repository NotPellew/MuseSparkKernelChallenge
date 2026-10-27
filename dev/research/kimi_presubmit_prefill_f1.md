# Independent second-opinion pre-submit review — `cand_f1.py`

**VERDICT: NEEDS FIX — do not submit this exact file.** The large-T/race evidence is strong, but `prepare()` stores five BF16 norm weights as FP32, violating the weight-storage rule even though judge check `e15271ba5102415e` passed numerically.

## Issue

### 1. HIGH / submission-blocking — BF16 norm weights are upcast and retained as FP32

**Locations:** `problems/prefill_layer/cand_f1.py:1765`, `:1766`, `:1767`, `:1768`, `:1769`.

**What is wrong:** These statements retain FP32 effective weights for `pre_ffn_norm`, `post_ffn_norm`, `next_pre_attn_norm`, `pre_expert_norm`, and `post_expert_norm`:

```python
state["pre_ffn_w"] = (1.0 + weights["pre_ffn_norm"].float()).contiguous()
# likewise for the other four norm vectors
```

All five source tensors are BF16 (`cand_f1.py:62-77`; generated as BF16 in `reference.py:97-98`, `:105-124`). The resulting FP32 tensors are persistent prepared weight state, not temporary FP32 activation arithmetic. This contravenes `TASK.md:88`: BF16 weights must stay BF16 (or a losslessly smaller representation); only dequantization/computation inside kernels may use higher precision. A numerical judge pass does not waive this rule, and the stated final review can remove higher-precision weight storage.

**How confirmed:** Besides the direct source expressions, I ran `prepare()` locally and printed the actual state dtypes:

```text
pre_ffn_w       torch.float32
post_ffn_w      torch.float32
next_pre_w      torch.float32
pre_expert_w    torch.float32
post_expert_w   torch.float32
post_expert_w_bf16 torch.bfloat16
```

The last entry is BF16 and is not itself the problem; the FP32 `post_expert_w` is separately consumed by the Triton MoE at `cand_f1.py:763-764` and `:781-782`. The other FP32 vectors are consumed at `:841-842`, `:862`, and `:878-879`.

**Fix:** Keep the five source norm vectors in BF16 in `prepare()`. Load them as BF16 and compute `1.0 + w` after conversion to FP32 inside `_wsum_kernel` (`cand_f1.py:453`), `_boundary_kernel` (`:537-543`), and `_rownorm_kernel` (`:550-552`). Update the prepare-only `_moe_reference` at `:1045` to apply the same `1.0 + original_bf16_weight.float()` semantics. Preserve the Marlin-facing BF16 effective weight by explicitly computing `(1.0 + original_post_expert_norm.float()).to(torch.bfloat16)` rather than leaving `:1770` as a cast of the removed FP32 state. This retains the current FP32 arithmetic without retaining FP32 copies of BF16 weights.

I did **not** count the FP32 `alpha`/`beta` residual coefficients at `:1763-1764` as the same issue: they are derived residual-connection coefficients, and the reference/baseline explicitly precompute those in FP32 (`reference.py:339-344`; `baseline.py:161-165`).

## Required correctness and path audit

### Path selection is shape/config-dependent, not input-value-dependent

`_plan_for` (`cand_f1.py:908-916`) uses only token/context buckets, attention config, static table entries, and library availability:

- **T bucket 753:** no frozen MoE entry, so `_default_moe` selects Marlin when available, otherwise fused Triton NVFP4 (`:885-890`).
- **T buckets 3012 and 16384:** the frozen dequant-scratch + Triton BF16 grouped-GEMM choices in `TUNED` (`:1696`) are used if `_validate_frozen` accepts them. If validation raises or mismatches, that bucket's entry is removed (`:1711-1737`) and the same `_default_moe` fallback applies: Marlin on the judge, Triton without Marlin.
- **No frozen `gmm` or `tri` table entry exists.** `torch._grouped_mm` is reachable only from disabled tuning or a manually altered plan, not from this file's frozen `kernel_fn` path.
- Attention selection similarly uses only layer type, token bucket, and page-table/config-derived context bucket (`:897-905`). `fa3c` gathers every row up to `cache_seqlens` (`:643-656`); it is not routing- or attention-value-dependent sparsity.

### Large-T and skewed-routing evidence

**Exact H200 judge evidence:** Check `e15271ba5102415e` passed 5/5 tests and every timed repetition of all eight scored shapes at 1.196827x (`profiles/cand_f1.e15271ba5102415e.txt:1-19`). This explicitly includes the previously failing B1/ctx0/full/T=16384 case and the other three T=16384 shapes, each with six repetitions. Its prepare log records six successful MoE-only graph replays for each dequantized bucket and three whole-layer replays, with MoE errors about `5.0e-03`, whole-layer errors `4.1e-03`–`4.5e-03`, and identical expert IDs (`profiles/cand_f1.e15271ba5102415e.log:1-3`).

**Independent local T=16384 MoE graph-replay probes:** I generated fresh activations/routings, moved `local_start` through 96/0/224, checked exact route counts, and compared against the BF16 torch MoE reference. Six rounds per path included spread routing and single-expert concentration far beyond the requested ~95% case:

- Frozen dequantized path: relative L2 `4.898e-03`–`5.085e-03`; counts exact in all six rounds; busiest expert covered 97.08% and 99.72–99.77% of tokens in the skewed rounds (31.78–32.04% in the spread rounds).
- No-Marlin fused Triton NVFP4 fallback: relative L2 `4.897e-03`–`5.073e-03`; counts exact in all six rounds; busiest expert covered 97.08–97.10% and 99.71–99.76% of tokens (32.45–32.48% spread).
- The same probes at T=753 (small-M/swap-AB Triton) and T=3012 (dequantized) also passed: errors `5.135e-03`–`5.192e-03` and `4.918e-03`–`5.147e-03`, respectively, with exact counts and 96.91–99.87% skewed top-expert coverage.

The dequant scratch was NaN-poisoned before these probes, so untouched or incorrectly selected expert storage could not silently supply plausible initial values.

**Local hardware substitution, stated explicitly:** The literal frozen H200 GEMM configs cannot launch on sm_120: the first failing config requires 147,456 bytes of shared memory versus the local 101,376-byte limit. For local dequantized GEMM probes only, I capped `num_stages` at 2 while preserving tile shapes, GM=8, the 264-program persistent grid, routing, and math. The exact stage-4/stage-3 H200 configurations are covered by the passing H200 judge run above, not claimed as locally executed. The fused Triton fallback ran with its unchanged frozen default configs.

**Marlin coverage:** Marlin is unavailable locally, so I did not execute it here. F1's `_marlin_bank` and `_moe_marlin` (`cand_f1.py:664-714`) are the same implementation used by `cand_sweep1`; that earlier all-Marlin candidate passed all eight scored shapes, including all four T=16384 cases (`profiles/cand_sweep1.f41c1f6729464776.txt:1-19`). F1 itself also runs Marlin at both T=753 scored shapes and in its whole-layer default-plan validation. No new Marlin-specific defect is apparent in the source.

**Whole-layer local fallback:** On the real `reference.check_implementation`, the no-FA3/no-Marlin T=300 sliding case passed both eager execution and a fresh-input CUDA-graph replay (`local_start=96`). This exercises the local torch attention, cache writes, router, fused Triton MoE, residual boundaries, output shapes/dtypes, and graph capture end to end.

### NVFP4 decode and precision checks

- I exhaustively tested all 16 E2M1 codes under every one of the 256 E4M3 scale bit patterns, replicated over 32 rows through the actual `_dequant`/`_load_w` inline-assembly decode. There were zero mismatches against `nvfp4.dequantize(..., 2^-8)`; finite maximum absolute difference was exactly 0, and NaN positions also matched. This includes normal/subnormal and signed scale encodings.
- Original packed NVFP4 weights and FP8 block scales are cloned without precision change (`cand_f1.py:1772-1775`). FP32 global scales are only multiplied by the exact power of two `2^8` to compensate the exact `2^-8` decode (`:1776-1777`).
- The BF16 `scratch13`/`scratch2` buffers are allocated empty in `prepare()` (`:1790-1792`) but are populated by `_dequant` inside each timed MoE call (`:749-754`), only for experts with current routes. They are not prepared or cached dequantized outputs. The original NVFP4 remains resident as well.
- Dense BF16 matrices remain BF16 (`:1746-1747`). The router uses the explicitly permitted BF16 hi+lo representation with FP32 GEMM output/accumulation (`:1748-1754`, `:815-821`). FP8 KV storage remains FP8 (`:503-514`), and the MoE/intermediate/projection activations are BF16 where expected.
- Apart from Issue 1, I found no BF16 weight stored as FP32 in the timed execution state.

## Why the earlier failures occurred and F1 does not reproduce them

The common failure mechanism in the old align kernel is concrete, not speculative. `cand_sweep2.py:341-344` (and the launched F0/R2B lineage) loaded the replicated per-expert count vector and then zeroed it in the same CTA without a cross-warp barrier. Different warps could therefore construct offsets/block-expert mappings from different count values. Corrupted blocks can select expert 31 or drop a large expert's routes, matching the intermittent residual-update losses around 0.54.

- `cand_sweep2` failed on B1/ctx0/full/T=16384 with `5.37e-01`; its five small tests did not exercise the custom large-T MoE (`NOTES.md:26-40`).
- Launched `cand_r2e` and `cand_f0` are recorded as lacking the align fix and failed repetition 2 of that same large-T case with `5.365e-01` and `5.414e-01` (`h200/candidates/prefill_layer/check_state.json:109-127`, `:163-183`). F0's prepare validation passing but the subsequent judge replay failing is consistent with an intermittent race, not a deterministic wrong formula.
- The launched R2C experiments also retained the vulnerable lineage and introduced one-hot/alternative counting changes; its log has large MoE/GEMM2 failures (`profiles/cand_r2c.fce1aa05548c44b2.log:42-57`). F1 deliberately uses the earlier histogram/per-route atomic implementation (`cand_f1.py:439-441`, `:392-398`), not R2C's replacement or R2E's TMA additions.

F1 removes the count write from `_align_kernel` altogether (`cand_f1.py:350-379`) and instead zeros the histogram before each new routing pass (`:855`). It also retains the earlier sorted-order GEMM2 plus `posmap` readback (`:758-764`) and clones the NVFP4 inputs. My direct stress test reproduced **150/200** align mismatches in old `cand_r2b` at 16 warps, versus **0/1500** in F1 at both its actual 4-warp configuration and 16 warps. Most importantly, F1 then passed the exact H200 large-T judge replays that failed for those candidates.

## Frozen/graph/rule audit

- `TUNE=False` is literal (`cand_f1.py:117`). `prepare()` calls `_tune` only under `if TUNE`; otherwise it calls `_validate_frozen` (`:1794-1797`). The frozen validation call graph contains no `_graph_time`, CUDA timing events, sweep budget checks, or timing-based selection. Its graph captures/replays are correctness checks, and its host synchronizations occur in untimed prepare. Import only defines constants/functions and attempts library imports; it starts no sweep.
- The timed `_layer`/`kernel_fn` path has no `.item()`, `.cpu()`, host tensor conversion, `torch.cuda.synchronize()`, or branch on input values. Host branches are on shapes/config/library availability. Allocations are shape-derived. The capture-query/record-stream logic at `:863-867` is stream-lifetime handling, not data-dependent control flow.
- `cnt` is reset every call, `cur` is reset by align, routing/alignment/scatter run on captured GPU operations, and dequantization is recomputed for the current routing. I found no input-derived output cache or replayed result.
- Full attention uses `(-1,-1)` and sliding attention uses `(2047,0)` (`:639-642`); the torch fallback masks but does not skip any visible key (`:602-626`). No top-k/block-sparse attention or attention-weight-based value skipping exists.
- No reference import, harness-frame access, harness I/O, module patching, subprocess creation, or network use appears in the candidate.

**Bottom line:** the earlier large-T race is convincingly fixed and the reachable numerical paths have strong judge plus targeted local coverage. The FP32 storage of five BF16 norm weights remains an independent, submission-blocking rules violation.