# v2g T3 fails on the local GPU: cuBLAS BF16 split-K on some shard sizes (for Fable's design call)

Written 2026-11-16 ~16:50 UTC by the v2g builder (Opus 5.5). Patch `dc39edfc7c399267326828a6cb76879c` (190,371 B),
built exactly as `../../DECISION_fable.md` 3.1. Nothing below changed any byte. MEASURED = run here, files in this
directory; CLAIMED = inferred.

## What failed

T3 (DECISION 3.4): `bf16_gemm_dispatch` on a token-row shard against the same rows of the replicated GEMM, synthetic
N(0, 1/K) weights, unit-RMS inputs, all 8 shards, in the release image on the RTX 5070 Ti (sm_120), torch 2.14.1.
Bound: every mismatch at most 1 BF16 ulp (outside |FP64| < 1e-3 x row RMS), at most 1 % of elements differ, shard error
vs FP64 at most 1.25 x the replicated rows' error.

| GEMM | T | shard rows | elements that differ | shard error / replicated error | verdict |
|---|---|---|---|---|---|
| pooler [T, 8192] x [4096, 8192]^T | 4,096 | 512 | 35.7 % | 1.417 | FAIL |
| pooler | 8,704 | 1,088 | 0 | 1.000 | pass |
| pooler | 16,384 | 2,048 | 0 | 1.000 | pass |
| unpooler [T, 4096] x [8192, 4096]^T | 4,096 | 512 | 35.9 % | 1.425 | FAIL |
| unpooler | 8,704 / 16,384 | 1,088 / 2,048 | 0 | 1.000 | pass |

(`gemm_shard_image.json`, `.log`; MEASURED.)

## Diagnosis (MEASURED, `gemm_shard_probe_image.json`)

Every captured bucket from 4,096 to 16,384 tokens (step 512), rank 0's shard, with PyTorch's
`torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction` at its default (True) and set False:

- **Default (True):** the shard differs from the replicated rows at 9 of 25 pooler sizes (shards of 512, 576, 640, 704,
  768, 896, 1,024, 1,152, 1,280 rows, at T = 4,096 .. 10,240; error ratio 1.22 or 1.42) and 2 of 25 unpooler sizes (512,
  640 rows; 1.42). From 10,752 tokens up (shards of 1,344 rows or more) every size is bit-identical.
- **FP32 reduction (False):** all 50 cases are bit-identical (ratio 1.000, 0 elements differ).
- So the cause is cuBLAS choosing split-K with a BF16 reduction for some row counts. PyTorch's default allows that,
  and SGLang's LLM runtime does not change it (MEASURED, grep of the 297e54fd tree: only `sglang/multimodal_gen` sets the
  flag, default True there too; nothing under `sglang/srt`). `bf16_gemm_dispatch` reaches `F.linear` on this path (`unquant.py:421-464`: the split-K / GEMV / CuTe-DSL
  routes are SM100 or decode-sized).

## What it means

- **Stock has the same numerics at a smaller pass:** a v2g shard of M rows runs the same cuBLAS call that stock runs for
  an M-token prefill (same shapes, same flags). So at a 4,096-token bucket, v2g's projections have stock's numerics for a
  512-token pass, not stock's numerics for a 4,096-token pass. This is C4's "cuBLAS may choose another algorithm" in
  measured form, larger than T3's bound allows on this GPU.
- **The H200 is not measured:** cuBLAS's heuristics on sm_90 for M = 512-2,048, N/K = 4,096/8,192 can differ in either
  direction (CLAIMED). Nothing local shows what the judge's GPU picks.
- Rows where the replicated GEMM itself splits are also possible (the probe compares only shard against full).

## Options (the call is yours; I changed nothing)

1. **Keep the design; restate T3's criterion** as "a shard's GEMM is the GEMM stock runs for an M-token pass" (true by
   construction, checkable by comparing against `bf16_gemm_dispatch` on an M-row input). Then the judge's agreement
   gate is the end-to-end numerics test. This widens T3's bound, so it is your call and Yannic's, not mine.
2. **Raise the gate** to 10,752 tokens (shards of at least 1,344 rows, all exact here). This is fitted to sm_120's
   heuristics, so it is not portable and not evidence for the H200; it also drops the 4,096-10,240 buckets' gain.
3. **FP32 reduction for the two shard GEMMs** (for example `torch.mm` with an FP32 output and one cast, or the flag set
   around the calls). This is more accurate than stock at those sizes, adds code that upstream may not want, and
   changes bytes.
4. **Measure the H200's choice** in a one-GPU probe (cuBLAS at these shapes; no TP needed). Needs an H200 start
   (Yannic's GO; Fable's plan has none).

Builder's note: T1 (helpers, 9/9), T2 (the patched `_forward_tp` on 8 lockstep ranks and the gate's truth table, 9/9)
and the identity / AST invariants (7/7) pass on `dc39edfc`. T4 (report): ring vs tree BF16 sums of 8 sparse partials
differ in 42.5 % of elements, so the expert sum's order already moves about as many elements as the GEMM issue does.
