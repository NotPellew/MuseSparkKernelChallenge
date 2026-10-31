# PRE-REGISTRATION v2 (amends skew_ratetest_prereg_2026-10-31.md md5 7bb412f6): A/A side + overdispersion-aware T2 (KernelLab, 2026-10-31 ~02:00 CET)
Written BEFORE any K=30 data exists (amendment requested by T3 in to_kernellab/20261031-0215, md5 3f547dea). v1 is superseded; everything in v1 not changed below still holds.
Scorer: `dev/research/kl_skew_ratetest_v2.py` (md5 b24a0463). Record md5 of this file and the scorer in the job line.

## Changes vs v1
1. **New side s9onB** (A/A): a renamed copy of s9on, loaded and run exactly like every other side (own module instance, same slot rules, interleaved in the shuffled round-robin). Not pooled into OLD. Sides 8, files 48; validity rule unchanged (any miss = INVALID).
2. **T2 is overdispersion-aware.** Reason (MEASURED, s10_numerics REPORT fisher_out / soak_bitdiff_out): same-code instances differ beyond binomial (b32 sliding bit-diff 77/150/74 of 300, chi2 ~55 on 2 df; id-flips b32 sliding q8: 94 in s8d_off vs 2-6 elsewhere). The existing K=5 data already gives phi = 6.25 on S8.
   - phi = max(1, Pearson chi2/(k-1)) of the alternate-row counts over the 5 OLD-type instances (s9on, s9off, s8d, s8doff, s9onB).
   - z test of NEW pooled vs OLD pooled alternate-row rate with variance multiplied by phi.
   - **FAIL if p_phi < 0.01 AND |rate NEW - rate OLD| > |rate s9onB - rate OLD|.** Plain Fisher and A/A-vs-OLD Fisher are printed for reference only.
3. T1, T3, T4, alpha, K, cases, verdict mapping: unchanged. (s9onB is not part of OLD for T1/T4.)

## Power / false alarm (simulated, 1000 runs each, 3 NEW + 4 OLD + 1 A/A instances of 30 calls)
| truth | no instance spread: v2 / v1 | logit spread sd 0.5: v2 / v1 |
|---|---|---|
| 10 % = 10 % (false alarm) | 0.2 % / 0.6 % | 2.2 % / 4.7 % |
| 50 % = 50 % (false alarm) | 0.7 % / 0.9 % | 4.2 % / 10.7 % |
| 10 % -> 29 % | 76 % / 81 % | 56 % / 71 % |
| 5 % -> 20 % | 73 % / 78 % | 61 % / 73 % |
| 5 % -> 15 % | 39 % / 41 % | 36 % / 45 % |
| 50 % -> 70 % | 56 % / 65 % | 26 % / 54 % |
- With instance spread, v1's Fisher false-alarms at 5-11 % instead of 1 %, which confirms T3's point. v2 halves that but stays above 1 % because phi from 5 instances is noisy. v2 pays for it with less power on a mid-rate shift.
- A FAIL under v2 is a real NEW-vs-OLD gap beyond instance spread; a PASS still only means "not distinguishable at this power".

## Memcheck gate (window C), replaces "0 errors"
- Gate pass: `compute-sanitizer --tool memcheck --report-api-errors no` reports **0 memory errors**.
- Second record: the default run (API errors on) may contain only the known Triton 3.8.0 `loadBinary` probe, `cuFuncSetAttribute(..., SHARED_MEMORY_MODE/ALLOW_OVERSIZED)` = CUDA_ERROR_INVALID_VALUE for `_gemm_splitk`, once per load. Any other API error, or this one on a different kernel = FAIL.
