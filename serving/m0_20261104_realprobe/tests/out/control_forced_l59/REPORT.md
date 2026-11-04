# M0d real-weight probe (round 3): summary (2026-11-04T13:08:36Z)

**REALPROBE NO BLOCKER; COMPLETE**

Validator: box/rp_summary.py (PREREG_v3.md section 3). Every pass is re-derived from raw records; the raw tables are in the stage JSON files (see tools in README).

## Blockers

- none

## INVALID evidence

- none

## Fetch failed closed (tell T3)

- none

## Incomplete (not a pass)

- none

## Report only (named for T3)

- non-root control (report only): OK; FAST (the build dir was writable after all) in 0.01 s; {'uid': 1000, 'gid': 1000, 'HOME': '/home/yannic', 'build_root': '/home/yannic/.cache/torch_extensions'}
- Q5 MEASURED memory: peak 31.8 GiB of 150.0 GiB (412 NVML samples, 250 ms; before the race 0.6 GiB); 80 GB-card headroom 42.7 GiB
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L59 r0 gates ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T385', 'T<8 pooled'] (T1 2.044e-02; T2 2.053e-02; T3 2.055e-02)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L59 r1 gates ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T385', 'T<8 pooled'] (T1 2.046e-02; T2 2.050e-02; T3 2.047e-02)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L59 r2 gates ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T385', 'T<8 pooled'] (T1 2.038e-02; T2 2.056e-02; T3 2.045e-02)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L59 r3 gates ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T385', 'T<8 pooled'] (T1 2.047e-02; T2 2.051e-02; T3 2.055e-02)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L59 r4 gates ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T385', 'T<8 pooled'] (T1 2.046e-02; T2 2.052e-02; T3 2.052e-02)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L59 r5 gates ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T385', 'T<8 pooled'] (T1 2.050e-02; T2 2.056e-02; T3 2.056e-02)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L59 r6 gates ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T385', 'T<8 pooled'] (T1 2.042e-02; T2 2.055e-02; T3 2.060e-02)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L59 r7 gates ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T385', 'T<8 pooled'] (T1 2.038e-02; T2 2.046e-02; T3 2.047e-02)
- cleanup verified by the daemon: container absent True, scratch absent True

## Q5 judge-default build, 8 racing ranks (MEASURED)

- verdict PASS; builds ['SC6']; hook wall per rank min / max 0.03 / 0.06 s; NVML peak 31.8 GiB; libraries under /root/.cache/torch_extensions/py312_cu129: True

## Q1 real hook in serving's admission mode (MEASURED)

| layer | FAST / FALLBACK / other | sweep | builds | worst serving-gate value / bound |
|---|---|---|---|---|
| 1 | 8 / 0 / 0 | ['full'] | ['SC6'] | 0.59 |
| 2 | 8 / 0 / 0 | ['short'] | ['SC6'] | 0.15 |
| 31 | 8 / 0 / 0 | ['short'] | ['SC6'] | 0.15 |
| 59 | 8 / 0 / 0 | ['short'] | ['SC6'] | 0.15 |

## Q3 M0d vs stock vs stock A/A, eight-rank sums (MEASURED; a conditional proxy, report only)

| layer | worst vs stock (case) | its stock A/A | worst gap / A/A | worst row vs stock | worst vs oracle (R, iso) | min bit share |
|---|---|---|---|---|---|---|
| 1 | 7.777e-04 (E4) | 5.692e-04 | 1.40 | 1.139e-03 | 6.190e-04 | 0.9850 |
| 2 | 8.001e-04 (R1) | 6.319e-04 | 1.45 | 1.121e-03 | 6.248e-04 | 0.9848 |
| 31 | 8.567e-04 (E1) | 6.530e-04 | 1.55 | 1.149e-03 | 6.246e-04 | 0.9848 |
| 59 | 2.079e-02 (R1) | 4.825e-04 | 43.09 | 2.097e-02 | 2.081e-02 | 0.0000 |

## Q2 all 60 NVFP4 layers (MEASURED)

- measured 60; guard failures []; LUT []; plain PRMT []; header []

## Q4 the 14 widths on synthetic weights (MEASURED)

- numerics PASS (322 cases; worst vs oracle 6.469e-04, worst vs stock 7.600e-04); soak PASS (28 of 28 runs pass)

## Stages

| stage | state | rc | last progress |
|---|---|---|---|
| q5build | OK | 0 | done:q5build |
| stockwarm | OK | 0 | done:stockwarm |
| q1 | OK | 0 | done:q1 |
| q3 | OK | 0 | done:q3 |
| q2 | OK | 0 | done:q2 |
| q4 | OK | 0 | done:q4 |
| q5nonroot | OK | 0 | done:q5nonroot |

Not established: real activations, TP8 / EP8, the full model, DFlash acceptance, exact-token agreement, TTFT, throughput; layers other than 1, 2, 31, 59 numerically; unsampled scale outliers; the judge's user / mounts / CPU quota. No timing result is claimed.

