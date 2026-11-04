# M0d real-weight probe (round 3): summary (2026-11-04T13:08:00Z)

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
- Q1 CONDITIONAL fallback (report only, for T3): Q1 L31 r0 fails only full-sweep gates ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T385', 'T<8 pooled']; serving runs that sweep here only if no unsampled earlier layer (of 2..30) cached build PRMT
- Q1 CONDITIONAL fallback (report only, for T3): Q1 L31 r1 fails only full-sweep gates ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T385', 'T<8 pooled']; serving runs that sweep here only if no unsampled earlier layer (of 2..30) cached build PRMT
- Q1 CONDITIONAL fallback (report only, for T3): Q1 L31 r2 fails only full-sweep gates ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T385', 'T<8 pooled']; serving runs that sweep here only if no unsampled earlier layer (of 2..30) cached build PRMT
- Q1 CONDITIONAL fallback (report only, for T3): Q1 L31 r3 fails only full-sweep gates ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T385', 'T<8 pooled']; serving runs that sweep here only if no unsampled earlier layer (of 2..30) cached build PRMT
- Q1 CONDITIONAL fallback (report only, for T3): Q1 L31 r4 fails only full-sweep gates ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T385', 'T<8 pooled']; serving runs that sweep here only if no unsampled earlier layer (of 2..30) cached build PRMT
- Q1 CONDITIONAL fallback (report only, for T3): Q1 L31 r5 fails only full-sweep gates ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T385', 'T<8 pooled']; serving runs that sweep here only if no unsampled earlier layer (of 2..30) cached build PRMT
- Q1 CONDITIONAL fallback (report only, for T3): Q1 L31 r6 fails only full-sweep gates ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T385', 'T<8 pooled']; serving runs that sweep here only if no unsampled earlier layer (of 2..30) cached build PRMT
- Q1 CONDITIONAL fallback (report only, for T3): Q1 L31 r7 fails only full-sweep gates ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T385', 'T<8 pooled']; serving runs that sweep here only if no unsampled earlier layer (of 2..30) cached build PRMT
- Q2 layer 31: a scale byte below 0x40: plain PRMT build there (extra cold build)
- cleanup verified by the daemon: container absent True, scratch absent True

## Q5 judge-default build, 8 racing ranks (MEASURED)

- verdict PASS; builds ['SC6']; hook wall per rank min / max 0.03 / 0.05 s; NVML peak 31.8 GiB; libraries under /root/.cache/torch_extensions/py312_cu129: True

## Q1 real hook in serving's admission mode (MEASURED)

| layer | FAST / FALLBACK / other | sweep | builds | worst serving-gate value / bound |
|---|---|---|---|---|
| 1 | 8 / 0 / 0 | ['full'] | ['SC6'] | 0.59 |
| 2 | 8 / 0 / 0 | ['short'] | ['SC6'] | 0.15 |
| 31 | 0 / 8 / 0 | [] | [] | None |
| 59 | 8 / 0 / 0 | ['short'] | ['SC6'] | 0.15 |

## Q3 M0d vs stock vs stock A/A, eight-rank sums (MEASURED; a conditional proxy, report only)

| layer | worst vs stock (case) | its stock A/A | worst gap / A/A | worst row vs stock | worst vs oracle (R, iso) | min bit share |
|---|---|---|---|---|---|---|
| 1 | 7.777e-04 (E4) | 5.692e-04 | 1.40 | 1.139e-03 | 6.190e-04 | 0.9850 |
| 2 | 8.001e-04 (R1) | 6.319e-04 | 1.45 | 1.121e-03 | 6.248e-04 | 0.9848 |
| 31 | 2.074e-02 (R1) | 4.518e-04 | 45.91 | 2.074e-02 | 2.076e-02 | 0.0000 |
| 59 | 7.693e-04 (E1) | 6.793e-04 | 1.56 | 1.115e-03 | 6.821e-04 | 0.9834 |

## Q2 all 60 NVFP4 layers (MEASURED)

- measured 60; guard failures []; LUT []; plain PRMT [31]; header []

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

