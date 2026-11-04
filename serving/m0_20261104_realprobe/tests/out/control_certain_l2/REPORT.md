# M0d real-weight probe (round 3): summary (2026-11-04T13:08:18Z)

**REALPROBE BLOCKER (8): stop the first check and go to Yannic**

Validator: box/rp_summary.py (PREREG_v3.md section 3). Every pass is re-derived from raw records; the raw tables are in the stage JSON files (see tools in README).

## Blockers

- B3 fallback (full sweep, certain in serving): Q1 L2 r0: [fast-moe m0d] experts@0: stock Marlin (RuntimeError: self-test T1: worst row 2.044e-02 (tol 0.0052) vs the stock-boundary oracle)
- B3 fallback (full sweep, certain in serving): Q1 L2 r1: [fast-moe m0d] experts@32: stock Marlin (RuntimeError: self-test T1: worst row 2.046e-02 (tol 0.0052) vs the stock-boundary oracle)
- B3 fallback (full sweep, certain in serving): Q1 L2 r2: [fast-moe m0d] experts@64: stock Marlin (RuntimeError: self-test T1: worst row 2.038e-02 (tol 0.0052) vs the stock-boundary oracle)
- B3 fallback (full sweep, certain in serving): Q1 L2 r3: [fast-moe m0d] experts@96: stock Marlin (RuntimeError: self-test T1: worst row 2.047e-02 (tol 0.0052) vs the stock-boundary oracle)
- B3 fallback (full sweep, certain in serving): Q1 L2 r4: [fast-moe m0d] experts@128: stock Marlin (RuntimeError: self-test T1: worst row 2.046e-02 (tol 0.0052) vs the stock-boundary oracle)
- B3 fallback (full sweep, certain in serving): Q1 L2 r5: [fast-moe m0d] experts@160: stock Marlin (RuntimeError: self-test T1: worst row 2.050e-02 (tol 0.0052) vs the stock-boundary oracle)
- B3 fallback (full sweep, certain in serving): Q1 L2 r6: [fast-moe m0d] experts@192: stock Marlin (RuntimeError: self-test T1: worst row 2.042e-02 (tol 0.0052) vs the stock-boundary oracle)
- B3 fallback (full sweep, certain in serving): Q1 L2 r7: [fast-moe m0d] experts@224: stock Marlin (RuntimeError: self-test T1: worst row 2.038e-02 (tol 0.0052) vs the stock-boundary oracle)

## INVALID evidence

- none

## Fetch failed closed (tell T3)

- none

## Incomplete (not a pass)

- none

## Report only (named for T3)

- non-root control (report only): OK; FAST (the build dir was writable after all) in 0.01 s; {'uid': 1000, 'gid': 1000, 'HOME': '/home/yannic', 'build_root': '/home/yannic/.cache/torch_extensions'}
- Q5 MEASURED memory: peak 31.8 GiB of 150.0 GiB (412 NVML samples, 250 ms; before the race 0.6 GiB); 80 GB-card headroom 42.7 GiB
- Q2 layer 2: a scale byte below 0x40: plain PRMT build there (extra cold build)
- cleanup verified by the daemon: container absent True, scratch absent True

## Q5 judge-default build, 8 racing ranks (MEASURED)

- verdict PASS; builds ['SC6']; hook wall per rank min / max 0.03 / 0.06 s; NVML peak 31.8 GiB; libraries under /root/.cache/torch_extensions/py312_cu129: True

## Q1 real hook in serving's admission mode (MEASURED)

| layer | FAST / FALLBACK / other | sweep | builds | worst serving-gate value / bound |
|---|---|---|---|---|
| 1 | 8 / 0 / 0 | ['full'] | ['SC6'] | 0.59 |
| 2 | 0 / 8 / 0 | [] | [] | None |
| 31 | 8 / 0 / 0 | ['short'] | ['SC6'] | 0.15 |
| 59 | 8 / 0 / 0 | ['short'] | ['SC6'] | 0.15 |

## Q3 M0d vs stock vs stock A/A, eight-rank sums (MEASURED; a conditional proxy, report only)

| layer | worst vs stock (case) | its stock A/A | worst gap / A/A | worst row vs stock | worst vs oracle (R, iso) | min bit share |
|---|---|---|---|---|---|---|
| 1 | 7.777e-04 (E4) | 5.692e-04 | 1.40 | 1.139e-03 | 6.190e-04 | 0.9850 |
| 2 | 2.064e-02 (E1) | 5.416e-04 | 39.71 | 2.077e-02 | 2.056e-02 | 0.0000 |
| 31 | 8.567e-04 (E1) | 6.530e-04 | 1.55 | 1.149e-03 | 6.246e-04 | 0.9848 |
| 59 | 7.693e-04 (E1) | 6.793e-04 | 1.56 | 1.115e-03 | 6.821e-04 | 0.9834 |

## Q2 all 60 NVFP4 layers (MEASURED)

- measured 60; guard failures []; LUT []; plain PRMT [2]; header []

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

