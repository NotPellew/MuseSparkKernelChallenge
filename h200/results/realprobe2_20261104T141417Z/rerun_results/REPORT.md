# M0d real-weight probe (round 3): summary (2026-11-04T15:13:49Z)

**REALPROBE BLOCKER (15): stop the first check and go to Yannic**

Validator: box/rp_summary.py (PREREG_v3.md section 3). Every pass is re-derived from raw records; the raw tables are in the stage JSON files (see tools in README).

## Blockers

- B3 fallback (full sweep, certain in serving): Q1 L1 r0: [fast-moe m0d] experts@0: stock Marlin (RuntimeError: self-test T128: rel L2 4.656e-04 (tol 0.0012), worst row 5.477e-03 (tol 0.0052) vs the stock-boundary orac
- B3 fallback (full sweep, certain in serving): Q1 L2 r0: [fast-moe m0d] experts@0: stock Marlin (RuntimeError: self-test T400: rel L2 5.342e-04 (tol 0.0012), worst row 5.978e-03 (tol 0.0052) vs the stock-boundary orac
- B3 fallback (short sweep, certain in serving): Q1 L2 r1: [fast-moe m0d] experts@32: stock Marlin (RuntimeError: self-test T128: rel L2 8.537e-04 (tol 0.0012), worst row 5.673e-03 (tol 0.0052) vs the stock-boundary ora
- B3 fallback (short sweep, certain in serving): Q1 L59 r2: [fast-moe m0d] experts@64: stock Marlin (RuntimeError: self-test iso32: local expert 17 rel L2 4.225e-03 (tol 0.0028))
- B3 fallback (full sweep, certain in serving): Q1 L1 r3: [fast-moe m0d] experts@96: stock Marlin (RuntimeError: self-test T400: rel L2 3.500e-04 (tol 0.0012), worst row 6.573e-03 (tol 0.0052) vs the stock-boundary ora
- B3 fallback (short sweep, certain in serving): Q1 L31 r3: [fast-moe m0d] experts@96: stock Marlin (RuntimeError: self-test iso32: local expert 26 rel L2 3.539e-03 (tol 0.0028))
- B3 fallback (full sweep, certain in serving): Q1 L1 r6: [fast-moe m0d] experts@192: stock Marlin (RuntimeError: self-test T400: rel L2 3.824e-04 (tol 0.0012), worst row 6.761e-03 (tol 0.0052) vs the stock-boundary or
- B3 fallback (short sweep, certain in serving): Q1 L31 r6: [fast-moe m0d] experts@192: stock Marlin (RuntimeError: self-test iso32: local expert 13 rel L2 3.772e-03 (tol 0.0028))
- B3 fallback (short sweep, certain in serving): Q1 L59 r6: [fast-moe m0d] experts@192: stock Marlin (RuntimeError: self-test T128: rel L2 7.334e-04 (tol 0.0012), worst row 5.790e-03 (tol 0.0052) vs the stock-boundary or
- B3 fallback (later-layer sweep): Q3 L1 r0
- B3 fallback (later-layer sweep): Q3 L2 r1
- B3 fallback (later-layer sweep): Q3 L31 r3
- B3 fallback (later-layer sweep): Q3 L31 r6
- B3 fallback (later-layer sweep): Q3 L59 r2
- B3 fallback (later-layer sweep): Q3 L59 r6

## INVALID evidence

- none

## Fetch failed closed (tell T3)

- none

## Incomplete (not a pass)

- none

## Report only (named for T3)

- non-root control (report only): CRASH; None in None s; {'uid': 1001, 'gid': 1001, 'HOME': '/nonexistent', 'build_root': '/nonexistent/.cache/torch_extensions'}
- Q5 MEASURED memory: peak 33.55 GiB of 140.4 GiB (762 NVML samples, 250 ms; before the race 1.2 GiB); 80 GB-card headroom 41.0 GiB
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L59 r0 gates ['T385'] (T385 5.252e-03)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L31 r1 gates ['T32'] (T32 5.226e-03)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L2 r4 gates ['T400'] (T400 5.671e-03)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L31 r4 gates ['T256', 'T400'] (T256 6.515e-03; T400 6.052e-03)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L59 r4 gates ['T5', 'T385', 'T400', 'T<8 pooled'] (T5 6.434e-03; T385 6.182e-03; T400 6.462e-03)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L59 r5 gates ['T385', 'T400'] (T385 5.615e-03; T400 6.235e-03)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L2 r7 gates ['T385'] (T385 6.222e-03)
- Q1 FORCED FULL SWEEP WOULD FAIL (report only, for T3): Q1 L31 r7 gates ['T8'] (T8 4.722e-03)
- cleanup verified by the daemon: container absent True, scratch absent True

## Q5 judge-default build, 8 racing ranks (MEASURED)

- verdict PASS; builds ['SC6']; hook wall per rank min / max 165.25 / 165.34 s; NVML peak 33.55 GiB; libraries under /root/.cache/torch_extensions: True

## Q1 real hook in serving's admission mode (MEASURED)

| layer | FAST / FALLBACK / other | sweep | builds | worst serving-gate value / bound |
|---|---|---|---|---|
| 1 | 5 / 3 / 0 | ['full'] | ['SC6'] | 0.84 |
| 2 | 6 / 2 / 0 | ['full', 'short'] | ['SC6'] | 0.83 |
| 31 | 6 / 2 / 0 | ['full', 'short'] | ['SC6'] | 0.90 |
| 59 | 6 / 2 / 0 | ['short'] | ['SC6'] | 0.93 |

## Q3 M0d vs stock vs stock A/A, eight-rank sums (MEASURED; a conditional proxy, report only)

| layer | worst vs stock (case) | its stock A/A | worst gap / A/A | worst row vs stock | worst vs oracle (R, iso) | min bit share |
|---|---|---|---|---|---|---|
| 1 | no eight-rank sums | | | | | |
| 2 | no eight-rank sums | | | | | |
| 31 | no eight-rank sums | | | | | |
| 59 | no eight-rank sums | | | | | |

## Q2 all 60 NVFP4 layers (MEASURED)

- measured 60; guard failures []; LUT []; plain PRMT []; header []

## Q4 the 14 widths on synthetic weights (MEASURED)

- numerics PASS (322 cases; worst vs oracle 7.675e-04, worst vs stock 6.726e-04); soak PASS (28 of 28 runs pass)

## Stages

| stage | state | rc | last progress |
|---|---|---|---|
| q5build | OK | 0 | done:q5build |
| stockwarm | OK | 0 | done:stockwarm |
| q1 | OK | 0 | done:q1 |
| q3 | OK | 0 | done:q3 |
| q2 | OK | 0 | done:q2 |
| q4 | OK | 0 | done:q4 |
| q5nonroot | CRASH | 4 | cpu:q5nonroot:start |

Not established: real activations, TP8 / EP8, the full model, DFlash acceptance, exact-token agreement, TTFT, throughput; layers other than 1, 2, 31, 59 numerically; unsampled scale outliers; the judge's user / mounts / CPU quota. No timing result is claimed.

