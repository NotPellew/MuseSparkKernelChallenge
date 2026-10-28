# Nearby T=24..64 robustness lane

Scope: measurement first for team NotPellew. No scored gain expected. Base is `rebase/cand_vj_np2w.py`, MD5 `f94e8b59fd6080533f379383e6506085`; SGLang baseline is `baseline.py`, MD5 `39d19069f53373f6ea459cafc43af1ab`. Neither file is edited here.

## Step 1 protocol

- Four independent paired blocks, AB/BA/AB/BA, 40 cold-L2 CUDA-graph replays per shape and arm. A = SGLang `baseline.py`; B = np2w. Shapes: T = 24, 32, 33, 40, 48, 64, sliding and full, ctx 80000, q_len 1.
- One nsys graph-node trace of np2w at T = 32 and 33, sliding and full, 20 cold-L2 replays per shape.
- Every box arm has a `timeout`; the job runs exclusively through `h200/remote_dev.sh` on `okc-h200p`.
- No new candidate is involved, so candidate preflight/localwarm is not applicable to Step 1. Python/shell syntax checks are run locally before queueing.

## Result: STOP at Decision 1

**MEASURED:** every T=33..64 speedup is at least 1.3x, so the review risk is negligible under the agreed gate. No Step 2 candidate was created and no scored-shape A/B or fence gate was needed. np2w, np2b and submitted files remain untouched.

### Step 1a: SGLang / np2w paired A/B (job 0509-nearby-step1)

All numbers below are **MEASURED**. Times are medians over four blocks and 40 paired cold-L2 graph replays per block, with empty-graph replay cost subtracted. Speedup is the median paired SGLang-time/np2w-time ratio. Every shape passed correctness in every block.

| T | layer | SGLang us | np2w us | speedup | four-block ratio range |
|---:|---|---:|---:|---:|---:|
| 24 | sliding | 332.61 | 161.76 | 2.0541x | 2.0450..2.0626 |
| 24 | full | 712.75 | 271.42 | 2.6265x | 2.6237..2.6272 |
| 32 | sliding | 270.85 | 153.97 | 1.7592x | 1.7562..1.7605 |
| 32 | full | 621.44 | 317.31 | 1.9589x | 1.9541..1.9636 |
| 33 | sliding | 275.42 | 179.15 | 1.5378x | 1.5358..1.5422 |
| 33 | full | 638.24 | 348.11 | 1.8340x | 1.8335..1.8374 |
| 40 | sliding | 287.36 | 189.18 | 1.5193x | 1.5162..1.5214 |
| 40 | full | 936.42 | 396.43 | 2.3714x | 2.3694..2.3740 |
| 48 | sliding | 298.11 | 187.95 | 1.5857x | 1.5781..1.5949 |
| 48 | full | 943.33 | 433.47 | 2.1779x | 2.1738..2.1855 |
| 64 | sliding | 339.57 | 204.26 | 1.6648x | 1.6537..1.6692 |
| 64 | full | 1040.56 | 505.57 | 2.0551x | 2.0532..2.0556 |

The minimum T=33..64 ratio is **MEASURED 1.5193x** at T=40 sliding. Raw blocks and the generated summary are in `results/ab/` and `results/ab_summary.md`.

### Step 1b: np2w nsys spans (same job)

All numbers below are **MEASURED** from 20 cold-L2 graph-node replays per shape, dropping the first two from each median. The nsys span and the A/B event time are different measurement modes and must not be mixed.

| layer | metric | T=32 us | T=33 us | delta us |
|---|---|---:|---:|---:|
| sliding | whole-graph span | 163.296 | 176.656 | +13.361 |
| sliding | dense total | 59.104 | 68.128 | +9.024 |
| sliding | MoE | 90.208 | 78.272 | -11.936 |
| sliding | launch/PDL residual | -11.904 | 5.168 | +17.072 |
| full | whole-graph span | 304.048 | 345.745 | +41.697 |
| full | dense total | 59.024 | 67.520 | +8.496 |
| full | MoE | 72.432 | 82.400 | +9.968 |
| full | launch/PDL residual | -12.688 | 5.008 | +17.696 |

`launch/PDL residual` is span minus the sum of kernel durations: gaps minus overlap, not a standalone launch-time measurement. **MEASURED:** no separate norm-gate graph node appears in these four traces. Full per-kernel tables are in `results/profile/spans.md`; the raw CSV and order metadata are beside it.

**CLAIMED interpretation:** do not read the MoE deltas as the isolated cost of the T>32 kernel switch: the shapes use different generated inputs and routing, and the sliding/full MoE deltas have opposite signs. The robust conclusion is the Decision 1 ratio, not a precise decomposition of the earlier CUPTI +51 us cliff.

The box job returned rc=1 only because the stock analyzer counted cuBLAS `splitKreduce_kernel` nodes as external flush reductions (160 segments instead of 80). The A/B, nsys profile and CSV export had all completed successfully. `analyze_spans.py` splits only on the external `at::native::reduce_kernel`; it produced the verified local report from that CSV. `job.sh` now uses this analyzer for reproducibility.

Status: **COMPLETE; stopped at Decision 1 as instructed.**
