# Serving rehearsal summary (shard62): h200/results/serving_rehearsal/shard62

Candidate arm: ourswgs. MEASURED unless marked DERIVED. Rules: README.md section 4 (decided below).

## Per rung (unprofiled turns; MEASURED)

| c | stock step ms | cand step ms | ratio | stock TTFT0 ms | cand TTFT0 ms | ratio | accept |
|---|---|---|---|---|---|---|---|
| 1 | 31.47 | 22.75 | 0.723 | 921 | 673 | 0.73 | 1.004566210045662 |
| 4 | 33.52 | 25.70 | 0.767 | 3980 | 2710 | 0.68 | 1.004566210045662 |
| 16 | 52.64 | 34.45 | 0.654 | 14051 | 8829 | 0.63 | 1.004566210045662 |
| 32 | 88.72 | 54.02 | 0.609 | 20388 | 13941 | 0.68 | 1.004566210045662 |

## Startup (s; informational, D3 uses the port's own build / prepare; shard_read depends on the page cache, see prewarm)

| arm | prewarm | healthy after | shard_read_s | weight_load_s | fast_moe_prepare_s | draft_load_s | prefill_capture_s | verify_capture_s | draft_capture_s |
|---|---|---|---|---|---|---|---|---|---|
| stock | 37 | 429 | 10.0 | 13.1 | - | 0.4 | 352.2 | 6.0 | 3.6 |
| ourswgs | 308 | 259 | 10.0 | 28.1 | 14.4 | 0.4 | 143.9 | 5.2 | 7.3 |

## Step split (torch profiler; heuristic buckets, audit top kernels in summary.json)

| arm c | moe | attention | lm_head | target_gemm | target_other | drafter | select | accept | memcpy | unattributed | idle | non-forward (unprofiled step - busy) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stock c=1 | 59.5% | 3.3% | 2.5% | 17.5% | 13.9% | 0.6% | 0.0% | 0.0% | 0.0% | 5.1% | 3.1% | 0.74 ms (2 %) |
| stock c=16 | 74.9% | 2.7% | 1.6% | 10.8% | 5.4% | 0.4% | 0.0% | 0.1% | 0.0% | 3.5% | 1.4% | 1.10 ms (2 %) |
| stock c=32 | 80.9% | 2.2% | 1.4% | 7.6% | 4.4% | 0.3% | 0.0% | 0.1% | 0.0% | 2.8% | 0.8% | 1.27 ms (1 %) |
| ourswgs c=1 | 56.9% | 4.5% | 3.5% | 24.3% | 8.3% | 0.8% | 0.0% | 0.1% | 0.1% | 7.1% | 2.2% | 0.45 ms (2 %) |
| ourswgs c=16 | 62.0% | 4.5% | 2.5% | 17.4% | 6.8% | 0.6% | 0.0% | 0.2% | 0.0% | 5.5% | 1.7% | 0.54 ms (2 %) |
| ourswgs c=32 | 68.4% | 3.9% | 2.2% | 13.7% | 5.8% | 0.6% | 0.0% | 0.2% | 0.0% | 4.8% | 1.1% | 0.97 ms (2 %) |

## Decisions

| rule | verdict |
|---|---|
| clock | PASS |
| D1 | GO |
| D2 | PASS |
| D3 | OK |
| D4 | STOCK-NONDETERMINISTIC/OK-RELATIVE |
| D6 | MOE-FIRST |
| D7 | NOT-WORSE |

SUMMARY_RC 0 (VALID)
