# l2-prefetch — `cp.async.bulk.prefetch.L2.global` from a compute-bound neighbour

**Hypothesis (CLAIMED, doc #6):** TRT-LLM's `xqa/tma.h` prefetches the next kernel's bytes into L2 while the current
kernel computes; "unquantified; hides descriptor/L2 latency". Our decode layer runs a compute-bound kernel right
before a weight-heavy one, so the first 32 MB of the 40 MB weight stream could arrive from L2 (~2× HBM) instead of
HBM. Test: A = 20 µs of FMA (calibrated per block), B = 40 MB of TMA through a 2-stage 32 KB ring, arms
A, A+prefetch, B, A→B, (A+prefetch)→B. `B_after_A` is derived per repetition, so the extra graph node is common bias.

**What result changes our plan.** If `B_prefetched_vs_not` ≲ 0.95 *and* `A_issue_cost` ≈ 1.0, add a "prefetch my
successor's first N bytes" prologue to every compute-bound kernel in the decode graph (and size N by how much of the
successor's stream fits in L2 while we compute). If `A_issue_cost` > 1.02, the issue itself costs and only large
prefetches are worth it. If `B` is unchanged, the prefetch is being dropped or evicted — do not ship it.

**MEASURED locally (sm_120, 3 blocks × 12 reps):** A 18.4 µs, B 49.2 µs (0.81 TB/s, its HBM is the limit),
AB 67.6, ABpf 63.5 → `B_prefetched_vs_not` 0.905 REAL WIN, `AB_total` 0.939 REAL WIN, `A_issue_cost` 1.004 NOISE.
The local GPU is not the judge: on H200 all 32 MB fits in the 50 MB L2 and B is 4–5× faster, so the expected effect
there is larger, not smaller — but only the queued run decides it.

**CLAIMED, not measured here:** that a *judge-shaped* decode kernel's first tile is on the critical path enough for
this to show up end-to-end. This bench measures the two-kernel window only.
