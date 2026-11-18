# First-token attribution on one eight-H200 node

**Question.** During one uncached, 74,160-token coding request on scored B, which phase occupies enough exposed wall time to justify building E? Stock measures how that time moved. A clean request measures latency through the first positive completion count. Nsight measures intervals inside the same client boundary. A win in this experiment is a diagnosis. It confers no serving-stage or leaderboard verdict.

## Fixed arms and order

Use the judge image and launch arguments in launch.json, TP8/EP8, on a single HGX H200 SXM NVSwitch node. A is unmodified SGLang 297e54fd. A2 is another load of the same stock sources. B is 8f97133774f5acf97cd6e2a034392291. Each run starts a fresh container, target, draft and KV cache. Each source variant gets its own compiler-cache directory. Only the two profile containers add host NVTX annotations. The original and installed source hashes cover every B file and all diagnostic edits. setup.py fails before serving if they disagree.

Run ten loads in this order.

1. Throwaway warm stock, then warm B.
2. Clean block 0 in order A, B, A2.
3. Profile B, then profile A, apart from clean timing.
4. Clean block 1 in order A2, B, A.

Every process first completes one warm coding request. Each clean load then serves three uncached requests, one at a time, in seed order 6201, 6202, 6203. Each profile load serves just seed 6201 after warm-up and profiles its first turn. This gives six requests per clean side and two Nsight reports. All requests use the pinned target tokenizer and shuffle public inference source files in the exact image into coding contexts. Each starts with a distinct first token, contains exactly 74,160 IDs, and requests 220 output tokens with EOS ignored. Four sealed payload hashes bind all arms, including warm-up. A valid streamed request has zero cached tokens, 220 completed tokens and at least one positive completion event. Sampling uses temperature 0.7, top-k 64 and top-p 0.95. The prompt contents and fixed length model an agentic first turn. The judge varies lengths and holds its own inputs.

## Path and clock gates

Before each warm request, require the completed server startup, the resolved judge parameters, all eight rank log prefixes, and B's 60-fast/0-fallback and 62-row-shard admissions on each rank. Recheck in scoring. Each request must show four 16,384-token prefills and one 8,624-token prefill in its own log byte window. Require B's native prefill graph for all five. Stock uses its own native graph policy, which must repeat across A, A2, clean and profile runs. In both traces, require all eight physical GPUs, distinct matching target TP rank scopes, exact prefix offsets, kernel-level records for all five chunks and the intended grouped-projection or Marlin dispatch per rank/chunk. Require QKV, O and the correct attention mode for each of the 62 layers in each of the five chunks on every rank. Require router and draft FC on every rank and all three B MoE collectives. Reconcile SQLite activity counts, expert signatures, window and all eight per-device partitions in scoring.

Read the supported clocks of all eight GPUs. Select the highest common memory step, then the highest common SM step at or below 1320 MHz for that memory step. Lock SM clocks. Each measured request gets a 100 ms P4 log covering all GPUs through completion. Require at least ten busy samples per rank, at least one at 50% or above, the selected actual SM and memory clocks throughout every busy sample and no team P4 slowdown bits. Reject a missing device, P4 file or incomplete request. Release clocks on exit. Timing uses the complete unmodified server run with its usual eager nodes and captured graph replays. No Nsight or source annotations in clean timing.

## Attribution and decision

Arm the profiler 3 seconds before sending. End the inner client range as soon as the first streamed completion arrives. Leave a 2-second collection tail, outside the measured interval. Use Nsight Systems graph-node tracing with NVTX precapture to resolve graph-replay nodes to their original build-site phase. Use live CUDA submission scopes for eager work. Clip all intervals to the inner client range. The union across devices distinguishes one active phase, heterogeneous overlap, and all devices idle. Per-GPU unions, stream lanes, per-chunk totals and raw launches remain available. Sums of kernel durations can exceed wall time.

The fixed decision buckets are full and sliding attention together, TP/EP communication, dense target projections, experts, draft context, router/norms, and all GPUs idle. Keep the attention modes and the individual collectives separate in the raw ledger. For correctly aligned collective calls record entry skew, the interval all ranks were executing, and exit skew. Those intervals can include device waits. For all-GPU idle spans record whether the following submission arrived during the gap, was already submitted, or lacks a correlation. Use host CUDA APIs, OS runtime calls of at least 50 µs and raw synchronization records to investigate causality. An upper bound on an exposed interval is not a speedup claim.

- **INVALID** if an identity, hardware, price, deadline, correctness-of-workload, P4, arm path or trace coverage gate fails. A timeout, interruption or absent verdict yields no result. Keep partial raw files.
- **INCONCLUSIVE** if either block's median of paired stock/stock TTFT ratios differs from one by more than 3%, or either trace's TTFT is outside 0.75–1.35 times its same-prompt two-load clean median. Also inconclusive if less than 75% of either wall interval is assigned to the fixed buckets, if the largest B bucket fails either minimum (300 ms and 15% of B wall), or if the two largest B buckets differ by less than 3% of B wall.
- **PROFILE_READY** otherwise. Report the two clean block medians per arm, the stock/B and A/A paired ratios, trace overhead, both wall partitions, phase deltas and the largest exposed B bucket. Use the aligned collective arrivals, chunk and layer geometry, and roofline to pick a causal experiment inside that bucket. A faster scored patch requires its own tests and review.

For a communication lead, test whether the last arriving ranks are still doing upstream work or all ranks spend the interval in the collective. For attention, compare the 16 full layers with the 46 sliding layers as prefix grows. For a dense or draft lead, compare GEMM time with the per-shape floor and look for replication and hidden-state motion. For idle, inspect host submission and synchronization against stream readiness. If multiple phases overlap or the reference floor is approached, report that limitation before proposing a change.

## Stop and cost

One new eight-GPU spot allocation with a fresh quote and a provider maximum below $3/GPU-hour. T3 owns the start, external stop fuse and verified stop. At most one start attempt per hour. Start-request-to-stop cap 7200 seconds, body ends at deadline minus 600 seconds, independent stop fuse at deadline minus 300 seconds. Stop as soon as the batch exits, including errors. No retry or extension under this request. Pre-stage the image and both immutable models. Never cold-download models during the paid window. Existing one-GPU authority cannot release this request.
