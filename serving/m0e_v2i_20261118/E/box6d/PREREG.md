# Six-layer E versus B first-turn profile

**Decision.** Does E shorten the layer interval on eight H200s relative to B, and which operations account for the difference? This is a single-capture diagnostic. Each comparison requires complete evidence from E and B. A third stock capture supplies absolute attribution when time permits.

## Workload and order

Use the digest-pinned SGLang judge image at base `297e54fd`. B is `8f97133774f5acf97cd6e2a034392291`, E is `01647ff42c954b2d7920e55e8841f314`. The common trace instrumentation has a separate expected source manifest for each arm. Fetch real target layers 0–5, embeddings, final norm and language head. Preserve the original tensor bytes, shapes and scale tensors. Shorten the layer count and the three per-layer lists. Layer 0 has BF16 experts, layers 1–5 use NVFP4. Layers 1 and 5 use full attention. The other four attend to a 2,048-key window. The sampled sixth layer uses the model's final-layer epilogue.

Each arm uses its own clean server process in the pinned image, TP8/EP8, target only, FA3, FP8 KV and the frozen admission policy. Every process sends one disjoint uncached 74,160-token warm request before the profiler range. Each capture then sends the same sealed uncached 74,160-token prompt, streams exactly one output token and executes four 16,384-token chunks followed by 8,624 tokens. The patched tail chunk uses the 8,704-token graph. The capture covers submission through the first streamed completion. Nsight records CUDA kernels, copies, graph nodes with their capture-time ranges, NVTX and OS runtime. Export the reports on this PC after STOPPED.

1. Capture E once. Immediately after the capture on the same server, run seeds 6202 and 6203. Each must return one token over five graph chunks within its 20-second timeout. Both replay requests are mandatory, including per-rank graph path checks on the profiled request and chunk-log checks on both replays.
2. Capture B once. Require successful E and B exits, checksummed reports, and the E replay receipt.
3. Decide stock once from E and B's actual BEGIN-to-READY seconds. With `t = max(E,B)`, start stock only when `body_end − now ≥ max(240, ceil(1.4 × t)) + 45`. If time is shorter, record `SKIPPED_BUDGET`. If admitted, allow stock to run until body end minus 45 s. A budget interruption requires a running-container observation at the cutoff and its timeout receipt. Retain partial stock artifacts. An early crash, contradictory receipt or failed gate invalidates the run. There is no retry.

The fixed order gives the E replay first priority. A cold driver or an executable specialization missed by the shipped cache can cost more during E initialization. Only warmed requests enter the measured range. The profiler can still affect host scheduling. One observation per arm supplies neither a noise distribution nor a balanced clean A/B.

## Evidence and decision

Require all eight full H200s connected by NVLink; identical supported SM/memory steps on all ranks; P4 samples every 100 ms, peak busy utilization at least 50% on each GPU, matching busy clocks and allowed throttle bits. Choose the common SM clock at or below 1,320 MHz with maximum common memory clock. Verify the expected image digest and installed source fingerprints. Verify the pinned cold-transfer receipt, per-arm cache inventories, warm and measured prompt hashes, zero cached tokens, all five live chunk sizes, complete first-token response, manifest-checked trace, and release, stop and cleanup records.

On every rank, require stock's Marlin path when stock completes, five fast layers and six row-sharded layers for B/E, and both expected residual-boundary captures for E. In every participating arm/chunk/rank require its own QKV, output, attention, expert and marker evidence. Require E's attention-input gather graph nodes in every layer. Unknown or missing evidence for a mandatory comparison yields INVALID. A valid budget skip suppresses stock analysis only.

Each layer has a distinct pair of stream-ordered one-warp marker kernels. The rank span runs from the end of the begin marker to the start of the end marker. A cell on this single node spans the earliest begin-marker end through the latest end-marker start over eight ranks. Sum the thirty layer/chunk envelopes for each arm and form B/E. Cross-rank envelopes of neighboring layers can overlap. The independently recorded client TTFT and the phase/stream tables retain non-layer work, including the last gather or norm.

| Verdict | Pre-registered rule |
|---|---|
| E_FASTER_IN_PROFILE | B/E ≥ 1.03 and E faster in at least four of five chunks |
| B_FASTER_IN_PROFILE | B/E ≤ 1/1.03 and B faster in at least four of five chunks |
| INCONCLUSIVE | Both mandatory arms passed all gates and neither directional rule holds |
| INVALID | A mandatory artifact, replay, path, hardware, time, source, stop or cleanup gate failed |

Retain per-layer and per-chunk ratios, per-kernel intervals, stream gaps, host calls, matched collective arrivals, phase unions, client TTFT and lane diagrams. The result describes c1 and these six layers. DFLASH, late-layer routing, full-model queueing, c16/c32 and held-out agreement are unmeasured. Ten successful E replay chunks are a short exercise of the graph piece. The challenge's separate 2,000-replay qualification and scored-run review requirements still apply.

## Epochs and cost

The PC fixes UTC epoch R before the only Start API attempt. At a verified policy maximum P and fresh quote Q, require 0 < Q ≤ P < 3. For the dedicated $2.140 policy set D = R + min(2,100, floor(4,500/P)) = R+2,100. Body end = D−600 = R+1,500. External PC fuse = D−300 = R+1,800. STOPPED confirmation is due at D. The PC copies raw evidence before stopping and starts resource deletion immediately after STOPPED and fuse disarm. The cleanup deadline is STOPPED confirmation +300 s. Capture and report failure if closure misses its deadline. All cold boot, transfer and compilation count from R. Each new attempt would require separate approval.

