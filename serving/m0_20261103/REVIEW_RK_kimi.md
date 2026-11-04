# Independent review R-K (Kimi): M0 / M0b serving MoE

Review time: **2026-11-03 01:56:23 UTC** (`date -u` run immediately before writing). Reviewer: R-K, independent of the builder and of the parallel Sol review. Scope: source and retained receipts only; no GPU execution, compilation, installation, OKC, Git command, box operation, or child agent. CPU-only `python3 -I` checks were used for hashes and patch validation.

## Verdicts, blockers first

| Artifact | Verdict | Reason |
|---|---|---|
| **M0**, `out/patch_m0.diff`, MD5 `aa615b1a2d57be36dd9978613785ce4e` | **BLOCKED** | Its completed-GEMM rounding deliberately differs from stock Marlin. The only stock-vs-oracle measurements show a large avoidable mismatch, and M0b already supplies the correction. Do not spend a serving check on M0. |
| **M0b**, `out_m0b/patch_m0b.diff`, MD5 `ca83947827bc86073e2f8acca684e4ea` | **CLEAN-WITH-RISKS** | I found no source-level serving-rule, hook, EP-map, all-reduce, or patch-scope blocker. This is a source verdict, **not release qualification**: native sm_90a WGS execution, graph safety, real H200 numerics, startup, memory, and full-model output agreement remain open. |

**Shared release gate:** neither artifact should go to `okc serve check` or submit before the applicable H200 gates below pass. The local test explicitly says that the WGS kernel was **not executed** (`tests/image_check_m0.py:4`). SASS/preflight comparisons are useful but do not close this gate.

### B1 — M0 does not follow stock Marlin's rounding sequence

- **Source:** M0 rounds `d4 * gsc` once for gate/up at `out/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py:2193-2194`, and likewise for down at `:2214-2215`. Its oracle makes the same single-rounding choice at `:3705-3712`.
- **Stock:** Marlin first converts both accumulators to the output scalar type, then multiplies by the global scale in BF16: `serving/sglang/python/sglang/kernels/jit/csrc/gemm/marlin_moe/marlin_template.h:1533-1534,1547-1549`.
- **MEASURED (retained sm_120 receipt, oracle vs actual stock Marlin, not WGS execution):** M0's single-rounding oracle differs by **5.82e-3 to 5.99e-3 relative L2**, with only **28–30% bit-identical outputs**, across the reported cases (`tests/out/image_check_m0.json`). This is not a predicted token-divergence rate, but it is a substantial and unnecessary numerical difference before accumulation-order effects are even included.
- **Concrete fix:** use M0b's `OKC_MRND=1` double-rounding blocks, regenerate the artifact and hashes, and rerun all native qualification. The simplest fix is to select M0b rather than M0.

### B2 — M0b is not yet qualified on its only target architecture

- **Source/evidence:** `tests/image_check_m0.py:4` states that the sm_90a-only WGS kernel was not run. `README.md:59-81` records local contract tests and compile/SASS evidence, not native kernel results. There is no H200 graph, soak, serving, startup, or memory receipt in this artifact set.
- **Concrete fix:** run the exact-MD5 H200 qualification below, including eager and captured calls, real Marlin comparisons, and the required queued-replay soak. A compile-only PASS must not be presented as a functional or race-safety PASS.

## Serving-rule and patch audit

**MEASURED (direct CPU rerun):** `serving/tools/check_patch.py --json` is CLEAN for both exact patches. M0 is **208,671 bytes** and M0b **209,695 bytes**, below the **737,280-byte** limit; each changes four allowed `.py` files under `python/sglang/`, with no model-loader path, binary, rename, or mode change. Longest added line is **367 characters**, below the 400-character rule. All **54** entries in `MD5SUMS_ALL`, and the overlay/patch entries in each variant's `MD5SUMS`, match direct MD5 recomputation.

I found no prohibited output caching, request-dependent replay, lower-precision activation substitution, harness/result interaction, or change to the released drafter, attention window, router, or top-8 contract. The extension cache contains compiled code, not activations or outputs (`.../muse_spark_fast_moe.py:3136-3173`). Weight packing replaces the layer's sole bank rather than adding a second persistent layout.

The new defaults are active without judge environment changes (`out/overlay/python/sglang/srt/environ.py:1769-1774`). Both Arm A states still require device gating; the switch is not evidence of safety by itself.

## Integration correctness: source findings

### Hooks and fallback

- The load hook calls `prepare_layer` before Marlin repacking and deletes native checkpoint parameters only after a non-`None` result (`out/overlay/python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py:129-154`). On refusal it follows the original alias/repack path.
- The forward hook preserves the stock pre-expert norm, then returns the fast local weighted sum only when `fast_moe` is committed (`out/overlay/python/sglang/srt/layers/muse_spark_fp4_moe.py:578-626`). The stock Marlin body and finalize remain in place for uncommitted layers.
- `prepare_layer` performs shape, scale, EP, and norm checks before constructing the bank (`port_tail_m0.py:159-233,367-415`). Repacking and the self-test read but do not rebind checkpoint tensors. Thus ordinary Python/check/build failures leave a usable stock layer. A CUDA async fault or kernel deadlock is not a safely recoverable refusal and must be excluded by native testing.
- There is intentionally no runtime fallback after commitment; the checkpoint parameters have been freed. Runtime metadata mismatches fail loudly (`port_tail_m0.py:113-143`).

### EP8 and the real collective

- SGLang computes `num_local_experts = 256 / EP` and `local_expert_start = ep_rank * num_local_experts` (`serving/sglang/python/sglang/srt/models/muse_spark.py:526-538`), and constructs the contiguous global-to-local map at `srt/layers/muse_spark_fp4_moe.py:176-183`. The port checks that exact map (`port_tail_m0.py:190-202`).
- The fast path consumes global IDs directly. Its routing subtracts `p.lo` and uses signed `0 <= e < p.nloc` tests, mapping everything else to `-1` (`out/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py:526-546`). It therefore neither applies the expert map twice nor aliases non-local/negative IDs to local expert zero.
- The patch does not touch `models/muse_spark.py`. The actual TP all-reduce remains in `_reduce_and_unpool` at `serving/sglang/python/sglang/srt/models/muse_spark.py:750-774`, especially `:760`; unpooling remains after it. BF16 endpoint expert layers also remain stock.
- This source reasoning covers ranks with offsets `32*r`, including nonzero ranks. It does **not** replace an actual eight-rank collective test.

### Eager, CUDA graphs, prefill, and serving buckets

The steady-state Python path uses metadata-only checks, contiguous/dtype conversions, one output allocation, and fixed 384-token chunking (`port_tail_m0.py:113-143`). It has no input-value `.item()`, host sync, or data-dependent Python branch. The extension uses the current CUDA stream, checks cooperative occupancy/launch errors, and leaves PDL off (`.../muse_spark_fast_moe.py:3089-3122`). Weights and scratch are retained outside per-call graph allocations.

This is compatible in structure with eager and graph execution, but **capture/replay is unmeasured**. The self-test is eager only (`port_tail_m0.py:338-364`). T=385 exercises one 384+1 chunk boundary, not multi-chunk prefill at 16K. Decode/target-verify buckets and graph/eager transitions still require the exact tests listed below.

## Numerics: what M0b proves and what it does not

M0b implements the two stock rounding points in the active WGS epilogue: `bf16(d4)`, multiplication by `gsc`, then BF16 again (`out_m0b/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py:2196-2205,2222-2228`). Its FP64 oracle mirrors that sequence at `:3722-3725`. The power-of-two rescaling argument is valid in the normal range; subnormal/overflow behavior still needs boundary coverage.

**MEASURED (retained sm_120 receipt, double-rounding oracle vs actual stock Marlin, not WGS execution):** relative L2 is **2.25e-4 to 5.96e-4**, with **97.0–99.6% bit-identical outputs** (`tests/out/image_check_m0b.json`). This is much closer than M0 but not bit equality. Marlin's accumulation tiling/order, WGS's WGMMA/stream-K order, SiLU evaluation, post-expert normalization, and top-k reduction are not all made stock-identical by this change. Stock's finalize uses FP32 norm and weighted accumulation (`kernels/ops/muse_spark_v12/fused_post_expert_norm_weighted_sum_triton.py:31-60`), while WGS uses its own reduction order at `.../muse_spark_fast_moe.py:2853-2937`.

The **M0b 6e-4 / M0 1e-3 self-test is only a per-layer kernel-vs-own-oracle gate** (`port_tail_m0.py:338-355`). It is meaningful for catching bad repacking, routing, and gross kernel defects on real layer weights. It is **not** a stock-output-match bound:

1. The oracle itself differs from actual Marlin in the sm_120 receipt.
2. The actual WGS kernel was not included in that comparison.
3. One aggregate relative L2 can hide a bad low-traffic expert or row; there are no per-expert max/row gates.
4. Synthetic normal activations and routes do not cover real hidden-state outliers, BF16 subnormal boundaries, or 60-layer feedback.
5. Later layers run only T=128 plus the empty-route case; the full shape sweep runs once per device/build (`port_tail_m0.py:22-25,338-364,402-406`).

Consequently, 60-layer and 220-token agreement is **UNKNOWN**, for M0b as well as M0. A passing startup self-test must not be reported as admission evidence. An official eight-GPU serve check remains necessary after single-H200 qualification.

## Robustness, startup, and memory

- **MEASURED (contract receipt/source arithmetic):** the sole persistent bank is **864 MiB/layer plain** or **840 MiB/layer SC6**. **CLAIMED (multiplication):** 60 NVFP4 layers require **50.625 GiB/rank plain** or **49.21875 GiB/rank SC6**, replacing rather than adding to the stock expert bank. Actual real-weight SC6 eligibility is unknown.
- **MEASURED (direct source arithmetic):** shared scratch totals **164,685,344 bytes = 157.056 MiB/device**, allocated once, not per layer (`.../muse_spark_fast_moe.py:3400-3413,3452-3464`). It supports only one serialized forward stream. Any target/draft or two-batch overlap requires independently owned scratch; prove the judge configuration is serialized or change ownership before enabling overlap.
- During prepare, the old and new banks coexist temporarily. **CLAIMED (lower-bound arithmetic):** plain old+new banks alone are **1.6875 GiB/layer**, plus scratch and packing/oracle temporaries. The FP64 oracle materializes a **256 MiB** dequantized W13 matrix, a **256 MiB** expanded W13 scale tensor, and **128 MiB** of int64 W13 codes before further products (`.../muse_spark_fast_moe.py:3693-3698`). Exact peak is unmeasured. SGLang later garbage-collects and calls its available-memory helper before KV sizing (`srt/mem_cache/kv_cache_configurator.py:2564-2579`), but startup peak and the retained scratch still need measurement.
- The compiler child has a **1,200-second** timeout (`port_tail_m0.py:20-21,68-89`). The parent then calls `_ext`/`load_inline` again outside that deadline (`.../muse_spark_fast_moe.py:3500-3521,3162-3173`). A normal cache hit should be short, but the complete parent load/import is not literally deadline-bounded. Make this a non-building verified import or bound it if startup hang immunity is required.
- Repack plus the eager self-test has no overall deadline. **UNKNOWN:** cold JIT, first full self-test, each later-layer T=128 test, all-60-layer startup, multi-process build-lock behavior, and failure recovery on a real node. A kernel hang in the in-process self-test is not caught by `try/except`.

## Required single-H200 qualification batch

Use the exact patch/module hashes, fresh result directories, stock A/A plus balanced A/B order, explicit warm-up, hard path/hash gates, and busy-clock/power-cap logs. Keep clean CUDA-graph timing separate from per-kernel nsys passes on both arms. Every numeric below from this future batch must be labeled MEASURED with its raw receipt.

1. **Cold build and refusal controls**
   - Start with empty extension caches; build M0 and M0b with Arm A on/off and force both PRMT/plain and SC6/ineligible scale paths. Record compiler wall time, parent import time, lock waits, failures, and child cleanup. Exercise more than one compiler client to expose lock races.
   - In fresh processes test default-on, master-switch-off, build failure, self-test failure, bad norm/map/shape, and unsupported scale refusal. Off/refusal must produce stock Marlin outputs and leave every checkpoint tensor unchanged; default-off must not build or activate WGS. Log the actual active path per layer so an all-stock run cannot masquerade as a candidate PASS.
   - Measure real scale bytes on every available early/late real-weight shard and report which layers are SC6/plain; do not infer eligibility from synthetic scales.

2. **Native per-layer numerics against actual Marlin**
   - On retained real weights, especially late layers with unequal gate/up scales, compare M0 and M0b directly with stock Marlin and with the boundary-aware oracle. Include all eight offsets `0,32,...,224`; no-local, one-local, each local expert one-hot, hot-expert, uniform, and skewed routes; zero/tiny/large activations and rounding/subnormal boundaries.
   - Cover T=`1,4,8,16,17,31,32,33,127,128,129,255,256,257,383,384,385,768,1024` and a 16,384-token prefill. Check both Arm A states and every scale layout actually selected.
   - Report relative/max/per-row/per-expert errors, bit-identical fractions, non-finite counts, and empty-route exact zeros. Explain rather than hide outliers under one global norm. Verify that the startup threshold does not systematically reject real layers; any fallback changes the performance and numerics ledger.
   - Add intermediate gate/up, SiLU-product, and down-output comparisons so a final norm cannot conceal a wrong earlier BF16 boundary.

3. **CUDA-graph lifetime and race soak**
   - Capture and replay eager-equivalent calls for decode/target-verify T=`1,4,8,16,32` and `8,32,128,256`, plus graph/eager and bucket transitions. Exercise prefill tails `383/384/385`, multi-chunk `768/1024`, and 16K prefill separately.
   - For every scored decode/verify shape, run at least **2,000 queued replays versus synced controls** on the exact adapted artifact, with fresh inputs, alternating layers and shapes, no-local/hot routes, cross-layer scratch reuse, and neighboring collective/stream activity. Repeat for both Arm A states; any illegal access, hang, stale output, or mismatch is a failure, not a fallback.
   - Prove no two execution lanes can share `_SHARED`; if the real configuration overlaps calls, implement per-lane scratch and repeat this entire gate.

4. **Startup and memory ledger**
   - Measure first full self-test and subsequent T=128 self-tests, repack time per layer, cold JIT, and full 60-NVFP4-layer startup to healthy with cold caches. Include the 62-layer synthetic model with stock BF16 endpoints and run under a hard deadline. The retained plan records a 35-minute check window and 90-minute scored window; do not approach either without an explicit margin decision.
   - Record allocated and reserved peaks during repack/self-test, after originals are freed, after graph capture, and after KV allocation. Confirm one bank per layer, exactly one scratch set per serialized device lane, expected KV capacity, and no second hidden layout. Compare against stock under the same model and flags.

5. **Full-depth behavior and output agreement**
   - On the 62-layer synthetic model, compare stock-self with candidate at concurrency `1,4,16,32`, graphs on/off, prefill/decode/verify, and bucket transitions. Run completed 220-token multi-turn conversations with prefix/SWA reuse. Record first/later token agreement, first divergence layer/token, logprobs/KL where available, acceptance, TTFT, and clean exit. Preserve stock BF16 endpoint coverage.
   - Use stock-self A/A variability as the baseline. If that baseline is saturated or uninformative, mark it so and rely on teacher-forced per-layer controls; do not invent a serving threshold from 6e-4.
   - A single H200 cannot load the released TP8/EP8 model or validate real eight-rank collectives. The official 8xH200 serve check must still establish real-weight 60-layer output match, exactly 220 tokens/request, TTFT <=2x stock at every rung, rank-specific startup/memory health, and actual throughput.

6. **Performance only after correctness/lifetime**
   - Time stock Marlin, M0, and M0b on identical real weights at verify T=`8,32,128,256`, nearby decode sizes, and chunked prefill, with Arm A on/off. Use graph replay for decode/verify and balanced interleaved blocks with cold/warm cache controls. Test the CLAIMED M0b epilogue cost rather than accepting the README's <=0.2 us estimate.
   - Report time moved into other kernels/waits, not just removed. Supply the script-extracted per-operation timing/wait table, roofline comparison, busy clocks and power-cap fractions, and separate nsys passes. Then run full-depth synthetic serving at c=`1,4,16,32` to measure end-to-end effect and TTFT.

## Bottom line

M0 should not be promoted: its avoidable single-rounding discrepancy is already visible in the oracle-to-stock control. M0b is the correct next artifact and has a sound source-level integration shape, but its closer rounding is not an output-match proof. Treat native H200 numerics, queued graph safety, bounded startup/memory, and the official real TP8/EP8 output/TTFT check as mandatory gates, not optional follow-ups.
