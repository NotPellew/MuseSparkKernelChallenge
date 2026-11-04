# Serving plan: start November 3, opening-ready November 5

Written after `date -u`: **2026-11-02 16:16:44 UTC**. Design sub-agent, read-only investigation; this document is the only write. No OKC commands, Git commands, box operations, installation, compilation, GPU execution, or child agents were used. Future actions below are proposals for the orchestrator, not execution receipts or new authorization.

**Recommendation:** build a refreshed **MoE-only serving patch** from the portable keell WGS implementation, reusing the existing serving adapter's contracts. Freeze it before opening, with a separately validated stock-math fallback. Keep attention, dense/router replacements, prefill, and persistent drafting out of the initial scored patch. They remain ranked follow-ups. The serving-specific numerical and distributed gates determine admission; the kernel-board scores do not.

**Two immediate blockers:** `serving/patch.diff` is empty, and the rehearsed c1b implementation skips required completed-GEMM BF16 boundaries. The rehearsal therefore supplies infrastructure and diagnostic evidence, not a submission-ready kernel. Repair or replace the body before another serving check.

## Evidence conventions and fixed scope

- **MEASURED(source)** means an observation retained in the named artifact, or a directly inspected source/specification fact. Historical device measurements were read, not reproduced in this pass. Source inspection is explicitly identified and establishes no execution result.
- **CLAIMED(basis)** includes arithmetic extrapolations, interpolations, estimates, proposed thresholds, work allocations, and calendar conversions. These are not measured serving results. Table headers apply the label to every numeric cell in that table. **UNKNOWN** means the requested observation is absent; no zero or estimate is silently substituted.
- Fixed track constraints are **MEASURED(specification)** from `serving/RULES.md:11-29,50-59`: TP8/EP8; H200; exactly 220 output tokens per request; TTFT at most 2 times stock at each load; concurrency 1/4/16/32; DFLASH width 8; released draft weights; BF16 activation boundaries; FP8 KV; top-8 experts; sliding window 2,048; 1 scored run and 3 checks daily. `RECON_2026-10-27.md:56-57` records c=16-only checks with a 35-minute deadline and scored runs up to 90 minutes. Quota/reset behavior and judge installation remain to be confirmed at opening, without a speculative pre-opening run.
- Opening is **CLAIMED(user-supplied schedule, timezone conversion)**: November 5, 12:00 PT = **20:00 UTC / 21:00 CET**. The requested planning delivery is November 3 around 06:00 UTC / 07:00 CET. All work slots below use UTC; add one hour for CET. No pre-opening check availability is assumed.
- Layer-count correction, **MEASURED(source)**: released `serving/tools/tiny_muse/ref/meta-models_Muse-Spark-Open-816B-A42B-NVFP4_config.json`, `text_config`, contains **62 total layers**, including **60 NVFP4 expert layers, indices 1–60**; endpoint experts at indices 0/61 stay BF16. The interior has **45 sliding + 15 full** layers; the entire model has **46 sliding + 16 full**. Use the requested **60-layer** multiplier for the portable NVFP4 opportunity. Preserve stock endpoint expert paths and include them in full-model correctness and TTFT. The old rehearsal made every layer NVFP4 and cannot cover those endpoints.

## 1. Current serving state and blockers

### What is actually present

| Artifact | Current observation — MEASURED(source inspection unless stated) | Consequence |
|---|---|---|
| `serving/patch.diff` | **0 bytes**; SHA256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | Contains no changes. It is not the rehearsed patch or a meaningful first candidate. Do not accidentally submit it. |
| `serving/rehearsal_2026-10-30/out/patch_c1b.diff` | **235,049 bytes**; SHA256 `6a88f85dd3c4f6ab5d5c8a1130c3bd396ef459ab4ba2925213aefbec4f5acde4` | Actual retained rehearsal patch against the recorded `a55ab7d5` base. Earlier README size figures belong to earlier revisions. No Git command was used to revalidate ancestry here. |
| Rehearsed patch contents | Changes `python/sglang/srt/environ.py`, `layers/quantization/muse_spark_nvfp4_moe.py`, `layers/muse_spark_fp4_moe.py`, and adds `layers/moe/muse_spark_fast_moe.py` | No attention, dense, scheduler, or DFlash speedup is included. The patched local source has these hooks. |
| Environment defaults | `environ.py:1769-1774`: `SGLANG_ENABLE_MUSE_SPARK_FAST_MOE=True`, layout `wgs` | No environment change by the judge is needed to activate the patch. `split/full` are debug options and must not enter the release. |
| Load hook | `MuseSparkNvFp4FusedMoEMethod._process_weights_for_marlin`, `muse_spark_nvfp4_moe.py:129-156` | Calls `prepare_layer` before Marlin repacking; on success binds `layer.fast_moe`, frees native expert tensors. Failed preparation leaves stock Marlin. |
| Forward hook | `MuseSpark1xFp4Experts._forward_marlin`, `muse_spark_fp4_moe.py:578-606` | Keeps stock pre-expert norm, then replaces expert GEMMs/post-expert norm/local weighted combine. Surrounding collectives remain in the model. |
| Adapter contracts | `PORT_PLAN_moe.md:3-52`; generated module `_stock_gate_global_scale`, `_kernel_norm_weight`, `_check_layer`, `_shared`, `prepare_layer` | Gate-column global scale, BF16-rounded global scales, exact effective norm gain, EP offset, startup refusal, bounded compiler wait, and shared scratch already have an implementation. Reuse contracts, not the obsolete math. |

### What the rehearsal established

**MEASURED(H200, synthetic single-rank model):** `h200/results/serving_rehearsal/shard62/report_shard62.md:5-19`:

| Concurrency | Stock step, ms | c1b WGS step, ms | Candidate/stock | Stock first-turn TTFT, ms | Candidate first-turn TTFT, ms |
|---|---:|---:|---:|---:|---:|
| 1 | 31.47 | 22.75 | 0.723 | 921 | 673 |
| 4 | 33.52 | 25.70 | 0.767 | 3,980 | 2,710 |
| 16 | 52.64 | 34.45 | 0.654 | 14,051 | 8,829 |
| 32 | 88.72 | 54.02 | 0.609 | 20,388 | 13,941 |

The retained report ends `SUMMARY_RC 0 (VALID)`. It demonstrates successful loading, preparation, graph capture, drafter-on serving, and a latency improvement on that synthetic workload. Startup to healthy was **MEASURED 429 seconds stock / 259 seconds candidate**, including **14.4 seconds candidate prepare** with a cached build; source: report startup table. Cold source JIT remains additional. The image build/SASS controls and fault-injection/refusal controls are described in `rehearsal_2026-10-30/README.md:110-152` and `out/`.

Its limits are material:

- **MEASURED(source/model construction)**: random weights, TP1/EP1, top-8 of the local 32 experts, prompts of 4,096 tokens, and all 62 expert layers quantized. Real EP8 has approximately one local route per token on average, rather than eight (**CLAIMED uniform-routing arithmetic: 8 × 32 / 256**). Skew and the slowest rank determine actual latency. `README.md:207-228` documents the deviations.
- **MEASURED(report)**: acceptance is **1.004566** in both arms. This random drafter result gives no evidence for acceptance with released weights, nor for real tokens/second.
- **MEASURED(det summary)**: `det/summary_det.json`, D4, contains **0/80 identical stock-self turns** and **0/160 candidate-vs-image turns**. D7 has **16/88 identical candidate-self turns**. Thus `OK-RELATIVE` and `NOT-WORSE` are comparisons against a saturated synthetic disagreement baseline. They do not establish full-model output matching or justify a loose match threshold. Exact refusal-path kernel controls are separate evidence.
- **MEASURED(later clock audit)**: `dev/research/serving_waitshift_2026-10-30/RESULT.md:10-19` found busy clocks stock/candidate **1,680/1,485 MHz at c=16** and **1,650/1,425 MHz at c=32**, with SW-power-cap flags. The report's idle-inclusive `clock PASS` missed this. Keep observed step ratios as behavior under that cap; do not call them a controlled same-clock kernel A/B. New reports must use busy-only clocks and power-cap fractions. Do not reopen the hint-only energy idea: `dev/kb/serving.md:189` records the negative Hopper waitbench result.
- No real multi-GPU collective, real full-model agreement, real endpoint-expert coverage, or official serving check is established by these files. `PREP_STATUS.md` and lower sections of `PORT_PLAN_moe.md` have stale “not run” statements; the retained results supersede those statements only within rehearsal scope.

### Blocking defects and missing qualifications, ordered

1. **RULE-BREAK under the team's BF16-boundary portability requirement:** the existing WGS body consumes completed gate/up FP32 values directly in SiLU, then rounds only its product: `muse_spark_fast_moe.py:3080-3089`. Its down-projection norm path multiplies FP32 results by the gain before any completed-GEMM BF16 round: `:3093-3103`; the alternate `epi_B` path does the same at `:921-931`. The archived diff contains the same code at `patch_c1b.diff:3165-3188`. The self-test reference at `muse_spark_fast_moe.py:4528-4544` also needs stock-boundary rounding. Rehearsal success does not waive this rule. Replace with the repaired portable body and rebuild the stock-semantics oracle; do not ship c1b unchanged or call it the numerical fallback.
2. **Submission artifact absent:** assemble a new reviewed diff against the pinned base, including its new module, without overwriting the old rehearsal artifact. Only the orchestrator performs future Git/export actions. This planning pass did not do so.
3. **Output gate UNKNOWN:** real-stock self-agreement, exact threshold, sampling parameters, and candidate agreement remain unknown. Neither smaller FP32 error nor deterministic reductions prove agreement with stock.
4. **Single-layout ownership and startup:** the standalone keell `prepare` allocates its own scratch for each state and uses list-plus-concatenation repacks. A serving adapter must share scratch safely, bound transient packing memory, and release the checkpoint copies. A same-process runtime fallback after freeing weights cannot magically call Marlin; stock fallback is a load-time decision or a fresh server start.
5. **Judge install/cold startup:** source-only trees previously lacked bundled Rust TreeCore extensions. The tested overlay preserves the image's installed extensions. `README.md:25-51` records the fix and the still-unknown judge install procedure. Do not add model-loader edits or rely on local JIT caches being present on the judge.
6. **Exact adapted release needs device qualification:** board checks of source kernels do not cover the serving adapter, real weights/scales, persistent counters, cross-layer sharing, or collectives. Old `READINESS.json` files can predate later board measurements; use exact retained results for speed and separate receipts for remaining gates.

## 2. Step budget and which kernels can move it

### Whole-step reference and shape mapping

**MEASURED(published stock row copied into RECON:79-84)**: per-user rates are **225.7 / 129.2 / 49.3 / 36.2 tokens/s** and acceptance **4.2 / 4.3 / 4.3 / 4.3**. **CLAIMED(arithmetic)** step duration = acceptance / rate, giving:

| Concurrency — MEASURED(spec) | Target rows — MEASURED(source, `dflash_worker_v2.py:2621-2622`) | Whole stock step, ms — CLAIMED(rate arithmetic) | Rehearsal stock → old c1b step, ms — MEASURED(report) |
|---:|---:|---:|---:|
| 1 | 8 | 18.61 | 31.47 → 22.75 |
| 4 | 32 | 33.28 | 33.52 → 25.70 |
| 16 | 128 | 87.22 | 52.64 → 34.45 |
| 32 | 256 | 118.78 | 88.72 → 54.02 |

The published figures are ratios of summary statistics, not direct per-step traces. They must not be subtracted from the rehearsal as though they were one experiment. RECON's original target/rest estimate (`:256-282`) is **CLAIMED**: target verify about **16.7 / 21–23 / 35.5 / 48.8 ms**, with remaining **2.3 / about 10 / about 51 / about 70 ms**. That remainder includes unknown draft/head/sampling/host/collective/prefill costs; it is not measured draft time.

**Serving is verify-first:** use T=8c, including graph padding and ragged/tail fallbacks. A `decode 32` MoE or dense row is useful for c=4 because its matrix row count is identical. A `decode B=32,q_len=1` attention/layer row is **not** c=4 verify attention; no such substitution is made below. Keep generic nearby-shape behavior, not only the displayed buckets.

### Fresh board evidence at the serving row counts

Source identifiers below name retained JSON `benchmarks[]` entries. **MEASURED** values are `baseline_ns/1000` and `median_ns/1000`, not profiler kernel-span sums. **CLAIMED** scaled values are those measurements multiplied by layer counts; they omit real distributed waits and interaction effects.

| ID | Source under repo root | Exact source MD5 — MEASURED(file hash) |
|---|---|---|
| M | `problems/moe_w4a16/pubbase_20261102/keell/profiles/cand_keell_p.1c51e51c8289455e.json` | `4e48974e59cfeb27bda5ba43813d6986` |
| S | `problems/moe_w4a16/smallt_onelayout_20261102/profiles/cand_sow8_v1.d311b8ff9b1349e3.json` | SOW evidence; see its notes for variant identity |
| A | `problems/attention_decode/finalpush_20261102/profiles/cand_hard3_pf3.3cf5e1c0f5264ec9.json` | `69bc91ed5172cf83d85e0d78cb9bcdca` |
| D | `problems/bf16_proj/finalpush_20261102/profiles/cand_hyb2.28c58e7c92e4426d.json` | `c3e90b88cc2093a624c62ad3012c1f27` |
| L | `problems/decode_layer/pubbase_20261102/keell/profiles/cand_keell_p3_sow4b.39e82c36037e4d3d.json` | `e561aaf435a21443cf14ff5c2bfb2474` |
| P | `problems/prefill_layer/finalpush_20261102/profiles/cand_hard2b_c.f0b8e15c0913422a.json` | `485b9d33965834a298e871590239a27d` |

**MoE is the initial high-value port**:

| c / T | Stock → portable WGS, µs/layer — MEASURED(M) | Stock → portable WGS, ms across 60 layers — CLAIMED(×60) | Saving / whole public step — CLAIMED(transfer arithmetic) | MoE floor, µs/layer — CLAIMED(M's roofline model) |
|---|---:|---:|---:|---:|
| 1 / 8 | 142.464 → 72.456 | 8.548 → 4.347 | 4.200 ms / 22.6% | 37.319 |
| 4 / 32 | 213.728 → 128.681 | 12.824 → 7.721 | 5.103 ms / 15.3% | 70.755 |
| 16 / 128 | 460.144 → 177.816 | 27.609 → 10.669 | 16.940 ms / 19.4% | 101.341 |
| 32 / 256 | 620.464 → 215.301 | 37.228 → 12.918 | 24.310 ms / 20.5% | 108.944 |

These are opportunity estimates, not promised serving savings. The remaining portable-WGS-to-floor headroom is **CLAIMED 2.11 / 3.48 / 4.59 / 6.38 ms across 60 layers**, calculated from this table. A second expert layout is not the route to that headroom.

**SOW caveat:** the headline **MEASURED 39.8 → 29.9 µs** concerns **T=1**, which is not a steady DFLASH target-verify shape. At **T=8**, retained SOW and base draws are **MEASURED 84.198 µs (S)** versus **72.456 µs (M)**, from different judge runs. They do not establish a serving win or a controlled causal loss. The requested layer candidate uses SOW only through **T<=3**, and b4 WGS for **T=4..32** (`REVIEW_sol_p3sow4b.md`, dispatch audit). Its SOW component therefore does not improve the ordinary target-verify rungs. Keep SOW out of the first serving release unless a same-bank, serving-shape comparison supplies a new reason to include it.

**Attention and dense opportunity**, excluding endpoint layers:

| c | Attention stock → ours, weighted µs/layer — CLAIMED((45×sliding+15×full)/60 of MEASURED A) | Attention stock → ours, ms/60 layers — CLAIMED(same sum) | Dense excluding router, stock → ours, µs/layer — CLAIMED(sums of MEASURED D rows) | Dense saving ms/60 layers — CLAIMED(×60) |
|---:|---:|---:|---:|---:|
| 1 | 26.056 → 8.511 | 1.563 → 0.511 | 50.176 → 33.141 | 1.022, with small-T gather caveat |
| 4 | UNKNOWN, no B=4/q_len=8 board observation | UNKNOWN | 62.448 → 47.907 | 0.872 |
| 16 | 72.796 → 34.102 | 4.368 → 2.046 | 69.936 → 59.771 | 0.610 |
| 32 | 123.120 → 57.707 | 7.387 → 3.462 | 84.240 → 73.360 | 0.653 |

**Small-T gather caveat:** D's unpooler at m=8 measures a local output slice; the real all-gather supplies all columns. Preserve the gather and compute normalization only after the full real output is available. The identity-harness zero tail is not a serving gain. At m=8, the safer initial dense opportunity is pooler alone: **MEASURED 21.776 → 13.859 µs (D)**, **CLAIMED 0.475 ms/60 layers**. It is still a changed GEMM with match risk.

Router row times from D are **MEASURED stock → ours 26.432→7.225 / 15.280→5.441 / 16.288→6.010 / 17.344→6.887 µs** in c order. A raw ×60 subtraction overstates recoverable time because the router runs beside the pooler. The critical-path report below bounds that benefit. In particular keep the FP32 router input and FP32 weights at T<=8; a faster, more accurate router is still not necessarily token-identical to stock's TF32 math.

For scale only, L gives **CLAIMED 60-layer totals 16.243→7.177 / 34.644→16.364 / 48.751→21.601 ms** at c=1/16/32, using its measured sliding/full entries with the real interior layer mix. No c=4 verify measurement exists. This is a combined-layer counterfactual with identity collectives, not an additional saving to add to M/A/D. **MEASURED(file size)** L is **895,875 bytes**, already exceeding the serving diff budget before adapters; D alone is **726,549 bytes**. Extract selected code, preserve licenses, and remove board-only tuning/tooling rather than concatenating whole files.

P is a prefill/TTFT opportunity, not a verify-step multiplier. At the cached-turn B=1/q_len=753 workload, **MEASURED(P) sliding 1,067.536→577.409 µs and full 1,496.048→946.565 µs** imply **CLAIMED 70.480→40.182 ms over the interior 45+15 layers**. The public wall-time prefill shares are only **CLAIMED 13/10/7/20% (RECON:91, rate arithmetic)**. Neither a layer-board aggregate nor one prompt size predicts long first-turn TTFT; defer this port.

### Glue, sampling, draft, waits: what is and is not measured

Use `dev/research/serving_critical_path_2026-10-30.md:14-83`, not the old multi-stream duration sums. Its attribution is a trace-based estimate of the dependency path; router-gap charging is uncertain. The following is **MEASURED(trace timing, existing old-c1b rehearsal), ms/step**, with **CLAIMED attribution** for charged router gaps. These are the original synthetic full-depth measurements, not a real serving decomposition:

| c | MoE | Dense main stream | Attention | Glue/main target_other | Exposed router wait | Draft body label | Target head | Unattributed | Launch+misc | Profiled wall |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 12.97 | 3.99 | 0.87 | 1.56 | 0.32 | 0.19 | 0.81 | 1.57 | 0.52 | 22.80 |
| 4 | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN; unprofiled step 25.70 |
| 16 | 21.36 | 4.91 | 1.36 | 2.03 | 1.25 | 0.22 | 0.87 | 1.89 | 0.56 | 34.45 |
| 32 | 36.78 | 6.21 | 1.93 | 2.81 | 1.44 | 0.30 | 1.21 | 2.57 | 0.58 | 53.85 |

Rounded rows need not sum exactly. c=4 has no trace: `serving_ep8_rescale_2026-10-30.md:38` interpolates non-MoE durations, which cannot recover its actual overlap or sampling split. Obtain the missing c=4 profile before claiming its per-operation budget.

- **CLAIMED(glue scaling)** dividing measured target_other by the rehearsal's 62 layers then multiplying by 60 yields **25.16 / 32.74 / 45.32 µs per layer → 1.51 / 1.96 / 2.72 ms** at c=1/16/32. This bucket includes several norms/casts/cache operations and cannot all be eliminated. Stock already fuses important boundaries.
- **CLAIMED(old EP8 Method-B model)** replacing synthetic MoE by board times and target-head time by one eighth gives corrected candidate steps **13.23 / 23.46 / 29.68 ms** at c=1/16/32; MoE shares **31/47/46%**, main dense **30/21/21%**, attention about **7/6/7%**. Source: critical-path report `:132-147`. These old-c1b, no-communication desk numbers are useful for ranking only; not new portable-WGS predictions. The analogous c=4 model is **19.16 ms, 41% MoE (CLAIMED interpolation, rescale:73-82)**.
- **Sampling is UNKNOWN as a complete isolated bucket.** Tiny `accept/select` percentages are rounded labels, not proof of zero sampling cost. The unattributed bucket contains a second vocab GEMM and sampler/post-logit work (`rescale:116`); do not call the **0.19–0.30 ms** draft label the complete drafter cost. Target/draft vocabulary work changes under real TP sharding and gathers. Preserve RNG consumption and acceptance semantics.
- **CLAIMED(router opportunity, critical-path report:158)** a low-resource fused router could recover roughly **0.9–1.3 ms/step** at c>=16. The existing exposed wait is **MEASURED/attributed about 1.25/1.44 ms**, not the entire side-stream duration. Numeric/router-id risk makes it a follow-up, despite its small implementation size.
- **Communication, cache-hit behavior, real draft acceptance, and scheduling remainder are UNKNOWN on the real node.** The early RECON suggestion that a large unmeasured remainder is draft work is a hypothesis. A whole-step graph is not automatically new work: the pinned source already captures target verify and draft graphs.

**Ranking implication:** portable MoE gives the strongest isolated first lever, especially at c>=4; c=1 has meaningful dense work too. Attention is next by long-context headroom, but KV correctness makes its expected loss high before the first submission. Dense codec and router have smaller marginal gains and independent match risks. Glue helps only when a specific measured wait or repeated computation is removed without changing stock math. Do not sum these budgets into an asserted total speedup.

## 3. Ranked port list and the initial release boundary

Paths in this section are relative to `serving/sglang/python/sglang/`. Roles are future assignments, not agents started by this task.

### Rank A: portable WGS MoE — initial candidate M0

**Builder:** Opus, with Sol proof review and Kimi independent review. Take `cand_keell_p.py`, not the unmodified public file and not the rehearsed c1b arithmetic. Both existing reviews concern the source kernel; review the final adapter independently.

- **Exact sites:** `srt/layers/quantization/muse_spark_nvfp4_moe.py`, `MuseSparkNvFp4FusedMoEMethod._process_weights_for_marlin`; `srt/layers/muse_spark_fp4_moe.py`, `MuseSpark1xFp4Experts._forward_marlin`; implementation in `srt/layers/moe/muse_spark_fast_moe.py`; defaults in `srt/environ.py`. Replace the generated body through a new owned generator/artifact, preserving the old rehearsal version.
- Parameterize preparation with `layer.local_expert_offset` and the local tensor indices separately. Standalone `LOCAL_START=0` and its slicing of a global weight object cannot be copied literally onto a local serving shard. Runtime ids stay global; mask to the owned contiguous range. Do not apply the expert map twice.
- Keep the gate column of the native global-scale pair and stock BF16 scale rounding. Preserve BF16 completed gate/up before SiLU, BF16 product, BF16 completed down before FP32 gain/norm, and final BF16 output. Use the effective gain convention expected by the selected new body; do not apply the old inverse-gain adapter plus a new gain transformation without checking both together. Include a boundary-aware stock oracle and unequal gate/up scales from late layers.
- **Memory — CLAIMED(source arithmetic):** plain one-bank codes/scales are **864 MiB/layer ×60 = 50.625 GiB/rank**. Exact SC6 scales, where eligible, reduce that to **840 MiB/layer ×60 = 49.219 GiB/rank**; basis: candidate stage bytes **35,840 vs 36,864**, keeping codes exact. Real all-layer SC6 eligibility is not established by the earlier PRMT observation; test actual scale bytes. A second plain bank adds **50.625 GiB/rank**, prohibited. Retain one bank per layer in every switch state.
- **Scratch — CLAIMED(source allocation arithmetic):** candidate `_make_scratch` totals **164,685,344 bytes, about 157.06 MiB**, excluding outputs/maps/alignment, from constants at `cand_keell_p.py:174-193,6558-6573`. Allocate this once per device/serialized execution lane, not once for every layer. Keep graph address stability and reset counters inside the graph execution. TBO or concurrent forwards require independently owned scratch and a new memory/lifetime review; do not enable them initially. Bound per-layer repack peaks and free original parameters only after all startup checks pass.
- **Collectives:** returns the local normalized expert weighted sum. Leave `MuseSpark1xMoE._reduce_and_unpool`, `models/muse_spark.py:750-774`, including the real all-reduce at `:760`, in place. Routing is replicated and expert shards compute locally; this selected Marlin/direct-dispatch path is not a request to introduce an all-to-all. The stock endpoint expert path remains unchanged.
- **Risk to matching: medium-high.** Repaired boundaries remove a rule violation but different MMA/reduction/SwiGLU association can still change logits/tokens. Deterministic sum-of-squares alone is insufficient. Admission depends on full-model agreement at the serve check, not merely FP32 reference error.
- **First-release choice:** WGS for all row counts, with its legal chunked prefill support validated. There is no per-batch Marlin fallback after repacking to WGS. A compile/precondition/self-test failure must leave the layer wholly stock before commit; after commit, invalid runtime state fails visibly. Test the off/default path in a fresh server. Drop debug `split/full` release modes and all board-only timing/probing switches.

### Rank B: stock-math DFlash/graph cleanup — fallback E0, additive only after proof

**Builder:** Sonnet via OpenCode for bounded source/backport work; Sol and Kimi review. This is the lowest arithmetic-risk lane, but no ready performance gain is established.

- Candidate sites: `srt/speculative/dflash_utils.py::compute_dflash_sampling_correct_drafts_and_bonus`, `srt/speculative/dflash_worker_v2.py::_accept_block` and `forward_batch_generation`, and `srt/models/dflash.py::DFlashDraftModel.project_target_hidden`.
- `internet_leads_upstream_20261102.md:68-94` reports upstream sampler tiling/context-projection overlap and draft attention/FC leads. **MEASURED(source inspection)** the pinned non-greedy helper calls `tree_speculative_sampling_target_only` (`dflash_utils.py:1104`), not an already-present `speculative_sampling_classic_kernel`. Verify the real call/ABI before promising a small cherry-pick. Importing or backporting the necessary callable must fit allowed `python/sglang/` source paths, with no missing wheel dependency or `kernels/`-only hunk.
- **CLAIMED(survey estimate)** sampler tiling might save **60–100 µs/step** at small c, with no measured upstream speed result in the supplied survey. The reported **MEASURED(upstream, not reproduced)** bitwise tests are a lead, not our proof. Establish identical probabilities, accept lengths, bonus tokens and RNG sequence with supplied coins, including greedy/no-op paths, before allowing it in E0. If stock does not use this branch or its duration is insignificant, stop the lane.
- A side-stream projection must use captured dependency events, preserve ownership through accept/next-draft reuse, and use separate scratch from target MoE. It adds activation buffers, not expert weights; bytes/peak remain UNKNOWN until implemented. Keep TP collective order identical across ranks. Event reordering can affect behavior even with identical kernels.
- **Risk:** low for a proven identical arithmetic sampler with identical RNG use; medium for new stream overlap. E0 contains only demonstrated stock-math changes and retains Marlin. Merely disabling M0 produces stock, not a speedup; if E0 has no measured win, record that and do not spend a check on an empty/renamed stock patch.

### Rank C: dense pooler and router — optional later candidate, excluded from M0

**Builder:** Opus; reviewers Sol and Kimi. Extract selected routines from `cand_hyb2.py` and the legal layer helpers; do not port its entire autotuning/encoded-history machinery.

- **Exact sites:** `srt/layers/quantization/unquant.py::bf16_gemm_dispatch` for scoped target qkv/o dispatch; `srt/models/muse_spark.py::MuseSpark1xMoE._forward_experts` at its `pre_expert_proj` call (`:854`); `_reduce_and_unpool` for the ordinary `post_expert_proj` fallback (`:773`); `MuseSpark1xRouter.forward_split2` (`:284`) and `_forward_experts` router call (`:866-873`). Prepare module-owned lossless layouts through the model's `post_load_weights` (`:1698`), never by editing `srt/model_loader/`.
- Prefer pooler-only first, leaving FP32 router and stock route selection intact. Keep lossless weight round-trip checks on actual weights, with raw-BF16 fallback for codec escape/cap failures. Do not assume the old real-weight codec-cap observation has been fixed for every matrix. Fixed legal bucket dispatch is preferable to repeated per-layer timing at startup.
- **Memory — CLAIMED(dense shape arithmetic):** the two replicated expert projections are about **128 MiB/layer** together, or **7.5 GiB/60 layers**. A retained three-quarter-size codec copy would add approximately **5.625 GiB/rank** if both raw copies remain. Repacking in place of originals can instead reduce storage, but preserving all fallback paths and registration/lifetimes requires a design proof. Pooler alone has half those costs. Workspace and exceptions add overhead; use an actual peak-memory ledger, not the ideal ratio as a budget.
- **TP/EP:** pooler is replicated; qkv/o are TP-sharded. `RowParallelLinear.forward` must still complete its TP all-reduce before post-attention norms. For unpooler, preserve `_reduce_and_unpool`'s EP sum and `gemm_ag/gemm_local` branch. `kernels/ops/muse_spark_v12/gemm_ag.py:48-81` admits the multicast small projection at **M<=8** on suitable communicators, so c=1 may produce a real gathered/deferrable slice. `MuseSpark1xDecoderLayer.forward:1088-1092` gathers that slice in `forward_with_ag`. Never norm the local slice or a TP partial, and never assume other columns are zero.
- **Risk:** medium for dense reduction-order changes; high leverage on tokens for router changes because one top-k flip changes experts. FP32 at T<=8 and legal hi+lo above it are necessary, not sufficient. Report top-k-id flips and threshold margins against stock as well as FP64 accuracy.

### Rank D: attention — highest next long-context opportunity, excluded from opening patch

- **Exact sites:** `srt/models/muse_spark.py::MuseSpark1xAttention.gated_attention` around q/k norm, RoPE, `RadixAttention` and gated output norm; `srt/layers/attention/flashattention_backend.py::FlashAttentionBackend.forward_extend` for `TARGET_VERIFY` and metadata, plus `forward_decode` for generic fallback handling. The whole A kernel spans more than FA3 alone; port either that entire legal boundary with an explicit adapter or only its attention core, avoiding duplicate RoPE/KV writes/norms.
- Use real `cu_seqlens_q`, full/SWA page tables, SWA-translated cache locations, positions, descales and request lengths. One owner writes each new KV row exactly once. Keep every key and the released window; retain BF16 boundaries and stock query/KV precision. Stock FA3 handles unsupported/ragged/prefill cases; the same canonical KV pool must remain usable after either path.
- **Memory:** no second KV cache or weight bank; extra split/merge scratch and metadata need a bounded per-graph ledger. Exact peak is UNKNOWN until the serving adapter is built. TP stays at the existing head partition; the o-projection all-reduce remains outside attention.
- **Risk: high.** A different FP8 rounding/reduction can change tokens; an incorrect cache write corrupts later turns. Exact-file H200 sync checking, queued replay stress, long-context/SWA prefix reuse and rollback controls are prerequisites. Existing board compliance/reviews do not cover the serving adapter.

### Rank E: prefill and persistent drafting — deferred

- Prefill integration is `MuseSpark1xAttention.forward/gated_attention` through backend `forward_extend` in ordinary `EXTEND`, plus the same MoE adapter and projections. P's whole-layer file contains harness collective stand-ins; extract components with real collectives. Keep stock prompt/chunk/cache behavior until tested. **Risk: high** for both output matching and the first-token bound; scratch/chunk/KV peaks are UNKNOWN. No second MoE layout.
- Draft FA4 selection would live in `srt/arg_groups/speculative_hook.py` default resolution and draft backend construction. Draft FC work lives in `srt/models/dflash.py::DFlashDraftModel.__init__/project_target_hidden`. The released FC is replicated; changing its TP execution introduces a real gather and different accumulation. **CLAIMED(survey)** the FC is **671 MB/rank**, with a possible saving around **130 µs/step**; no H200 port measurement is provided. The survey says the upstream sharded-FC route is hardware-gated outside small M; it is not an H200 drop-in.
- Drafter-only numeric changes can alter proposals, acceptance, verify batch composition and RNG consumption. Target verification preserves the intended distribution, but does not promise the same output sequence as stock. Keep the released weights and draft algorithm. Do not bundle this with a new target kernel in the first calibration check.
- **Persistent-draft notes are missing from the supplied survey snapshot.** A text/path search found no specific persistent-DFlash design note in `serving/`, the survey directory, or serving KB, and no matching phrase in research Markdown. The survey's “persistent” hits concern other kernels. Treat the requested persistent-draft lead as **UNKNOWN**, not an implemented feature or a speed estimate. A persistent execution of the unchanged released drafter could be studied later; replacing/retraining it is forbidden. Prompt lookup/n-grams are separately allowed by the rules, but their acceptance/output effects make them unsuitable for the opening patch.

## 4. Validation strategy and quota decisions

### Local RTX 5070 Ti: cheapest rejection first

Future local work uses `dev/gpurun`, a single active job, the standing **8 GiB cap**, `MAX_JOBS=1`, and **MemAvailable >=10 GiB before compilation** — **MEASURED(instructions)**. Keep actual compiler/run receipts. No compiler success grants GPU execution or H200 authority. This planning task ran neither.

1. CPU/source: exact patch inventory; base provenance; plain inspectable source and attribution; allowed paths/extensions; no loader edits, renames, binaries, oversized lines, or stale external imports. Enforce **MEASURED(spec) 737,280-byte patch / 400-character added-line bounds** with `serving/tools/check_patch.py`. Confirm default-on versus default-off release behavior and all scale switch states. Add CPU checks for each adapter change; retain frozen inputs/results.
2. Losslessness/contract controls: code/scale repack inversion, SC6 eligibility including plain/generic rejection, unequal gate/up scales, exact effective norm gain, global-to-local mapping across the full EP rank range, no-local routes, hot experts, chunk tails, and multiple different prepared layers. Confirm all inactive ABI slots alias the sole bank rather than holding hidden extra copies. Do not treat aliases as separate weights when counting memory.
3. Compatible numerical tests: actual local runnable kernels and glue only, against boundary-aware stock math. Hopper WGMMA/cooperative execution and FA3 serving are unavailable on this card in the recorded setup. A reduced sm_120 fixture is explicitly a fixture; its success is not native WGS evidence. Test sampler math with fixed supplied random coins if the installed local API permits it; otherwise defer that exact API test to the image/VM.
4. Build the final patch and fallback export, run import/API tests in the already available judge image where possible, preserve Rust extensions, and record a cold compile budget. Do not install missing packages or launch the whole server on sm_120 just to rediscover the known unsupported path.

### Single preemptible H200 VM: GO required, finite windows

**Yannic's explicit GO is required per proposed batch.** The plan neither queues nor starts it. The orchestrator verifies price **strictly below $3/GPU-hour**, approved scope/caps, current clock/path gates, and release admission; keep `HOLD_START` armed between finite batches, keeper disabled, and stop when work drains. Honor the standing one-start-attempt-per-hour limit. If interrupted/preempted, retain partial/INVALID evidence and return the next decision to T3; do not retry or create fresh result draws automatically.

Propose **CLAIMED allocations two bounded windows, up to 3 GPU-hours each**, with declared stage caps and overhead before GO. At the cap price their combined compute is **CLAIMED less than $18**, excluding storage/other charges; this is a budget ceiling proposal, not a current quote or authorization. Reduce/cancel the second window if the first closes all gates.

The preregistered jobs follow `h200/spec/RUN_TEMPLATE.md`: warm after restart; exact per-side path/hash assertions; fresh results; renamed-copy A/A; balanced independent A/B blocks and fresh processes; clocks read back at supported steps; separate per-kernel nsys passes on both arms, apart from clean graph timing. Include busy-only clocks and cap fractions because sustained serving may hit the governor. Report time moved into other kernels or waits. Do not normalize power-capped behavior into an unmeasured same-clock speedup.

Admission order:

1. **Stock determinism diagnostic before kernel calibration.** `internet_leads_upstream_20261102.md:56-66` reports SGLang PR #47188's Marlin residency/lock issue. Its **MEASURED(upstream)** mismatches were on non-Hopper hardware; H200 applicability is UNKNOWN. Use the unpatched stock kernel with fixed Muse inputs, interleaved different-M launches, graph and synchronized controls, changing layers/scale regimes; the lead suggests **CLAIMED 300 launches and 5–10 minutes**. Also record stock output variation from the actual model-level path. Do not import the fix as a first speedup: the cited low-level source is outside allowed `python/sglang/`, and changing stock's incorrect/nondeterministic behavior can itself change the match result. Diagnose without exploiting the race or treating it as permission to loosen correctness.
2. **Port numerics and lifetime before timing.** Compare M0 to actual Marlin and a stock-boundary reference on retained real-weight shards where available, especially late-layer scales; otherwise label synthetic coverage and retain the real-weight gap. Report relative/max/row errors, output bits, zeros on empty shards, route ids, and per-layer drift. Preserve all norms/BF16 boundaries. Check actual dynamic-smem occupancy and cooperative launch results. Validate both preparation fallback and fully active release defaults.
3. **Queued graph stress of the exact adapted artifact.** Require at least **MEASURED(instruction) 2,000 queued replays per scored shape versus synced runs** before submitting async/mbarrier/split-K/launch-order changes. Cover serving T=8/32/128/256 as well as changed nearby/tail dispatches, fresh inputs, scale-switch states, empty/hot routes, cross-layer scratch reuse and graph-bucket transitions. An illegal access/hang is a failure, never an acceptable fallback. Exact H200 sync checking is additionally needed if attention enters a later release. A kernel-parent soak does not qualify changed adapter lifetime/order.
4. **Rehearsal at two useful scales.** Use the small model for startup/refusal and a full-depth synthetic one-rank model for sustained execution. Preserve the existing all-local-routing run as a load stress; add the proposed EP8-density-correct local-route kernel test using global ids and local offsets without changing top-8 semantics. It tests a rank contribution, not full-model agreement. Measure c=4 explicitly this time; profile c=1/4/16/32 and include long-context and prefix/SWA reuse controls. Check completed 220-token multi-turn requests, TTFT, capture, health, clean exit and memory peaks. Synthetic token agreement remains diagnostic only.
5. **Stock-self versus candidate agreement before using a check.** Same prompts, sampling settings/seeds, repeat/restart/batch composition controls, both greedy and non-greedy where supported. Compare first/later-turn ids, first divergence, full-turn agreement, logprobs/KL where available, acceptance and token counts. Use stock-self as the A/A baseline; do not invent the judge threshold. If the synthetic stock baseline is again saturated at zero agreement, mark the test uninformative and rely on per-op/teacher-forced controls; do not proclaim a pass. A single H200 cannot load/qualify the complete released TP8/EP8 model, so full-model output matching remains the reason for an official check.

For every new timing result, builders supply script-extracted per-operation times and preceding/following waits with reasons, plus roofline comparisons. The presentation is a lane diagram with measured-width boxes per stream and arrows for waits; summed profiler durations are not wall latency. This planner did not run a new timing experiment and does not invent such a diagram from bucket summaries.

### Cheapest first official check, and fallback tree

**Recommended check 1:** exact **M0 MoE-only** diff, defaults active on eligible NVFP4 layers, keeping stock target attention/dense/router, stock endpoints, collectives, DFLASH, sampler, scheduler and cache policy. It exercises the largest lever at **MEASURED(spec) c=16/T=128** with the least extra JIT/code. It simultaneously resolves install/startup, real-weight admission, real communication and full-model agreement. Do not spend a check on empty `serving/patch.diff`, obsolete c1b, standalone SOW at T=1, or an unrepaired rule violation.

If prechecks show a clear numerical/semantic failure, repair it before the check. If exact-stock output alignment remains a concern without a local disqualifying result, Yannic chooses whether to spend this check on M0's calibration or on a **nonempty, locally proven E0**. Real-stock nondeterminism does not imply arbitrary candidate divergence is accepted.

After check 1, read all available correctness fields, per-request token counts, first/later agreement and KL, TTFT, throughput/interactivity, acceptance, startup/fallback/path logs, and rank-specific memory/communication failures. Fields listed in old `PORT_PLAN_moe.md:286-294` are leads; use the actual result schema, not assumed names. Never report a green check if it silently ran entirely stock.

| Check outcome | Next action; maximum check budget is MEASURED(spec) 3/day |
|---|---|
| M0 correct, faster, no integration concerns | Submit the exact checked diff once reviews and replay gates are complete. No obligation to spend checks 2/3. A c=16 pass still leaves other rungs to the scored run. |
| Matching fails, otherwise healthy | Inspect first divergence and layer/scale controls; check 2 is an actual corrected M0 or proven E0. Do not add attention/router changes or loosen numerical criteria. If no safe improvement is ready, hold the scored run. |
| Memory/install/capture/collective failure | One causal repair and fresh exact artifact; check 2 verifies it. Repeated deployment failures consume the reserve, not a rationale for a broader bundle. |
| M0 marginal/slower but correct | Use actual c=16 evidence to decide whether measured E0 or one independently justified change merits check 2. No automatic reroll or renamed identical code. |
| A later distinct candidate fails | Check 3 is reserved for one resolved blocker/final cumulative artifact; retain the earlier checked passing diff. Never submit untested cumulative bytes. |

**CLAIMED(team selection policy):** seek a clear c=16 gain, with **5%** as the old RECON conservative target, rather than promoting a sub-noise change; reported stock spread there was **MEASURED(published RECON row) 0.68%**. This is not an organizer eligibility threshold or a replacement for current error bars. Before any score attempt require two clean different-vendor reviews of the exact release, required soak/sanitizer evidence, patch checks, and immediate hash reassertion. Yannic/T3 controls the scored action; this plan issues no auto-submit authority for a new serving release.

## 5. Hour-by-hour execution proposal, November 3–5

Everything in this section is **CLAIMED(work allocation and decision deadlines)**. Rows denote the hour starting at the displayed UTC time; they are ownership slots, not booked VM jobs. Overnight agents can finish finite authorized tasks and report; Yannic has no implied overnight attendance. VM rows run only after explicit GO and admitted release. Move blocked hardware tasks to the next approved window while continuing local work; do not leave a VM idle. Kernel-track resources remain shared until its deadline, so T3 reserves a single GPU/compiler owner at a time.

Roles: **T3** orchestrates and owns final exports/releases; **B-M** = Opus MoE builder; **B-E** = Sonnet/OpenCode stock-math and harness builder; **B-D** = Opus dense/attention desk follow-up, lower priority; **R-S** = Sol reviewer/proofs; **R-K** = Kimi independent reviewer. Use bounded briefs with KB links; no more than the standing Kimi session limit. No Astra coding/review role. Assign lower-stakes edits/rechecks through OpenCode to maintain the standing Claude usage mix; do not create a new research lane merely to fill a slot.

| UTC hour | November 3: establish a legal adapter | November 4: qualify and freeze | November 5: opening operations |
|---|---|---|---|
| 00 | T3 inventories exact sources/rehearsal artifacts and reserves owners. | B-M reconciles previous window receipts; failures retained. | Frozen artifact watch; no speculative code changes. |
| 01 | R-S documents c1b boundary defects and corrected oracle contract. | B-E implements only causal harness/report fixes from receipts. | R-S final source/hash inventory and KB handoff. |
| 02 | B-M extracts WGS-only serving body; keeps stock boundary hooks. | B-M fixes adapter findings locally, without new algorithm work. | R-K checks final review scope against exact release. |
| 03 | B-M separates local tensor indexing from global EP offsets. | Local tests exercise actual repaired paths, fallback and scale modes. | B-E validates handoff result parser against retained fixtures. |
| 04 | B-E builds stock-exact fallback candidate and validates sampler ABI fit. | R-S checks memory ownership and graph lifetime changes. | T3 prepares opening checklist and candidate/fallback pointers. |
| 05 | R-S checks BF16/scales/norm rules and defines numerical rejects. | R-K reviews revised release independently. | No GPU job unless an approved finite blocker remains. |
| 06 | T3 accepts plan/handoffs; sends Yannic concrete decisions below. | T3 merges review conclusions; no majority vote. | Confirm kernel-track close/resource handoff; no serve check yet. |
| 07 | Local CPU mapping, repack losslessness and multi-layer-state checks. | B-E verifies token/logprob accumulation and busy-only clocks. | Preserve all old board/rehearsal artifacts. |
| 08 | B-M local compatible numerics; source-only native-path gaps listed. | B-M closes exact adapted-candidate numerical issues. | Local cold-import checks if justified by a new issue. |
| 09 | R-K adapter review; B-E exact fallback/refusal controls. | T3 proposes the second finite VM batch with concrete stages. | Yannic/T3 choose M0 or proven E0 and approve opening action. |
| 10 | T3 presents sealed finite VM batch, price/clock/closure requirements. | Yannic GO decision; otherwise continue local work. | Reconfirm release path/defaults, exact manifest and quotas plan. |
| 11 | Yannic GO decision and resource handoff. | Approved VM window: warm, stock controls, repaired path numerics. | B-E checks patch scope/size/line bounds on frozen export. |
| 12 | Approved VM window: warm + stock Marlin determinism diagnostic. | VM: finish queued-vs-synced replay coverage, not a timing reroll. | R-S reasserts no unreviewed adapter drift. |
| 13 | VM: native port numerics, occupancy, fallback, layer reuse. | VM: c=4 and missing causal profiles, both-arm nsys separately. | R-K closes exact release findings or records a HOLD. |
| 14 | VM: initial finite rehearsal/graph and memory checks, close batch. | VM closes/drains/stops; T3 checks receipts and hard failures. | T3 prepares first-check result interpretation and fallback branches. |
| 15 | T3 validates receipts; B-M fixes proven defects locally. | B-M/B-E finalize only fixes already supported by evidence. | Yannic resolves remaining correctness-versus-speed choice. |
| 16 | B-E explores measured stock-math fallback only if the ABI permits. | R-S and R-K exact-artifact final reviews, different vendors. | T3 verifies M0's full gate ledger and ready-to-run artifact. |
| 17 | Local graph/lifetime checks for compatible components. | T3 chooses initial candidate; exclude unqualified extras. | Freeze/no-touch interval; retain revertable passing artifacts. |
| 18 | R-S audits first window time moved, clocks and missing c=4 coverage. | B-E final patch/import/overlay/API checks; no installs. | Confirm opening is 20:00 UTC; no early command to consume quota. |
| 19 | R-K reviews test gaps; B-D records attention/dense desk backlog only. | T3 freezes M0, E0 if viable, manifests, reviews and receipts. | Reassert exact hash and default active path; opening-ready. |
| 20 | T3 decides which gaps require the second VM window. | Freeze buffer: fix only a proven blocker, triggering affected checks/review. | At opening, authorized operator starts check 1 of selected exact diff. |
| 21 | B-M prepares next finite stage list; no idle VM. | Local final verification if a freeze-blocking fix occurred. | Inspect returned check; if passed and admitted, start scored run of same diff. |
| 22 | B-E documents startup/fallback and check-result procedures. | R-S/R-K close final review receipts; no new tuning. | If check failed, spend check 2 only on an existing justified repair/fallback. |
| 23 | T3 status: release candidate, blockers, GO request if needed. | T3 confirms opening handoff and conditional action tree with Yannic. | Check 3 only for a resolved blocker; preserve results across UTC reset, no rerolls. |

**Critical path:** by **CLAIMED deadline November 4, 19:00 UTC / 20:00 CET**, have the actual nonempty checked-format patch, fallback if it wins, exact manifest, different-vendor reviews and completed hardware gate receipts. By **CLAIMED November 5, 19:00 UTC / 20:00 CET**, no remaining packaging work. A submission can be *ready* when the track opens, but the first full-model check cannot finish before opening. With the **MEASURED(spec) 35-minute check limit**, a clean unqueued result could permit the first score attempt around **CLAIMED 20:35–21:00 UTC**, subject to queue/startup time. Do not promise immediate scored acceptance at 20:00 UTC or waive the check to meet that wording. A scored run may extend past the UTC daily reset; do not assume which day's quota is charged without the actual service response.

## Decisions Yannic must make

| When — CLAIMED(planned deadline) | Concrete decision |
|---|---|
| November 3 before the first VM slot | Approve a finite reviewed single-H200 batch, budget, shared resource slot and stop conditions. The proposal is up to 3 GPU-hours; current price/admission must be read at release. No eight-GPU rental is requested. |
| November 3 at receipt review | Accept portable-WGS-only M0 as the initial target-numerics change; leave SOW/attention/router/codec/prefill/draft redesign out. If the legacy body is repaired instead, it receives its own exact review and all adapted-release gates. |
| November 4 before the second VM slot | Approve only the remaining bounded H200 gap-closing batch, or cancel it when unnecessary. Decide whether missing hardware evidence means a stock-math E0 opening candidate or a delayed scored run. |
| November 4 freeze | Select M0 versus a proven faster E0 based on matching controls, startup/memory and measured serving-shape evidence. If neither is qualified, mark opening readiness failed with the smallest missing observation; no ceremonial stock submit. |
| November 5 before opening | Authorize the first serve check and conditional scored action on its passing exact diff. A passing c=16 check is not proof of c=1/4/32 TTFT/acceptance; accept that residual risk explicitly, backed by the single-rank multi-rung controls. |
| After the first official result | Decide the next lane from actual bottlenecks and match margin: attention for long-context cost, pooler/router for exposed dense waits, stock-math draft work if measured, prefill only for demonstrated TTFT value. Keep the unlocated persistent-draft lead outside commitments. |

The learning deliverable from each lane is the explanation of **which bytes, operations, exposed dependencies or startup costs changed**, and which costs moved elsewhere under real collectives and the power cap. Preserve source, numerical, stress, timing, output-match and full-serving verdicts separately.
