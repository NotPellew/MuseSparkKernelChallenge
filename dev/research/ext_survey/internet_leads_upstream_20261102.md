# Upstream and paper scan since 2026-11-01 18:00 UTC, plus InferenceX AgentX verdict

Research only. Authored 2026-11-02 ~09:50 UTC (`date -u` read 09:46:21 UTC before writing). No GPU, compile, okc, VM, git or installs. GitHub was read through `gh api` / `gh pr view`, plus web fetches of the InferenceX pages. Downloaded text is treated as data.
Labels: **MEASURED(src)** = number reported by the PR/repo authors, not reproduced here. **CLAIMED(basis)** = my estimate. **SRC** = I read the code.

**Bottom line.** I found **no new lead worth more than about +1 % of the decode-layer board on H200**. Nearly all post-11-01 upstream kernel work is Blackwell (sm_100a/103a/107a), AMD or DSV4-specific. The Hopper-relevant items are corroboration, variants of closed rows, or serving-side items of well under 1 % each. Part A has no kernel content at all.

**One structural fact for the serving track.** The patch base `a55ab7d5` is a snapshot from about Oct 15, not current main. SRC: `layers/muse_spark_layers.py` and `layers/muse_spark_fp4_moe.py` are still flat, so the base predates #44717 (Oct 16). Almost every Muse/DFLASH PR since Oct 16 is therefore absent from the base (Apache-2.0, backportable). Most of them are B200/GB300-gated or DP-attention-gated, so they are worth little on H200.

---

## Part A: InferenceX AgentX, SGLang optimisations

Source page: https://inferencex.semianalysis.com/agentx/optimizations/sglang (the page lists scheduler, cache and PD-staging work only).

Serving context used for each verdict, all SRC/doc:
- Judge flags (`serving/RULES.md`): TP8/EP8, Marlin MoE, FA3 attention, FP8 KV, DFLASH with 8 draft tokens, `--enable-hierarchical-cache`, overlap scheduler on. There is no DP attention and no PD disaggregation.
- Muse hybrid cache is the `UnifiedRadixCache` SWA component (`managers/schedule_policy.py:75`).
- Base env: `arg_groups/muse_spark_hook.py:28` pins `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=False` for Muse. The current upstream hook still does this (checked via `gh api`).
- Stock prefix-cache hit is already 0.92 at all four rungs (`serving/RECON_2026-10-27.md:80-84`).

"Kernel board" means any of the decode-layer stages.

| PR | What it is (PR metadata) | Merge state | In the Muse serving base? | Kernel board | Serving verdict |
|---|---|---|---|---|---|
| [#26907](https://github.com/sgl-project/sglang/pull/26907) | Keep the SWA window suffix at eviction (UnifiedRadixCache; the checkpoint knob defaults off) | **Closed 2026-07-13, not merged.** A maintainer said to use `FREE_OUT_OF_WINDOW_SLOTS` first. | No. The base has that env, but Muse forces it False. | No | Low. MEASURED(PR): DSV4, GB300 1P/1D, C30, `swa_full_tokens_ratio` 0.007–0.02, HiCache off (cache hit 8 % → 94 % only at ratio 0.015). Far from our 8×H200 agg setup with hit already 0.92. |
| [#27210](https://github.com/sgl-project/sglang/pull/27210) | Cap SWA compute locks to one window | **Closed 2026-09-29**, auto-closed by the idle-PR cap, not on merit | No | No | Low. MEASURED(PR): peak SWA use 51 % → 40 %, HiCache off. |
| [#29369](https://github.com/sgl-project/sglang/pull/29369) | Free full-KV ancestors of SWA tombstone leaves | **Closed 2026-09-29**, same reason | No | No | Low. MEASURED(PR): +12 % completed requests, DSV4 GB300 PD, ratio 0.02, full-pool occupancy 74 % → 8 %. A pool-pressure fix for tiny SWA ratios. |
| [#30339](https://github.com/sgl-project/sglang/pull/30339) | [AMD] stale SWA ring buffer on prefix reuse, DSV4 `unified_kv` | Merged 2026-07-09 | Predates the base, but ROCm/DSV4 only | No | N/A |
| [#30255](https://github.com/sgl-project/sglang/pull/30255) | DSV4 prefill Triton recompilation across context lengths (runtime scalar) | Merged 2026-07-08 | Predates the base, DSV4-only files | No | N/A for the FA3 path. The "−36 % TTFT, +26.75 %" is a compile-count fix on the DSV4 sparse-prefill kernel. |
| [#30365](https://github.com/sgl-project/sglang/pull/30365) | DSV4 spec: remove per-step seq-len D2H so overlap works | Merged 2026-07-15 | Predates the base, `deepseek_v4_backend.py` only | No | N/A. Our DFLASH path already avoids the sync: SRC `dflash_worker_v2.py:586-590` (`_use_triton_compact_rebuild` on CUDA) and `flashattention_backend.py:597,758` use CPU mirrors. |
| [#30461](https://github.com/sgl-project/sglang/pull/30461) | DSV4 draft SWA transfer for disaggregated MTP | Merged 2026-07-09 | DSV4 + PD only | No | N/A (no PD in judge flags) |
| [#30497](https://github.com/sgl-project/sglang/pull/30497) | DSV4 overlap scheduling for online C128 MTP | **Open** | No | No | N/A |
| [#31294](https://github.com/sgl-project/sglang/pull/31294) | Skip no-op top-k/top-p renorm in EAGLE verify | Merged 2026-07-16 | Yes. SRC `eagle_utils.py:938-955` has the `need_top_k_sampling` guard. | No | N/A. DFLASH uses its own sampler (`dflash_utils.py`). |
| [#33662](https://github.com/sgl-project/sglang/pull/33662) | DSV4 EAGLE prefill host syncs | Merged 2026-08-11 | DSV4-only | No | N/A |
| [#32042](https://github.com/sgl-project/sglang/pull/32042) | PD decode overlap with resource leases (opt-in) | **Closed 2026-09-29.** Comments cite a 15 % regression on DSV4 disagg MTP. | No | No | N/A (PD only) |
| [#32196](https://github.com/sgl-project/sglang/pull/32196) | Keep EAGLE DP graph / token metadata consistent (21 files, DSA / attention-DP) | Merged 2026-09-29 | Predates the base; DSA/DP-attention code paths | No | N/A. The judge flags use no DP attention. |
| [#29417](https://github.com/sgl-project/sglang/pull/29417) | [AMD] unified-KV HiCache on DSV4 | Merged 2026-07-09 | AMD/DSV4 only | No | N/A |
| [#28534](https://github.com/sgl-project/sglang/pull/28534) | [AMD] JIT staged HiCache write-back | Merged 2026-07-09 | AMD-labelled | No | N/A |
| [#29735](https://github.com/sgl-project/sglang/pull/29735) | FlashInfer GDN prefill with extra-buffer radix cache | Merged 2026-07-29 | GDN models only | No | N/A (Muse has no linear-attention layers) |

The other AgentX pages (vLLM, TensorRT-LLM, AITER) were read in full:
- **vLLM page** (https://inferencex.semianalysis.com/agentx/optimizations/vllm): hybrid prefix retention, CPU-offload connectors, async lookups. The only kernel items are ROCm: #51183 KDA direct write, #51714 AITER sparse-MLA selection (+5.22 % AgentX output tok/s, MEASURED(page)), and #51713 AITER GEMMs (+2.3 % at low concurrency).
- **TensorRT-LLM page** (https://inferencex.semianalysis.com/agentx/optimizations/tensorrt-llm): incremental tokenization (185 → 11.3 ms per turn, MEASURED(page), Qwen3.5 trace), NIXL descriptor coalescing, CuTeDSL MXFP8 tactics, and context-graph capture for MiniMax-M3.
  - One caution that matches our rules: TRT-LLM **disabled corrupt split-K MoE tactics** after they crashed 5 of 7 AgentX runs. That is the same class as our queued-vs-synced replay race rule (`dev/kb/infra.md:158`).
- **AITER page** (https://inferencex.semianalysis.com/agentx/optimizations/aiter): context-parallel process groups, 64-bit addressing, persistent MLA decode. All ROCm and DeepSeek MLA, with no Hopper decode kernel.

**Part A verdict.** None of the 15 SGLang PRs touches a decode kernel, so they cannot help the kernel boards. For the serving track they are DSV4/ROCm/PD/DP-attention-specific, closed, or about cache retention at tiny SWA ratios. They are not worth a serving lane. The only gain they could plausibly give is a hit-rate lift above the stock 0.92 (see lead 7).

---

## Part B: ranked leads

Each lead gives: mechanism, URL and date, stages touched, evidence, license, portability and legality, KB collision, cheapest falsifier and a rough µs/% effect. All "effect" figures are CLAIMED with the stated basis.

### Lead 1 (serving, decision value): stock Marlin MoE may be run-to-run non-deterministic on H200, and that sets the output-match gate

- **Item.** SGLang [#47188](https://github.com/sgl-project/sglang/pull/47188) "marlin: keep one block per SM in the MoE kernel". Open, created 2026-10-29, updated 2026-11-02 09:34 UTC. Fixes issue #44999.
- **Mechanism.** The split-K reduction of `moe_wna16_marlin_gemm` chains blocks through a global lock array. That is only correct with one resident block per SM. `determine_exec_config()` sizes the launch by occupancy and may launch 2–4 blocks per SM.
- **Evidence.** MEASURED(PR): sm89, synthetic W4A16 MoE (E=128, top-8, M=64), 4–6 % of launches differ and 3–4 of 64 tokens are wrong. After the fix: 0/300 mismatches, and cost is equal or ±5 % over M=1..256 (0.287 vs 0.297 ms at M=1).
- **Base check (SRC).** `kernels/jit/csrc/gemm/marlin_moe/moe_wna16_marlin.cuh:569-582` lets `allow_count` reach **4 when `thread_m_blocks == 1`** (decode shapes) and sets `blocks = sms * blocks_per_sm` (`:752`). So the stock path the judge runs can use more than one block per SM. The PR reports sm86/sm89 only; Hopper is untested there.
- **Why it matters.** `AGENTS.md` and `dev/kb/serving.md` name the output-match gate ("as well as stock agrees with itself") as the existential serving risk. If stock Marlin is bit-nondeterministic on H200, stock-vs-stock agreement is below 100 %, which loosens the gate for our numerically different MoE kernel. If it is deterministic, the gate is likely near-exact.
- **License and legality.** Apache-2.0 (SGLang). A diagnosis and decision input, not a code port. No rule issue.
- **KB collision.** New. `dev/kb/serving.md` §2 "Hard Correctness Gates" and `RECON` §1.3 raise the gate but carry no determinism probe.
- **Cheapest falsifier.** On the single H200 VM, run the PR's harness (`test/registered/unit/layers/quantization/test_marlin_moe_determinism.py`: 300 launches, fixed input, each preceded by a random-M launch) with Muse expert shapes, on the base kernel. 5–10 minutes, no 8-GPU node. Outcome A: 0 distinct outputs, so assume a near-exact gate and do not spend a check calibrating loosely. Outcome B: several distinct outputs, so the gate is looser than feared.
- **Effect.** Not µs. It prices the key serving risk and possibly saves one of the 3 daily `okc serve check` runs.

### Lead 2 (serving, bit-exact, small): DFLASH small-batch reject sampling and verify-hidden side-stream overlap

- **Item.** SGLang [#47807](https://github.com/sgl-project/sglang/pull/47807), open, created 2026-11-02 00:31. Authors report it as tuned on a TP4 NVFP4 hybrid SWA + DFLASH + HiCache deployment.
- **Mechanism.** (a) `speculative_sampling_classic_kernel` runs one program per request and scans the vocabulary twice, leaving the device idle at small batch. Below the SM count a split path runs (requests × vocab tiles) with identical arithmetic. (b) `--speculative-overlap-ctx-projection` projects the verify hidden states into the draft context features on a side stream, overlapping accept and sampling.
- **Evidence.**
  - MEASURED(PR): bitwise-equal outputs vs stock across batch, chain depth and V=129280 (50 GPU tests).
  - Speed: "to be added before this PR leaves draft" (the PR text says so). No timing number exists.
  - End-to-end only "parity with the authors' out-of-tree version".
- **Fit.** Sampling and acceptance sit in the "everything else" bucket (`RECON` §2.4). Both parts are bit-exact or same-call, so they carry no match-gate risk. The change applies only if the judge samples with temperature above zero; greedy takes the Triton accept branch instead. The judge's sampling mode is unknown.
- **License and legality.** Apache-2.0, a portable Python/CUDA patch under `python/sglang/`. No precision change. Not a board item.
- **KB collision.** New (not in `dev/kb/serving.md`).
- **Effect (CLAIMED).** About 8 chain positions × 2 scans × 0.81 MB (V=202048 fp32) per request on one SM, roughly 60–100 µs per verify step at c=1..4. That is ≤0.5 % of the 19–33 ms step and about 0 at c≥16 (batch near the SM count). Below the c=1 noise (4.6 %), at the edge for c=16 (0.68 %).
- **Falsifier.** One nsys of the stock verify step at c=1, c=4: read the `speculative_sampling_classic_kernel` duration. If under 20 µs, drop it.

### Lead 3 (serving, drafter-only numerics): DFlash2 draft attention FA3 vs FA4, and the replicated draft `fc`

- **Items.**
  - Upstream default: SGLang [#45683](https://github.com/sgl-project/sglang/pull/45683), merged 2026-10-30. It defaults a detected `DFlash2DraftModel` to **FA4** on supported NVIDIA platforms.
  - Reference recipe: InferenceX H200 and H100 Muse recipes set `speculative-draft-attention-backend: fa4` and hicache 120 GB with `max-running-requests` 2–128 (`SemiAnalysisAI/InferenceX`, `inferencex-e2e/.../musespark/sglang/h200-fp4-mtp/agentic.yaml`, last updated 2026-10-19).
  - Draft `fc`: [#45895](https://github.com/sgl-project/sglang/pull/45895), open, 2026-10-22: TP-split draft `fc` with a multicast all-gather. Authors say the weight is replicated and the slice GEMM is not bitwise equal; the flag is opt-in and SM10.3-gated beyond M=8.
- **Base check (SRC).** `arg_groups/speculative_hook.py:812-870`: when `--speculative-draft-attention-backend` is unset, the draft uses the **target** backend (fa3 on H200), not fa4. `models/dflash.py:705-713`: `fc` is a `ReplicatedLinear`. The draft config (`serving/tools/tiny_muse/ref/RadixArk_Muse-Spark-Open-DFlash2_config.json`): 5 sliding layers, window 2048, non-causal, 64/8 heads, d128, hidden 8192, intermediate 28672, five target taps so `fc` K = 40960.
- **Bytes per rank per step (CLAIMED, arithmetic).** `fc` replicated = 40960 × 8192 × 2 B = **671 MB** (~170 µs at ~3.9 TB/s). Draft MLP + attention TP8 shards ≈ 0.9 GB.
- **Why it is low risk.** The drafter only proposes tokens and the target verifies them. Draft numerics change acceptance length at most, not the target's token distribution, so match-gate exposure is small (not strictly zero: verify batch layout can shift).
- **Effect (CLAIMED).** Splitting `fc` over TP8 with an NCCL gather (authors measured 18.5 µs per call at TP4, ~20 µs at TP8): save ~130 µs per step, which is ~0.7 % of the 19 ms c=1 step and ~0.1–0.2 % at c≥16. FA4 for the draft: ≤0.1 %. The 12-bit BF16 codec on the draft's dense weights: ≤100 µs per step. Total at most ~0.7–1 % at c=1 and ≤0.3 % at c=32.
- **License and legality.** Apache-2.0. Legal under the DFlash rule ("make it run faster, don't change it"). A repack of draft weights is lossless.
- **KB collision.** New. The drafter is listed as "outside the layer problems, the unknown" (`RECON` §2.2 row 12).
- **Falsifier.** One nsys of a stock decode step at c=1: sum the draft forward (5 layers, `fc`, selector). If the whole draft forward is under 1 ms, drop the lead.

### Lead 4 (evidence for our dense codec): FlashInfer SM90 "WCX" lossless BF16 weights, a published H100 efficiency datum

- **Items.** FlashInfer commits [`753db98b`](https://github.com/flashinfer-ai/flashinfer/commit/753db98b) (2026-10-31 05:43 UTC, #8089) and [`12adf085`](https://github.com/flashinfer-ai/flashinfer/commit/12adf085) (2026-10-31 22:54, #8147). Codec file: `flashinfer/moe_ep/kernel_src/sm90/cake_bf16_megamoe/shim/cake_wcx.py`. The commits are hours before the 11-01 18:00 cutoff, kept because they are the strongest Hopper-specific item found.
- **Mechanism.**
  - Per 32 BF16 values: a 1-byte header (max exponent), then 12 bits per element (sign + 7-bit mantissa + 4-bit exponent offset 0..14, code 15 = zero).
  - Rare chunks escape: inf/NaN, or an offset above 14.
  - A raw chunk keeps 48 bytes in place and 16 bytes in a per-stage escape slot. The slot count S is fixed per weight tensor (the tensor-wide maximum, capped at 192) so stage addresses are computable.
  - A stage is one 32 KiB B-tile (256 n × 64 k) kept as a 3-stage ring of compressed stages; the swap-AB WGMMA path decodes it before the MMA.
  - Layout: 48 B data + header + escapes per stage.
- **Evidence.**
  - MEASURED(PR), one MoE layer on H100 80GB HBM3, CUDA 13.3, graph timing, paired bootstrap CI: compressed size **0.77×**, tokens per rank ≤128 give **1.167×–1.252× (graph) / 1.165–1.252× (eager)**. For example hidden 7168 / inter 2048 / 256 experts / top-8 / EP8 at T=8: 968.1 → 791.4 µs (1.223×).
  - The ideal ratio for 0.766× bytes is 1.305×, so this is about 91–93 % of the byte-ratio ideal, at 8 to 128 tokens per rank. Those rows are mostly weight-stream bound at 0.8–1.0 ms; our dense sk2 shapes are ~10 µs.
  - Cost: copies sit next to the BF16 weights (+0.77× memory per MoE layer on that backend).
- **Fit to our stages.** This is the same family as our sk2 12-bit lossless BF16 codec (`dev/kb/bf16_proj.md:45-46` B-04/B-05 `lskc`/`lzk`), applied here to BF16 MoE experts, which is **not** our NVFP4 MoE. Differences: header byte per 32 plus an escape-slot ring (ours: see B-04/B-05), and decode into shared memory for SS-WGMMA.
- **KB collision.** A variant of closed/known rows B-04, B-05 and B-K12-P1 (`dev/kb/bf16_proj.md:177-180`, RS-WGMMA decode into registers) and the TMA row (`:174-175`, "gap is kernel structure / decode placement"). Not a new lever; an independent confirmation of 12.25 bits per element.
- **License.** Apache-2.0 with a per-file header (FlashInfer). Ideas only recommended for the shared-memory stage layout; our kernels are our own.
- **Legality and portability.** Lossless, BF16 in, BF16 out: legal and portable.
- **Cheapest falsifier.** None needed to proceed. Use it as a reference: compare the bytes-vs-time ratio of our sk2 codec kernels at m≤32 against the 91–93 % figure; the closed `dev/kb/bf16_proj.md:109` gap analysis (our 57–71 % of bus vs rivals 65–79 %) is the open comparison. The decode-placement difference (shared-memory stage vs register RS) is the only unexercised variant, and it is on the closed D1 probe path.
- **Effect.** No new µs claimed.

### Lead 5 (RULE-BREAK for us, design reference only): FlashInfer SM90 NVFP4 MegaMoE (FP8 activations)

- **Items.** FlashInfer #6343 and #6517 (`flashinfer.megamoe`), wired into SGLang by [#45613](https://github.com/sgl-project/sglang/pull/45613) "SM90 NVFP4 MegaMoE via FlashInfer", open, updated 2026-10-28.
- **Mechanism.** One persistent kernel does dispatch, both expert GEMMs, SwiGLU and combine, with NVFP4 weights and **FP8 activations**. At load it converts the ModelOpt experts: Marlin nibble order, one global scale per expert, and local scales "rebalanced into the kernel's range without changing the dequantized values".
- **Evidence.** MEASURED(PR): DeepSeek-V4-Flash NVFP4 on 8×H200, TP8/DP8/EP8: 1.34× prefill TTFT and 1.13× decode ITL vs DeepEP + DeepGEMM FP8 (W8A8); parity with the SM90 FP8 MegaMoE; GSM8K 0.965 vs 0.975.
- **Verdict.** **RULE-BREAK.** FP8 activations violate the "activations stay BF16" rule (`TASK.md` "Activations", AGENTS.md portability) for both boards and serving. Not to be measured or built.
- **Idea worth noting.** The per-expert scale rebalancing keeps dequantized values unchanged; compare with our KPERM3 scale handling. License Apache-2.0.
- **Effect.** None for us.

### Lead 6 (variant of closed rows): FlashInfer `cake_tinygemm2_wgmma` sm_90a programs

- **Items.** [`edb2273a`](https://github.com/flashinfer-ai/flashinfer/commit/edb2273a) (2026-11-01 15:16 UTC, #8201) and [`b8f0b051`](https://github.com/flashinfer-ai/flashinfer/commit/b8f0b051) (2026-11-01 21:55, #8232).
- **Mechanism.** WGMMA programs for `tinygemm_bf16` (SRC `flashinfer/gemm/routergemm.py:1948`: BF16 in / weight / bias / out, FP32 accumulate, 1–8 rows, 16 pipeline stages). The commit text says the packed programs read the bias in the MMA warps only so the producer issues its first copies without a pending global load, and weights use an L2 evict-first hint. Outputs are bit-identical to `csrc/tinygemm2.cu`. 903 of 1008 measured H100 shapes route to a generated program.
- **Evidence.** Commit text only; no per-shape time was inspected in this pass.
- **Fit.** A plain BF16 weight stream for 1–8 rows. It streams 1.0× weight bytes while our sk2 codec streams 0.75×, so it cannot beat the codec at the same bandwidth. The evict-first hint is moot under our cold-L2 timing, and the MoE own-weight evict_first idea is already closed (`dev/kb/decode_layer.md` "Do not retry").
- **KB collision.** Variant of closed rows (router/tiny-GEMM B-24 `dev/kb/bf16_proj.md:85`, decode "Do not retry").
- **License.** Apache-2.0, ideas only.
- **Effect.** None claimed.

### Lead 7 (serving, low, base-verified): SWA host-tier ratio for HiCache

- **Item.** The `--hicache-swa-host-ratio` flag in #47807 (default 0 = unchanged): size the host SWA tier as if the device pool used a given ratio, so a prefix hit finds its trailing window on device or host.
- **Mechanism.** A prefix hit needs the trailing sliding window at the match point. Host tiers follow `--swa-full-tokens-ratio`; a too-small host SWA tier limits hits while the host has room.
- **Evidence.** CLAIMED by the PR (no numbers). Stock hit is already 0.92 (MEASURED, published stock row).
- **Effect (CLAIMED).** If hit rises 0.92 → ~0.96, prefill tokens drop by up to ~50 % of the missed 8 %. Prefill is 7–20 % of wall time per `RECON` §1.2, so ≤1.5 % at c=32 and ≤0.5 % at c=1..4. Flags are fixed, but the default can change in the patch.
- **Falsifier.** Read cache-hit by turn at c=16 from a stock `okc serve check` log (the cache report is already enabled). If the miss is concentrated in turns where the SWA host tier is the constraint, test the ratio; otherwise drop.
- **License / legality.** Apache-2.0; legal (scheduling/cache sizing). Not a kernel lead.

### Lead 8 (calibration only, no build): published whole-layer/step monokernels for verify

- **Items.**
  - SGLang [#44798](https://github.com/sgl-project/sglang/pull/44798) (Helion Muse Spark verify megakernels; #44668 is the 5-layer stack), open.
  - vLLM [#63440](https://github.com/vllm-project/vllm/pull/63440), merged 2026-11-02 04:46: FlyDSL decode monokernel for Muse Spark DSpark verify steps on MI355X.
- **Evidence.**
  - MEASURED(PR #44798): 4×GB300, T=8, forced acceptance 4.5, c=1. The verify step goes 9.38 → 8.65 ms (**1.084×**). A first version with the o-proj/tail megakernels gave 1.10× before maintainers' tail/o-proj optimisations shrank it to 1.03×; trimming restored 1.08×. Per-kernel: attention 12.3 → 10.1 µs, router 13.4 → 12.7, MoE 61.9 → 55.6, lm_head 137.4 → 135.9.
  - MEASURED(PR #63440): MI355X, AgentX, **+57 % / +28 %** interactivity / throughput at c=1 vs the faster stock recipe, +35–45 % at c=2..8. That baseline is an unoptimised AMD stock stack.
- **Collision.** Same family as D-MEGA / D-MEGA-PARTITIONS (NO BUILD, `dev/kb/decode_layer.md:396`), whose estimate was ~+0.8 to +1.5 % realistic against a tuned stack. The GB300 +8 % is against FlashInfer/CuTe stock; ours is already ~2.13× stock. Calibration for the serving go/no-go only. No build.
- **Portability / legality.** Different hardware (GB300, MI355X), Helion/FlyDSL; ideas only.

---

## Checked, nothing new

Hopper/H200 relevance noted where the item looked close.

| Item | Date | Why nothing new |
|---|---|---|
| SGLang [#47683](https://github.com/sgl-project/sglang/pull/47683) tiny GEMM (DSMEM epilogue) | head `e186c2ec` 2026-11-02 06:14 | Still open. Only change since the 11-01 survey is an early return for an empty batch. BF16-input limit for the router unchanged. |
| SGLang [#47512](https://github.com/sgl-project/sglang/pull/47512) JIT softmax/argmax | merged 11-02 03:39 | SM100-only dispatch. MEASURED(PR, B300): argmax bs=1 V=163840 12.3 → 2.41 µs; softmax 1 row 4.38 → 3.06 µs. CLAIMED: at ≤256 rows once per step ≈ 0.05 ms of 19–119 ms. |
| SGLang [#47784](https://github.com/sgl-project/sglang/pull/47784) `moe_finalize_fuse_shared` JIT | merged 11-02 02:09 | trtllm-gen deferred-finalize path (B300 numbers); our MoE replaces Marlin and its finalize. |
| SGLang [#47641](https://github.com/sgl-project/sglang/pull/47641) warp-per-token MoE router (covers Muse routing) | open | B200 numbers (Muse 1.64 → 1.27 µs at T=1, old JIT kernel as baseline); generic top-k. Our router is fused into the pooler. |
| SGLang [#45828](https://github.com/sgl-project/sglang/pull/45828) Hopper small-M GEMV | open, updated 11-02 | FP8-block GEMV for M≤8; the BF16 tiny GEMV covers only N≤64, M≤4 (our router is N=256, projections far larger). The authors report the router matvec neutral. |
| SGLang [#47188](https://github.com/sgl-project/sglang/pull/47188) | see lead 1 | Counted there. |
| SGLang #47678 / #47685 / #47765 / #47770 (DFlash host-path items) | open | DP-attention (DEP16/32) and simulated-acceptance items; the judge flags use neither. |
| SGLang #47129 "Muse Spark B200 runtime optimizations" | open | Gated `SGLANG_MUSE_B200_OPTIMIZATIONS=false`; includes a paged-allocator JIT change and a DFlash prefill/decode interleave. Authors note quality losses (GSM8K −3/−8, AIME −1) with no equivalence claim. B200-only. |
| SGLang #46739 / #46622 (compact graph buckets; fused RMSNorm for FP32 residuals) | open/closed | Authors' own text: not ready; throughput fell at intermediate concurrencies (compaction) and AIME lost answers (RMSNorm). B200. |
| SGLang #46884 (HiCache overlap read-done) | merged 10-30 | Base check: `model_executor/runner_utils/shared_read_event.py:26-49` has no HiCache gate, so the stall it removes is not in the base. |
| SGLang #46082 trtllm_mha split decode KV across CTAs | open | Blackwell `trtllm_mha`; our backend is FA3. |
| SGLang #45613 SM90 NVFP4 MegaMoE | see lead 5 | FP8 activations. |
| FlashInfer W4A16 NVFP4 fused/mega MoE, `cake_fused_moe_w4a16` (#7315, 10-25) and `cake_mega_moe_w4a16` (#7557, 10-27) | merged | `sm_100a`/`sm_103a` only (commit titles). Not a Hopper kernel; the nearest SM90 NVFP4 route is FP8-activation (lead 5). |
| FlashInfer `cake_fmha` hd64 q1 decode (#8241, 11-02 01:23) and `cake_msa` FP8 paged decode (#8264) | merged | `sm_100a`/`sm_103a`. The SM90 `cake_hopper_msa` is sparse top-k block-select attention (Oct 21–27), which violates our all-key rule. |
| FlashInfer #8032 (`mm_bf16` PDL autotune, 10-30), #8182 (H100 top-k/top-p sampling L2 prefetch twins) | merged | Generic PDL variant selection / sampling at V=262144, batch 128. No decode-layer stage. |
| FlashAttention [#2973](https://github.com/Dao-AILab/flash-attention/pull/2973) swap-AB split-KV decode (10-30) | merged | `[CuTe, SM100]`. No Hopper decode change since 10-25. |
| QuACK, CUTLASS, DeepGEMM, ThunderKittens, TileLang, Triton | since 10-25 | QuACK last commit 10-29 is Rubin (sm_107); CUTLASS 10-28 is a Windows build fix; DeepGEMM and ThunderKittens have no commits since 10-25; TileLang is Ascend/sm_12x examples; Triton is AMD/Gluon/Proton plus #12565 cluster-barrier restriction. No sm_90a decode change. |
| vLLM Muse Spark (#64553 CUDA routing kernel, #64955 padding-skip routing, #64638 AG+norm fuse, #62192 batch-invariant NVFP4/W4A16) | 10-29 to 11-01 | Model-support/routing and batch-invariance kernels; nothing Hopper-specific that beats our fused chain. |
| TRT-LLM Muse Spark model (#21042, 10-30) and MiniMax-M3 NVFP4 decode megakernel (#20306) | merged | B200 CI only, no fused kernels in #21042; #20306 is Blackwell. |
| Cloudflare Unweight (https://github.com/cloudflareresearch/unweight-kernels) | repo created 2026-04-15 | BSD-3, lossless BF16 MLP weights on Hopper (Huffman exponents over a 16-value palette, verbatim rows for rare exponents, ThunderKittens reconstructive matmul). Older than the window and the same entropy family already in the KB (`dev/kb/bf16_proj.md:114`, 10.7-bit prefix code). |
| arXiv 2610.28947 (2:4 sparsity vs quantization) | 2026-10-20 | About semi-structured sparsity: not our contract. |
| MonoMoE arXiv 2609.04244, ExactMoE arXiv 2608.15383, FoldAttention arXiv 2609.33410 | Sept/Aug | Out of the Oct-25 window. MonoMoE and FoldAttention already in the KB; ExactMoE is symmetric group-128 INT4 on routed experts, not NVFP4. |
| DFLASH host syncs (AgentX-style D2H removal) | base SRC | `dflash_worker_v2.py:586-590` already uses the Triton compact rebuild on CUDA; the remaining `.item()` calls (`:1126`, `:1149`) sit in a non-default branch. |
| Muse hook `FREE_OUT_OF_WINDOW_SLOTS=False` | base and current upstream | Deliberate upstream default; no evidence it is wrong for Muse. Not a lead. |

An arXiv API search from this machine returned nothing and web search returned no new in-window Hopper decode-kernel papers (Oct 25–Nov 2); the older hits above were checked and set aside.

## Rule and portability flags

- **RULE-BREAK:** the FP8-activation NVFP4 MoE route (lead 5): FP8 activations violate the "activations stay BF16" rule. FlashInfer SM90 NVFP4 MegaMoE and SGLang #45613 must not be measured, built or ported.
- No lead above asks for a lower-precision activation, cached output, sparse attention, a second MoE bank, or a BF16 router at T≤8. Leads 2, 3 and 7 are serving-only changes and do not touch the board files.
- Lead 4 and the codec cross-reference touch lossless BF16 only.
