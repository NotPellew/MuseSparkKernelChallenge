# External MoE decode / W4A16 kernel survey for NotPellew

Date: 2026-10-29. Read-only survey; no GPU jobs, `okc`, or box jobs were run.

## Reading the claims

- **CLAIMED** means the linked project/paper states the mechanism or result. It was not reproduced here.
- **MEASURED (ours)** refers only to the existing NotPellew KB/probe evidence cited below.
- Every µs range marked **ESTIMATED** is my extrapolation for `cand_vj_hard5.py`, not a measurement. Ranges are per named shape, not additive, and include an implementation-risk discount.
- License labels distinguish code reuse from idea-only reading. The public-code policy requires attribution and the normal two reviews, soak, and nearby-shape checks.

Measured anchors are in `problems/moe_w4a16/bs256/HANDOFF.md:151-190`: at judge-like bs256, fixed/serial work ≈11 µs, 3.87→4.08 TB/s ≈9 µs, dequant ≈10 µs, MMA interaction ≈2 µs, and split-expert re-reads ≈8 µs. The L2R result is uninformative for its target because its A/B had no split experts (`dev/kb/moe_w4a16.md:323-337`).

## Our actual unpack cost (the comparison bar)

The active WGS path uses `DQ7=True` (`problems/moe_w4a16/rebase/cand_vj_hard5.py:4280-4287`). Per 32-bit word = **8 E2M1 codes**, per consumer thread per k16 step:

| component | source | instructions / 8 weights | instructions / weight |
|---|---|---:|---:|
| E2M1 placement into 4 BF16x2 registers | `dq4`, 7 ALU + 2 IMAD.SHL (`cand_vj_hard5.py:715-738`) | **9** | **1.125** |
| pair of E4M3 scales → BF16x2 | one PRMT + one IMAD (`cand_vj_hard5.py:3101-3107`) | **2** | **0.250** |
| apply row scales | four HMUL2 (`cand_vj_hard5.py:3106-3107`) | **4** | **0.500** |
| **total, excluding code/scale LDS, WGMMA, addressing, and ring control** | | **15** | **1.875** |

This agrees with the probe's ≈15-instruction accounting (`problems/moe_w4a16/bs256/HANDOFF.md:76-80`). The 9-op code decode is already the result of an exhaustive layout search; the KB says not to search that family again (`dev/kb/moe_w4a16.md:141-149`). Small-M `mma.sync` builds share `dq4`, but their scale scheduling differs, so the 15/8 total above is specifically the WGS hot path.

Prepare may permute/interleave the original codes and scale bytes, as `_pack_codes`, `_wgs_copy`, and friends already do. It may not materialize BF16/FP16/FP32 weights, requantize INT4/NVFP4, or precompute a dequantized scale bank (`problems/moe_w4a16/TASK.md:72-78`). Runtime/transient BF16 fragments in registers or shared memory are fine. All proposals below keep fresh-input routing in the timed call.

# Top 5 actionable items

## 1. Multicast one weight stream to the CTAs sharing a split expert

**What.** Put the two 64-token chunks of a >64-token expert into a 2-CTA cluster and walk their K stages in lockstep. One `cp.async.bulk` multicast fills both CTAs' code+scale rings; each CTA keeps its own activations, dequantization, and accumulators. This attacks gap **(4)** directly and does not depend on the second chunk hitting L2. Chord/DeepGEMM already has the required mechanism: `num_tma_multicast_b`, a cluster transaction barrier, and empty arrivals directed at peer CTAs ([`sm90_w4a16_gemm.cuh`](https://github.com/novitalabs/chord/blob/7ca91d84a66baea66181af99bab6aace04d39589/chord_kernels/operator/include/deep_gemm/impls/sm90_w4a16_gemm.cuh)). The source's scheduler deliberately supports 2-way multicast, which is the right initial scope.

**Source quote.** “`num_tma_multicast_b = ... kNumTMAMulticast`” and, on release, “`empty_barriers[stage_idx]->arrive(target_cta)`.” CUTLASS exposes the same TMA multicast building blocks under BSD-3-Clause.

**License.** [Chord Apache-2.0](https://github.com/novitalabs/chord/blob/7ca91d84a66baea66181af99bab6aace04d39589/LICENSE); [CUTLASS C++ BSD-3-Clause](https://github.com/NVIDIA/cutlass/blob/main/LICENSE.txt). Reusable with attribution.

**ESTIMATED effect.** **4–7 µs at bs256; 1–2 µs at bs128.** MEASURED (ours): ≈34–40 MB of extra reads costs ≈8–10 µs at bs256. Perfect 2-way reuse removes most of that; the range discounts cluster scheduling, phase skew, and barrier overhead. Test the existing L2R candidate on genuinely split routings first; multicast is the stronger fallback if L2 hit rate is insufficient.

**Status / conflicts.** CLAIMED (mechanism exists); no external µs claim for this use. This is not the rejected own-weight L2 prefetch or the untargeted L2R A/B. It is also not split-K: no additional reduction is introduced.

## 2. Rebalance, rather than merely deepen, the WGS ring: 4 weight stages + 2 x stages

**What.** The current 3W+3X ring leaves only 1,280 B of the 227 KiB dynamic-SMEM budget. Use a fourth 36 KiB weight stage, drop the third 32 KiB x stage, and alias `S.ent` after `wgs_gather` has finished with it. Exact static accounting:

- current: `22,272 + 3*36,864 + 3*32,768 = 231,168 B`;
- proposed: `22,272 + 4*36,864 + 2*32,768 = 235,264 B`;
- after overlaying dead `ent[EMAX]` (6,144 B): **229,120 B < 232,448 B**.

Other dead routing fields can provide more margin. This targets gap **(2)** while preserving the same total arithmetic. Hazy's megakernel uses explicit 16 KiB SMEM pages so a successor can start loading as soon as a page is released ([“Sharing Shared Memory to Eliminate Memory Bubbles”](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)); MonoMoE similarly aliases routing, up-projection, and down-projection buffers by lifetime ([design doc](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.0.post1/docs/design_docs/monomoe_kernel.md#shared-memory-moe_shm--224-kb)).

**Source quote.** Hazy: “instructions have to explicitly request and release [pages] … allowing them to start issuing memory loads as early as shared memory becomes available.” MonoMoE: “buffers with disjoint lifetimes alias the same storage.”

**License.** [Hazy/ThunderKittens MIT](https://github.com/HazyResearch/ThunderKittens/blob/main/LICENSE); [FlashInfer Apache-2.0](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.0.post1/LICENSE). Ideas are straightforward to reimplement locally.

**ESTIMATED effect.** **2–6 µs at bs256; 1–3 µs at bs128.** MEASURED (ours): closing 3.87→4.08 TB/s is worth ≈9.3 µs at bs256; reaching only 4.0 TB/s recovers ≈5.9 µs. The lower end accounts for losing one x buffer and possible readiness stalls.

**Status / conflicts.** CLAIMED (SMEM paging/aliasing); the 4W/2X design and estimate are ours. **Do not confuse this with measured uniform NS4 variants.** bs32 NS4 won ≈1%, while deeper small-decode rings lost (`dev/kb/moe_w4a16.md:278-280,304-307`). This is a different bs128/256 trade: W depth increases while X depth decreases. Chord also reports that indiscriminate deeper rings lengthen barrier recycling ([optimizations](https://github.com/novitalabs/chord/blob/7ca91d84a66baea66181af99bab6aace04d39589/docs/optimizations.md#h200-grouped-w4a16-h200_grouped_prefill--h200_grouped_decode)); therefore this is an A/B, not a presumed win.

## 3. Small-batch weight-major execution with the dense token tile resident on chip

**What.** For bs1/8 (and a guarded bs16 variant), stop constructing expert-local gathered activation tiles. Keep the whole `[M,4096]` BF16 token tile in SMEM, place M on the MMA/WGMMA N dimension, stream expert-weight tiles, and discard unrouted output lanes in the epilogue. Only active experts are scheduled; all intermediate stores and the final norm remain route-filtered. This is MonoMoE's key architectural distinction, not merely “persistent fusion” ([paper §3.1](https://arxiv.org/html/2609.04244v1#S3.SS1)).

At **bs≤8**, our expert-local jobs are already padded to N=8, so the dense tile does **not add MMA work**. It removes gather, per-expert activation layout writes, and repeated expert-local x reads. At bs16, N=16 can double some jobs' tensor work, so it needs a separate A/B and should not be enabled at bs≥32.

**Source quote.** “Each resident CTA loads the input tile on chip and uses compact routing metadata to select the token lanes relevant to its current expert… Tokens are neither sorted by expert nor dispatched into a capacity-padded tensor” ([MonoMoE §3.1](https://arxiv.org/html/2609.04244v1#S3.SS1)). The older [implementation design](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.0.post1/docs/design_docs/monomoe_kernel.md) shows the full routing-window TMA resident in SMEM; the original megakernel implementation arrived in [FlashInfer PR #3424](https://github.com/flashinfer-ai/flashinfer/pull/3424).

**License.** FlashInfer [Apache-2.0](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.0.post1/LICENSE); MonoMoE paper is idea evidence, not a license limitation on our independent implementation.

**ESTIMATED effect.** **2–5 µs at bs1/8; 1–4 µs at bs16; 0 at large bs.** This removes part of the MEASURED (ours) fixed ramp and x-gather path, with extra L2 traffic from replicating the small input tile across CTAs. The estimate is deliberately below the full ≈8.6 µs ramp. MonoMoE CLAIMS up to 1.54× over Triton grouped GEMM on H200, but that is FP8, different shapes, and not a transferable µs number.

**Status / conflicts.** CLAIMED (weight-major architecture); the route-filtered BF16/NVFP4 adaptation is ours. Do not apply the bs≥128 “stage x once” rejection to this small-M design; that measurement concerned a different traffic regime (`dev/kb/moe_w4a16.md:90-91`).

## 4. Register-resident, joint 4-route finalize (plus two-token load batching)

**What.** In the existing final pass, process 2–4 routes as a group: load their y rows once into registers, compute all sums of squares jointly, then normalize and accumulate from those registers. Do not re-read the same rows from L2. Interleave the two bs256 tokens' first loads before either reduction. This preserves the current grid barrier and output math; it is not another fused-combine redesign.

SGLang's TRTLLM finalize already keeps `input_frag` / `scaled_frag` resident across SSQ and normalization and uses `_joint` to reduce 1–4 independent expert sums together ([kernel](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/kernels/ops/muse_spark_v12/fi_trtllm_moe_finalize_with_rmsnorm_cutedsl.py#L470-L520)). Its four-expert path uses a few shuffles rather than our eight independent five-shuffle reductions.

**Source quote.** “Load the whole group before consuming any expert's values”; `_joint`: “Reduce 1-4 independent expert sums across a full warp, in place.”

**License.** [SGLang Apache-2.0](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/LICENSE). Reimplement as CUDA; do not import a CuTeDSL runtime dependency. CUTLASS's C++ files are BSD, while its CuTeDSL directory has separate terms ([CUTLASS license notice](https://github.com/NVIDIA/cutlass/blob/main/LICENSE.txt)).

**ESTIMATED effect.** **2–4 µs at bs256; 0.3–1 µs at small shapes.** MEASURED (ours): the two dependent L2 rounds cost ≈6.6 µs at bs256; removing the second round has a ≈3.3 µs ceiling, and two-token batching attacks the remaining latency. Joint reductions add a smaller instruction saving. A 4-route group needs roughly 32 y registers/thread plus accumulators and should fit the post-GEMM register budget better than caching all eight routes.

**Status / conflicts.** CLAIMED (SGLang mechanism); the WGS integration and estimate are ours. No conflict with rejected zgc/last-CTA fusion: grid structure and combine ownership stay unchanged.

## 5. Defer ordinary expert epilogues onto producer/prefetch warps

**What.** Move non-split jobs' SwiGLU/store epilogues off the consumer WG critical path. Accumulate unit i, hand its accumulator/scratch to the two producer warps, and let consumers start unit i+1's dequant/WGMMA while producers finish the stores. Keep the existing designated-finisher path for split units and the existing final pass. This is the MonoMoE “deferred epilogue of the previous expert” pattern ([design doc](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.0.post1/docs/design_docs/monomoe_kernel.md#per-expert-warp-duties) and [paper §3.3](https://arxiv.org/html/2609.04244v1#S3.SS3)).

**Source quote.** “The expensive part … is deferred to prefetch warps inside the NEXT expert's K-loop”; “Only the final expert in a block’s sequence … runs its epilogue inline.”

**License.** [FlashInfer Apache-2.0](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.0.post1/LICENSE).

**ESTIMATED effect.** **0.5–2 µs per shape**, mostly where full-unit epilogues expose between stages. This is lower than MonoMoE's potential because our BF16 path has no FP8 requantization/max reduction, and we have 2 rather than 4 producer warps. A scratch handoff that adds a full global round trip is likely a loss; use existing SMEM/fixup storage or a small register-to-SMEM handoff.

**Status / conflicts.** CLAIMED (deferred-epilogue architecture); our expected gain is modest and uncertain. This is **not** the rejected last-arriver or grid-wide combine: it does not change final ownership or add a grid barrier. Producer starvation and consumer/producer WAR correctness are the stop conditions.

# Full ranked mechanism table

Top-five rows are abbreviated here; their reasoning and caveats are above. All unmarked gains are ESTIMATED ours. CLAIMED source results are not transferable measurements of hard5.

| rank | mechanism and exact source | target gap(s) | license | estimated effect for us | claim status |
|---:|---|---|---|---|---|
| 1 | [2-way TMA multicast for split experts, Chord/DeepGEMM](https://github.com/novitalabs/chord/blob/7ca91d84a66baea66181af99bab6aace04d39589/chord_kernels/operator/include/deep_gemm/impls/sm90_w4a16_gemm.cuh) | (4), some (2) | Apache-2.0 / BSD-3 | **4–7 µs bs256** | CLAIMED mechanism; MEASURED ours ≈8–10 µs re-read gap |
| 2 | [4W+2X ring using lifetime SMEM paging, Hazy](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles) + [MonoMoE union](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.0.post1/docs/design_docs/monomoe_kernel.md) | (2) | MIT / Apache-2.0 | **2–6 µs bs256** | CLAIMED mechanism; new trade is ours |
| 3 | [Dense-token weight-major small-M MoE, MonoMoE §3.1](https://arxiv.org/html/2609.04244v1#S3.SS1) | fixed ramp, x gather; small-M latency | Apache-2.0 | **2–5 µs bs1/8** | CLAIMED architecture and up to 1.54× on other FP8 workloads |
| 4 | [Register-resident joint 4-route finalize, SGLang](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/kernels/ops/muse_spark_v12/fi_trtllm_moe_finalize_with_rmsnorm_cutedsl.py#L470-L520) | (3), final pass | Apache-2.0 | **2–4 µs bs256** | CLAIMED mechanism; MEASURED ours two L2 rounds |
| 5 | [Deferred ordinary epilogues, MonoMoE §3.3](https://arxiv.org/html/2609.04244v1#S3.SS3) | exposed epilogues, some (3) | Apache-2.0 | **0.5–2 µs/shape** | CLAIMED mechanism on FP8; lower BF16 upside ours |
| 6 | [PIPE4-like deeper dequant/WGMMA overlap, Chord `wait<1>`](https://github.com/novitalabs/chord/blob/7ca91d84a66baea66181af99bab6aace04d39589/docs/optimizations.md#L28-L38) | (1), (5) | Apache-2.0 | **≈2 µs bs256; up to ~30 µs only at N64 skew** | CLAIMED 3–6%/1–5% theirs; MEASURED ours interaction ≈2 µs typical |
| 7 | [K2-SSQ + light one-read finalize](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/kernels/ops/muse_spark_v12/fi_trtllm_moe_finalize_with_rmsnorm_cutedsl.py) | (3), final pass | Apache-2.0 | **1–3 µs bs256**, but extra phase-B atomics | CLAIMED finalize math; alternative integration ours |
| 8 | [2-CTA/SM latency window, Chord](https://github.com/novitalabs/chord/blob/7ca91d84a66baea66181af99bab6aace04d39589/docs/optimizations.md#L51-L56) | (1), (5), small-M | Apache-2.0 | **0–4 µs**, high implementation risk | CLAIMED +3–14% theirs; **conflicts with our smem/I1 measurements** |
| 9 | [Semi-static first populated token tile, Chord](https://github.com/novitalabs/chord/blob/7ca91d84a66baea66181af99bab6aace04d39589/docs/optimizations.md#L122-L147) | small-M instruction scheduling | Apache-2.0 | **0–1 µs** | CLAIMED 186 vs 216 µs theirs; our WGS already specializes NTT and tiny jobs have one tile |
| 10 | [Shape-aware stream-K / block-M and wave-aware BN, Chord](https://github.com/novitalabs/chord/blob/7ca91d84a66baea66181af99bab6aace04d39589/docs/optimizations.md) | tails, hot experts | Apache-2.0 | **0–2 µs** | CLAIMED 1–4% and schedule wins theirs; our cost-weighted stream-K already covers much of it |
| 11 | [Token/column-stripe readiness without a grid-wide spin, MonoMoE](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.0.post1/docs/design_docs/monomoe_kernel.md#site-3--phase-4--5-handoff-flag-counters-no-barrier) | (3), barrier/tail | Apache-2.0 | **0–2 µs**, high risk | CLAIMED theirs; **zgc/last-arriver lost 13–35% ours** |
| 12 | [Persistent grouped flat raster + tail-only stream-K, Humming](https://github.com/vllm-project/humming/blob/db930afa2256cba49b3e46c0589323c3e80b0bfb/humming/include/humming/scheduler.cuh) | work decomposition | Apache-2.0 | **0 incremental** | CLAIMED mechanism; MEASURED ours already has cost-weighted persistent stream-K |
| 13 | [Marlin striped partition and serial same-column reduction](https://arxiv.org/html/2408.11743) | non-persistent alternative | Apache-2.0 | **0 incremental** | CLAIMED theirs; our persistent stream-K is a superset for this shape |
| 14 | [TRT-LLM small-K single-WG prefill/rolling schedules](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/launchers/moe_gemm_tma_ws_mixed_input_launcher.inl) | small-M, non-persistent alternative | Apache-2.0 | **0–2 µs**, likely less than our fused path | CLAIMED mechanism; only pre-MMA E8M0, wrong scale contract directly |
| 15 | [PDL + split kernels instead of one mega, DeepGEMM](https://github.com/deepseek-ai/DeepGEMM/blob/cbe1727eacd9ad704795584ce1421dd1f5a8d67e/csrc/apis/mega_moe.hpp) | fusion vs launch/tail | MIT | **−2 to +2 µs** (sign unknown) | CLAIMED mechanism; current one-kernel path already removes boundaries |
| 16 | [Mirage MPK decentralized SM task graph](https://arxiv.org/html/2512.22219v1) | general persistent architecture | Apache-2.0 | **0 direct; paged SMEM/readiness ideas counted above** | CLAIMED up to 1.7× end-to-end theirs, not MoE/W4A16-specific |
| 17 | [Hazy instruction interpreter + 4-chunk activation readiness](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles) | fusion and readiness | MIT | **0 direct** | CLAIMED 78% H100 BW theirs; our WGS already has per-stage doneAs readiness |
| 18 | [Triton `fused_moe`: sorted-token token-major grouped GEMM](https://github.com/vllm-project/vllm/blob/224b2f54f19d44bfb96edfe16c6343c7495853d3/vllm/model_executor/layers/fused_moe/fused_moe.py) | token-major baseline | Apache-2.0 | **negative vs hard5** | CLAIMED mechanism; motivates item 3, not a port candidate |
| 19 | [TRT-LLM Marlin: two GEMMs + activation + top-k sum](https://github.com/NVIDIA/TensorRT-LLM/blob/4ccdca1e8492444848a6dfb29f38913354f45a32/tensorrt_llm/_torch/moe/fused_moe/marlin/base.py#L355-L437) | split two-GEMM architecture | Apache-2.0 | **negative vs fused hard5** | CLAIMED mechanism; exact NVFP4×BF16 but no custom RMSNorm |
| 20 | [DeepGEMM MegaMoE](https://github.com/deepseek-ai/DeepGEMM/blob/cbe1727eacd9ad704795584ce1421dd1f5a8d67e/deep_gemm/mega/__init__.py#L329-L359) | distributed persistent architecture | MIT | **not runnable on SM90** | CLAIMED SM100 dispatch; BF16 path requires BF16 weights, incompatible with our packed W4 |
| 21 | [DeepEP low-latency dispatch/combine](https://github.com/deepseek-ai/DeepEP/blob/main/README.md) | EP communication, not grouped GEMM | MIT | **0 for this single-GPU shard** | CLAIMED communication mechanism; no local expert-GEMM/dequant mechanism |
| 22 | [QuACK CuTe kernels](https://github.com/Dao-AILab/quack/blob/main/README.md) | implementation framework | Apache-2.0 | **0 direct** | CLAIMED Hopper GEMM/epilogue support; no W4A16 grouped-MoE path found |
| 23 | [LMDeploy TurboMind hardware-aware pack + ILP](https://arxiv.org/html/2508.15601v2) | packing and general GEMM | Apache-2.0 | **0 incremental** | CLAIMED up to 61% lower serving latency theirs; not an exact NVFP4 grouped-MoE mechanism |

# Whole-MoE architectural approaches (widened scope)

These are the useful design contrasts beyond the numbered gaps.

| approach | concrete mechanism and source | relevance / estimated effect | status and license |
|---|---|---|---|
| **Weight-major, full token tile** | MonoMoE puts the complete generation-step tile on tensor-core N and partitions CTAs over weight tiles ([§3.1](https://arxiv.org/html/2609.04244v1#S3.SS1)). | Highest-value new architecture for bs≤8; see item 3. | CLAIMED; FlashInfer Apache-2.0 |
| **Expert-local token-major grouped GEMM** | vLLM/SGLang builds `sorted_token_ids`, `expert_ids`, and padded M blocks, then each CTA computes an M×N tile ([vLLM source](https://github.com/vllm-project/vllm/blob/224b2f54f19d44bfb96edfe16c6343c7495853d3/vllm/model_executor/layers/fused_moe/fused_moe.py)). | Good at large M; repeats weights per M block and pays alignment/gather. Not a replacement for our persistent engine. | CLAIMED; Apache-2.0 |
| **Persistent weight-stripe schedule** | MonoMoE keeps one CTA/SM and reassigns groups over output stripes for both GEMMs, with different up/down group sizes ([§3.2](https://arxiv.org/html/2609.04244v1#S3.SS2)). | Already close to hard5's persistent row-block/stage split; independent up/down partition remains a tuning reference. | CLAIMED; Apache-2.0 |
| **Fine-grained GEMM1→GEMM2 readiness** | MonoMoE publishes scale+payload sentinels per expert; Hazy uses four activation chunks ([MonoMoE](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.0.post1/docs/design_docs/monomoe_kernel.md), [Hazy](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)). | hard5 already has per-stage `doneAs`, so no new gain. MonoMoE's writer-only final polling differs from zgc but is risky. | CLAIMED; Apache-2.0 / MIT |
| **Fused epilogue under next expert's stream** | MonoMoE defers activation/requant and down accumulation to prefetch warps ([§3.3](https://arxiv.org/html/2609.04244v1#S3.SS3)). | Item 5; use only when existing producer warps have slack. | CLAIMED; Apache-2.0 |
| **Single-WG prefill-all vs rolling refill** | TRT-LLM mixed-input launcher picks prefill for K≤384 and rolling for longer K, with 3–5 CTAs/SM at small N ([launcher](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/launchers/moe_gemm_tma_ws_mixed_input_launcher.inl)). | Alternative for latency-bound small batches, but our 4096-K, fused two-GEMM case and E4M3 scales need a rewrite. | CLAIMED; Apache-2.0 |
| **Dequant+MMA in same compute WG (ImFP)** | LiquidGEMM rejects separate dequant→SMEM→MMA WGs; multiple compute WGs each dequant and MMA different fine-grained tasks, allowing hardware warp scheduling to overlap them ([§5.1](https://arxiv.org/html/2509.01229v1#S5.SS1)). | hard5 already follows the good pattern with 4 consumer WGs. Extra dequant-specific WGs and BF16 SMEM round trips are not recommended. | CLAIMED; paper ideas only; public reimplementation has no clear license |
| **SS WGMMA after SMEM dequant** | TileLang dequantizes packed B into `B_dequantize_shared`, then `T.gemm` reads it ([example](https://github.com/tile-ai/tilelang/blob/v0.1.12/examples/dequantize_gemm/example_dequant_gemm_bf16_mxfp4_hopper.py#L298-L373)). | Can amortize dequant across token tiles, but 4× BF16 expansion competes with our full SMEM ring. **Likely negative at bs256**; only consider for N≥32 after a standalone A/B. | CLAIMED; MIT; MXFP4, not NVFP4 |
| **Ping-pong consumer WGs** | CUTLASS/Machete and LiquidGEMM overlap one WG's dequant with another's MMA ([Machete mainloop](https://github.com/vllm-project/vllm/blob/224b2f54f19d44bfb96edfe16c6343c7495853d3/csrc/quantization/machete/machete_mainloop.cuh#L8-L25), [LiquidGEMM](https://arxiv.org/html/2509.01229v1)). | Already structurally present. Deeper `wait` only addresses the ≈2 µs typical MMA interaction, not the ≈10 µs dequant issue cost. | CLAIMED; Apache-2.0 |
| **Persistent task graph / instruction VM** | [Mirage MPK](https://arxiv.org/html/2512.22219v1) compiles SM-level dependencies; [Hazy](https://github.com/HazyResearch/Megakernels/blob/main/demos/low-latency-llama/llama.cuh) interprets precomputed instructions and pages SMEM. | Not a new MoE engine by itself. SMEM page lifetimes and fine-grained events are the portable pieces. | CLAIMED; Apache-2.0 / MIT |

# Packing, unpacking, and group-scale mechanisms (widened scope)

## Direct instruction comparisons

| mechanism | exact source and what it does | versus our 15 ops / 8 weights | estimated effect / verdict | status and license |
|---|---|---|---|---|
| **Our DQ7 + PRMT scale path** | [hard5 `dq4`](https://github.com/vjeux/okc-2026/commit/3fa2f6b8c529a1107581dda54cfbb0b818223437) as embedded at `cand_vj_hard5.py:715-738,3101-3107` | 9 code ops + 2 scale-build + 4 scale HMUL2 = **15/8** | Baseline; already better than the generic paths below. | MEASURED ours; upstream Apache-2.0 |
| **Marlin E2M1→BF16 bit placement + bias multiply** | [`dequant<half2/nv_bfloat162,kFE2M1f>`](https://github.com/vllm-project/vllm/blob/224b2f54f19d44bfb96edfe16c6343c7495853d3/csrc/quantization/marlin/dequant.h#L434-L470): sign/exponent masks, shifts, then exponent-bias HMUL2. | Roughly 7 placement ops + 2 bias HMUL2 per 4 values before group scaling; our prepacked DQ7 is 9 per 8. **No win.** | 0; do not replace DQ7. The LOP3/PRMT techniques are already represented. | CLAIMED source; Apache-2.0 |
| **Chord INT4 excess-8 + fused scale** | [`fast_int4_to_bf16_convert_scaled`](https://github.com/novitalabs/chord/blob/7ca91d84a66baea66181af99bab6aace04d39589/chord_kernels/operator/include/deep_gemm/ptx/ld_st.cuh): LOP3 magic 128+u, HSUB2(136), HMUL2 scale; sign flip folded into pack. | 4×(LOP3+HSUB2+shift+HMUL2) per 8 = 16 ops, different INT4 semantics. Our 15/8 is already competitive and exact for E2M1/E4M3. | 0. Useful warning: their HFMA(-136*scale) fusion was rejected for coherent rounding error, so do not “optimize” our subtract/scale into that form. | CLAIMED source; Apache-2.0 |
| **LiquidQuant IMAD+XOR** | [LiquidGEMM §4/§5.3](https://arxiv.org/html/2509.01229v1#S5.SS3): overflow-safe UINT4→INT8, 7 instructions per 8 including unpack; dual-MMA pack feeds one LDS.128 for 2 MMAs. | Numerically incomparable: INT8 tensor-core path and two-level integer scales, not BF16/E4M3. Adopting it requires requantization and quantized activations. | **Not legal as a drop-in.** Dual-MMA fragment packing is already present in hard5. | CLAIMED; paper ideas only. Public [reimplementation](https://github.com/Scicom-AI-Enterprise-Organization/LiquidGEMM) says “MIT-style” but has no LICENSE file, so its code is idea-only |
| **QServe progressive quantization + compute-aware reorder** | [QServe §4.1](https://arxiv.org/html/2405.04532v3#S4.SS1): protective INT8 range enables packed register dequant; weights reordered for compute layout. | Same W4A8 obstacle as LiquidGEMM. Its core layout lesson—one wide load per MMA fragment—is already applied. | 0 direct; no precision change allowed. | CLAIMED; [OmniServe Apache-2.0](https://github.com/mit-han-lab/omniserve/blob/main/LICENSE) |
| **FLUTE 256-entry pair LUT / 16-entry warp-shuffle LUT** | [`packbits_utils::dequantize`](https://github.com/HanGuo97/flute/blob/main/flute/csrc/packbits_utils.hpp): two 4-bit indices form an 8-bit lookup into BF16x2, or each nibble indexes a lane-held table via `__shfl_sync`; then HMUL2 scale. | Pair LUT adds a random SMEM load per 2 weights plus extract/scale work; warp LUT adds about one shuffle per weight. This shifts work to already-busy MIO and is not a credible win over 1.125 integer ops/code. | **Likely 0 to negative (possible +1–3 µs regression at bs256)**; only test if MIO is proven idle. H100 support is marked unoptimized by FLUTE itself. | CLAIMED; Apache-2.0 |
| **Machete WGMMA-fragment pre-shuffle** | [mainloop comment](https://github.com/vllm-project/vllm/blob/224b2f54f19d44bfb96edfe16c6343c7495853d3/csrc/quantization/machete/machete_mainloop.cuh#L8-L25) and [weight pre-shuffling explanation](https://developers.redhat.com/articles/2024/10/14/introducing-machete-mixed-input-gemm-kernel): pack multiple WGMMA loads into one 128-bit LDS; weights are register-A. | hard5 already has natural-k WGMMA fragment order, wide LDS, and transposed register-A orientation. | 0 direct; retain as layout validation evidence. | CLAIMED; Apache-2.0 |
| **Humming late scale promotion on C** | [`WGMMA::wait_and_promote`](https://github.com/vllm-project/humming/blob/db930afa2256cba49b3e46c0589323c3e80b0bfb/humming/include/humming/mma/wgmma.cuh#L161-L208) can defer scale loads/promotion, while `transform_b` supports register dequant. | Scale-on-C needs extra accumulator banks/promotion at group boundaries. Chord and hard5 instead fold scale into BF16 weights, avoiding that bank. | 0 / likely worse registers; no change. | CLAIMED; Apache-2.0 |
| **CUTLASS mixed-input `scale_convertor` / groupwise scaling** | [`sm90...mixed_input.hpp`](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/csrc/nv_internal/tensorrt_llm/cutlass_extensions/include/cutlass_extensions/gemm/collective/sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp#L852-L898): convert and scale fragments in the RS mainloop. | Confirms the architecture, not a cheaper E2M1/E4M3 sequence. Direct path is MXFP4/UE8M0 or INT4, not our group-16 E4M3. | 0 direct; use pipeline/multicast pieces only. | CLAIMED; Apache-2.0 / CUTLASS BSD-3 |
| **TileLang scalar exponent assembly / SMEM dequant** | [`_tir_u8_to_f4_to_bf16`](https://github.com/tile-ai/tilelang/blob/v0.1.12/examples/dequantize_gemm/example_dequant_gemm_bf16_mxfp4_hopper.py) builds sign/exponent/mantissa explicitly and stores BF16 to SMEM. | More scalar work plus BF16 SMEM traffic; scale is MXFP exponent, not E4M3 group scale. | Negative for our decode ring. | CLAIMED; MIT |

## Dequant conclusion

No surveyed mechanism offers a credible, rules-compatible drop-in reduction below our current **15 non-MMA instructions per 8 weights**. The useful external lesson is instead:

1. avoid repeated weight reads and repeated dequant through reuse (multicast / scheduling);
2. keep dequant and MMA in the same compute WG and overlap independent WGs (already done);
3. do not move dequantized BF16 tiles through SMEM unless that proves cheaper than the SMEM/LSU cost;
4. do not adopt W4A8/FP8 activation techniques, precomputed BF16 scale banks, or lossy repacks.

The remaining ≈10 µs dequant gap is therefore an **instruction-throughput / scheduling problem**, not evidence that we missed Marlin's standard bit trick. PIPE4 addresses only the separate ≈2 µs interaction at judge-like bs256. Chord's actual kernel also gates `wait<1>` off for small-M bandwidth-bound cases and reports −6–10% from delaying stage release there ([`kW4A16Wait1` rationale](https://github.com/novitalabs/chord/blob/7ca91d84a66baea66181af99bab6aace04d39589/chord_kernels/operator/include/deep_gemm/impls/sm90_w4a16_gemm.cuh)); this supports gating any deeper-wait experiment to N≥32 skew, not changing the whole WGS path.

# Important conflicts with our KB

- **Deeper rings are not uniformly good.** Our small-decode NS4/NS5 lost; Chord also limits buffered-K depth. Item 2 is specifically a bs128/256 4W/2X trade with an exact SMEM overlay, not a retry of those variants.
- **Two CTAs/SM is not a free dequant fix.** Chord's +3–14% CLAIMED window is real for its shapes, but our smem is full and the specified 2-CTA dequant-once design was already rejected (`dev/kb/moe_w4a16.md:90,186`). Only a fundamentally smaller-stage redesign would be new; it is not top-five.
- **Do not resurrect last-arriver/grid-flat combine.** MonoMoE's writer-only counters are a different implementation, but zgc's measured 13–35% loss dominates any optimistic estimate. Items 4 and 5 deliberately keep the current final ownership/barrier.
- **L2R remains untested for its target.** Its NOISE result had no split experts; it cannot be used to reject split-expert multicast or L2 reuse.
- **WGMMA wait depth must be gated.** Our probe says ≈2 µs typical benefit and larger only at N≥32 skew. Chord independently reports losses when deferred release hurts a bandwidth-bound stream.
- **Published speedups are not ours.** MonoMoE is FP8; Chord is INT4/group-32 with different K/N; LiquidGEMM/QServe are W4A8; Hazy/MPK are mostly whole-model BF16 systems. Their mechanisms are useful, their latency ratios are not transfer evidence.
