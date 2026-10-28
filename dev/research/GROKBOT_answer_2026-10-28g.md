# GROKBOT answer 2026-10-28g: prior art for dynamic tail scheduling (ASK_GROKBOT_moe_tail_prior_art.md)

This is report-only. I read web pages and raw source over HTTP. I did not clone or run anything.
Licenses come from the GitHub license API or the file headers on 2026-10-28.
Quotes are verbatim; "…" marks a cut.

## Bottom line
- **No published Hopper small-batch decode MoE number for dynamic vs static scheduling turned up** (UNVERIFIABLE).
- The production consensus: use static strided persistent scheduling for equal-cost work, and use an atomic ticket counter with LPT ordering only where unit costs vary.
- The best-documented ready-made pattern is **FlashAttention-3's `DynamicPersistentTileScheduler`** (BSD-3):
  - one `atomicAdd` per claim, made by a single producer thread **one unit ahead**;
  - the claim is broadcast via smem;
  - LPT order;
  - the semaphore is reset in-graph by a later kernel.
- The second idea that maps directly onto our phase-B question is **readiness flags instead of a phase barrier** (MonoMoE in FlashInfer, Apache-2.0 repo; also b12x and MPK). A phase-B unit waits only for its own inputs.

## 1. How production kernels schedule the tail

| Source | License | Scheduling (quote) | Static or dynamic |
|---|---|---|---|
| CUTLASS `PersistentTileSchedulerSm90Group` (grouped GEMM), [link](https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/gemm/kernel/sm90_tile_scheduler_group.hpp) | BSD-3-Clause (file header) | `static constexpr bool IsDynamicPersistent = false;` … "We need to hard code the number of stages here since the scheduling is static and it can benefit from a larger number of stages without worrying about imbalances." Next unit: `current_work_linear_idx_ += total_grid_size_ * uint64_t(advance_count);` | Static, grid-strided |
| CUTLASS `PersistentTileSchedulerSm90StreamK`, [link](https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/gemm/kernel/sm90_tile_scheduler_stream_k.hpp) | BSD-3-Clause | "Persistent Thread Block (TB) scheduler leveraging stream-K decomposition"; `IsDynamicPersistent = false`. It splits the K-iterations of tiles across CTAs evenly and fixes up partials through a workspace. | Static, but **even split of work along K** |
| DeepGEMM `Scheduler::get_next_block` (masked/contiguous grouped, MoE), [link](https://github.com/deepseek-ai/DeepGEMM/blob/891d57b4/deep_gemm/include/deep_gemm/common/scheduler.cuh) | MIT | `const auto next_block_idx = (++ current_iter) * kNumSMs + blockIdx.x;` then it walks `grouped_layout` per expert to map the index to (m, n). The Mega MoE scheduler (`scheduler/mega_moe.cuh`) is also wave/expert-strided. | Static, grid-strided |
| FlashAttention-3 `DynamicPersistentTileScheduler`, [link](https://github.com/Dao-AILab/flash-attention/blob/main/hopper/tile_scheduler.hpp) | BSD-3-Clause | "This scheduler targets the causal (or local) case where each tile takes different amount of time. We use longest-processing-time-first scheduling: the longest remaining tile is assigned to the first SM that's free. SM indicates they are free by incrementing a semaphore. However, we have to make sure K & V still fit into L2 cache, so we perform scheduling on "sections" of the head & batch dimension…" Claim: `current_work.tile_idx = atomicAdd(params.tile_count_semaphore, 1) + int(gridDim.x);` in `prefetch_next_work` by `threadIdx.x % NumProducerThreads == 0`, broadcast through smem with two named barriers. LPT: `block = params.m_block_divmod.divisor - 1 - block;` For varlen, a prepare kernel sorts the batches by descending block count. | **Dynamic, LPT** |
| MonoMoE (Amazon, arXiv 2609.04244; code "in the FlashInfer repository"), [paper](https://arxiv.org/abs/2609.04244) | Paper: arXiv license not checked. FlashInfer repo: Apache-2.0. | "A fixed resident grid iterates across selected experts…" "fine-grained readiness flags connect producers to consumers without launch boundaries or grid-wide phase barriers." "a consumer waits only for the flag associated with its input. Independent expert groups can therefore progress at different rates instead of synchronizing at a common boundary." Residency: "launches at most one CTA per SM … The kernel remains a standard CUDA launch rather than a cooperative launch, so it can still be captured by CUDA Graphs." | Static round-robin expert groups, plus **readiness-flag handoff** |
| b12x / sparkinfer `docs/moe-execution-model.md`, [link](https://github.com/local-inference-lab/sparkinfer/blob/1a88b389/docs/moe-execution-model.md) | Repo now redirects to local-inference-lab/b12x: Apache-2.0. I read the text from the search-index snippet because the direct fetch returned empty. | "Partial expert tiles, differing slice counts, memory locality, and scatter contention give fused items enough cost variance that work stealing often wins. Where a phase becomes rectangular and equal-cost, arithmetic assignment wins" … "streamed publication requires a readiness-aware queue; materialized work permits either a grid or a non-readiness queue; choose per phase from measured cost variance". | Per-phase choice |
| MPK / Mirage (OSDI '26), [pdf](https://www.usenix.org/system/files/osdi26-cheng.pdf) | Mirage repo: Apache-2.0 | "a fully dynamic strategy based on persistent Grouped-GEMM can balance work across SMs, but introduces fine-grained synchronization overheads. MPK therefore uses a hybrid strategy … tasks refine their workload allocation dynamically and split work more evenly while avoiding the overheads of fully dynamic scheduling … this hybrid strategy consistently outperforms purely static partitioning across all batch sizes." | Hybrid: static structure plus runtime split from routing metadata |
| Hazy Megakernels, [blog](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles) | MIT | "We schedule each SM's instruction sequence ahead of time on the Python side, and notably we can reuse each schedule for hundreds of forward passes!" Dependencies go through global-memory counters. | Static per-SM queues plus counters |
| SonicMoE (Tri Dao blog), [link](https://tridao.me/blog/2026/sonicmoe-blackwell/) | sonic-moe repo: Apache-2.0 | "On Hopper, we often have a fixed, static linear pre-assignment of tiles to CTAs … zero synchronization overhead, but it is susceptible to workload imbalance … A dynamic persistent tile scheduler … requires a global semaphore counter in GMEM and atomic traffic. The advantage of dynamic persistent over static persistent is often not obvious or decisive." (Blackwell CLC removes the atomics; it is not available on sm_90.) | Static on Hopper |
| vLLM fused_moe, SGLang, TensorRT-LLM MoE | vLLM: Apache-2.0. TRT-LLM: Apache-2.0 (LICENSE file; the API says NOASSERTION because of mixed third-party code). SGLang: not checked. | NOT examined in source this turn (UNVERIFIABLE). The MonoMoE paper describes vLLM's decode path as token-major Triton grouped GEMM. | — |

## 2. Published gains (dynamic vs static)

| Source | Result (CLAIMED by source) | Caveat |
|---|---|---|
| Stream-K paper (Osama et al., PPoPP '23, [arXiv 2301.03598](https://arxiv.org/abs/2301.03598)) | On A100, over 32,824 shapes: average 1.23× (FP64) and 1.63× (FP16→32) vs data-parallel CUTLASS; peak 5.63× and 14.7×. | Dense GEMM on A100, not MoE decode. This is the wave-quantization case. |
| b12x | Static grid beat the queue on a regular phase: TP4 batch 1024, 1153 → 1134 µs. The queue won at TP2 batch 2048: 2802 vs 2959 µs. | Large batch, not decode T ≤ 256. |
| MPK | The hybrid "consistently outperforms purely static" (Fig. 10). | No number in the quoted text. |
| SonicMoE | Dynamic is "often not obvious or decisive" on Hopper. | — |
| Small-T Hopper MoE decode, dynamic vs static | **None found.** | — |

## 3. Pitfalls with quotes, and what they mean for us

| Pitfall | Source | What it means for us |
|---|---|---|
| **Atomic latency and contention** | FA3 hides the claim latency by making it one unit ahead (`prefetch_next_work`). Only one thread per CTA does the atomic. | With ≈132–256 CTAs and units of several µs, the claim count is small. The risk is the latency on the critical path, not contention (ESTIMATED). So prefetch the ticket. |
| **Determinism** | CUTLASS `ReductionMode`: "Turnstile accumulation ensures deterministic numeric behavior" vs Nondeterministic, where "floating-point rounding error will depend on the order of accumulation". MonoMoE accumulates with `atomicAdd` and is therefore nondeterministic. | If a stolen unit owns whole output columns (no K-split), moving it between CTAs does **not** change the summation order, so the result stays deterministic. Only K-split stealing needs a turnstile or a fixed-order combine. |
| **Semaphore reset under CUDA graphs** | FA3 resets in-graph: `flash_prepare_scheduler.cu:77` `if (threadIdx.x == 0 && tile_count_semaphore) { *tile_count_semaphore = 0; }`. The combine kernel resets `semaphore_to_reset` from its last block (`flash_fwd_combine_kernel.h:439-441`). | With PDL, the reset must be ordered before the next replay's first claim. Do it in a later kernel of the same graph, or let the last-finishing CTA do it after a done-counter. |
| **Co-residency and cooperative launch** | MonoMoE: one CTA per SM via launch bounds plus a host occupancy check. It is not cooperative and stays graph-capturable. | Spin-waiting on readiness flags deadlocks if the producers are not resident. Keep grid ≤ resident capacity, and check it as MonoMoE does. |
| **L2 locality is lost with free stealing** | FA3 schedules within L2 "sections". | For MoE, steal within the same expert first, so expert weights already in L2 are reused (ESTIMATED). |

## 4. Two concrete ideas for Kimi's lane (ESTIMATED applicability, not measured)
1. **LPT ticket tail (FA3 pattern; BSD-3 code may be reused with attribution).**
   - Keep the static WGS assignment for most of the work.
   - Put only the last ~10–20 % of phase-A units, cut finer, into a global queue sorted largest-first by the cost model.
   - CTAs claim with `atomicAdd` made one unit ahead.
   - Reset in-graph.
   - Expected effect: cut the phase-A spread (7–17.6 µs MEASURED by Kimi) toward one tail-unit time. The size is UNVERIFIABLE until measured.
2. **Readiness-flag phase B (MonoMoE / b12x idea; FlashInfer and b12x code are Apache-2.0).**
   - Replace the phase-A→B barrier with per-256-column `doneAs` flags.
   - A CTA that finishes phase A early claims a phase-B unit whose flags are set; otherwise it takes the next ticket.
   - This needs guaranteed residency, which we already have via the cooperative/persistent grid.
   - It overlaps the phase-A tail with phase-B work, so the gain is bounded by min(phase-A spread, phase-B work available early).
