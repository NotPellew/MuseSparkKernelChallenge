# Why v2c reports +12.3 GB of weight memory (and loses 36 % of its KV cache)

Written 2026-11-13 00:01 UTC (`date -u`) by a research sub-agent (Opus 5.5) for T3. Research only: nothing built,
no packet or patch changed, git read-only, no VM, no okc, no GPU work. The 297e54fd source came from my own depth-1 fetch
in dev-job session `20261112T235111-memory-gap-v2c-research-0e7570ed1688` (now finished). The judge image
`lmsysorg/sglang@sha256:f832b5c3...` is **not** on this machine (`docker image inspect` says "No such image"), so I
did not read the image's env or its PyTorch version; nothing was pulled.

Labels: **MEASURED** = a number from a file, with its path. **SOURCE-READ** = code I read, as file:line.
**CLAIMED** = inference, with its basis. Stock paths are under `python/sglang/` at 297e54fd. `P:n` = line n of
`serving/m0e_v2c_20261111/patch.diff` (md5 75f5bab8, MEASURED).

## Summary

- **SGLang's "weight" number is not a tensor count.** It is the drop in device-wide free memory
  (`cudaMemGetInfo`, read after `torch.cuda.empty_cache()`) across the whole `load_model` call, post-load hooks included.
  Memory that PyTorch keeps cached but cannot give back counts as weight, and KV sizing never sees it as free.
- **Most likely cause (H1): our bank sizes do not fit the segments that the freed checkpoint tensors leave behind.**
  - Each layer's down bank (280 MiB) can only fit into the previous layer's freed 512 MiB `gate_up_proj` segment.
    PyTorch splits that segment, and the 232 MiB remainder can never be released while the bank lives in it.
  - Predicted: 60 × 232 MiB = 13.59 GiB of stranded memory.
  - Observed gap: +12.31 GiB measured vs −1.25 GiB expected from tensor bytes = 13.56 GiB.
- **The judge's own numbers rule out a live-tensor leak.** "Weight" grew 12.31 GiB, but KV shrank only 9.13 GiB.
  About 2.8 GiB of the "weight" growth was reused by later allocations, and live tensors cannot be reused.
- **The smaller KV pool explains the c=16 TTFT exclusion.** 16 conversations of 74-86K tokens need 1.28-1.37M tokens
  of device KV. That fits stock's 1.89M tokens but not our 1.20M, so prefixes cycle out under LRU at c=16 and not at c=4.
- **Fix (host-only; kernel and bank bytes unchanged):**
  - call `torch.cuda.empty_cache()`, then allocate both banks at their exact sizes before any temporaries;
  - optionally also call `empty_cache()` after the checkpoint tensors are freed.
  - Predicted: reported weight about 68.6 GiB (stock − 1.25), KV about stock + 1.6 GiB. GPU use stays pinned at
    mem-fraction 0.85, so the +2 GB rule is not touched. Lossless is not touched either.

## Q1. How 297e54fd measures weight memory and sizes the KV pool

| step | what it does | where (SOURCE-READ) |
|---|---|---|
| free memory | `get_available_gpu_memory(..., empty_cache=True)` calls `torch.cuda.empty_cache()` and then `torch.cuda.mem_get_info(gpu_id)`: device-wide free bytes / 2^30 | `srt/utils/common.py:427-456` |
| weight | `before = get_available_gpu_memory()` at the start of `load_model`, `after = ...` at its end, `weight_load_mem_usage = before - after` | `srt/model_executor/model_runner.py:1272, 1364-1365` |
| what the window covers | `load_model_with_memory_saver` (model init on device, `load_weights`, then every module's `process_weights_after_loading`), `post_load_model`, `maybe_precompile_model_kernels_after_loading`, `install_monokernel_forward`, `load_kv_cache_scales` | `model_runner.py:1310-1362` |
| reported field | `internal_states[0].memory_usage.weight = model_runner.weight_load_mem_usage` (rounded) | `srt/managers/scheduler_components/internal_state.py:80`, `memory_usage.py:30` |
| loader order | model parameters are created on the GPU (`with target_device:`); all weights are loaded; then `postprocess_weights` runs each module's `process_weights_after_loading` in model order. There is no `empty_cache` between modules (only after online NVFP4 quantization) | `srt/model_loader/loader.py:1013-1023, 1079-1089`; `empty_cache` only at `1064-1066` |
| pre-load baseline | `pre_model_load_memory` = the minimum free memory over all ranks before load | `srt/distributed/bootstrap.py:193-219` |
| KV budget (post-capture) | `free_gb` = free memory after `empty_cache`, minimum over ranks; `headroom = pre_model_load_memory × (1 − 0.85)`; `budget = free − headroom − mm_reservation + already-backed pool bytes` | `srt/model_executor/model_runner_components/kv_pool_runtime.py:66-77, 142-147` |
| startup_available | read later with `empty_cache=False` | `srt/managers/scheduler.py:1264-1266` |

**Consequence (CLAIMED from the rows above):**
- A block that is free inside PyTorch's cache, in a segment that still holds one live tensor, counts as used both in
  `weight` and in KV sizing.
- Total GPU use is still pinned at 0.85 of the pre-load free memory. That is why the judge reports
  `over_stock_gb = 0` while `startup_available` is equal on both arms: 20.717 vs 20.678 GiB (MEASURED,
  `serving/m0e_v2c_20261111/scored_run_8439879335a2402c_20261112T234649Z.json`, `result.launch_settings.derived`).
- SGLang prints "GB" but divides by 2^30, so every figure in this report is GiB.

**PyTorch caching allocator rules (SOURCE-READ, PyTorch v2.9.0 `c10/cuda/CUDACachingAllocator.cpp`; the image's
PyTorch version is not checked):**
- **Segment size:** a request of 10 MiB or more gets its own segment, rounded up to 2 MiB (`get_allocation_size`,
  :2947-2955).
- **Best fit:** a free block is found with `lower_bound` on a set ordered by size, so the smallest free block that is
  large enough wins (:2966, comparator :817-822).
- **Splitting:** the block is split when more than 1 MiB would remain (`should_split`, :2937-2945; `max_split_size`
  defaults to unlimited).
- **Release:** `empty_cache` releases only unsplit blocks, that is whole free segments (`release_blocks`,
  `!block->prev && !block->next`, :3440-3451).
- **Docs:**
  - [PyTorch CUDA notes](https://docs.pytorch.org/docs/2.15/notes/cuda.html): empty_cache does not free "the occupied
    GPU memory by tensors".
  - Same page: expandable_segments exists to avoid "slivers of unusable memory".
  - [Allocator devlog](https://docs.pytorch.org/devlogs/eager/2026-06-01-cuda-caching-allocator/): "the front portion
    serves the allocation, the back portion becomes a new free block"; blocks in different segments "can never merge".

## Q3. What the patch frees and what it keeps

| item | what happens | where |
|---|---|---|
| checkpoint ("native") tensors | freed after admission with `del layer._parameters[native]` for all 6 aliases; the fast path never sets the Marlin aliases (`w13_weight`, …), so no second reference exists | SOURCE-READ P:2943-2947 |
| banks | the layer owns them as non-persistent buffers (no copy) | SOURCE-READ P:237-249 |
| bank allocation | `_fill_bank` packs expert 0 first (temporaries), then `torch.empty(per × 32)`; gate/up bank first, then down | SOURCE-READ P:2116-2131, P:2133-2143 |
| scratch | one set per device in the module-level `_SHARED`, allocated lazily during the first layer's self-test | SOURCE-READ P:2312-2343 |
| self-test, mixed check, admission bookkeeping | module state holds strings and counters only (`_MIXED`, `_LEDGER`, `_GIVE_UP`) and compiled modules (`_EXTS`, `_LOADED`); the FP64 references are locals | SOURCE-READ P:84-90, admission and selftest bodies |
| rejected layer | banks are locals of `_prepare` and are dropped; the stock Marlin path takes the natives | SOURCE-READ P:144-235 |
| update refusal | `_derived_weight_cache_error` is a string attribute | SOURCE-READ P:2930-2934 |
| `empty_cache` | **not called anywhere in the patch** (`grep -c empty_cache patch.diff` = 0); SGLang does not call it between modules either | MEASURED / SOURCE-READ |
| per-layer live leak | stage 3 left 0.185 GiB allocated after each item (`allocated_end` 198,240,256 B; per-item `empty_cache` in the harness), which is about the 157 MiB scratch plus harness inputs; no per-layer live leak of the size needed (231 MiB/layer) | MEASURED `h200/results/m0e_20261111T232344Z/raw_results/20_part_b/run/items/*.json`; harness `serving/m0e_v2c_20261111/box/m0e_probe.py:166-180, 469` |

**Sizes per rank and layer (computed from SOURCE-READ shapes: 32 local experts, h = i = 4096):**

| tensor | stock (native, and the Marlin repack, same size) | v2c SC6 bank | v2c non-SC6 bank |
|---|---|---|---|
| gate/up | codes 512 MiB + scales 64 MiB, two segments | `wa` = 560 MiB, one segment | 576 MiB |
| down | codes 256 MiB + scales 32 MiB, two segments | `wb` = 280 MiB | 288 MiB |
| total | 864 MiB (905,969,664 B) | 840 MiB (880,803,840 B) | 864 MiB |

- **Stock (SOURCE-READ):** the Marlin repack produces tensors of exactly the native sizes
  (`srt/layers/quantization/marlin_utils_fp4.py:528-576`). So each layer's outputs refill the previous layer's freed
  512/256/64/32 MiB segments with nothing left over.
- **v2c:** each bank is bigger than any single freed segment of its own kind. The checkpoint stores codes and scales
  separately; a bank holds both.
- **v2c temporaries (SOURCE-READ):**
  - self-test reference: 256 MiB (gate/up) and 128 MiB (down) FP64 dequant blocks per expert (P:2799-2804, `_reference`);
  - scale checks: 64/32 MiB bool temporaries (P:1950-1965).

## Q2. Known upstream cases

- **[sglang PR #24854](https://github.com/sgl-project/sglang/pull/24854)** (merged 2026-05-10):
  - post-update weight processing "creates transient CUDA allocations that fragment PyTorch's block cache", growing
    reserved memory until OOM;
  - the fix calls `torch.cuda.empty_cache()` while the engine is paused.
  - This is the same problem class as ours, on the RL weight-update path.
- **[sglang PR #25190](https://github.com/sgl-project/sglang/pull/25190)** (merged 2026-05-13):
  - NVFP4 `process_weights_after_loading` keeps memory down by writing derived bytes "into the source's storage in place"
    when shapes match;
  - otherwise it falls back to allocating a separate Parameter;
  - it cites about 15 GiB per rank for Kimi-K2.5 NVFP4 (CLAIMED by the PR).
  - In-place aliasing does not fit us directly: our banks are bigger than the native tensors.
- **Same file, 297e54fd:** the stock loader already calls `torch.cuda.empty_cache()` after online NVFP4 weight loading
  (`loader.py:1064-1066`, SOURCE-READ). That is in-tree precedent for `empty_cache` after a memory-reshaping load step.
- **[sglang PR #19188](https://github.com/sgl-project/sglang/pull/19188)** (closed) proposed removing the implicit
  `empty_cache` in `get_available_gpu_memory` during distributed weight updates (stragglers). That counts against
  `empty_cache` on hot paths, not at startup.
- **vLLM:** my searches found no issue or PR specific to Marlin repack and KV shrinkage (thin result; not a negative
  finding).
- **PyTorch:** `max_split_size_mb` "can reduce fragmentation" but is "a last resort"; `expandable_segments` addresses
  "slivers of unusable memory" ([CUDA notes](https://docs.pytorch.org/docs/2.15/notes/cuda.html)).

## Q4. Does the smaller KV pool explain the c=16 later-turn TTFT?

**Probably yes (CLAIMED, arithmetic on MEASURED inputs).**

- **Workload** (scored-run JSON `result.shape`, MEASURED): first turn 74,160 tokens, +753 new and 220 output tokens per
  turn, 13 turns.
  - A conversation holds 74K tokens at turn 1 and 85.8K at turn 13, about 80K on average.
- **Device KV needed to keep every active conversation resident:**

  | load | tokens needed | stock fits (1,889,034) | v2c fits (1,200,288) |
  |---|---|---|---|
  | c=4 | 0.32-0.34M | yes | yes |
  | c=16 | 1.28-1.37M | yes | **no** |
  | c=32 | 2.56-2.75M | no | no |

  The SWA pool shrank the same way: 960,230 vs 1,511,227 tokens. All capacities are MEASURED, JSON `derived`.
- **Later-turn TTFT p90** (JSON `result.rungs`, MEASURED):

  | load | v2c | stock |
  |---|---|---|
  | c=1 | 0.20 s | — |
  | c=4 | 0.221 s | — |
  | c=16 | **1.144 s** | 0.17 s (limit 0.34 s) |
  | c=32 | 4.999 s | at least 2.5 s (CLAIMED: c=32 was not excluded under the 2× rule) |

  The step appears exactly where v2c's pool stops covering the working set. At c=32 both arms are over capacity.
- **Mechanism (CLAIMED):**
  - The judge's later turns come back in a cycle, so the LRU radix cache (`radix_eviction_policy 'lru'`, startup log)
    tends to evict exactly the prefix that is needed next.
  - With `--enable-hierarchical-cache`, evicted prefixes live in the host pool: 11.8M tokens / 48.48 GB per rank
    (startup log line 171, MEASURED). A later turn then waits on a host-to-device load-back, plus queueing behind other
    loads and evictions, instead of hitting device memory.
  - A full re-prefill would cost seconds: the first turn at c=1 has p90 8.8 s. The observed 1.14 s therefore looks
    like load-back plus queueing, not re-prefill. This is not separated by any measurement.
- **Docs:** [HiCache design](https://docs.sglang.io/advanced_features/hicache_design.html) and
  [best practices](https://docs.sglang.ai/advanced_features/hicache_best_practices.html) describe the GPU, host and
  storage tiers and the write and prefetch policies. They give no TTFT numbers for thrashing.
- **Confirm-check (no box):** none exact. On a future run, compare the cache-hit and HiCache load-back counters
  (`--enable-cache-report` is on) at c=16 against stock.

## Q5. Ranked hypotheses for the +12.31 GiB

Data (MEASURED, JSON `derived`):
- weight 82.16 vs 69.85, so Δ = +12.31;
- kvcache 28.51 vs 37.64, so Δ = −9.13;
- graph memory: prefill + target_verify + draft_decode + decode = 16.06 vs 16.46, so Δ = −0.40.

Expected from tensor bytes (audits, CLAIMED from source): −1.41 GiB (SC6 on 60 layers) + 0.153 GiB scratch =
**−1.25 GiB**. So **13.56 GiB is unexplained**, or 231.4 MiB per MoE layer (60 layers: CLAIMED, `dev/kb/serving.md:145`
via the Opus audit).

**Fingerprint for H1 vs H3 (CLAIMED, MEASURED inputs):**
- If the extra 12.31 GiB were live tensors, KV would have shrunk by about 12.31 − 0.40 = 11.9 GiB. It shrank by
  9.13 GiB.
- So about 2.8 GiB of the "weight" was free space that later default-pool allocations reused: the draft model's
  weights and runtime buffers load after the target in the same process.
- Live tensors cannot be reused that way; cached free blocks can.

| # | hypothesis | evidence | cheapest confirm or reject | smallest host-only fix |
|---|---|---|---|---|
| **H1** | **Bank sizes strand allocator segments.** Each layer's `wb` (280 MiB) best-fits into the previous layer's freed 512 MiB `gate_up_proj` segment (the freed 256 MiB down segment is too small); the split leaves a 232 MiB hole that `empty_cache` can never release. `wa` (560 MiB) is bigger than every freed segment, so it gets a new exact segment | **Quantitative fit:** 60 × (512 − 280) MiB = 13.59 GiB predicted vs 13.56 GiB gap (predicted weight 69.85 − 1.25 + 13.59 = 82.19 vs 82.16 measured); fingerprint above; allocator rules SOURCE-READ; stock's same-size repack avoids it | **(a) Local GPU, about 5 min, no kernel** (sm_120 is fine via `dev/gpurun`): replay the allocation sequence at ½ scale (every size stays above 10 MiB, so the same rules apply) for 6 layers: natives created up front, then per layer scale-check temporaries, `wa`, `wb`, FP64 temporaries, free the natives. After `empty_cache`, read `mem_get_info` and `memory_stats()["inactive_split_bytes.all.current"]` and `memory_snapshot()` segments with allocated < total. Expect about 116 MiB stranded per layer without the fix and about 0 with it. `packing.build_banks` and `verify_banks` are plain torch and can run unmodified on synthetic natives. **(b) Next approved H200 job:** log the same three stats after load | `torch.cuda.empty_cache()` then preallocate `wa` and `wb` at exact sizes (same `per` formula as `verify_banks`) **before** any temporary, and fill them in place; optionally `empty_cache()` after `del layer._parameters[native]` (P:2946). Kernel and bank bytes unchanged |
| H2 | Same family, smaller terms: the scratch (157 MiB, first layer) or a bank splits a self-test or verify temporary's segment; non-SC6 layers strand 224 MiB instead of 232 | plausible from the code; size-dependent; cannot be pinned without the run's per-rank "N fast, M stock, SC6" line (cut from the judge's shortened startup log) | the same replay, with the scratch allocated at its real point | the same fix, plus `runner.shared_state(dev)` right after the first `empty_cache` |
| H3 | A live-reference leak (natives, FP64 references, closures, Marlin buffers kept) | **rejected (CLAIMED):** the code read shows no surviving reference; no tensor is 231 MiB/layer; the stage-3 `allocated_end` (0.185 GiB) is about the scratch; the fingerprint contradicts it; a native leak would be 864 MiB/layer = 50 GiB | the replay's `memory_allocated()` delta; on the box `memory_allocated()` after load, patch vs stock (H1 predicts about −1.25 GiB) | none needed |
| H4 | Memory outside torch: the extension's cubin per build, or the build child's CUDA context (the child calls `torch.cuda.get_device_capability()` on its default GPU 0, P:572) | **rejected by size:** at most a few hundred MiB, once; the child exits before the measurement (`communicate`, P:595-606) | none needed | none |

### Recommended fix and risk

- **What:** in `packing.build_banks` (P:2133), first `torch.cuda.empty_cache()`, then allocate `wa` and `wb` with
  `torch.empty` at their exact sizes, then pack the experts into them.
  - This changes the `_fill_bank` signature (P:2116): it receives the bank instead of allocating it after `pack(0)`.
  - The `empty_cache` returns the previous layer's freed native segments to the driver. Each bank then gets a fresh,
    exact segment, and nothing can split a 512 MiB segment.
- **Optional:**
  - one `empty_cache()` after the natives are deleted in the quant hook (P:2946), so the last layer leaves no holes;
  - preallocate the scratch at the first layer.
- **Lossless and kernel bytes:** unchanged. The bank contents, `verify_banks`, the CUDA sources and the launch are all
  the same. The Stage-1 device proof should stay IDENTICAL (CLAIMED).
- **Rules:**
  - The judge's weight number should drop to about stock − 1.25 GiB, and KV should rise to about stock + 1.6 GiB
    (about 1.95-1.97M tokens; CLAIMED).
  - The memory is really returned to the driver, not hidden, so this follows the +2 GB rule's intent. `over_stock_gb`
    stays 0 because total use is pinned at 0.85.
- **Expected effect on the score (CLAIMED):** the c=16 working set fits again, so the later-turn TTFT should return near
  stock and the rung should count. c=32 also gains capacity parity with stock.
- **Risks:**
  - Any byte change restarts the staged check at stage 1 (team rule).
  - `empty_cache` synchronizes the device and calls `cudaFree` once per layer: CLAIMED to be well under a second per
    layer at load, against a 371 s startup now.
  - If the image sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (not checked; SGLang does not set it, and the
    stock launch env lists only two variables, `serving/organizer_snapshot_20261111T2106Z/serving_api.json`
    `launch.env`), H1's mechanism changes and the fix is a harmless no-op. Check the image env before relying on the
    prediction.
  - This is not proven until the replay or a box log shows the stranded bytes.
- **Rejected alternatives:**
  - a global `max_split_size_mb` or expandable segments: process-wide side effects, a launch env change, interaction
    with VMM paths;
  - a private `MemPool` for the banks: more code, interacts with graph pools;
  - in-place aliasing as in PR #25190: the banks are bigger than the natives.

## Not verified

- The judge image's PyTorch version and env: the image is not local.
- This run's fast/stock and SC6 layer counts: that log line is in the 798 lines the judge cut from the startup log.
- The real placement order in the server: other modules' post-load hooks (attention FP4 linears) run between MoE
  layers and could fill some holes. That would lower the prediction, not raise it.
- The c=16 mechanism: load-back vs re-prefill vs retraction is not separated.
- Stock's own weight number contains whatever stranding stock has; only the delta is analysed.
