# Proxy-fence evidence review (beam, 2026-10-28)

Read-only web research for team NotPellew (CUDA kernels on H100/H200, sm_90a). Decides whether the 0.3-5% proxy fences can be removed. Sources: PTX ISA 9.4, CUDA Programming Guide (async copies / TMA), CUTLASS `sm90_pipeline.hpp`, FlashAttention-3, ThunderKittens, DeepGEMM, NVIDIA developer forums.

## Verdict table

| # | Scenario | Verdict |
|---|---|---|
| Q1 | Threads read a shared-memory stage with **generic** loads (`ld.shared`/`ldmatrix`), then `mbarrier.arrive` ("empty"); producer waits and TMA-refills (`cp.async.bulk`, async proxy) the same stage. | **REQUIRED** (consumer side, before the arrive). |
| Q2 | Kernel writes global memory with generic stores, publishes via release/acquire flag; **another CTA of the same kernel** TMA-loads (`cp.async.bulk` global→shared) that data. | **REQUIRED on the writer side only**; reader side **NOT REQUIRED**. |
| Q3 | Kernel A writes global with generic stores; Kernel B (next in stream, or PDL-dependent after `griddepcontrol.wait`) TMA-loads it. | **NOT REQUIRED** (kernel completion / `griddepcontrol.wait` suffice). |
| Q4 | If the reader is **`wgmma`** (async proxy) instead of `ld.shared` (generic), does Q1 change? | **NOT REQUIRED** (changes from REQUIRED), assuming `wgmma.wait_group` precedes the empty arrive. |

---

## Q1 — WAR: generic smem reads → empty arrive → TMA refill

**Verdict: REQUIRED.**

PTX ISA §8.6 (Proxies) states the core rule:

> "A memory proxy, or a proxy is an abstract label applied to a method of memory access. When two memory operations use distinct methods of memory access, they are said to be different proxies. **A proxy fence is required to synchronize memory operations across different proxies.**"

PTX ISA §9.7.10.28.2 (Async Proxy) identifies the proxies involved:

> "The `cp{.reduce}.async.bulk` operations are performed in the asynchronous proxy (or async proxy). Accessing the same memory location across multiple proxies needs a cross-proxy fence. For the async proxy, `fence.proxy.async` should be used to synchronize memory between generic proxy and the async proxy."

Ordinary `ld.shared`/`ldmatrix` are generic-proxy accesses (§8.6: "Unless otherwise specified, memory operations ... use generic method of memory access, i.e. a generic proxy"). `cp.async.bulk` is async-proxy. `mbarrier.arrive.release`/`mbarrier.try_wait.acquire` establish causality between threads, but per §8.6/§8.9.5 that causality orders generic-proxy accesses among themselves and async-proxy accesses among themselves; it does **not** bridge generic reads to async writes. The fence must be executed by the reading thread before the arrive so its prior generic reads are ordered with the producer's later async write through the handshake.

PTX ISA §9.7.15.4 (fence) on composition (why a thread-local fence is enough to compose with the mbarrier handshake):

> "Bi-directional proxy fences do not directly synchronize with other fences in the sense that fences with `.release` or `.acquire` semantics do. Instead, bi-directional proxy fences take effect within a single thread and therefore do not have a `.scope` qualifier. Their cross-proxy synchronizing effect composes with other forms of synchronization according to the rules of the Memory Consistency Model."

**What production code does:**

- **CUTLASS `PipelineTmaAsync::consumer_release`** does **not** fence. From `include/cutlass/pipeline/sm90_pipeline.hpp`:

  ```cpp
  CUTLASS_DEVICE
  void consumer_release(uint32_t stage, uint32_t skip = false) {
      detail::pipeline_check_is_consumer(params_.role);
      empty_barrier_ptr_[stage].arrive(dst_blockid_, is_signaling_thread_ & (!skip));
      ...
  }
  ```

  URL: https://raw.githubusercontent.com/NVIDIA/cutlass/main/include/cutlass/pipeline/sm90_pipeline.hpp

  CUTLASS pipelines assume the consumer reads the stage through the **async** proxy (wgmma/TMA), so no generic→async fence is needed. Its fence is used only where generic writes precede async reads, e.g. the TMA epilogue (`sm90_epilogue_tma_warpspecialized.hpp`): `cutlass::arch::fence_view_async_shared(); // ensure smem writes are visible to TMA`. URL: https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/epilogue/collective/sm90_epilogue_array_tma_warpspecialized.hpp

- **FlashAttention-3** (Hopper): no generic-read-then-TMA-refill WAR path; its consumer reads K/V via wgmma (async proxy) of TMA-filled smem (async proxy). It does fence on the complementary RAW path, e.g. AppendKV: `asm volatile ("fence.proxy.async.global;");` with comment "We need this sync so that the gmem write from the consumers is visible to the producer that might do TMA read after that." URL: https://github.com/Dao-AILab/flash-attention/blob/main/hopper/flash_fwd_kernel_sm90.h (line 399).

- **ThunderKittens**: fences before TMA store (`fence.proxy.async.shared::cta` before `cp.async.bulk.global.shared::cta`), i.e. generic→async RAW, in `include/ops/thread/util/tma.cuh`. No generic-read→empty-arrive WAR fence found; its attention path consumes TMA-loaded tiles via wgmma. URL: https://github.com/HazyResearch/ThunderKittens/blob/main/include/ops/thread/util/tma.cuh

- **DeepGEMM**: no `fence.proxy.async` at all in sm90 code; uses `fence_view_async_shared` only on sm100. Its sm90 GEMM uses TMA + wgmma (async proxy) throughout. URL: https://github.com/deepseek-ai/DeepGEMM

- **NVIDIA developer forum** (mcarilli2, Jan 2026) asks exactly this WAR question and notes there is no documented implicit fence for generic reads → async writes; the only implicit fence is the reverse direction (async→generic on completion). Thread: https://forums.developer.nvidia.com/t/why-arent-there-explicit-async-proxy-generic-proxy-fences-in-the-cuda-guide-tma-prefetching-example/357574

---

## Q2 — RAW global: generic stores → flag → TMA global→shared (other CTA)

**Verdict: REQUIRED on the writer side only; NOT REQUIRED on the reader side.**

PTX ISA §9.7.10.28.2: completion of `cp.async.bulk` gives an implicit generic-async fence **async→generic** only. The reverse (generic writes → async reads) is not implicit anywhere. PTX ISA §8.8 (Release/Acquire Patterns) lists a release pattern as "a release or acquire-release memory fence followed by a strong write on M in program order" and an acquire pattern as observing completion then `fence.acquire`. But proxy fences are needed to bridge proxies: a generic-store release followed by an async-proxy TMA read in another thread is not ordered unless a `fence.proxy.async.global` sits on the writer side before publication, so the generic writes become visible to the async proxy.

The CUDA Programming Guide TMA 1-D example demonstrates the required writer-side fence (generic smem writes → TMA read):

> "5. Use a proxy fence to ensure shared memory writes (generic proxy) become visible to the subsequent bulk-asynchronous copy (async proxy)."

with code:

```cpp
ptx::fence_proxy_async(ptx::space_shared);
__syncthreads();
```

and note:

> "This orders the writes to shared memory before subsequent reads from bulk-asynchronous copy operations, which read through the async proxy."

URL: https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html (§4.12.2.1)

For the **global** (cross-CTA) version, FlashAttention-3's AppendKV path is the production confirmation, fencing on the writer (consumer) side before the producer TMA-reads:

```cpp
// We need this sync so that the gmem write from the consumers is visible to the producer
// that might do TMA read after that.
asm volatile ("fence.proxy.async.global;");
```

URL: https://github.com/Dao-AILab/flash-attention/blob/main/hopper/flash_fwd_kernel_sm90.h

**Reader side:** not required for the TMA load itself. The load is an async-proxy operation; once its completion is observed (barrier wait), the implicit async→generic fence makes the data visible to later generic reads. A reader-side `fence.proxy.async` is only needed if the reader thread later does **generic writes** to the same buffer before another async read (the reverse WAR), not for consuming the TMA-loaded data.

---

## Q3 — Across kernels: Kernel A generic writes; Kernel B / PDL TMA-loads

**Verdict: NOT REQUIRED.**

PTX ISA §9.7.15.14 (`griddepcontrol`):

> "`.wait` modifier causes the executing thread to wait until all prerequisite grids in flight have completed and **all the memory operations from the prerequisite grids are performed and made visible to the current grid**."

That wording covers all memory operations (across proxies) of the prerequisite grid, so a PDL-dependent kernel after `griddepcontrol.wait` needs no proxy fence for Kernel A's generic writes.

For the plain "next kernel in the stream" case, kernel completion establishes the same global visibility: all of Kernel A's writes (generic proxy included) are performed and visible at global scope before Kernel B begins, so Kernel B's async-proxy TMA reads see them without a proxy fence. PTX's proxy-fence machinery is a within-kernel (single-program) construct for composing proxies with synchronization; cross-kernel ordering is provided by kernel completion / stream ordering / `griddepcontrol.wait`.

No production code surveyed (CUTLASS, FA3, ThunderKittens, DeepGEMM) inserts `fence.proxy.async` across kernel boundaries.

---

## Q4 — If the reader is `wgmma` (async proxy) instead of `ld.shared`

**Verdict: NOT REQUIRED (Q1's answer changes).**

PTX ISA §9.7.17.4 (wgmma Async Proxy):

> "The `wgmma.mma_async` operations are performed in the asynchronous proxy (or async proxy). ... The completion of a `wgmma.mma_async` operation is followed by an implicit generic-async proxy fence. So the result of the asynchronous operation is made visible to the generic proxy as soon as its completion is observed."

When the consumer reads the stage through `wgmma.mma_async` (async proxy) and the producer refills it with TMA (async proxy), both accesses use the **same** proxy, so §8.6's cross-proxy fence requirement does not apply. Ordering is provided by `wgmma.wait_group` (completion of the read) before the consumer's empty-barrier arrive; the implicit fence is only relevant if generic code later reads the accumulator/result. CUTLASS's `PipelineTmaAsync` assumes exactly this: `consumer_release` is a bare `empty_barrier.arrive(...)` with no fence, because the consumer is expected to have waited on its wgmma group before releasing the stage.

Caveat: this removes the *proxy* fence only. The consumer must still call `wgmma.wait_group` (and `wgmma.fence` where required by the PTX wgmma register contract) before the empty arrive, otherwise the stage can be overwritten while reads are in flight. CUTLASS issue #3721 (open) is the cautionary example for the opposite direction (generic `cp.async` writes → wgmma reads), which *does* require a fence because the proxies differ.

---

## Bottom line

- Keep fences where generic-proxy code reads a stage that is TMA-refilled (Q1) — these are **REQUIRED** by the PTX proxy model, even though hardware currently appears to tolerate their absence.
- Keep the writer-side fence for generic global writes consumed by TMA (Q2) — production (FA3 AppendKV) confirms it.
- Fences are **not** needed across kernels (Q3) or when the reader is `wgmma` (Q4); those can be dropped where they only fence async-proxy↔async-proxy or cross-kernel edges.

Sources: PTX ISA 9.4 (§8.6, §8.8, §9.7.10.28.2, §9.7.15.4, §9.7.15.14, §9.7.17.4); CUDA Programming Guide §4.12.2.1; CUTLASS `include/cutlass/pipeline/sm90_pipeline.hpp` and `include/cutlass/epilogue/collective/sm90_epilogue_array_tma_warpspecialized.hpp`; FlashAttention-3 `hopper/flash_fwd_kernel_sm90.h`; ThunderKittens `include/ops/thread/util/tma.cuh`; DeepGEMM `deep_gemm/` (sm90); NVIDIA developer forums threads 357574 and 316226.