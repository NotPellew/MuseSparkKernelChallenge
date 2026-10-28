# What to look for in NVIDIA's docs: the fence question

## The pattern in our code (one sentence)
Threads **read** a shared-memory buffer with ordinary loads (`ld.shared` / `ldmatrix`, the "generic proxy"), then tell the producer "done" by arriving on an mbarrier. The producer waits on that mbarrier and starts a **TMA copy** (`cp.async.bulk`, the "async proxy") that **overwrites** the same buffer.

**The question:** do the reading threads need `fence.proxy.async.shared::cta` before they arrive? This is a write-after-read hazard across two "proxies". It costs us 5.25 % on prefill, 2–3 % on the small MoE builds and ~0.26 % on decode.

## Background in 30 seconds
The GPU has several "proxies", i.e. paths into memory. Ordinary loads and stores use the **generic** proxy. TMA (`cp.async.bulk`) and `wgmma` use the **async** proxy. NVIDIA's memory model says the two paths are **not automatically ordered with each other**; `fence.proxy.async` is what orders them. Everyone agrees on the read-after-write case, where a generic write is followed by a TMA read of the same data: the fence is required there. The open question is the **read-then-overwrite** case.

## What to read, and what to look for

1. **PTX ISA §8.6 "Proxies"** — https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#proxies
   - Look for the sentence on when accesses via **different proxies** need a proxy fence. Does it say "accesses" in general (covering reads too), or only "writes"?
   - Any wording like "a generic-proxy read and a subsequent async-proxy write to the same location".

2. **PTX ISA, memory consistency model: the async proxy part** — https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#async-proxy (and the "Memory Consistency Model" chapter around it)
   - Look for an **implicit** fence: the models claim completion of an async operation gives an implicit async→generic fence, but never generic→async. Check whether that is what it says.
   - Look for whether an **mbarrier arrive/wait (release/acquire) pair** orders accesses *across* proxies, or only within one proxy. This is the crux: if mbarrier arrive/wait orders generic reads before the later async write, then **no fence is needed**.

3. **The `fence.proxy` instruction** — https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar
   - Look for the description of `fence.proxy.async` and its use cases. Is the **WAR** case (generic read → async write) listed, or only RAW (generic write → async read)?

4. **CUDA C++ Programming Guide: async thread / async proxy** — https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#async-thread-and-async-proxy
   - Look for the TMA examples. Where do they place `fence.proxy.async` (`cuda::device::experimental::fence_proxy_async_shared_cta()`)? Is it only after writing shared memory that TMA will **store** to global (RAW), or also after **reading** a buffer that TMA will refill (WAR)?

5. **NVIDIA's own code, which does NOT fence here**
   - `consumer_release` in https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/pipeline/sm90_pipeline.hpp: just an mbarrier arrive.
   - The mixed-input mainloop https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/gemm/collective/sm90_mma_tma_gmma_rs_warpspecialized_mixed_input.hpp: copies a stage shared→registers with ordinary loads (`copy_tensors_MK`), then `consumer_release`, with no fence.
   - If the spec clearly requires the fence, CUTLASS has a latent bug. If the spec says mbarrier ordering is enough, our fences are unnecessary.

## What answer settles it
- **Fence needed:** the spec says generic and async proxy accesses (reads included) to the same location need `fence.proxy.async` even when ordered by mbarrier arrive/wait. Then we keep everything as is.
- **Fence not needed:** the spec says mbarrier arrive/wait orders generic reads before subsequent async-proxy writes, or that the proxy rule applies only to writes. Then we can drop the consumer fences: about +5 % prefill, +1–3 % MoE small builds, +0.26 % decode.
- **Still unclear?** The fastest settler is an NVIDIA engineer's answer, e.g. on the NVIDIA Developer Forums under CUDA Programming and Performance. Quote the exact pattern from the top of this page and link the CUTLASS mixed-input file.

## Not the question (already agreed, no need to check)
- Reader is `wgmma` only (no ordinary loads): no fence needed; waiting for the wgmma to finish is enough.
- Generic **write** → TMA **read** in the same kernel: fence needed (we have it).
- Write in one kernel, TMA read in the next kernel (or after `griddepcontrol.wait`): no fence needed.
