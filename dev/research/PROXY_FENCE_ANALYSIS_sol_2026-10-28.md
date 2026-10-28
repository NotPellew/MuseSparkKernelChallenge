# Proxy-fence analysis for NotPellew — H200 / sm_90a

2026-10-28. Independent source and specification analysis. No okc, compilation, GPU execution, or new timing. Only this report was written in the repository. Performance and soak results below are supplied observations, not measurements performed for this analysis.

## Verdicts

“Required” below means the instruction/programming contract requires a generic↔async ordering mechanism. It does **not** mean the published formal model proves that every conservative fence currently present is individually necessary. In particular, the minimum placement of a fence across a thread handoff is underspecified; see the qualification below.

| Pattern | Verdict | Cheapest form I can defend from the inspected sources |
|---|---|---|
| **A. Generic shared reads → empty arrive → producer acquire → TMA overwrite** | **Required** cross-proxy ordering; **ambiguous** whether a representative-thread fence alone suffices under the published formal model. | Each actual generic reader fences after its last relevant reads, before the release that permits overwrite. Keep the existing all-reader arrivals. A fence can cover several already-read stages: it need not be repeated for each subsequent arrival. No fence is needed for a stage with no subsequent conflicting reuse. |
| **B. Generic global stores → device release/acquire counter → another CTA's TMA load** | **Required** cross-proxy ordering. **Ambiguous** which one-sided placement alone is sufficient/minimal. | Conservative K6 form: writers fence once per publication batch before their rendezvous/release; each TMA issuer fences after acquiring a newly published source region. Reuse that acquire/fence for subsequent loads of that unchanged region. The current reader fence need not repeat for every phase-A k-slice of one acquired job. |
| **C1. Kernel A stores → ordinary ordered kernel B → TMA** | **Not required** as an additional explicit data proxy fence. | Use the existing stream/event/graph dependency; zero extra data fences. An unordered kernel pair is outside this verdict. |
| **C2. Kernel A stores → correctly established PDL dependency → `griddepcontrol.wait` → B's TMA** | **Not required** by the documented wait contract; this is an instruction-contract conclusion, not a new axiomatic PDL proof. | The TMA-issuing thread waits before issuing dependent memory operations. Zero extra data fences. `launch_dependents` alone is insufficient. |
| **D. WGMMA shared reader → empty release → TMA overwrite** | **Not required** as an additional proxy fence for these operand bytes: both accesses use async proxy. | Commit/wait until all groups touching the released stage are complete, then the correct release/acquire handshake. Use the smallest sufficient wait depth, not necessarily `wait_group 0` on every stage. Generic code/scale reads in the same allocation still fall under A. |

**Prefill conclusion:** keep the generic-reader protection, but the default KPS=1 and KPS=2 `consumer_item` paths admit **one all-lane fence for each pair of stages**, with unchanged arrivals and WGMMA waits. This halves their fence executions without requiring the disputed lane-0 cumulative-fence interpretation. Default KPS=4 does not admit that exact substitution.

## Specification evidence and its boundary

Read live: NVIDIA PTX ISA **9.4**, not quoted from memory. Short exact excerpts, with the rest expressed as analysis:

| Applies to | Exact excerpt | Location |
|---|---|---|
| A/B, generic↔async transition | “A proxy fence is required” | [PTX §8.6, Proxies](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#proxies) |
| A/B, representative-thread limitation | “take effect within a single thread” | [PTX §9.7.15.4, membar/fence](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar) |
| C1, API exception | “proxy-preserved base causality order” | [PTX §8.9.4, API synchronization](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#memory-synchronization) |
| C2, PDL wait | “all the memory operations” | [PTX §9.7.15.14, griddepcontrol](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-griddepcontrol) |
| D, WGMMA access method | “asynchronous proxy” | [PTX §9.7.17.4](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-async-proxy) |

Compact rule digest: bulk copies and WGMMA use async proxy. Observing their documented completion supplies an implicit generic/async fence for the completed operation. An ordinary release/acquire mbarrier orders participating threads; it does not expressly supply the reverse generic→async bridge for later unrelated bulk copies. API synchronization preserves proxy ordering, with a tensormap exception. PDL wait completes prerequisite grids and makes their memory operations visible to the dependent grid. The `.shared::cta` suffix selects storage; it does not make a bidirectional proxy fence a CTA-wide rendezvous. [PTX bulk completion](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#async-proxy), [mbarrier waits](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-test-wait-try-wait).

**Formal-model qualification.** [§8.9.5](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#causality-order) separates base causality from proxy-preserved causality. Its enumerated conditions cover generic same-address endpoints, same-proxy same-CTA endpoints, and alias fencing. I cannot derive a general rule allowing a fence in one thread to import every other thread's generic accesses merely because they precede a barrier. Conversely, reading those conditions as an exhaustive ban on ordinary cross-thread proxy-fence publication would undermine NVIDIA's own examples. The instruction description promises composition with synchronization but does not finish that formal derivation.

Consequently, **“a proxy fence is required” is well-supported; “the spec requires exactly 256 reader fences and rejects every equivalent placement” is stronger than the evidence.** The conservative reader-local form matches NVIDIA's documented per-writer publication strategy. The optimization below changes neither the threads that fence nor their cross-thread synchronization, so it does not depend on resolving that gap.

Independent supporting guidance: [CUDA Programming Guide §3.2.2.3.1](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html#async-thread-and-async-proxy) distinguishes generic-proxy asynchronous copies from async-proxy operations and includes prior **loads** as well as stores in the latter's ordering concern. Thus a WAR cannot be dismissed solely because the generic access is a read.

## A. Shared-memory WAR

For reader lane `i`, the intended chain is:

```text
LDS_i(old slot) → reader-local proxy fence → arrive.release_i(empty)
                                            ↓ matching phase
                                 producer wait.acquire(empty) → bulk overwrite
```

The initial TMA-full completion/wait protects the **earlier fill → read** direction. It cannot protect a generic read which has not yet happened against the **next refill**. Likewise, a WGMMA wait protects that WGMMA's operands; it does not retroactively turn the separate code/scale LDS addresses into async-proxy reads.

For this ring every consumer lane reads packed codes, even if several lanes share scale values. Predicating the fence on lane 0 would leave other lanes' code reads without their local bridge. Warp lockstep and the absence of observed failures are implementation evidence, not an alternative contract.

The proposed `__syncwarp(); if (lane == 0) fence();` has two separate problems as a claimed cheap, proven replacement:

1. It needs the disputed cross-thread cumulative import into lane 0. The inspected sources do not establish it as a general rule for arbitrary LDS→TMA handoffs.
2. If every lane still arrives, other lanes can arrive before lane 0 fences. Lane 0's own later arrival prevents barrier completion, so there is no simple barrier-count race, but that fact alone does not establish the missing proxy relation. If arrival changes to lane 0 only, expected counts must change from 256 to 8, and the warp rendezvous must cover every reader.

All-lane fencing is one dynamically issued instruction per converged warp, not 32 separately issued warp instructions. Lane-0 predication is therefore not a credible 32× fence-cost reduction. Adding `__syncwarp` can cost more; the existing comment at prefill:979 reports about 17% of its MoE span for an earlier syncwarp experiment. That comment is not a measurement of the combined replacement.

**Producer-only fence after empty acquire:** this is an attractive eight-consumer-warps→one-issuer reduction, and prefill already has a disabled `slot_proxy_fence()` hook. I classify its sufficiency as **ambiguous**, not proven wrong on H200. Do not call it a spec-proven replacement based only on the barrier's cumulative generic ordering. The same qualification applies to the bare mbarrier-only proposal.

There is a relevant NVIDIA precedent: [TransformerEngine PR #2695](https://github.com/NVIDIA/TransformerEngine/pull/2695), merged February 2026, moved an async shared proxy fence after generic shared computation and synchronization, before the next TMA iteration. I also read commit `75cc8caf789493cda0bc1f0817bf4ddb4727a88a` directly. This supports treating the WAR seriously; it does not prove an elected-thread minimum for our warp-specialized ring, or establish that an actual hardware failure occurred in their case.

## B. Same-kernel global RAW / decode K6

The base WGS path is concrete: [decode base](../../problems/decode_layer/rebase/cand_vj_base.py) has xA stores at 7917–7919, CTA synchronization at 7924, then a release counter update at 7930. The TMA producer acquires `xready` at 7862 or `doneAs` at 7865 and bulk-loads at 7869. Phase-A epilogues also publish `doneAs` at 7989/8039. [make_h1.py](../../problems/decode_layer/rebase/make_h1.py):691–728 adds the two-sided K6 protection.

My conservative chain is:

```text
each writer: stores → fence.proxy.async.global → writer rendezvous
publisher:                                         → release counter
TMA issuer:                     acquire ready count → fence.proxy.async.global → TMA loads
```

An empty/shared barrier for the TMA **destination** cannot publish its **global source**. A `.shared::cta` fence cannot solve this global-data issue either.

The code already contains the necessary readiness accounting; a fence cannot repair an incomplete count or a readiness flag published before all writers. K6's per-writer batching before the existing rendezvous is sensible. The claim that **both** sets of fences are individually required is unproven; deleting one side requires a clearer cross-proxy composition argument than the current formal text supplies.

There is, however, a safe frequency reduction within that conservative arrangement. Phase A acquires `xready` once on `j != curj`; all 16 k-slices of that job then use the same immutable xA publication. Put the issuer fence in that successful-acquire branch, before the first dependent TMA, rather than at every slice. Phase B acquires a distinct `doneAs[j, st]` publication per slice, so it retains a fence per newly acquired slice. This removes repeated fencing of an already acquired region without moving the fence across the acquire.

## C. Kernel boundaries and PDL

For ordinary ordered kernels, a stream/event/graph dependency supplies the missing cross-kernel ordering. Requiring per-writer generic→async fences in kernel A for every ordinary tensor passed to a later TMA kernel would contradict that explicit API exception. Updated **tensor-map descriptors** remain a separate issue; these conclusions concern payload data.

For PDL, my verdict follows the wait's documented completion-and-visibility guarantee. Kernel B must not replace the wait with a flag that only says A has launched, or assume that A's early `launch_dependents` publishes later stores. The prerequisite relationship must actually exist. Treating launch overlap as permission to read incomplete predecessor data is invalid regardless of fences.

At the requested prefill site, [hard1](../../problems/prefill_layer/rebase/cand_vj_hard1.py):967–970 implements `pdl_enter()`. `moe_gather_kernel` invokes it at 2898 before writing `xt`. The fused MoE consumer invokes it at 2452, or at 2485 with early shared-memory initialization, before the producer obtains `p.xt` and issues TMA at 2521–2535. The launch helper uses programmatic stream serialization at 685–693. These source paths support **zero added data proxy fences for gather→p.xt**.

This is distinct from GEMM1→GEMM2 **inside** the fused kernel. Its producer uses the device acquire and global proxy fence at 2512–2516. Do not use the cross-kernel verdict to remove those handoff protections. Also, kind==0 output is bulk-copied, waited, then globally fenced at 2586–2588; it is not simply the generic-store case B.

## D. What CUTLASS/CuTe actually do

Inspected public CUTLASS at pinned commit [`91843b71d90737e0a9b86f7d9df213cff5a3526f`](https://github.com/NVIDIA/cutlass/tree/91843b71d90737e0a9b86f7d9df213cff5a3526f). Raw files fetched from that pin matched the earlier main-branch reads.

* [`PipelineTmaAsync::consumer_release`](https://github.com/NVIDIA/cutlass/blob/91843b71d90737e0a9b86f7d9df213cff5a3526f/include/cutlass/pipeline/sm90_pipeline.hpp#L646) calls the empty barrier's arrive. It inserts **no proxy fence and no WGMMA completion wait**. Neither obligation can be inferred from the function's name.
* The actual [SM90 SS-GMMA mainloop](https://github.com/NVIDIA/cutlass/blob/91843b71d90737e0a9b86f7d9df213cff5a3526f/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp#L546) calls `warpgroup_wait<K_PIPE_MMAS>()` before releasing the corresponding older stage. Its tail waits for zero outstanding groups before releasing the remainder. This is the pertinent example for D, not proof for separate generic LDS readers.
* [`fence_view_async_shared`](https://github.com/NVIDIA/cutlass/blob/91843b71d90737e0a9b86f7d9df213cff5a3526f/include/cutlass/arch/barrier.h#L787) emits `fence.proxy.async.shared::cta` with a compiler memory clobber. It supplies no rendezvous or implicit elected-lane aggregation.
* [CuTe `tma_store_fence`](https://github.com/NVIDIA/cutlass/blob/91843b71d90737e0a9b86f7d9df213cff5a3526f/include/cute/arch/copy_sm90_tma.hpp#L1212) uses the same proxy instruction. NVIDIA's [TMA programming example](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html#using-the-tensor-memory-accelerator-tma) explicitly has each shared-memory writer fence before the CTA rendezvous that precedes an elected TMA store.

Thus CUTLASS supports omitting an extra fence for a correctly completed **pure WGMMA-reader ring**. It does not justify dropping the prefill weight-code fence: prefill's RS-WGMMA reads X through async proxy, but the compressed codes/scales supplying its register A fragments are read by LDS. `wgmma.fence` is also not a replacement for data proxy publication.

## Cheaper correct prefill release fencing

Source identity: hard1 MD5 `56236d80a81850936abf15f13f369334`; base MD5 `9a3884c8f5ac016e35815c6e7c337851`, matching NOTES. Their CUDA diff is the added all-lane fence in `rel_sync()` at hard1:1049–1055. `MOE_ALLLANE_RELEASE=1`, `MOE_SYNCWARP_RELEASE=0`, `MOE_PROXY_FENCE=0`. Empty barriers count 256 readers at 2057/2474. KS=64; KPS defaults are 4 for N=32, 2 for N=64–128, and 1 for N≥160.

### Cover two stages with one reader-local fence

The fence has no slot address operand. In one reader, it covers **all relevant generic reads preceding it**, not only the slot named in the next mbarrier arrival.

For the normal WGMMA path with **KPS=1 or KPS=2**, at the early release of the previous stage:

1. The previous stage's last generic code/scale reads have happened.
2. The current stage's first code/scale block was loaded at 1704–1706 or 1768–1771.
3. For KPS=2, its second and final block was prefetched at 1777–1787, before the release at 1862 or 1880. Subsequent conversions use those register values. With default MMA32=0 there are no later generic X loads from that stage.
4. The fence can therefore cover **both previous and current stages' generic reads**. WGMMA's remaining reads of current are separately protected by the existing completion waits before its later release.

Number stages within one item `0..S-1`, where `S=64/KPS`. Keep the fence at releases performed while processing stages **1,3,5,…**. Skip it at releases while processing stages **2,4,6,…**. Keep **every existing arrive and every existing WGMMA wait**. For even S, the final stage was covered by the fence in stage S−1, so the tail's extra proxy fence is redundant. Tail WGMMA completion and tail arrival remain required.

Illustrative schedule, **not an applied patch**:

```text
process stage 0: load its codes/scales; no previous slot to release
process stage 1: load all its codes/scales
                 fence each reader                 // covers stages 0 and 1
                 existing wait + arrive for stage 0 // preserve actual wait placement
process stage 2: existing wait + arrive for stage 1  // stage 1 already fenced
process stage 3: load all its codes/scales
                 fence each reader                 // covers stages 2 and 3
                 existing wait + arrive for stage 2
...
tail: existing wait<0> + arrive for final stage      // final stage already fenced
```

This establishes the same reader-local bridge as hard1 for each released stage. It does not require proxy cumulativity from another lane, a new rendezvous, delayed stage release, or changed barrier counts. Implement the condition using item-local iteration parity, not the four-slot ring index; reset coverage at item boundaries. The existing release sites currently follow their waits; leave that order unchanged. Compiler memory clobbers must continue to keep the code/scale prefetches before the retained fence.

For **default KPS=4**, the early release at kk=0 has prefetched block 1 but not blocks 2/3 of current. A fence there cannot cover the whole current stage. Applying the alternating rule blindly would miss those later reads. Keep its existing reader-local fences. A rewrite could preload more blocks or delay a release to enable batching, but its extra registers or reduced pipeline slack need separate evaluation. The TRI, DEEP, MMA32, and future generic-reader variants require their own coverage calculation; the above is scoped to the inspected defaults.

| Default path | Existing fences per reader per item | Proposed fences | Barrier arrivals / MMA waits |
|---|---:|---:|---|
| `consumer_item`, KPS=1 | 64 | 32 | Unchanged |
| `consumer_item`, KPS=2 | 32 | 16 | Unchanged |
| `consumer_item`, KPS=4 | 16 | 16 | Unchanged |
| Older `consumer_tile` path | 63 | 32, by the analogous paired-read argument | Unchanged; review separately if enabled |

The same idea permits a fence before several releases when all their generic reads are already complete. A fence **once at the end of an item** cannot protect earlier releases that already allowed refills. A fence once when a physical slot is initialized cannot cover its future read/reuse cycles.

### Cost estimate

[Prefill NOTES:11](../../problems/prefill_layer/rebase/NOTES.md) records hard1/base = **1.0525** in paired graph-replay timing. The added instruction is issued by eight consumer warps per release. The paired-stage variant halves dynamic fence instructions in eligible item paths, with no added syncwarp; control overhead can be small if the two-iteration schedule is unrolled, but no generated-code or timing claim is made here.

An explicitly **linear planning estimate**: if fraction `f` of the observed 5.25% excess runtime is removable fence cost in KPS=1/2 paths, halving it gives `T_new/T_base ≈ 1.0525 − 0.02625 f`. At f=1 that is **1.02625× base**, about **2.49% less time than hard1**. At f=0.5 it is about **1.25% less than hard1**. This is not a measured bound: fence stalls, compiler scheduling, and the item-width distribution can make the effect nonlinear. KPS=4-heavy workloads may gain little. No absolute cycles/ns per fence can be inferred honestly from these aggregate data.

The cheapest defensible direction is therefore **reduce fence frequency while preserving per-reader coverage**, beginning with this two-stage case. The evidence does not support promising the whole 5.25% back, approving a lane-0 fence as spec-proven, or treating successful soaks as proof of fence redundancy.

## Audit record

Repository HEAD at inspection: `1b8921e2751959017c0ffef4996973e91063e804`. SHA-256:

```text
b8fab1af881165370f54c4b489a16ad473f4d7eb64b749db67b0f6733c0656fe  prefill/rebase/cand_vj_hard1.py
9da2dd27c1d0c47e623122a994298ecddec7bd952961f752b2c83fce8d2ed356  prefill/rebase/cand_vj_base.py
9201d04e5d731aa95ea48251e809f091158380bec11aeaf3650efb9560a7336e  decode/rebase/make_h1.py
```

Earlier WV9 and LDS→TMA review memories were consulted as leads. The pertinent PTX text, CUTLASS C++ implementation, local release paths, and source identities were checked again for this report. No prior hardware qualification was upgraded into a specification proof.
