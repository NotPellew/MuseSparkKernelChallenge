# WSK r20: focused memory-model and synchronization review

Reviewed 2026-10-27 for sm_90a / the stated 132-SM H200. This is a source-and-specification review, not a GPU qualification. No GPU access, compilation, `okc`, or edits to existing source were performed. The excluded presubmit/review files were not read.

| Question | Verdict | Disposition |
|---|---|---|
| (a) Shared-memory publication and proxies | **CORRECT for live operands** | The copy writers perform the required completion/publication operations. There is an intentional exception to the literal “every location has a writer” claim: unused padded B columns. See below. |
| (b) Stage reuse / WAR | **CORRECT** | The actual group waits finish every old-stage WGMMA before the counted empty arrivals permit either producer to overwrite it. |
| (c) Global readiness and progress | **AMBIGUOUS overall** | The release/acquire memory ordering is correct. The frozen grid is occupancy-bounded to 132 CTAs, but its ordinary launch does not establish the claimed unconditional co-residency/progress guarantee. |
| (d) Graph replay state | **CORRECT for ordered replays using this call path** | Combine resets global readiness after the fused grid completes; each new CTA initializes its barriers and cursors. Within a launch, cursors continue across K1/K2. |

No demonstrated stale-data or premature-reuse bug was found in the frozen path. The unresolved item is the launch/progress contract in (c), not the strength of the global memory fences.

## Source identity and effective configuration

`W` below means `problems/moe_w4a16/r20/wsk_post.py`; `F` means `problems/moe_w4a16/r20/cand_r20_fa.py`. The entire inspected W file occurs verbatim inside F: **F line = W line + 3693**. This was checked by reading text and parsing Python literals, without importing either file. Thus every W reference below also identifies the corresponding frozen code. Important references give both explicitly.

- W SHA-256: `e6a1141621e7d17cf3efb4852b234e22fd12ee777626c81e2070839d0fbf1b9b`.
- F SHA-256: `51d94d4f477b995bd656857a7a00336dc68bdd8b5a6aba2e4945e309c7e48944`.
- Both `_WSK_CUDA` literals have SHA-256 `d0e864015cca1a716bf2745e660c27de936e8107ab7d8f3d00089523b4b2b55e`.

`DESIGN_r20.md` was read first for the kernel review. Its original all-TMA activation plan is superseded by its revision at lines 218–242 and by the source. The frozen table, F:5080–5089, selects only `(NC,KS,KPS,S,NTMAX,MINB,PR,GT,RW,EP) = (4,1,4,4,32,1,0,2,1,0)` at buckets 128 and 256. Tuple defaults are W:1050–1055 / F:4743–4748. This means 640 threads, four consumer warpgroups, no cross-k-slice reduction, and the **done-barrier release thread**, not the optional EP=1 epilogue warp. I also traced the optional reduction/epilogue handoffs where they bear on the protocol, but they are not selected by FA.

The checked specification baseline is [PTX ISA 8.7, CUDA 12.8.1 archive](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html). All numbered PTX sections below use that edition unless stated otherwise. Current PTX 9.4 was additionally checked for the causality and acquire-pattern issues. NVIDIA's CUDA guide supplies the execution/launch contract, which cannot be established from a memory-ordering rule alone.

## (a) Shared-memory publication: CORRECT for live operands

### Barriers and participants

The helpers are actual release/acquire operations: `mbar_arrive` at W:70 defaults to release at CTA scope, and the successful `try_wait.parity` at W:71–83 defaults to acquire at CTA scope. The loop does not treat a failed try as success. See PTX [§9.7.13.15.13, mbarrier.arrive](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-arrive) and [§9.7.13.15.16, test_wait/try_wait](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-test-wait-mbarrier-try-wait).

Initialization is W:810–828 / F:4503–4521: `full` count is 3, `empty` count is 16, and initialization is followed by `fence.mbarrier_init.release.cluster` in the initializing thread and CTA barriers in `build_routing`. The routing routine ends with `__syncthreads` at W:264. The specialized init fence is present; it is not a substitute for the activation-data proxy fence. References: PTX [§9.7.13.15.9, mbarrier.init](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-init), [§9.7.13.4, membar/fence](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar-fence).

### Weight codes and scales: TMA async proxy to generic LDS

The bulk-copy helper is W:85–87 / F:3778–3780. Producer bookkeeping and copies are W:354–364 / F:4047–4057. The actual chain is:

```text
lane 0: arrive.expect_tx(full[s], NC * WB)
    -> producer-warp synchronization
    -> NC * RW bulk copies, each of WB1 bytes
    -> each copy's shared writes and complete_tx on full[s]
    -> successful acquire wait on full[s], in EVERY consumer thread
    -> ld.shared codes and scales
```

`WB = RW * WB1`, so the expected bytes equal the sum of the issued copies (W:315–316, 357–364). The two activation-warp arrivals cannot complete `full` before the weight producer contributes its arrival and expected transactions: at least that third arrival remains outstanding. The producer establishes the expectation before issuing any of its copies.

Consumer wait and loads are W:550–553 and 498–499 / F:4243–4246 and 4191–4192. The codes/scales have no intervening generic shared-store writer. Their addresses are within the consumer's copied `KPS * 2304` region. The loaded weights are decoded into **register A**; weights are not a shared WGMMA operand (W:503–517; instruction generator W:1023–1027).

The copy's `complete_tx` is the publication event for the data. It is not correct to argue that the earlier `arrive.expect_tx` release alone publishes subsequently issued async work. PTX [§9.7.9.25.4.1, cp.async.bulk](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk) gives complete-tx release semantics; [§9.7.9.25.2, Async Proxy](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#async-proxy) specifies the implicit proxy bridge on observed bulk completion. **No additional explicit consumer proxy fence is required for these LDS reads.**

### Activation B: non-bulk cp.async to async-proxy WGMMA

`cp.async.cg.shared.global` at W:89–90 is the non-bulk instruction. It must not be assigned to the async proxy merely because its name contains `async`: the relevant default/generic classification is PTX [§8.6, Proxies](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#proxies), together with [§9.7.9.25.3.1, cp.async](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async). The async-proxy assignment is explicit for bulk copies and WGMMA, not for this non-bulk copy.

For every copied activation chunk, the source implements:

```text
copying lane: cp.async -> cp.async.commit_group
    -> cp.async.wait_group that includes this stage
    -> fence.proxy.async.shared::cta, in that SAME copying lane
    -> __syncwarp, all lanes of its activation warp
    -> lane 0's release arrival on full[s]
    -> each consumer's successful acquire of full[s]
    -> WGMMA using the stage's B descriptor
```

Normal path: W:432–453 / F:4125–4146. Drain path: W:395–401 / F:4088–4094. The drain waits for all copies, fences in every lane, synchronizes, and emits every not-yet-emitted arrival. The two producer warps partition the row/chunk mapping at W:385–389 and 417–442; **both** warp arrivals are counted.

For this variant, `XP=2`. After committing group `u`, `wait_group<2>` completes group `u-2`; exactly that stage gets its arrival. This also works when some lanes have empty groups. The source tracks the first unpublished stage with `na`, preventing duplicate arrivals after a flush. See PTX [§9.7.9.25.3.3, cp.async.wait_group/wait_all](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-wait-group-cp-async-wait-all).

The explicit fence is needed **after copy completion and before publication** to the WGMMA consumers. Its current writer-side placement satisfies that obligation. A fence before `cp_wait` would not finish the copy; `wgmma.fence` alone would not publish shared data. References: PTX [§9.7.13.4, proxy fences](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar-fence), [§9.7.13.2, warp barrier ordering](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-bar-warp-sync), [§9.7.15.4, WGMMA Async Proxy](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-async-proxy), and [§9.7.15.7.1, wgmma.fence](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#asynchronous-multiply-and-accumulate-instruction-wgmma-fence).

**Relation to the earlier WV9 review.** Here, every copying thread waits for its **own** copies and executes its own proxy fence. There is no separate transposer/relay thread fencing copies it merely acquired from another thread. NVIDIA explicitly documents the writer-fence-then-thread-synchronization publication pattern in [Asynchronous Data Copies, “SMEM write and sync”](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html#using-the-tensor-memory-accelerator-tma). Replacing that rendezvous by this warp-sync/release/acquire chain preserves the relevant endpoints and scope. Consequently, I do not require a second fence in every consumer.

This is an instruction-contract and documented-publication argument, **not** a claim that §8.9.5 alone supplies a complete mixed-proxy axiomatic proof. The omission identified in `ASTRA_wv9_fence.md` remains in [current §8.9.5](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#causality-order): its proxy-preserved base-causality alternatives do not explicitly enumerate the generic/async case. Adding a consumer fence would not repair that specification-level omission. No fence removal is proposed here.

### Literal coverage exception: padded columns have no current-stage writer

The answer to “does **every** physically read location have a current-stage writer?” is **no**. W:417–442 / F:4110–4135 copies only rows `n < cn`, while W:770–779 chooses an instruction width `NTC` rounded up to 8/16/32/64. WGMMA therefore reads padding `cn <= n < NTC`, which can contain an earlier stage's bytes or uninitialized shared storage on first use.

This is not a missing-fence bug in the returned result. Those B columns affect only their corresponding accumulator columns. The epilogues store only `idx < cn` (W:652–663 / F:4345–4356; optional EP path W:710–727). There is no reduction across valid and invalid token columns. Padding is still covered by the stage's read-before-reuse handshake. However, one must not claim that the current code initializes every WGMMA operand byte. If that stronger invariant is required, zero-fill padded chunks through a tracked copy or an appropriately fenced store before publishing `full`.

Other consumer shared reads are ordinary generic-proxy communication: routing is written and CTA-synchronized before the split (W:196–264, 828–862). In optional KS>1/EP=1 paths, partial accumulators use per-thread `red_full` arrivals after their stores, matching waits before reads, and `red_empty` before overwrite (W:602–640, 698–738, 815–820). These shared partials are never fed directly to WGMMA, so they need no async proxy bridge.

## (b) Stage reuse / WAR: CORRECT

The important condition is completion of **all groups that read the old stage**, not merely the presence of a `wait_group<1>` somewhere.

Within each k64 step, the four k16 WGMMA operations (and both row tiles if RW=2) form one committed group (W:511–520 / F:4204–4213). The first step of the following stage commits a newer group, then executes `wg_wait<1>`. Thus all groups of the previous stage have completed when `rel` is released at W:542–544 / F:4235–4237. Subsequent steps in the same stage pass `rel=-1` (W:585–587); the KPS=1 path has the equivalent alternation at W:568–576. At a task boundary, `wg_wait<0>` drains the final stage before its empty arrival (W:592–600 / F:4285–4293).

The reverse chain is:

```text
all WGMMA reads of old stage s complete (group wait)
    -> each consumer warp synchronizes
    -> one release arrival per consumer warp on empty[s]
    -> all 16 arrivals complete empty[s]
    -> each producing thread successfully acquires empty[s]
    -> next TMA / cp.async writes to that slot
```

Both producer paths wait, not just the TMA lane: weights at W:356 / F:4049; activations at W:433 / F:4126. The first use skips the wait because no old reader exists. All consumer LDS/decode work for the old stage also precedes its release. The physical ring cannot be overwritten while a slower consumer warp still needs it.

PTX [§9.7.15.7.3, wgmma.wait_group](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#asynchronous-multiply-and-accumulate-instruction-wgmma-wait-group) supplies the completion semantics; [§9.7.15.4](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-async-proxy) supplies the implicit proxy fence on that completion. Subsequent copies are subject to the prior-instruction ordering in [§8.9.1.1, Asynchronous Operations](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#asynchronous-operations). An extra explicit proxy fence is not required on this empty handoff. Completion must not be replaced by `wgmma.fence` or by an ordinary release arrival while WGMMA remains pending.

The wait/commit calls are reached uniformly by each 128-thread warpgroup: the task and NTC selections are shared, `c` identifies the same consumer across its four warps, and per-column epilogue predicates occur after the drain (W:760–779, 650–663). A-register ping-pong also observes completion before buffer reuse (W:478, 520–521, 586–587); accumulator access is after the final drain.

The x pipeline's progress bound is consistent with this delayed release: `full(v+1)` is published at x iteration `v+1+XP`, before x iteration `v+S` can block on `empty(v)`. W:320–324 sets `XP <= S-2`; the frozen choice is 2 for S=4. Task-end draining only weakens this dependency. This is a source-level dependency argument, not a timing assumption.

## (c) Global rdy: memory ordering CORRECT; progress AMBIGUOUS

### Publication and acquire

For the selected EP=0 path the chain is:

```text
every storing consumer: K1 inter store
    -> release arrival on done[tc % 4]
    -> release thread's successful acquire of that done phase
    -> fence.acq_rel.gpu
    -> red.relaxed.gpu.global.add.s32(rdy[e], 1)
    -> K2 activation lane's successful readiness acquire pattern
    -> that lane's cp.async global read of inter
    -> the shared-memory publication chain in (a)
```

The stores and per-thread arrivals are W:658, 668–673 / F:4351, 4361–4366. The release thread is specifically WG0 warp 3 **lane 0**, W:846–857 / F:4539–4550. `done` counts `RG*128` arrivals (512 for FA), so the lane cannot publish after only its own stores or only one consumer's stores. The `dfree` handshake prevents done-slot reuse before the release thread consumes its phase. Optional EP=1 instead uses the explicit `bar.sync 1,32` after all epilogue-lane stores, then lane 0 fences and adds (W:722–741 / F:4415–4434); the comments mentioning only `__syncwarp` are older than the actual code.

The `.gpu` scopes cover these CTAs on the same device. The local `.cta` handoff can be followed by a `.gpu` release: it carries the earlier writers through causality, rather than limiting their output publication permanently to CTA scope. Relevant rules are PTX [§8.8, release/acquire patterns](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#release-and-acquire-patterns), [§8.9.4, memory synchronization](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#memory-synchronization), and [§8.9.5, causality](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#causality-order).

`wait_ready` is W:40–59 / F:3733–3752. Its fast path checks `ld.acquire.gpu.global`. Its slow path observes the threshold with `ld.relaxed.gpu.global`, then performs another `ld.acquire.gpu.global` on the same address. **Discarding the final acquire load's value is not a bug**: the strong-read-then-acquire alternative in §8.8 is exactly this pattern. It is not necessary to claim that the final load itself must have supplied the threshold value. The comment at W:50 describes that more narrowly than the proof requires.

Each task increments once. The threshold at W:426 equals `ceil(cnt/k1nt)*k1nrbg`, with the normal fused arguments set at W:937–938 / F:4630–4631. All three roles use the same routing/task decomposition (W:351, 410, 765, 851). Atomic additions form the observation chain to the terminal threshold read; it acquires all contributing releases, not just the last task's data. See PTX [§8.9.2, Observation Order](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#observation-order). `red` is an atomic operation; it need not itself be an acquire for this fan-in publication.

The poll is in every activation-copy lane before its first inter copy for an expert (W:425–442 / F:4118–4135). Computing the row pointer beforehand does not read inter. The global read is non-bulk `cp.async`, not a TMA global read or `__ldg` through a read-only path. Accordingly, there is no missing **global** generic-to-async proxy fence at this boundary. The shared-memory proxy bridge remains the one in (a).

**Under a zero initial counter, exact task counts, and completion of the protocol, K2 cannot validly observe stale K1 output.** The test-only count override and WSK_CTRL mutations are disabled by the frozen defaults (W:21–27, 1043, 1174–1178; F:3714–3720, 4736, 4867–4871).

### Grid capacity is correct; guaranteed scheduling is not established

The relevant launch evidence is:

| Item | Actual code / consequence |
|---|---|
| Grid size | W:1138–1139 / F:4831–4832 uses `_num_sms() * cached_occupancy[vi][bs]`. `_num_sms` reads device 0's SM count at F:2225–2229. For the stated single H200, this is 132. |
| Occupancy query | W:954–961 / F:4647–4654 passes the actual function, 640 threads, and the same batch-dependent dynamic shared-memory size as the launch. |
| Availability guard | F:4951–4965 builds the per-size positive occupancy map; F:4988–4992 rejects buckets without capacity through their upper size; F:5055–5060 guards dispatch. The dictionary's fallback-to-one is not the normal accepted FA path. |
| Resource bound | W:307–334, 877–881 gives 52 KiB/stage, four stages = 208 KiB before barriers/routing. Dynamic bytes are 218,416 at bs128, 222,000 at bs256, and 225,040 at bs361. |
| Launch mode | W:944–952 / F:4637–4645 has `cfg.attrs=nullptr`, `numAttrs=0`, then `cudaLaunchKernelExC`: **ordinary, not cooperative**. `__launch_bounds__(640,1)` at W:793 is not a scheduling reservation. |

Two such CTAs cannot fit in Hopper's 228 KiB shared memory per SM ([Hopper Tuning Guide §1.4.1.1](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html#occupancy)). If enabled by prepare's positive-occupancy check, the variant has occupancy **one**, so its grid is **132**, not an oversubscribed multiple of 132. This arithmetic was checked without querying a GPU; actual register allocation/occupancy was not measured in this review.

If those CTAs are all admitted, I find no internal K1/K2 dependency cycle: K1 does not wait on K2. Before a potentially blocking K2 poll, the x warp flushes its outstanding phase-A copies and full arrivals (W:395–401, 425–429), allowing its own consumers and release thread to finish K1. `pe` starts at -1 and is set only after acquiring an expert; retaining it during K2 is safe because readiness is monotonic until combine (W:392, 430). All required K1 work has a resident execution path under that residency assumption.

But **can fit** is not the same contract as **guaranteed to be co-resident**. CUDA permits ordinary blocks to execute in arbitrary order, concurrently or sequentially; the documented grid co-residency mechanism uses a cooperative launch plus an occupancy bound. See [CUDA C++ Programming Guide §1.3](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#a-scalable-programming-model) and [§8.7, Grid Synchronization](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#grid-synchronization). Neither the occupancy query nor the plain-launch comment at W:913–914 supplies that stronger guarantee.

If a K1-owning CTA is not admitted while resident CTAs reach K2 and poll for its contribution, those resident CTAs retain their resources. The pending producer then needs a scheduling/progress guarantee not established by this launch. The bounded-spin traps (W:55–57, 78–83) turn an unresolved wait into failure; they do not provide successful progress. I am **not** claiming to have reproduced this on the isolated H200, or that FA launches too many CTAs. The distinction is why the verdict is AMBIGUOUS rather than a demonstrated BUG or an unconditional CORRECT.

The following combine cannot be the initial cause of withholding a prerequisite WSK CTA: the early `griddep_launch` (W:796) permits the dependent only once every prerequisite CTA has signalled or completed, per PTX [§9.7.13.13, griddepcontrol](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-griddepcontrol). That does not independently make the ordinary fused launch cooperative.

## (d) Replay counters and parities: CORRECT for ordered replay

Global reset is part of the captured work, not merely prepare-time housekeeping:

1. F:2479–2480 creates `rdy` as 32 zeros.
2. The frozen fused call always invokes combine with `pdl=True` and `nrdy=32` (F:4895–4903). F:1904–1907 selects `moe_combine<true>` and supplies the counter pointer.
3. Every combine thread executes `griddep_wait` before any counter reset; token CTA 0's first 32 threads clear all 32 counters (F:1606–1607).
4. That wait requires prerequisite-grid completion, not merely that the early launch-dependents instruction ran. All WSK increments and polls have therefore finished before the reset. The next ordinary fused launch on this stream cannot pass the previous combine's completion (W:944–952; PTX §9.7.13.13 and [§8.9.4 API synchronization](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#memory-synchronization)).

Thus ordered replay N+1 begins with `rdy==0`, including entries for experts inactive in replay N. Although graph allocation addresses can persist, live inter values must again be produced before the new replay's readiness threshold is met. The discarded padding exception in (a) is not a cached live output.

Per-CTA barriers are a new lifetime on every launch: W:810–826 initializes all full/empty, reduction, and done/free objects. `mbarrier.init` initializes phase and transaction count to zero. The ring is not reinitialized midway through the fused launch:

| State | Initialization / continuation |
|---|---|
| Weight producer | `u=slot=0`, `ph=0` before the outer phase loop; continues through K1 and K2 (W:345–351). |
| Activation producers | Same ring initialization plus `pe=-1`, `na=0`; also outside the phase loop (W:390–406). |
| Consumers | `u=tc=0` before both calls to the phase runner; increments continue into K2 (W:761–788). |
| Optional epilogue | `tc=0` before both phase runners (W:688–752). |
| Done/free ring | EP=0 release thread counts only K1 tasks, matching consumers' GT-gated done arrivals (W:668–674, 850–857). K2 does not incorrectly reuse it with reset parity. |

For logical stage `u`, consumers wait for parity `floor(u/S)&1`; producers reusing its slot wait for the preceding empty phase, i.e. that parity XOR 1 (W:354–369, 433–458, 547–564). Empty completion requires all old consumers, and the next full completion requires all producers. A participant cannot be lapped by two completed generations while still relying on an old parity. The reduction and done rings have explicit reverse handshakes as well (W:607–640, 672, 738, 854–857).

Prepare contains two graph replays and a counter-zero assertion (F:5011–5022); these are **existing test code, not evidence of a run performed here**. Exception cleanup at F:5062–5068 is likewise not a recovery guarantee after a device trap. Concurrent independent invocations on unrelated streams sharing the same `state["rdy"]` are outside this proof; that shared scratch would require separate ownership or synchronization. The reviewed contract is ordered challenge replays.

## Required changes and coverage boundary

1. **To make (c) an unconditional correctness claim, establish the launch/progress contract.** Use a supported cooperative launch with the checked occupancy bound, or change scheduling so a resident CTA never blocks awaiting work owned only by a CTA that may be unscheduled. A separated K1/K2 launch boundary also establishes the needed ordering. Preserve graph compatibility and the combine dependency when implementing whichever option is chosen. If the intended contract is instead the isolated-H200 ordinary scheduler assumption, state that assumption explicitly; do not present grid sizing alone as a published guarantee.
2. **No additional data-path fences are required by this review.** Retain both activation-writer proxy-fence sites, copy completion, WGMMA group waits, empty handshakes, done handoff, GPU release/acquire pattern, and combine reset. A consumer-side proxy fence or stronger global fence does not fix the launch issue.
3. **Only if every physical operand byte must have a defined writer:** initialize the discarded B padding before publication. This is an optional strengthening of the operand invariant, not an identified returned-output corruption.

This review does not certify compiler lowering, SASS ordering, numerical accuracy, routing arithmetic generally, performance, fallback engines, or live residency. It establishes the source-level protocol above using the published instruction contracts, explicitly distinguishing their guarantees from the ordinary-launch scheduling assumption and the formal mixed-proxy axiomatization gap.
