# G3 C2 review: cand_keell_p3_sow5.py

Reviewed 2026-11-02, with closing source checks at 15:38:18 UTC after `date -u`.

**Verdict: CLEAN (OK to check). Blockers: none.**

Target MD5 verified before reading the implementation and again at closure: `4e4c9541bdf50fb8f78a99012efc4465`. Parent: `e561aaf435a21443cf14ff5c2bfb2474`. This is the requested C2 delta review against the CLEAN parent under `BRIEF_G3_REVIEW.md`. It approves the off-board check gate only; H200 correctness, performance, replay race freedom and serving qualification remain unestablished.

All candidate line references below are to `cand_keell_p3_sow5.py`.

## Barrier initialization and first use

No initialization-order blocker found.

- Actual indices are weight-full 0..2, weight-empty 3..5, x-full 6..8 and x-empty 9..11 (`:5643-5651`). At M<=16, weight-producer lane 0 initializes exactly 0..5, with full count 1 and empty count NW=16, then executes `fence.mbarrier_init.release.cluster` (`:5846-5851`). The producer warp alone uses `S.fcnt`; the consumers' route uses `S.wc`, not this scratch (`:4196`, `:4286-4403`, `:6435-6449`). FAST1 is disabled in this WGS build.
- The same initializing lane executes `fence.proxy.async.shared::cta` before either early expect-tx/copy (`:5853-5856`). Its TMA completions therefore target initialized full barriers. No early operation needs an x barrier or another thread's initialization. Early copies touch only weight-ring slots 0/1, beyond the separately allocated `Smem` object (`:6555-6556`); consumers do not yet read those slots. The inherited `early_issue()` returns immediately for WGS (`:5387-5390`).
- Consumer tid 0 initializes exactly 6..11 and executes its initialization fence (`:6675-6690`). It never reinitializes 0..5 on this path. The two initialization loops are disjoint, even if either warp runs first.
- Every producer lane and every consumer participates in the **same** `WS_JOIN`, defined as counted `bar.sync 2, NTL` (`:4113-4118`, `:5860`, `:5911`, `:6767`). Producer lanes return only after that join. Consumers' first weight/x full waits are later in `wgs_seg` (`:6216-6218`); the x producer's first ring use is later at `:5931-5935`. Neither consumer-only `CTA_SYNC` nor named barrier 7 is being mistaken for the full join. Barrier 7 publishes routing to the x producer; it is a named CTA barrier, distinct from shared-memory `S.bars[7]`.
- For M>16 or WGSEI disabled, tid 0 retains the parent's initialization ownership. There is no uninitialized or doubly initialized ring barrier in the supported paths.

This reasoning uses the PTX rules for initialization before use and CTA synchronization, checked against NVIDIA's [mbarrier initialization documentation](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-init).

## Early stages, routing equivalence and trap

The early copy (`:5812-5818`) has the parent's phase-A source address, WGS_STG byte count and expect-tx count. The shared slot stride remains UNIT_BYTES, including the SC6 case where WGS_STG is smaller. Initial full phase is zero. Early slots need no empty wait because they have not previously been consumed.

At M<=16, a legal top-8 contains each expert at most once per token, so each expert has at most 16 rows and exactly one job. `wgs_ei_plan` reproduces local filtering, fat-before-skinny order, expert order within each class, cost prefixes, unsigned range arithmetic, `wgs_stage_at` and REORD start (`:6435-6488` versus `:4331-4369`, `:6372-6428`). Per-round match groups have one writer per expert; `__syncwarp` separates the non-atomic shared count updates. Empty routing returns n=0. The launcher enforces aligned, contiguous topk IDs (`:7102-7104`).

The main producer checks both the early count and every used `(stage, expert)` pair (`:5870`, `:5879-5882`). A skipped early stage increments `ws` explicitly and still executes the for-loop's `gs` and `n` increments. Thus zero-stage and one-stage ranges, REORD wrap, slot reuse, parity changes, the n-2 landing wait and the transition into phase B retain their parent sequence. No stage is issued twice or omitted. The trap is a failure path for a disagreement, not an output/replay shortcut; no legal-input disagreement was identified.

**MEASURED independent CPU checks in this review:**

- Lane-oriented plan model versus the test's route/ranges Python model: **27,567 CTA cases, zero mismatches** in used fields, including n=0/1/2 and nloc values 1/2/7/16/31/32. Additional G=512 controls deliberately exercise one-stage ranges; this is a hypothetical control, not a claim about the current H200 launch grid.
- Parent versus early-issue sequence/slot/full-phase/empty-wait/pacing models: **12,000 A/B range pairs and 1,421,424 stages, zero mismatches**, including empty and one-stage ranges and cross-phase continuation.

## Direct x and slot reuse

`wgs_ei_xtile` (`:5822-5841`) uses the same `S.ent[S.jS[j]+r] >> 3` token, stage offset and KPERM3 source words as gather (`:6024-6031`). Subtracting gather's stage base leaves exactly `((r/8 * 32 + lane) * 8 + r%8)` uint4 entries. Every live BF16 bit is copied without arithmetic or conversion; padded rows are explicitly zero. The gather path leaves padding unwritten, so the equality claim concerns **real rows**, with zero padding separately verified.

All writing lanes wait for x-empty before reuse (`:5931`), perform their generic stores, execute their own shared async-proxy fence, then synchronize the warp before lane 0 arrives on x-full (`:5932-5935`). Consumers wait on x-full before wgmma. Their unchanged releases occur after the last group reading that slot retires (`:6285-6290`, `:6304-6305`). Plain x-full arrivals have no transaction debt; phase B can subsequently reuse the same barriers with expect-tx. The applicable proxy ordering and completion rules were checked in NVIDIA's [WGMMA async-proxy documentation](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-async-proxy).

**MEASURED independent CPU address checks:** counts 1..16, every K stage and padded row: **98,304 uint4 destination chunks**, **278,528 live source words** and **28,672 zero-padding chunks**, with no address mismatch, duplicate destination or out-of-range source word. These are symbolic address checks, not GPU execution.

## Scope, preserved paths and existing evidence

- **MEASURED exact reconstruction:** applied the generator's ten exact-count replacement anchors and header in memory to the pinned parent; result is byte-identical to the target, **908,454 bytes**. Only two top-level executable AST nodes change: `MOE_CUDA_SRC` and the intended `_moe` definition. Other embedded sources and host logic are unchanged. Read the original upstream file/diff, builder audit, C2 notes, parent review, root/decode TASK and AGENTS.
- The b4 define is added only at `:16727`; the outer dispatch is unchanged. The active C2 interval is T=4..16. Main retains WGSEI=0. At T=17..32, b4 skips the early plan, retains gather, returns nonzero x-producer lanes and uses its original lane-0 TMA logic. Phase B retains xB/doneAs publication and TMA; consumer math, epilogues, weight layout, FP32 router, BF16 boundaries and collective placement are unchanged. No new atomic, persistent input cache, harness dependency or precision exception is introduced.
- **Source-exactness clarification:** the new helper declarations/definitions are not all inside `#if OKC_WGSEI`. CPU preprocessing of main differs only by these unused additions; removing just those additions recovers the exact parent preprocessed source. Existing parent/target receipts have **88 identical canonical kernel SASS hashes**. This supports main-build device identity, not whole b4-binary identity at T>16.
- **Existing builder evidence, inspected, not rerun:** `local/local_c2_test.json:2-25` names this exact MD5 and reports P1 **417,024 CTAs**, zero plan/reference or Python mismatches; P2 **38,480 tiles / 2,850,304 live chunks**, zero mismatches or nonzero padding. Independently reconstructed its **19,914-byte CUDA source** from current verbatim cuts; it exactly matches `local/local_c2_test.cu`. P1 runs the actual route/ranges bodies and compares the fields the trap uses; it does not test the production ring/barrier protocol. Its recorded n=1 count is zero; the additional CPU controls above address bookkeeping for that case.
- Existing main preflight reports PASS/88 identical kernels. Existing SC6+PRMT b4 preflight reports PASS, 96 registers and no spills/stack. Independently recomputed `_ma_ext`'s source/define digest `79f9ea0555bc4698` from the current target and matched its recorded module name. A first receipt comparator used raw symbols and stopped because anonymous-namespace TU salts differ; comparison by the receipt's canonical symbols passes for all 88 bodies. This was a review-script mismatch, not a candidate failure.

No OKC, git, box, installs, CUDA compilation, GPU execution or child agents were used. CPU source checks and the C preprocessor operated in memory. The only repository write is this report.

## Residual risks

- Exact-target H200 end-to-end numerics, PDL/cooperative execution, cold prepare duration, timeout and speed remain UNKNOWN. Helper tests and source proofs do not establish runtime race freedom.
- The required 2,000 queued-versus-synced graph replay soak remains a submit gate for this async change; it does not block the G3 check.
- T=17..32 retains parent semantics but uses a changed b4 binary; scheduling/instruction-cache/performance effects are unmeasured. The 88-kernel identity receipt does not cover this b4 module.
- The inspected dedicated b4 compile receipt covers SC6+PRMT. The other supported scale-format path is source-reviewed here; this review launched no additional compile or runtime test for it.
