# Second submit-grade review: `cand_keell_p3_sow8.py`

Reviewed 2026-11-02 23:50 UTC after `date -u`.

**Verdict: BLOCKED.** The exact target must not be submitted in its current form. Two blockers are below. Composition, active-path portability/precision, and the inspected async protocols otherwise passed this source/CPU review. The judge-speed gate and the H200 replay soak remain separate requirements, not approvals implied by this report.

Target verified at intake and again immediately before writing:

- MD5 `0b197a54a025bcbea7cd4bf7467d3865`
- Size 947,129 bytes, below the 1,000,000-byte limit
- 18,375 lines

Scope followed `dev/research/FINAL_PUSH_20261102/BRIEF_SUBMIT_REVIEW.md`: no OKC, git, box, installs, child agents, GPU execution, or compiler invocation. Checks were source and CPU-only; the sole repository write is this report. The referenced `REVIEW_sol_p3sow6_v5.md` was not present at intake, so it was not used as evidence. Earlier lineage reviews and retained builder receipts are explicitly distinguished from new reviewer checks.

## Blockers

### B1 — The public single-file derivative does not carry the required NOTICE text

The candidate identifies the keell0renz repository/commit and Apache-2.0 at `cand_keell_p3_sow8.py:29-40`, but line 40 merely says to see `UPSTREAM_LICENSE` and `UPSTREAM_NOTICE`. Those sibling files are not part of the one-file public submission. The candidate does not contain the NOTICE's `Copyright 2026 team keell0renz (Bohdan Agarkov)` line, nor all of its applicable third-party attribution entries; compare `NOTICE:1-20` with the candidate header. In particular, the NOTICE entries for ZhimaoL/sglang and Madhavan113/ParadigmKernelChallenge are absent from the candidate.

Apache-2.0 section 4(d), retained in `UPSTREAM_LICENSE:107-114`, requires a readable copy of applicable NOTICE attributions within the derivative's NOTICE, source, accompanying documentation, or normal display. A reference to files that are not submitted with the Python source does not satisfy that requirement for this public artifact.

**Fix:** embed the applicable upstream NOTICE content, including the keell0renz copyright and third-party entries, as readable comments in the candidate itself. Retain the existing Nathen Fernandes MIT license at `cand_keell_p3_sow8.py:17685-17708` and the other original source attributions. Regenerate, reassert the new MD5, and review that exact public file. There is ample size headroom for the NOTICE.

### B2 — V5 can leave real build work running after `prepare` returns

The final `prepare` starts a daemon thread at `cand_keell_p3_sow8.py:18330-18342`, gives it a wall-clock-bounded join at `:18345`, and, when it is still alive, only prints a fallback message at `:18346-18347`. It then returns at `:18358-18359` without cancelling or joining that thread.

This is not a dormant path on the judge's H200: `_np5_arm` enables it at `:18264-18266`. The thread calls `_np5_build` at `:18269-18272`, which invokes both native `load_inline` builders (`:17976-17988` and `:18205-18218`). Consequently, a slow build can continue compiling/importing after the 230-second fallback decision, outside `prepare`, potentially overlapping correctness runs, graph capture, or timed execution. It also means returning before 300 seconds does not establish that prepare-time build work actually stopped within the 300-second prepare allowance (`TASK.md:27`, whole-run limit at `TASK.md:124`).

The deadline is not performance-based backend tuning: the source contains no CUDA-event adoption timing, and the numeric checks themselves are legitimate prepare self-checks. The blocker is the surviving background work and its escape from the prepare boundary, not the choice to retain cuBLASLt when a build is unavailable.

**Fix:** restructure V5 so no compiler/import thread can survive `prepare`. Use synchronous builds, or fully join before every return while demonstrating that the complete prepare remains below 300 seconds. A slow-build fallback must be selected without leaving background work alive; simply logging and returning is insufficient. Re-measure cold prepare and the total run on the exact fixed MD5.

## Composition: PASS

**New reviewer CPU check, MEASURED:** ran

```text
PYTHONDONTWRITEBYTECODE=1 python3 -I make_p3_sow7.py --check --v6 --out cand_keell_p3_sow8.py
```

from `glue_v`; it reported the exact target MD5 and size, with patches `V2,V4b,V5,V6`, and did not write a file. An independent in-memory reconstruction from the pinned p3_sow6 base, the three standalone patch sets, and the region-restricted V6 patch was **byte-identical** to all 947,129 target bytes.

An independent AST comparison against p3_sow6 and every single-variant file found exactly one substantive stack-only top-level node: `_graft_after_attention` at `:12595-12681`. Its two edits are disjoint:

- V2 changes only the boundary-2 dispatch at `:12677-12680`;
- V4b changes only the route branch at `:12631-12635` and adds the router module/helpers.

Every other target node matched a standalone variant. `MOE_CUDA_SRC` matches V6, `_ROUTER_FP32_CUDA` matches V4b, and the appended V5 definitions match V5. No stacked patch collides in `SOW_SRC`, the MoE dispatch tables, MoE build flags, attention/dense sources, or the final `_rq_gemm`. V6 intentionally affects both WGS builds compiled from the one MoE source.

**New reviewer CPU dispatch checks, MEASURED:**

- with SOW installed: T=1..3 -> SOW, T=4..32 -> b4, T=33/128/256 -> main; only main and b4 are built by the parent;
- without SOW: T=1..3 -> main, with every other route unchanged;
- V5 accepts qkv/o only at T=128; T=1..33, 127, 129, and 256 otherwise fall through, as do wrong K/dtype/dimension/device/alignment and absent-state cases. A noncontiguous input is made contiguous, matching the builder's retained test.

## Rules and whole-file integrity: apart from B2, no active violation found

A symbol-table-aware traversal of the actual override chain reached **100 Python function objects** from final `kernel_fn`. It found no `.item()`, `.cpu()`, `.numpy()`, `.tolist()`, CUDA synchronization, wall-clock call, print, file I/O, process creation, `exec`, or `eval` in that timed-path graph. Similar calls found in `prepare` are weight packing, self-checks, logging, or V5's deadline handling. Native launches use the current CUDA stream and shape/config/backend metadata, not input tensor values.

The final prepare chain does not run the retained dense/MoE timing tuners, rs128 bake, or diagnostic MoE A/B. Its route choices are fixed by shape, hardware/format availability, and numerical validity. V5 uses fixed-seed synthetic inputs in prepare only and stores weight-owned closures/packed weights, not live-input results. No active harness-frame access, reference import, network API, explicit process API, output replay, or data-derived cache was found.

The file is large and contains many historical definitions, but provenance and the final active-entrypoint section are visible rather than hidden. The dormant nonportable GLE/SL paths are not called by final `_after_attention` (`:16739-16742`). They should not be mistaken for active behavior; see the readability should-fix below.

## Portability and precision: PASS on the inspected reachable paths

- **FP32 router at T<=8:** boundary 1 separately writes the FP32 normalized router activation. The final `_pool_router_fp32` (`:14447-14451`) selects the fused BF16-pooler/FP32-router path when available; `_gle_frt` passes `hr` and `router_fp32` separately at `:14427-14443`. The fallback at `:13639-13648` uses the native FP32 GEMV at `:13722-13763`. V4b consumes those FP32 logits without rounding them. Above T=8, the prepared BF16 hi+lo router representation with FP32 accumulation is permitted.
- **One MoE layout:** final prepare selects WGS-only for PRMT-exact scales and Marlin-only otherwise at `:16770-16783`. SOW reads the same WGS bank slots 12/13; it adds no expert-weight copy. V5's packed o-projection copy is an ordinary dense BF16 weight repack, not another MoE layout.
- **No O1/N2:** the o projection is materialized before boundary 1. V5's `ol_projection` writes plain BF16 output and has no norm/statistics epilogue (`:18136-18150`), so serving can place TP all-reduce before the standalone boundary.
- **No N2b:** the small-T unpooler writes only this rank's 1024-column prefix of the persistent gather buffer (`:17610-17630`), but full-width boundary 2 reads every one of 8192 columns. V2 selects `glue_cluster_boundary<...,POST=true,SLICED=false,...>` at `:12059-12068`; all branch loads and norm arithmetic follow `griddepcontrol.wait` at `:11972-12027`. There is no zero-tail statistic or early tail store. A serving port must populate and order the real all-gather before this consumer.
- **BF16 boundaries:** the fallback boundaries round the completed branch and post-norm values (`:10915-10935`, `:11052-11073`); the cluster implementation has the corresponding explicit BF16 round trips. SOW/WGS round gate/up before SiLU, the SiLU product, and completed GEMM2 before applying the separately rounded gain, with FP32 y/norm/final route combination (`:5943-5996`, `:17139-17179`, `:17347-17374`).
- **No BF16-before-reduce in V5:** qkvbig exchanges FP32 partials and sums ranks in fixed order at `:17870-17893`; BF16 conversion occurs only afterward at `:17894-17907`. `ol_projection` accumulates through FP32 WGMMA and converts the completed result at `:18136-18150`. Its adopted instance has no split-K reduction. The numeric adoption bar alone would not detect every BF16-split-K scheme, so this conclusion rests on the actual source, not just the self-check.
- **Nearby shapes:** V5 is exactly T=128; V4b is exactly T=1..8 with guarded Triton fallback; V2's full-width BF16 cluster path has FP32/split/narrow fallbacks; MoE selection is smooth by the token ranges above. No value-dependent route or hidden-seed/target table was introduced by the stack.

## Attribution beyond B1

The V5 section gives the NathenFernandes repository, branch, full commit `86aff75e6aca72511bf9b41b6dc190bf1e763373`, source filename, extraction boundaries, and the complete MIT license at `:17684-17710`. The generator verifies source MD5s and copies the enumerated AST statements verbatim. That part passes. Original vjeux/alygg77, chenwainuo, Matsvei, and keell0renz provenance comments remain, but they do not replace the complete applicable NOTICE required in B1.

## Async/replay source review and H200 soak focus

The following are source findings, not race-free certification. The mandatory 2,000 queued-versus-synced CUDA-graph replays per scored shape remain required for the exact fixed candidate.

1. **SOW parity and readiness:** each CTA selects launch parity with `atomicInc` at `:17035-17040`; CTA 0 clears only the opposite parity at `:17104-17110`. Phase releases follow stores/fences and consumers acquire the full counts at `:17182-17204`, `:17244-17248`, and `:17339-17374`. Soak odd/even launch sequences, zero-local and hot/skewed routes, and alternate the same layer among SOW, b4, and main; also alternate independently prepared layers.
2. **Cooperative + PDL and PT:** SOW and WGS retain occupancy-bounded cooperative launches with optional programmatic serialization (`:17482-17512`, `:6965-6999`). PT triggers after the last weight issue (`:5831-5835`, `:17088-17092`, `:17115-17120`), while successor dependency waits remain before activation reads. Exercise PDL on/off and empty-work CTAs, and check that no queued replay consumes early unpooler/gather data.
3. **V2 cluster boundary:** every row has a complete 8-CTA cluster, with cluster synchronization before the dependency wait and both full-row reductions afterward. Stress T=1..8 and T=16 in the full producer/consumer chain, not just isolated kernels. Where possible, supplement judge data with nonzero gathered-tail stress to test the serving-facing N2b argument.
4. **V4b route kernel:** bias/gain prefetch is prepare-owned data; pooled/logits/local_start and all outputs are accessed after `griddepcontrol.wait` at `:13909-13927`. The host guard checks every vector/scalar operand's layout and alignment at `:17647-17672`. Include every T=1..8 plus forced guard fallbacks and compare ids, weights, local ids, and x against synced runs.
5. **V5 TMA/mbarrier/cluster reduction:** qkvbig uses TMA, mbarriers, DSMEM `st.async`, and cluster reduction; ol_projection uses TMA/mbarriers without PDL. Soak the adopted T=128 qkv+o chain and separately exercise the cuBLASLt fallback/adoption-failure state.
6. **V6 Arm A:** early release occurs only for a whole phase-A unit after all xB stores, their proxy fence, WGMMA drain, and the warpgroup barrier (`:6182-6207`). `wgs_flush` retains the GPU release at `:6012-6017`; split-unit and phase-B publication are unchanged. B4FIN finalization still waits for phase-B completion, not doneA. Focus on mixed whole/split units at T=4..32, 128, and 256, with long replay sequences designed to expose any premature phase-B xB read.
7. **Persistent gather/scratch:** alternate T=1..8 on one layer so every active prefix row is rewritten, and verify inactive/stale rows never enter output. Keep separate prepared states in the soak to expose accidental scratch or parity sharing.

Retained evidence, **not rerun by this reviewer:** the stacked route receipt pins p3_sow7 MD5 `a9bbabcb...` and reports 216 identity cases, 2,160 graph replays, and 1,296 PDL replays with zero mismatches on sm_120. The V2 review reports 36 numeric cases and 240 isolated cluster replays. These support the protocols but do not replace exact-target H200 NS=3/grid=132 qualification.

## Should-fix items

- **Correct the public-facing active-policy documentation.** The module docstring at `:60-75` and `:91-94` still says prepare times three dense backends and the expert backend, while final prepare explicitly disables those tuners and fixes one MoE layout. Summarize the actual final entrypoints near the top and label historical code as inactive. This is a readability issue, not evidence that the dormant paths execute.
- **Improve auditability of the generated/historical body.** The V5 BEGIN/END extract is well marked; apply the same clarity to old overrides and consider pruning dead experimental paths in a later cleanup. Do not make a large unreviewed cleanup for this deadline.
- **Narrow V5's `except BaseException` at `:18351`** to the intended build/numeric failures so control-flow exceptions are not swallowed. This does not address B2 by itself.

## Residual risks and open gates

- No exact-target H200 correctness run, judge check, cold prepare, 15-minute run, or speed measurement was performed here. Replacement of stack10 additionally requires the stipulated judge result at least 2.1347 and two clean reviews of the fixed MD5.
- The retained p3_sow7 preflight is PASS with 88/88 stock kernels identical to p3_sow6; the V6 single preflight is WARN only for the intended MEMBAR 179->177 changes, with 86/88 identical. These are lineage receipts, not a new exact-target compile. V5/b4/SOW/TVM host builds have separate coverage limits described in the earlier reviews.
- Marlin-only/non-PRMT, plain-scale alternatives, real TVM host ABI behavior, actual cooperative occupancy, and multi-layer TP8/EP8 serving integration remain runtime qualification items.
- Earlier triggers and releases can change contention and race windows even when source ordering is valid. A judge check is correctness/speed evidence, not proof of replay race freedom.
- The V5 first-review file referenced in the task was absent at intake; this review independently inspected V5 but does not claim to close that other reviewer's work.

**Bottom line:** composition and active portability/precision are sound at source/CPU level, but B1 and B2 make this exact MD5 **BLOCKED**. Fix both, publish a new hash, repeat the required reviews/checks, and run the focused H200 soak before any submit.
