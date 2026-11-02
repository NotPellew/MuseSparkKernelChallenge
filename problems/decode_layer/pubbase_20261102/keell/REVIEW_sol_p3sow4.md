# G3 delta review: cand_keell_p3_sow4.py

Reviewed 2026-11-02 15:01:46 UTC, after `date -u`.

**Verdict: CLEAN (OK to check). Blockers: none.**

Independently verified before and at review closure: target MD5 `6569952dcc98bd7e921642b0a7be9949`; parent MD5 `5364115c3a5386315ac479f953872fe9`. Scope is C1 relative to the previously CLEAN p3_sow3 parent. This is the G3 off-board check gate, not submit approval, H200 execution proof, or serving qualification.

Read the shared brief, root/decode TASK rules and AGENTS, parent review, builder audit, C1 generator/dispatch test/note/manifest, and affected target paths. Compared upstream MoE source with the target to confirm the inherited BF16 and synchronization repairs. No OKC, git, box, installs, compilation, GPU execution, or child agents. The only repository write is this report.

## Checks

1. **T=4..16 fits the existing b4 kernel.** `cand_keell_p3_sow4.py:6912-6915` admits M<=32 and places `sspart` in the final 64 rows of the EMAX-row FP32 y buffer. With EMAX=3072, live sorted rows are at most 8M<=256, and their partials occupy at most 256*256 floats, below that reserved region's 64*4096-float capacity. Neither region overlaps the stream-K fixups after ybuf. Routing (`:4285-4404`) makes one job per touched expert at these sizes: unique top-8 picks imply each expert count<=M<=32<FT_T=64; at most 32 jobs fit JMAX=88. The newly selected M<=16 uses only the existing NTT=1/2 cases (`:6206-6215`).

   The zero-job guard (`:6256-6265`) initializes all phase ranges to zero before any stage search. Producers and compute then perform no units; route positions are -1. The b4 final (`:6634-6680`) guards readiness polls, y loads, partial loads and contributions by those positions, and writes zero for an empty token. For live experts its target is 64 completions per job: 16 phase-B units times four warpgroups, published after the direct/split epilogues (`:5989-5994,6044-6051,6184-6187`).

   Cooperative launch remains mandatory and checked (`:6941-6976`): actual dynamic-smem occupancy, matching device, cooperative support, positive resident grid bound, launch attribute and launch status. M=4..32 selects the same `moe_fused<false>` specialization below OKC_BIGM=64. C1 adds no launch configuration or resource specialization.

2. **The BF16 boundary is retained.** At `:5948-5968`, both y stores and b4's squared terms use exactly `float(bf16(GEMM2 * global_scale)) * float(bf16(1 + normw))`. The gained product remains FP32, as in main; no square is taken from the unrounded GEMM2 accumulator. XOR offsets 4/8/16 sum the eight column lanes for each token's 16-column tile, with one guarded partial writer. The final (`:6653-6679`) consumes all 256 tile partials and applies the same route weight, `rsqrt(ss/4096 + 1e-8)`, ordered eight-route accumulation and BF16 output as main (`:6684-6765`). The intended numerical difference is FP32 sum-of-squares association, including permitted multiply/add contraction.

3. **One WGS weight bank.** `MOE_DEFINES` (`:6995`) retains NW=16 and WGS=1. b4 adds only `-DOKC_B4FIN=1`, plus the layer's existing scale-format suffix (`:16527-16530`). The producer reads `p.wAs/p.wBs` (`:5794-5817`), bound to slots 12/13 (`:6887-6891`). Final prepare retains only those WGS packed matrices (`:16503-16517`), with global scales/norm metadata and dummy alternate-layout slots. C1 neither constructs nor selects a second layout. Marlin-only fallback is unchanged.

4. **Shape-only dispatch and unchanged outer ranges.** The edited predicate uses only M (`:16527`). The final SOW wrapper (`:17692-17698`) still intercepts T<=3 when installed; otherwise those sizes retain main. T>=33 and M=None retain their parent behavior. Both main and b4 are already built by prepare's `_moe(1, st)` / `_moe(32, st)` (`:16569-16572`); the widened range adds no build. No router, collective, activation-boundary, timing/harness or weight-packing change was found.

5. **Exact diff closure.** Independently reconstructed C1 in memory from the pinned parent: byte-identical target. Undoing the predicate/comment/header produces the parent's exact AST; every embedded source is unchanged. The complete diff contains only the three header comments, one dispatch comment and the predicate change. All five C1 manifest entries match. Target size is 917,277 bytes, below the stated source cap.

## Verification evidence

- **MEASURED independent CPU:** supplied `c1_dispatch_test.py` passes; only T=4..16 changes, with SOW absent/present. A separate execution of the actual extracted dispatch functions passes 2,052 parent/target comparisons across M=None and T=1..512, plain/SC6 formats and SOW absent/present; the Marlin-only rejection remains.
- **MEASURED independent CPU models:** unique epilogue element/partial ownership passes for counts 1..32; final-item ownership passes for M=4..32 and grids 1..160; all 256 partial indices are covered once per route. Job/counter bounds pass 2,987 empty, all-local, skewed and random legal routing cases. A 32-row BF16-boundary/reduction model agrees with an FP64 sum of the stored gained values within relative 1e-6. These models verify indexing/arithmetic reasoning, not CUDA execution or races.
- **Existing compiler evidence, inspected rather than rerun:** `cand_keell_p3_sow4.preflight.json` reports PASS, identical stock device code versus parent and no flags. `compile_b4_keell_p3_sow4.preflight.json` reports PASS for b4+PRMT+SC6, both BIG variants at 96 registers/576 threads with zero spills/stack. Static occupancy estimates do not establish actual dynamic-smem residency; the runtime checks above remain necessary.

## Residual risks

- H200 correctness for newly selected T=4..16, including empty/skewed routes and both scale formats, is unverified here. CPU controls and compile receipts cannot establish it.
- FP32 reduction association can change downstream numerical errors; the exact target still needs its judge correctness check. No speedup is inferred from the finalizer's source structure.
- Existing async/split-K/launch-order qualification remains outstanding: the required queued-versus-synced replay soak must cover the newly selected b4 shapes before a submit. It does not block this G3 check.
- Cold prepare/total-run duration, real cooperative+PDL driver behavior and TP8/EP8 serving remain unverified by this delta review. C1 adds no prepare build or collective assumption.
