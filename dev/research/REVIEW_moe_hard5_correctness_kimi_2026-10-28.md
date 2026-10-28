# Independent pre-submit correctness review — MoE `cand_vj_hard5.py`

**Verdict: CLEAN WITH NITS.** Both hard3 blockers are fixed. Apart from the intended read-only-fence macro and its six call-site substitutions, hard5's `CUDA_SRC` is byte-identical to decode np1b's reviewed `MOE_CUDA_SRC`. Every substituted site is read-only with respect to the TMA weight stage, and every release is correctly synchronized across the consumer lanes. K6 and K7 are complete. No correctness, graph, precision, licensing, or occupancy blocker was found.

Reviewed on 2026-10-28 for Team NotPellew, H200 / sm_90a, CUDA 13.0, CUDA-graph replay. Candidate: `problems/moe_w4a16/rebase/cand_vj_hard5.py`, MD5 **b5569bc70a0da5ef1d3fef82457d7996**, SHA256 **9caecae0fddff6e0b6bb20930c9cba5230054fc0106e6687c8a4f87aeb8591f4**. Comparison: `problems/decode_layer/rebase/cand_vj_np1b.py`, MD5 **5e530be356b7a493b1953cf029dce453**. Line numbers below refer to the complete Python files, including embedded CUDA.

Scope: read the task/rules, review guides, hard3 review, np1b reviews, and fence decisions; verified hashes; extracted both CUDA literals with `ast` and compared their complete contents with `difflib`; inspected the complete base→hard5 and hard3→hard5 diffs; traced all six shared-stage releases, all xA/xB publications, zero-job control flow, dispatch/chunking, launch, persistent state, and licensing. No `okc` command, candidate edit, kernel launch, or fresh runtime correctness test was performed. Existing run artifacts are identified as such below.

## Nits (not correctness blockers)

1. **The fallback macro is not the verbatim macro described by the guide.** `cand_vj_hard5.py:555` is:
   ```cpp
   #define NP_READ_PROXY_FENCE() asm volatile("" ::: "memory")
   ```
   whereas the current standard macro in `dev/kb/infra.md:193-197` has a wholly empty `#else`. Thus `problems/moe_w4a16/rebase/NOTES.md:7` is wrong to call the candidate macro verbatim. The candidate still emits no PTX instruction on CUDA 13.0, so its hardware-lowering statement is true; the empty assembly's memory clobber is a conservative compiler barrier, not a loss of ordering. This is a code/guide mismatch and possible codegen/performance issue, not a correctness defect. Changing it would create new bytes requiring a new hash and validation.

2. **Stale cooperative-launch comment.** `cand_vj_hard5.py:3745-3747` says prepare picks a mode with an eager sweep. This file has no sweep: `_ext` unconditionally calls `okc_set_coop(1)` at `:4276`. The actual behavior is safer and correct; only the comment is stale.

3. **Inherited K7-adjacent info, unchanged from np1b.** `wgs_split` computes `((g1 - 1) >> 4)` when `g1 == 0` at `:2793-2795`. On the target compiler this is an arithmetic shift of `-1`; the result is unused because `(g1 & 15) != 0` short-circuits. This is the same pre-existing implementation-defined-but-harmless pattern recorded as np1b review N4, not a hard5 regression.

## CHECK 1 — both hard3 blockers are fixed

### 1. Split-unit xB publication now has the missing global proxy fence: PASS

- The sole xB-writing epilogue is `wgs_epi_tile<false>` at `cand_vj_hard5.py:2939-2953`.
- The split finisher reaches that epilogue at `:3020-3031`. It then executes `NP_GLOBAL_PROXY_FENCE()` on every warpgroup thread at `:3034-3035`, the 128-thread barrier at `:3036`, and only then the `doneAs` release at `:3037`.
- This exactly closes hard3 blocker 1. The direct whole-unit path is also covered by the fence at `:2981`, barrier at `:2982`, and kind-1 release at `:2986`. The TMA issuer retains its own fence at `:2862` after the acquire and before the bulk read at `:2863-2865`.
- The new fence is the same as decode np1b's `cand_vj_np1b.py:8107-8109`; there is no longer a kind-2/3 path that bypasses publication ordering.

### 2. WGS weight-ring consumer release is fenced and warp-synchronized: PASS

- All consumer lanes generically load codes and scales from the current weight slot at `cand_vj_hard5.py:3078-3086`.
- On the last load group, every lane executes `NP_READ_PROXY_FENCE()` at `:3088`, then `__syncwarp()` at `:3089`, and only lane 0 arrives on `BW_E + ws` at `:3090`.
- `BW_E` is initialized for `NW` arrivals at `:3454`, so each consumer warp contributes exactly one lane-0 arrival. The weight producer waits on that empty barrier at `:2813` before refilling the slot at `:2814-2818`.
- This restores the complete all-lane read fence → warp synchronization → empty-arrival sequence missing in hard3. `mbar_arrive1` also retains its `"memory"` clobber at `:1010-1011`.

**CHECK 1 result: both BLOCKER findings are repaired on the reviewed bytes.**

## CHECK 2 — complete CUDA comparison against decode np1b

The extracted hard5 `CUDA_SRC` has 3,568 lines; np1b `MOE_CUDA_SRC` has 3,560. The complete unified diff contains exactly seven hunks: one macro addition and six call replacements. There are no other whitespace, arithmetic, control-flow, launch, K1, K6, or K7 differences.

| hard5 location | np1b location | Remaining difference | Judgment |
|---|---|---|---|
| `:549-556` | absent after np1b `:5627` | Adds version-guarded `NP_READ_PROXY_FENCE`; CUDA ≥13.4 uses the read-only PTX form, older CUDA uses empty asm with a memory clobber | Intended read-only optimization; safe at the six audited sites. See nit 1 for the guide mismatch. |
| `:1300` | `:6372` | First skinny-ring `NP_WAR_FENCE` → `NP_READ_PROXY_FENCE` | Read-only weight slot; correct. |
| `:1602` | `:6674` | Second skinny-ring substitution | Read-only weight slot; correct. |
| `:2200` | `:7272` | Fat-unit substitution | Weight slot is read-only; separate x-stage write fence remains. |
| `:2405` | `:7477` | WSB substitution | `S.red` is separate storage, not the stage; correct. |
| `:2413` | `:7485` | Non-WSB substitution | Every lane fences/syncs before lane-0 empty arrival; correct. |
| `:3088` | `:8160` | WGS weight-ring substitution | Restores the hard3-missing ordering with the read-only form; correct. |

`NP_WAR_FENCE` remains defined at `cand_vj_hard5.py:542-548` but has **zero invocations**. All four np1b K6 invocations and the np1b K7 early return are otherwise byte-identical. Therefore hard5 is not literally byte-equivalent to np1b, but it is equivalent in the reviewed hardening behavior after accounting for the seven intended read-only substitutions above.

The complete base→hard5 diff additionally contains only the documented header/license/provenance changes, K1, the fence hardening, K6/K7, cooperative launch and binding, extension rename, and four-way prepare compilation. No dequantization, MMA/WGMMA, SwiGLU, normalization, epilogue, combine, routing distribution, output expression, or M=16 routing change was found.

## CHECK 3 — every read-only site is really read-only and lane-correct

Here “stage” means the TMA weight slot between its full wait and the empty arrival/refill. Stores to `S.red` are not stores into that slot.

| Site | Generic accesses between full wait and release | Synchronization and release | Result |
|---|---|---|---|
| Skinny ring, SKDYN copy | Scale/code loads at `:1221-1224`, `:1234`; `S.red` stores at `:1295-1298` only | All consumer threads fence at `:1300`, `CTA_SYNC` at `:1301`, then tid 0 refills at `:1302-1305` | PASS; no stage write, all reader lanes covered |
| Skinny ring, second copy | Scale/code loads at `:1521-1526`, `:1536`; `S.red` stores at `:1597-1600` only | Fence `:1602`, `CTA_SYNC` `:1603`, refill `:1604-1610`; `ring_issue_all` selects tid 0 on sm_90 at `:1044-1049` | PASS |
| Fat unit | `fat_compute_wg` reads weights at `:1909-1912`; `fat_compute` reads them at `:1979-1987`; neither writes the slot | Fence `:2200`, `CTA_SYNC` `:2201`, then `fat_issue` `:2203-2206`; its TMA issue is tid 0 at `:1760-1764` | PASS; WGMMA x and generic-LDS x are separate from the weight slot |
| WSB | Scale/code loads at `:2348-2351`, `:2359`; partial store to `S.red` at `:2404` | Fence `:2405`, `CTA_SYNC` `:2406`, tid 0 `ws_issue` at `:2407-2410` | PASS |
| Non-WSB empty arrival | Same slot loads; no stage store. The later `S.red` store at `:2422-2424` is outside the weight stage | Every lane fences at `:2413`, `__syncwarp` at `:2414`, lane 0 arrives at `:2415`; `S.wse` has `NW` arrivals at `:3372` | PASS |
| WGS weight ring | Initial/prefetch code and scale loads at `:3078-3086`; no store to the weight slot | Every lane fences at `:3088`, warp sync at `:3089`, lane 0 `BW_E` arrival at `:3090` | PASS; hard3 blocker 2 fixed |

No generic write into a weight stage was converted to the read-only macro. The full shared proxy fences remain at both skinny prologues (`:1109`, `:1456`), fat prologue (`:2128`), fat natural-x `cp.async` write → WGMMA read (`:2172`), fat drain (`:2243`), `early_issue` (`:2274`), and FAST1 (`:3409`). In particular, the fat natural-x write site did **not** get weakened.

## CHECK 4 — K6/K7, launch, shapes, rules, license, and budget

### K6 global xA/xB publication: PASS

- **xA writers:** both gather implementations store at `:2901-2902` or `:2912-2915`; every compute thread fences at `:2919`, then `CTA_SYNC` at `:2920`, before tid 0's `red.release` publications at `:2921-2928`.
- **Direct xB release:** every writer thread fences at `:2981`, warpgroup-synchronizes at `:2982`, and releases at `:2986`.
- **Split-finisher xB release:** fence/barrier/release at `:3034-3037`, as detailed above.
- **TMA issuer:** only producer lane 0 survives `:2835`; it acquires `xready`/`doneAs` at `:2856-2859`, fences at `:2862`, then issues `cp.async.bulk` at `:2863-2865`.

All other live bulk-TMA sources are prepare-time weight buffers (`ring_issue` `:1025-1040`, `fat_issue` `:1755-1769`, WGS weights `:2798-2821`, FAST1 `:3409-3425`). No third same-kernel activation publication path was found.

### K7 zero-job ranges and progress: PASS

`wgs_range` returns `g0 = g1 = 0` before any `wgs_stage_at` call at `:3215-3219`. `wgs_prefix(S, 0)` still initializes both prefix entries and totals at `:3197-3205`. Although hard3's extra defensive guards in `wgs_stage_at` and `wgs_cta_of` are gone, their invalid calls are unreachable: the former is called only below the K7 guard, and the latter only for an actual split unit at `:3174`, which requires nonzero jobs/total cost.

For `nj == 0`, routing still marks foreign positions `-1` at `:855-869`; the row prefix writes `S.jrow[0] = 0` at `:3500-3514`; gather has zero rows but reaches its common fence/barrier at `:2872-2929`; both producer stage loops are empty at `:2804-2821` and `:2840-2867`; consumer phases break without a pending flush at `:3162-3193`; all CTAs still reach the grid barrier at `:3564-3572`; and the WGS final pass writes every output row at `:3585-3644`, with all-foreign rows exactly zero.

`kernel_fn` selects the extension using the original M and then launches 384-row chunks at `:4492-4504`. Thus M=385 really exercises a WGS M=384 call followed by an M=1 all-foreign tail on the same extension. The supplied job-0271 `GATE_OK` / last-row-zero evidence covers this path.

### Cooperative launch and occupancy: PASS

- Both template instantiations use `cudaLaunchKernelEx` with `cudaLaunchAttributeCooperative` at `:3811-3835`; launch errors are checked and raised, not silently ignored.
- Cooperative mode defaults to 1 at `:3748` and is forced to 1 for every compiled extension at `:4275-4276`. `PDL = False` at `:4215`.
- The grid is the device SM count at `:4445`; kernels declare `__launch_bounds__(NTL, 1)` at `:3313-3314`, matching the one-CTA-per-SM design. The in-grid waits at `:3564-3572` therefore use a launch mechanism that validates co-residency rather than relying on a plain-launch scheduling assumption.
- There is no `okc_occ`/`cudaOccupancy` preflight. That is not a blocker here: an unsupported or oversized cooperative launch fails through the checked error path, and the passing H200 artifacts demonstrate the shipped configurations launch successfully. There is no automatic fallback to the unsafe plain launch.

### Nearby/held-out shapes and numerics: PASS by source plus existing evidence

Dispatch remains M≤4 tiny, M≤8 tiny2, M≤16 MID, M=17…63 WGS, and M≥64 big WGS at `:4492-4504`; `MID_MAX_M = 16` at `:4238`. This covers scored 1/8/16/32/128/256 and the required nearby 4/33/257/128-skewed/1 without shape-specific output caching. Chunking is shape-based and graph-safe. Arithmetic and precision are unchanged from base/np1b; all outputs are freshly allocated at `:4491` and freshly written.

If held-out scale bytes fail the exact PRMT precondition, `_scales_prmt_exact` and `_main_defines` at `:4221-4226`, `:4400-4408` select the existing non-WGS CUDA build, not a dequantized FP32 weight cache. The packed weights and same-precision fallback remain graph-safe; no new runtime branch on input values was introduced.

### Rules and persistent state: PASS

`state['w']` at `:4438-4449` contains losslessly permuted NVFP4 codes/scales, original FP32 global scales, a BF16 decode LUT, BF16 `post_norm_w`, and packed copies. Scratch at `:4472-4479` is activation/work storage. `fb_w13`, `fb_w2`, `fb_norm`, `_fallback_dense`, and `fallback_ms` are absent. `MAIN_FALLBACK_DEFINES` is a same-precision kernel configuration, not FP32 fallback state.

`kernel_fn` has no host synchronization, output cache, data-derived host branch, reference import, timing patch, network, or process creation. Compilation and the thread pool occur only in prepare at `:4452-4459`; the four modules use `ThreadPoolExecutor(max_workers=4)`. `PDL=False`, `DIAG=False`, `DIAG_VARIANTS={}`, and `DIAG_BW=False` at `:4215`, `:4239-4241`. Small-M atomic reduction nondeterminism is inherited from base, not introduced by hard5.

### Apache-2.0: PASS

The pinned upstream and modification notice are at `cand_vj_hard5.py:2-15`. I programmatically verified that candidate lines **53-253** reproduce all 201 lines of `h200/vjeux_cmp/vjeux/LICENSE` exactly. The local upstream SHA256 is `fadb138dcf234f2d07fb0a5d0a6f2d098dcdfe7fc969e2b5a91b0214fbf1ddb8`, matching `h200/vjeux_cmp/vjeux/ATTRIBUTION.md:22`; no NOTICE file is present.

### Prepare budget and existing evidence: PASS

- A stored same-path judge artifact, `problems/moe_w4a16/rebase/profiles/cand_vj_hard5.cb5a68718d314a0d.txt:1-8`, reports **5/5 tests passed**. Its log reports **`prepare_s=52.689`** at `.log:1`, far below 300 s. The JSON names the reviewed path but has no content hash, so this is corroborating same-path evidence rather than a fresh exact-byte rerun by this review.
- Supplied job **0271** evidence: changing-input soak, M=385/zero-last-row gate, and synccheck passed with `SYNC_CLEAN` / error summary 0. I did not rerun them.
- The valid performance context is job **0373**: **REAL LOSS 1.0062 [1.0032, 1.0091]**, as also recorded in `dev/research/VJAB_BUG_AUDIT_2026-10-28.md:88-96`. This is a performance cost, not a correctness failure.
- I do **not** rely on the old 1.0115 A/B number in `rebase/NOTES.md`: the audit identifies 0271's A/B arm as having measured base against hard2 due to the `AB_B_PATH` tool bug (`VJAB_BUG_AUDIT_2026-10-28.md:53-55`). That invalidates the old A/B magnitude, not the separately reported soak/M=385/synccheck gates.

## Bottom line

No correctness blocker remains. The split-unit xB fence and WGS weight-ring fence/sync are present and correctly placed; all six read-only substitutions are stage-read-only and lane-correct; K6/K7 and cooperative launch are complete; rules, Apache-2.0, nearby-shape handling, and the prepare budget pass review. The two documentation mismatches and one inherited K7-adjacent info item justify **CLEAN WITH NITS**, not BLOCKER. The measured 0373 real loss should remain a separate performance decision.
