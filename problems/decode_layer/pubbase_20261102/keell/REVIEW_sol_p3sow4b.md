# G3 short delta review: cand_keell_p3_sow4b.py

Reviewed 2026-11-02 15:13:15 UTC, after `date -u`.

**Verdict: CLEAN (OK to check). Blockers: none.**

Target MD5 independently verified first and again at closure: `e561aaf435a21443cf14ff5c2bfb2474`. Parent `cand_keell_p3_sow2.py`: `a60ebd60e0ebb5f96bf2a3aa45cb5f0d`. Scope is the requested C1 delta without L2, under the G3 off-board check gate. This does not approve a submit or qualify H200 runtime/serving behavior.

## Checks

1. **Exact delta confirmed.** The complete parent-to-target diff contains only three header comments (`cand_keell_p3_sow4b.py:2-4`), the C1 dispatch comment (`:16515`), and the predicate at `:16516`: `16 < M <= 32` becomes `4 <= M <= 32`. Independently reconstructed the target in memory from the pinned parent using the literal C1 patch data in `make_p3_sow4.py` and the header in `make_p3_sow4b.py`; the result is byte-identical. Reversing the patch/header recovers every parent byte. All three `MD5SUMS_p3_sow4b` entries match. **MEASURED artifact size: 895,875 bytes.**

2. **Outer ranges unchanged without L2.** `SOW_MAX_T` remains 3 (`:16608`), and the final `_moe` wrapper (`:17365-17368`) still returns installed SOW only at T<=3; otherwise it delegates to the patched parent. T<=3 therefore retains SOW, or main when SOW is absent. T=4..32 selects b4; only T=4..16 changes selection relative to p3_sow2. T>=33 and M=None retain main. `_graft_after_attention` and `_sow_install` are AST-identical to p3_sow2; all sixteen large embedded source strings are unchanged. There is no L2 routing integration or altered SOW consumer in this delta.

3. **The previously reviewed C1 context is preserved.** `MOE_CUDA_SRC`, `MOE_CPP_SRC`, `MOE_DEFINES`, and the active `_ma_prepare` are identical to reviewed p3_sow4. The dispatch still adds only `-DOKC_B4FIN=1` to the same WGS family and per-layer scale suffix (`:16517-16520`), using the single bank at slots 12/13 (`:16502-16504`). Prepare still builds main and b4 with `_moe(1, st)` and `_moe(32, st)` (`:16560-16561`), so widening the runtime interval adds no build. The b4 launcher admits M<=32, reserves its partials outside live y rows, and retains cooperative residency/status checks (`:6908-6972`). Its sum-of-squares partials retain the repaired BF16 GEMM2 and gain boundaries (`:5948-5968`), also checked against upstream. Its finalizer (`:6620-6680`) is the same one examined in `REVIEW_sol_p3sow4.md`. Removing L2 changes none of those dependencies. No additional precision, router, collective, weight-layout, harness or timing change is present.

## Verification evidence

- **MEASURED independent CPU:** executed the actual extracted two-function dispatch chain with stubbed builds for 6,150 parent/target comparisons: M=None and T=1..1024, SOW installed/absent, and three suffix configurations (empty, PRMT/plain, PRMT/SC6). Only T=4..16 changes main -> b4. WGS flags, scale suffixes, main/b4 cache reuse, state=None behavior and Marlin-only rejection remain intact. This validates host dispatch, not device execution.
- **Existing builder receipt, inspected rather than rerun:** `cand_keell_p3_sow4b.preflight.json` reports PASS against p3_sow2 with no flags. No compiler or GPU test was launched in this review.
- An initial CPU review script used the nonexistent label `MOE_SRC` instead of `MOE_CUDA_SRC` and stopped with KeyError after exact reconstruction passed. Correcting that review-script lookup yielded the passing source comparisons and dispatch controls above; candidate bytes were untouched.

Read the shared brief, root/decode TASK and AGENTS, builder notes/generators/manifest, prior p3_sow2/p3_sow4 reviews, upstream audit, and relevant target/upstream source. No OKC, git, box, installs, GPU execution, compilation, or child agents. The only repository write is this report.

## Residual risks

- Exact-target H200 numerics, empty/skewed routes, driver/PDL behavior, cold prepare duration and performance remain unverified by this source/CPU delta review. FP32 sum-of-squares association differs between main and b4; the judge check remains necessary.
- The prescribed 2,000 queued-versus-synced replay soak, including newly selected b4 shapes and inherited async changes, remains required before a submit. It does not block this G3 check.
- Prior parent/source reviews and existing compiler receipts do not establish TP8/EP8 serving qualification or race freedom.
