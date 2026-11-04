# G3 pre-check review: p3_sow9n

Reviewed 2026-11-03 00:03:07 UTC, after `date -u`.

**Verdict: CLEAN (OK to check). Blockers: none under BRIEF_G3_REVIEW.md.** This gates an off-board check only, not a submit, race-free execution, timing acceptance, or serving qualification.

Target: `cand_keell_p3_sow9n.py`, **MD5 `a3c1d46f85202c4471908e24ebec86f1`**, **961,090 bytes** (MEASURED by reviewer CPU checks). Target and parent hashes were checked at intake and again before writing. All candidate references below use this target's line numbers unless another file is named.

Read the G3 brief, root/decode TASK and AGENTS, generators and builder notes/audit, original upstream source, Kimi's p3_sow8 review, and the three standalone Sol reviews. Verified the requested deltas against source. No OKC, git, box, install, compiler invocation, GPU execution, or child agent was used. The sole repository write is this report.

## Exact source and composition checks

**MEASURED reviewer CPU checks:**

- Ran `python3 -I glue_v/make_p3_sow9.py --nov6 --check` from the keell directory. It printed the exact target MD5 and 961,090 bytes, explicitly **not written**. The actual target's MD5 matches that generated digest. The parent is `cand_keell_p3_sow7.py`, `a9bbabcb4e5469279c65ee7ebe6fa56c`.
- The complete parent-to-target byte diff contains only H1 (the three added header comments at `:2`), L1 (the embedded NOTICE/license replacing the sibling-file pointer at `:43`), J2 (the unused constant's comment at `:18492`), and J1 (the final prepare's join/adoption control flow at `:18577`). Comparing every top-level AST statement finds exactly one executable change: the final `prepare`. All native-source constants and code-generation functions are unchanged.
- Independently removed the comment prefixes from both embedded texts and compared them with `UPSTREAM_NOTICE` and `UPSTREAM_LICENSE`: all text matches, with trailing whitespace normalized by the generator. The keell0renz copyright and ZhimaoL/sglang and Madhavan113 entries are present; the existing v18 MIT notice remains at `:17926`. L1 closes Kimi B1 for the single-file artifact.
- Compared p3_sow9 -> p3_sow9n with p3_sow8 -> p3_sow7. Outside the provenance headers, all three removal edits are identical: the V6 macro/default and conditional early-publication edits inside `MOE_CUDA_SRC`. No extra device or host change is hidden in the no-V6 sibling.
- Ran the p3_sow7 generator with `-B -I --check`; it reproduces its pinned MD5 without writing. Compared every p3_sow7 top-level AST node against p3_sow6 and the V2/V4b/V5 standalone files: exactly one substantive stack-only node exists, `_graft_after_attention`. Independently combining the two standalone edits reproduces that node exactly: V4b inserts the route branch (`:12864`), and V2 removes the small-T short-circuit before boundary 2 (`:12910`). Their edited regions are disjoint.
- V5 remains an appended prepare/dense wrapper, restricted to qkv/o at T=128 (`:18595`). V2's full-width boundary selection and V4b's FP32-logit route consume the same parent interfaces. `MOE_CUDA_SRC` is byte-identical to p3_sow6; the active MoE selectors/defines match the parent. No V2/V4b/V5 implementation references or requires V6's publication change. The V6 name in the header documents an unapplied slot only.

The composed source preserves the separately reviewed precision and portability boundaries: FP32 router activation/logits at T<=8; full-width boundary-2 consumption after the dependency wait; materialized BF16 dense outputs before their consumers; no o-projection norm sums before TP all-reduce; and one expert-weight layout per prepared layer. Removing V6 changes none of those interfaces. This is source-composition evidence, not a new hardware test of the stack.

## J1: final prepare lifecycle

**No candidate-owned build/import worker survives a successful return from the final prepare. There are no remaining timed joins in its active chain.** Captured aliases resolve as follows:

```text
prepare                         :18563  V5
  _np5_parent_prepare           :17869  persistent gather wrapper
    _np_gather_parent_prepare   :17827  SOW wrapper
      _sow_parent_prepare       :16978  portable base prepare
```

The base performs its required builds/imports synchronously. SOW installs synchronously. The sole explicit worker reachable from this chain is V5's `_np5_thr.Thread` at `:18573`, whose target calls the two synchronous builders through `_np5_build` (`:18502`). `warm.join()` at `:18578` completes before adoption, numerical checks, or return. A failed worker is also joined; adoption can re-enter its builders synchronously, and an adoption exception clears the optional routes. No background worker publishes state.

An AST traversal resolving captured function aliases reached **107 global helper/class definitions** (MEASURED CPU source analysis). It found only that worker/start/unbounded-join sequence on the final prepare graph. The file retains these **inactive** timed joins:

- `:16636`: `_make_chen`'s nested `_rqbake`, joining the rs128 worker with a prepare-budget-derived timeout. Its old prepare wrapper is at `:16769`; final base prepare bypasses it.
- `:16927`: the old MFIN wrapper's 195-second-derived join. Final base prepare at `:16978` replaces this wrapper outright; `MFAB_LAYER` is also False.

The original parallel-build prepare (`:11589`, worker construction `:11633`) is likewise bypassed; its join at `:11637` is untimed anyway. Calling `_make_chen()` at import constructs its definitions/dictionary, without starting `_rqstart`.

**MEASURED reviewer CPU controls:** executed only the AST-extracted final wrapper with inert builders/parent/CUDA stand-ins and real CPU worker events. Unarmed, delayed-build, worker-exception and adoption-exception cases all left no worker alive after normal return; adoption was reached only after join. A fifth case confirms the exceptional-unwind limitation in residual risk 2. No candidate import, compiler, or CUDA initialization occurred.

## Preparation evidence and optional preflight

**Retained MEASURED evidence, not reviewer runtime:** `profiles/cand_keell_p3_sow6_v5.1678fe27a724430f.log:1-5` records both numeric checks and adoption of `['o', 'qkv']` at a rounded **212 seconds**. This was the successful-build branch, so J1 adds no waiting on that observed path. The exact **prepare_s 211.8 seconds**, and p3_sow6-line **213.6-220.7 seconds**, are **CLAIMED here from the task and the retained summary `dev/kb/judge_checks.md:75`**; the retained profile JSON does not expose prepare_s. Those predecessor observations support a check but do not measure p3_sow9n's cold preparation or prove its 300-second limit (`problems/decode_layer/TASK.md:27`).

Skipped the optional new compile-only preflight: the target changes no device source or code generator versus p3_sow7. **MEASURED comparison of retained compiler receipts:** p3_sow6 and p3_sow7 both record PASS, with identical canonical kernel keys and SASS hashes for all **88** stock kernels. Those receipts exclude the appended V5 modules and the changed router module; separate retained compiler evidence was already reviewed for the standalone variants. This review performed **zero compiler invocations and zero GPU launches**; it makes no new compile/runtime claim.

## Residual risks

- Exact-target cold prepare and the complete 900-second decode run remain unmeasured. An unbounded join exposes a genuinely slow/hung compiler to the judge's timeout, and a failed background build may be retried synchronously by adoption. The predecessor evidence does not show a high-likelihood timeout; it is not a hard budget guarantee.
- **Exceptional unwind is not joined:** if `_np5_parent_prepare` raises at `:18575`, control never reaches `warm.join()`. The CPU negative control confirms that the worker can remain alive after that exception. No usable state is returned and the run fails, so this does not recreate Kimi B2's normal-return overlap with capture/timing. For cleanup on every exit, put the worker join in a `finally` covering the parent call; J1's absolute comment is broader than its guarantee.
- Exact-target H200 graph execution, full-decoder numerics, and interactions among V2/V4b/V5 remain for the check. Python fallback cannot recover a hung native kernel or sticky CUDA fault.
- The required H200 2,000 queued-versus-synchronized replay soak per scored shape remains a pre-submit gate for the inherited async/PDL/cluster paths. G3 permits this check before that soak.
- A serving port must provide/order real TP all-reduce and all-gather and preserve state/scratch ownership across layers and requests. Source portability does not establish integrated TP8/EP8 serving or concurrent reuse of one prepared state's scratch.
