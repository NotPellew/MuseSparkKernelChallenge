# Third submit-grade delta review: `cand_keell_p3_sow9.py`

Reviewed 2026-11-03 00:03:39 UTC, after `date -u`.

**Verdict: CLEAN for MD5 `cded28b193ab0c72cae60cf71b429000`. Blockers: none.** REVIEW2's B1 and B2 are closed for the final public `prepare()` on its normal completion path. This is a source/CPU delta clearance, not an exact-target judge, cold-prepare, replay-soak, performance, or serving-runtime approval.

Target reasserted immediately before this report: **961,770 bytes, 18,616 lines**, below the 1,000,000-byte limit. Parent verified as `cand_keell_p3_sow8.py`, MD5 `0b197a54a025bcbea7cd4bf7467d3865`, 947,129 bytes and 18,375 lines. Scope remained read-only except this report: no OKC, git, box, installs, child agents, GPU execution, or compiler invocation. All executed checks were CPU-only Python with bytecode writing disabled.

## 1. Generator and independent byte diff: PASS

From `glue_v`, I ran the requested command (with `PYTHONDONTWRITEBYTECODE=1`):

```text
python3 -I make_p3_sow9.py --check
check: cded28b193ab0c72cae60cf71b429000 961770 bytes (not written)
```

A repeated run with the target's mtime and size captured before and after confirmed both were unchanged. Independently reading the two candidates also produced the claimed parent and target MD5s above.

An independent `difflib.SequenceMatcher(..., autojunk=False)` comparison found five non-equal opcodes representing exactly the four claimed edits and no others:

- **H1:** insert the three-line p3_sow9 header at `cand_keell_p3_sow9.py:2-4`.
- **L1:** replace the one-line external-file pointer (parent line 40) with 242 comment lines at `cand_keell_p3_sow9.py:43-284`.
- **J2:** replace only the `NP5_JOIN_S` comment at `cand_keell_p3_sow9.py:18503`; the now-unused constant remains.
- **J1:** replace the timed-join/fallback structure with the unbounded join and unconditional post-join adoption attempt at `cand_keell_p3_sow9.py:18589-18598`. Two diff opcodes cover this change because the final route-log line is unchanged.

The line accounting also agrees: +3 H1 lines, +241 L1 lines, and -3 J1 lines, for 18,616 total lines. No kernel source, dispatch, numerics, weight layout, or other prepare logic changed.

## 2. B1 — closed

I independently decoded the two delimited comment blocks by removing only their comment prefixes and compared them with the upstream files after the permitted trailing-space stripping:

- `UPSTREAM_NOTICE`: **exact match**, all 33 lines, embedded at `cand_keell_p3_sow9.py:46-78`.
- `UPSTREAM_LICENSE`: **exact match**, all 202 lines, embedded at `cand_keell_p3_sow9.py:82-283`.

This includes the keell0renz copyright and the ZhimaoL/sglang, Madhavan113/ParadigmKernelChallenge, and other NOTICE entries whose absence drove B1. The separate full Nathen Fernandes MIT attribution and license remain at `cand_keell_p3_sow9.py:17930-17952`. The single public Python file now carries both required upstream texts itself; no sibling file is needed to read them.

## 3. B2 — closed on every normal return; no timed join remains active

I traced the actual captured prepare chain, not merely same-named historical definitions:

```text
prepare@18574
  -> _np5_parent_prepare = prepare@17880
  -> _np_gather_parent_prepare = prepare@17838
  -> _sow_parent_prepare = prepare@16989
```

The aliases are at `:18571`, `:17877`, and `:17835`. The policy `prepare` at `:16989-17060` constructs a fresh state at `:16992` and never calls `_mfin_prior_prepare` or `_rq_prior_prepare`. This is why the older timed joins are inactive:

- rq/gv/flush `_rqbake`: `thr.join(timeout=...)` at `:16647`, reached only through the superseded rq `prepare` at `:16780-16808`;
- diagnostic MFIN build: `th.join(timeout=...)` at `:16938`, in the superseded wrapper at `:16932-16947`.

**Timed joins remaining in the final chain: none.** A symbol-table-aware AST traversal from final `prepare`, including captured aliases and reachable helpers, covered 107 source function/class objects. It found exactly one explicit thread constructor/start pair: V5's daemon `warm` at `:18584-18585`. Its only join is `warm.join()` with no timeout at `:18589`, before adoption and the sole normal return at `:18600`. The other reachable native builders use direct `load_inline` calls and do not start a source-level Python build thread.

The V5 worker's build exception is caught inside `_bg` at `:18578-18582`, so that failure also terminates the worker and permits the join to finish. The subsequent adoption attempt may fail and clear `st['np5']`, but it cannot leave this worker running after a successful public `prepare()` return.

**Abnormal-path qualification:** if `_np5_parent_prepare(weights)` itself raises at `:18586`, control bypasses the join, so the daemon can survive while the aborted prepare unwinds. This is not the B2 normal-return hole and cannot overlap correctness or timing in a run whose prepare failed. A `try/finally` would nevertheless provide stronger cleanup on abort; see residual risks.

## 4. J1 prepare-time risk and retained evidence

`TASK.md:27` allows `prepare()` up to **300 s**; `TASK.md:124` gives the whole run **15 minutes**, compilation included. J1 removes V5's internal 230-second wait cutoff. Consequently, source now bounds normal prepare duration only by completion of the parent work, both V5 builds/imports, the remaining join, warm launches/repacking, numeric adoption checks, and synchronization. There is **no hard source-level 300-second deadline** and no protection against a hung compiler.

There is now favorable retained H200 evidence for the V5-only variant, job `1678fe27a724430f`:

- its result is `status ok`, 13/13 tests passed (`profiles/cand_keell_p3_sow6_v5.1678fe27a724430f.txt:1-8`);
- its actual log adopts both `o` and `qkv` at **212 s** (`profiles/cand_keell_p3_sow6_v5.1678fe27a724430f.log:1-5`);
- the team ledger records **prepare_s 211.8** and p3_sow6-line checks at 213.6-220.7 s (`dev/kb/judge_checks.md:75`).

Because that old-code run entered adoption rather than the `warm.is_alive()` fallback, its worker had already finished when the timed join occurred. Thus J1's unbounded join would not have added a wait on that particular draw. This is useful evidence, not an exact-p3_sow9 cold-cache guarantee. The older bf16-board two-build block of 75.7 s including timing (`GLUE_VARIANTS.md:172-174`) is secondary evidence only.

## Residual risks (5)

- **Exact-target duration remains unmeasured.** A slower or hung cold nvcc/import can now hold prepare beyond 300 s or the 15-minute whole-run limit. The 212-s V5-only result does not certify this MD5; run the required exact-MD5 judge check and inspect its `[np5]` lines and total runtime.
- **Failed builds can cost time twice.** `_bg` logs a build failure but does not publish success; after the join, `_np5_adopt` re-enters the qkv and o builders at `:18555` and `:18562`. A failed build can therefore be retried synchronously before the fallback is retained. This leaves no background worker, but consumes prepare budget. Passing the built handles or a success flag into adoption would remove that risk.
- **Abort cleanup is not exception-safe.** As noted above, an exception at `:18586` bypasses `:18589`. If cleanup on failed prepare is desired, wrap the parent call and subsequent logic so `warm.join()` runs in `finally`; this is not a normal-return/timed-work blocker.
- **Runtime async qualification remains open.** No exact-target H200 correctness run, 2,000 queued-versus-synced CUDA-graph replays per scored shape, multi-layer test, or TP8/EP8 serving test was performed here. Those gates still apply to V5's TMA/mbarrier/cluster code and the inherited async stack before submit.
- **External historical documentation is stale.** `GLUE_VARIANTS.md:145-148` and the retained local V5 logic test still describe/test the old 230-s late-build fallback. They do not alter candidate behavior, but should be updated separately to describe J1; the candidate's own J2 comment is correct.

**Bottom line:** the exact p3_sow9 diff is limited to the claimed fixes, attribution is self-contained, and no build/import thread can survive a normally returning final `prepare()` through a timed join. **CLEAN; no blockers.** Exact-MD5 judge timing/correctness and the required async soak remain separate submit gates.
