# v2g-r1 confirmation review (Opus 5.5), 2026-11-16 ~19:58 UTC

Target: `patch.diff`, md5 **`b74ab50871dffaa5ac1d7f9aef3d05f4`**, 191,520 B (MEASURED, `md5sum` / `stat`; equals `git show HEAD:` and `MD5SUMS:589`).
Base for comparison: `047ddc3bebe3e41e4b6b57b5e1781580` (`git show HEAD~:…/patch.diff`, MEASURED md5).
Scope: confirmation only of r1's fix for Sol F1 / my N1. Read-only; no GPU, okc, box or git writes.

## Verdict: SUBMIT-READY

No finding tagged VERDICT, SCORE, RULES or HANG.

## 1. The diff touches only `_row_shard_gemm`: confirmed

`diff` of the two patches (MEASURED) shows:
- the `muse_spark.py` `index` line (`84a1709` -> `cdf23bf`);
- the first hunk header, `+6,23` -> `+6,28` (5 more lines);
- the `_row_shard_gemm` docstring (2 lines reworded, 2 added) and body (save as a tuple; set `(False, allowed[1])`);
- the later hunk headers' new-side line numbers, each shifted by +5 (463->491, 613->644, 705->744, 774->843, 806->876, 1359->1438). Their contents are unchanged.

No other file or hunk changes. `check_patch.py` on r1: CLEAN (+3,560 / -3, longest 367 / 400, MEASURED).

## 2. The helper is correct: confirmed

Code (`patch.diff:3650-3672`):
```python
allowed = (matmul.allow_bf16_reduced_precision_reduction,
           matmul.allow_bf16_reduced_precision_reduction_split_k)
matmul.allow_bf16_reduced_precision_reduction = (False, allowed[1])
try:
    return bf16_gemm_dispatch(x, weight, None)
finally:
    matmul.allow_bf16_reduced_precision_reduction = allowed
```
- **Both fields saved and restored.** In the pinned torch 2.14.1+cu130 (`.venv-judge/.../torch/backends/cuda/__init__.py:173-182, 202-208`, read), the two getters return the two fields of `_get_cublas_allow_bf16_reduced_precision_reduction()`. The setter takes a 2-tuple of bools and passes both fields to `_set_…(rp, splitk)`, while a bare bool would mean `(v, True)`. Restoring with the saved tuple therefore writes back both fields exactly. A CPU-only run of this exact sequence with the pinned torch (MEASURED, this review): `(F,F)` -> inside `(F,F)` -> after `(F,F)`; `(T,T)` -> `(F,T)` -> `(T,T)`; `(F,T)` -> `(F,T)` -> `(F,T)`; setting `(T,F)` raises RuntimeError.
- **Restore on exception.** The `finally` runs on both return and raise. Restoring cannot raise itself: it writes back a state PyTorch already accepted, and `(T,F)` cannot be the saved state. T2's fail-first run covers this case (047ddc3b 10/11, with `(F,F)` coming back as `(F,T)` after return and after raise; r1 11/11; `evidence/r1_failfirst/`, MEASURED).
- **FP32 reduction during the call.** The first field is False inside the call in every case, as in 047ddc3b.
- **Split-K never loosened.** Inside the call the split-K field is the caller's own value. With the default `(T,T)` the GEMM sees `(F,T)`, byte-for-byte the state 047ddc3b set, so T3 / T3c / T7 and the speed case are unchanged.
- **Graph capture.** Unchanged in kind: one host-side global is read when the GEMM is issued and restored right after. No sync, no `.item()` and no value-dependent branch is added. The gate still excludes the compile path. The router GEMM on the side stream is issued outside the set/restore window, as before.

## 3. Earlier review unchanged

My `REVIEW_final_opus.md` findings stand. N1 is now resolved in the code and in the docstring wording. N2 and N3 are docs-only changes (REPORT says they were added to PR_DESCRIPTION; I did not re-read that text, since it does not affect a verdict). Stage 1 on r1: `STAGE1_SUITES PASS (31 of 31)` and `NEGATIVE_CONTROLS ALL CAUGHT (47 of 47)` (MEASURED, grep of `evidence/stage1/`). The only `STAGE1_SUITES FAIL` lines come from the negative control N6, which is meant to fail. T6 was not rerun, which is acceptable: at TP1 the helper never runs.

## Notes (none blocking)
- none tagged. The 8-rank NCCL path is still unverified locally, as for 047ddc3b; the first real 8-rank run is stage 4.

**Verdict: SUBMIT-READY. Blocking findings: none. md5 `b74ab50871dffaa5ac1d7f9aef3d05f4`.**
