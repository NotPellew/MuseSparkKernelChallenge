# v2g, test T3 finding (BF16 split-K in the shard GEMMs): decision (Fable 5.2, 2026-11-16, 17:09 UTC)

Answer to `BRIEF_fable_t3.md` (md5 `aeafafac…`). Design only: no okc job, no box, no GPU, no git write. I ran no test.

**Read:** the brief; `evidence/t3_local/FINDING_for_fable.md` (`feee54c4…`), `gemm_shard_probe_image.json` (`d17640ef…`), `gemm_shard_image.log` (`53164383…`); `tests/gemm_shard_image.py`, `gemm_shard_probe_image.py`, the head of `capture_image.py`; the row-shard hunks of patch draft `dc39edfc…`; `llms.txt:187` (snapshot `20261111T2106Z`); `unquant.py:421-452` in the local `a55ab7d5` checkout; the ledger line of 16:55:52Z.

**Labels:** as in `DECISION_fable.md`. **Names:** "test T3" is the GEMM numerics test; "the orchestrator" is the T3 thread.

---

## 1. Decision

1. **(a). The two shard GEMMs run with cuBLAS's reductions kept in FP32**, through one small helper that sets PyTorch's flag around the call and restores it (section 4). This is a new md5; `dc39edfc` does not go to the judge.
2. **Test T3's bound does not change.** The test runs on the patched call path, at all 25 bucket sizes. Expected on the local GPU: 0 differing elements in all 50 cases.
3. (b) and (c) are rejected. (d), an H200 probe, is not needed.
4. Plan, bars and stop rule are unchanged. My odds stay at about 45 % for a scored run (CLAIMED).
5. Yannic need not look.

---

## 2. The finding, checked

- **11 of 50 cases fail, not 9** (MEASURED, probe JSON): 9 pooler sizes and 2 unpooler sizes. Six are at 1.41-1.42x; five are at 1.22x with 26.8 % of elements differing, so they pass the 1.25x limit and fail the 1 % limit. The brief's 9 is the pooler count.
- **With FP32 reduction on both sides, 50 of 50 are bit-identical** (MEASURED: rank 0's shard, synthetic weights).
- **Why cuBLAS does this (CLAIMED, the usual reason):** a GEMM with few output rows has fewer output tiles than the GPU has SMs. cuBLAS then splits the K dimension over more thread blocks to fill the GPU and sums the pieces afterwards. PyTorch's default lets it hold the pieces in BF16. 1.42 is about √2 and 1.22 about √1.5: one more BF16 rounding, of the full or of half the variance (DERIVED from the ratios).
- **The affected row counts are irregular** (MEASURED): pooler, every multiple of 128 from 512 to 1,280, plus 576 and 704; unpooler, only 512 and 640. It is a heuristic of GPU and shape. The H200 has 132 SMs against 70 here (CLAIMED from memory), so its range plausibly reaches larger row counts: the 2,048-row shards of the main 16,384 bucket could be inside it.
- **1.42x is a number for synthetic weights only** (DERIVED). With independent random weights each half of K is about 0.7 of the total. On real activations the halves can cancel, and a BF16-rounded partial sum carries an error set by the partial's size, not the total's. Test T3 has no real weights (the checkpoint is gated), so the ratio on real data is unknown and can be larger.

---

## 3. Why (a)

| option | verdict | deciding reason |
|---|---|---|
| (a) FP32 reduction in the two shard GEMMs | **chosen** | Holds on any GPU by the flag's definition: every reduction runs in the compute type (FP32) and the result is rounded to BF16 once, at the boundary stock has. A shard row is never less precise than stock's row. It does not depend on which sizes the H200 splits, nor on the weights. |
| (b) raise the gate | rejected | Fitted to this GPU's cuBLAS heuristics. The H200's range is unknown and may include 2,048 rows, where no gate helps. It breaks the team's portability rule and drops the 4,096-10,240 buckets. |
| (c) keep the bytes, widen the bound | rejected | See below. |
| (d) H200 probe | not needed | (a) makes the numerics independent of the answer. The speed effect is read from the check's TTFT. |

Why not (c):

- **The rule** (`llms.txt:187`): "no lower precision, approximations or skipped work beyond what stock SGLang does". Under (c) a 4,096-token pass gets one more BF16 rounding in both projections than stock gives the same pass. "Stock does it at 512 tokens" is a reading. With no Q&A channel the team takes the conservative one.
- **Team rule B2:** a partial sum rounded to BF16 inside the GEMM is a rounding stock does not have at that pass.
- **Process:** a failed bound is not widened to pass. Yannic's record replaced stage 3 by tests T1-T7 as specified.
- **Unknown size:** how many buckets on the H200, and how large on real weights (section 2). The agreement gate would be the first measurement, with only two md5s allowed at the judge.
- **It is not the same as C3.** The expert sum's order (T4: 42.5 % of elements) reorders the same number of BF16 roundings, so precision is equal. Split-K in BF16 adds roundings, so precision is lower. The rule is about precision, not about bit-equality.

---

## 4. How exactly

`models/muse_spark.py`, after `_ROW_SHARD_MIN_TOKENS`:

```python
def _row_shard_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """BF16 GEMM of one rank's token rows, with cuBLAS's reductions kept in FP32.

    A shard has 1/tp_size of the rows. At some row counts cuBLAS then picks a split-K kernel that holds its
    partial sums in BF16 (PyTorch allows that by default), which it does not pick for the replicated GEMM at
    the full row count. Disallowing it here keeps a row's result independent of the sharding. PyTorch reads
    the flag when the GEMM is issued, so a captured graph keeps the choice made at capture.
    """
    matmul = torch.backends.cuda.matmul
    allowed = matmul.allow_bf16_reduced_precision_reduction
    matmul.allow_bf16_reduced_precision_reduction = False
    try:
        return bf16_gemm_dispatch(x, weight, None)
    finally:
        matmul.allow_bf16_reduced_precision_reduction = allowed
```

- **Two call sites**, replacing the direct `bf16_gemm_dispatch` calls in the `row_shard` branches of `_forward_experts` and `_reduce_and_unpool`. The collectives stay outside the helper. Nothing else changes; no other file changes.
- **CUDA-graph capture:** cuBLAS chooses its kernel on the host when the GEMM is issued, and capture records that kernel's launch. A replay runs no host code, so the choice made at capture holds for the graph's life, and the flag's value at replay does not matter. The flag is back at its previous value when the helper returns, so no global state outlives the call. (Per-call read: MEASURED in eager mode, the probe flips the flag between consecutive calls and the result follows. Under capture: DERIVED; test T3c measures it.)
- **Process-global flag:** each TP rank is its own process, and the forward, including the router's side stream, runs on one Python thread (CLAIMED; the reviewer checks). If another thread issued a BF16 GEMM inside the window, that one GEMM would get an FP32 reduction: more precise, not wrong.
- **New invariant I9** (reviewers, blocking tag: rules compliance): the flag is assigned only inside `_row_shard_gemm`, in the try / finally pair; the helper is called only in the two `row_shard` branches; those branches do not call `bf16_gemm_dispatch` directly.
- **C4 becomes:** a shard GEMM row is computed with FP32 reductions and one rounding to BF16. It equals the replicated row bit for bit on the test GPU (test T3) and is never less precise than stock's row on any GPU (DERIVED from the flag's definition).
- Not chosen: the flag set once at startup (it would change every other GEMM in the server, decode included: I2); an FP32 or TF32 GEMM with a cast (another kernel family, FP32 weight copies).

---

## 5. Is it allowed and stock-like?

- **Allowed** (my reading of `llms.txt:187`): it lowers no precision, approximates nothing and skips nothing. Where cuBLAS would have used a BF16 reduction, the shard GEMM is at stock's full-pass precision instead.
- **Stock-like:** it is a documented PyTorch numerics switch (PyTorch notes, numerical accuracy: reductions are "typically done ... in single-precision"; the BF16 flag "is turned on by default"). SGLang already carries the same flag as a server argument in its multimodal runtime (`multimodal_gen/runtime/server_args/server_args.py:491`, MEASURED by grep at `a55ab7d5`; the builder reports the same at `297e54fd`).
- **PR text, one sentence more (3.6):** "The shard GEMMs disallow cuBLAS's reduced-precision reduction, so a row's projection does not depend on the shard's row count; measured bit-identical to the replicated GEMM at all 25 sizes on <GPU>."
- **Residual, stated openly:** if stock's own replicated GEMM used a BF16 reduction at some bucket on the H200, v2g's rows there would be the more precise ones and differ from stock's. Unlikely at 4,096 rows and more (CLAIMED); not measurable without an H200.

---

## 6. Test T3's bound and the test changes

**Bound: unchanged** (at most 1 BF16 ulp outside the 1e-3 x RMS band; at most 1 % of elements differ; shard error at most 1.25x the replicated rows' error). Expect 0 differing elements. A nonzero count inside the bound passes and is reported to the orchestrator before the check.

| # | change | pass |
|---|---|---|
| T3 | Shard side through the tree's `_row_shard_gemm`; replicated side through `bf16_gemm_dispatch` at the process default (stock's call). All 25 buckets, both GEMMs, all 8 shards. Assert the flag is at its default after every call. | the unchanged bound, 50 of 50 |
| T3 controls | (1) the helper without the flag write: must fail at 4,096 (MEASURED today on `dc39edfc`). (2) the helper without the restore: the default-flag assertion must fail. | both fail |
| T3c, new | **Capture.** `_row_shard_gemm` alone in a CUDA graph (SGLang's breakable capture too, if cheap), pooler at 512 and 1,024 rows, unpooler at 512, real-valued data, 3 inputs replayed in turn, against the eager replicated rows at the default flag. Flag at its default after capture and after replays. Control: the same capture with the plain dispatch must differ. If the control does not differ, report "no power under capture"; the claim then rests on section 4's argument. | the unchanged bound; expect bit-identical |
| CPU, with T2 | A stub dispatch sees the flag False, the flag is restored after a return and after an exception, and a previous False stays False. AST check of I9. | pass |
| T3d | At the 25 shard sizes the dispatch reaches `F.linear` on Hopper (the GEMV route's size limit), by assertion or by file:line at `297e54fd`. | stated |
| T7 | Unchanged. Its data are integers, so it cannot see the flag; add only the default-flag assertion after capture and replays. | as before |
| report only | Graph-replay time of the shard GEMM with and without the helper at 512, 1,024 and 2,048 rows, labelled "sm_120, not the H200". It must not delay the build. | - |

- Synthetic weights are enough here: the claim is equality by kernel choice, which depends on shapes and flags, not on values (DERIVED). Under (c) they would not have been.
- `dc39edfc`'s result stays on file as FAIL, as written. The new md5 gets its own evidence directory and restarts stage 1 (T1, T2 and the identity tests again; they are quick).

---

## 7. Odds, plan, stop

- **Speed (CLAIMED):** the helper can cost time only where cuBLAS would have split. The shard GEMMs are 0.36 ms of a layer-chunk at 16,384 tokens (DERIVED, `DECISION_fable.md` 2.1). If they ran 30 % slower: +0.11 ms against case B's net of -1.4 ms, so c16 about 1.206 instead of 1.21. At twice as slow: about 1.196, still above the 1.180 bar. The collectives' rate remains the unknown that decides.
- **Agreement gate:** with (a) the projections add no difference against stock on the test GPU. The exposure this finding showed is closed in the bytes instead of being left to the check.
- **Plan:** about 15 lines and about one hour. The Nov 18 06:00 UTC deadline, the bars and the stop rule stand. v2g is not stopped.
- **(c) stays closed as a speed lever:** if the check shows the helper costs time, it is not taken out.
- **Back to me, with no workaround,** if the new md5 fails test T3 or T3c at the unchanged bound while the controls behave. That case would need Yannic (an H200 probe or a waiver).

---

## 8. Should Yannic look?

**No.** No bound is widened, no stage is waived, and there is no box or cost. His record of 16:55:52Z is for "the v2g md5 (once frozen)" and names the real-GEMM numerics test, which stays as specified. The orchestrator logs `dc39edfc`'s failure as written and gives him one line in the next briefing.

---

## 9. Not verified

1. The H200: which row counts split there, and what the helper costs there.
2. PyTorch's C++: my fetch of `CUDABlas.cpp` was cut before the BF16 `gemm`. That the flag is read per call rests on the builder's probe; that it maps to cuBLAS's "disallow reduced precision reduction" math mode is from memory (CLAIMED). The cuBLAS sentence ("forces any reductions ... to use the accumulator type") came back as a summary, not verbatim.
3. That the choice made at capture is what replays: an argument until test T3c runs.
4. Other threads issuing GEMMs in a rank's process during the helper's window: not grepped.
5. `unquant.py` read at `a55ab7d5`, not `297e54fd`.
6. The SM counts (70, 132) and every statement about cuBLAS's heuristics.
7. Whether cuBLAS under the flag wants more workspace on the H200. On the test GPU the bit-identity suggests a kernel without split (DERIVED).
