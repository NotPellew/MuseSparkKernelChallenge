# Independent correctness review: stack8d v2 delta

**Verdict: FINDINGS**

Scope: only the delta from git commit `1fea004` in `cand_stack8d.py`, `repro/judge_soak.py`, and `s8d_jobs.sh`. Read-only source review; no compiles, GPU runs, `okc`, or git writes. Reviewed MD5s match the brief: candidate `1c73881733467fb67222300e3d266b92`, soak `cec747ec3e415c6914d852b2a6f47198`, jobs `b8d1bf461b59a85692286ffa5d3279e3`.

## New findings

### F3 — The captured-path diagnostic is stale when the agent-attention exception fallback is taken

**Verified by reading:** `problems/decode_layer/stack/cand_stack8d.py:15025-15028` implements `_kernel_fn_fa3` with `st2 = dict(state)`. The exception path selects it at `cand_stack8d.py:15055-15059`. The new `state["np_last_path"]` assignment at `cand_stack8d.py:15402-15403` therefore updates only the shallow copy on that path. `problems/decode_layer/stack/repro/judge_soak.py:71-77` reads `np_last_path` from the original `state` after capture, and `judge_soak.py:126-127` prints it as the captured path.

**Concrete failure scenario:** the warm-up call at `judge_soak.py:71` takes agent attention and records `T=8 O1 + rw8 epilogue` in the original state, but `_decode_attention7` raises during graph capture. The captured graph then takes FA3 with O1 off and the consumer epilogue, while its new path string is stored only in `st2`. The soak prints the stale warm-up O1/rw8 path and can still print `ALL OK`. The comment at `judge_soak.py:77` is **CLAIMED** to identify “the epilogue the captured graph replays”; that is false for this fallback case. This is a diagnostic defect, not a demonstrated numerical-kernel defect.

### F4 — `san` exits successfully when a correctness case prints `FAIL`

**Verified by reading:** `problems/decode_layer/np2rr_v2b/san_w4.py:31-33` turns a failed `lc.check` into a `FAIL` line but does not raise or set a nonzero exit status; normal termination reaches `SAN DONE` at `san_w4.py:34-36`. `problems/decode_layer/stack/s8d_jobs.sh:68-70` sets `FAIL` only for a nonzero process status, a `Traceback`, or a missing sanitizer `ERROR SUMMARY: 0 errors`. It merely counts `^FAIL` lines in an informational `echo`, then exits with the unchanged variable at `s8d_jobs.sh:86-87`.

**Concrete failure scenario:** one case has a numerical/routing mismatch (`lc.check` returns false) but synccheck reports zero synchronization errors. The driver exits 0, emits no traceback, and the log contains both `FAIL rr=...` and `ERROR SUMMARY: 0 errors`. The job prints `S8D JOB san ... DONE fail=0` and exits 0. This contradicts the **CLAIMED** “exit 1 on any failed step” contract at `s8d_jobs.sh:3,10`.

### F5 — `ab` also retains false-success paths despite the new exit-status contract

**Verified by reading:** `problems/decode_layer/rebase/lab/ab_block.py:84-98` records a failed reference check as `ok=False` and prints `BAD`, but still writes its JSON and prints `BLOCK DONE` at `ab_block.py:101-103`, with normal exit status. In `problems/decode_layer/stack/s8d_jobs.sh:78-79`, a failed block pipeline is consumed by `|| echo "... FAILED"` without setting `FAIL`. The only new A/B validity check is that a nonempty verdict file exists (`s8d_jobs.sh:82-83`), followed by `exit $FAIL` at `s8d_jobs.sh:86-87`.

**Concrete failure scenario:** a candidate produces a wrong output in an otherwise complete A/B run. `ab_block.py` prints `BAD` but exits 0 and writes all blocks; merge/abstat produce a nonempty verdict, so the job exits 0 despite the failed correctness check. Separately, if a block process crashes, its `|| echo` returns 0 and leaves `FAIL=0`; remaining or stale block/verdict files can still satisfy line 83. Thus the **CLAIMED** any-failed-step behavior at `s8d_jobs.sh:3,10` is not implemented for `ab`.

## Original F1/F2 recheck — fixed by reading

- **F1 carried term and denominator are corrected.** `problems/decode_layer/stack/cand_stack8d.py:15178-15182` computes `a1 = sqrt(clamp(sigmoid(-w1)*(1+sigmoid(w1)), min=1e-3))` and the analogous `a2`, with `w = gate/0.3`. These are the formulas in `problems/decode_layer/reference.py:339-344`, using the corresponding attention/FFN gates assigned at `cand_stack8d.py:14562-14563`. The new `carried = a1*a2*data["stream"]` and `e2 = ||new_s2-ref_s2||/||ref_s2-carried||` at `cand_stack8d.py:15218-15219` now match the judge's carried term and residual-update comparison at `reference.py:651-659`.

- **The stream used for `carried` remains the original input after both calls.** The two calls occur at `cand_stack8d.py:15194,15202`. Their stream uses are inputs to separate output buffers (`cand_stack8d.py:15324,15333-15344,15364-15365`). The O1 C++ globals are `const float*` (`cand_stack8d.py:10477,10483`) and are read at `cand_stack8d.py:10808,11016`; the Triton paths load `STREAM` at `cand_stack8d.py:13817,13847,13972` and store only to distinct `S1OUT`/`HOUT` buffers. No in-place write to `data["stream"]` was found on either path.

- **Precision qualification, not a separate finding:** the check evaluates coefficients and the product in FP64 and then casts `carried` to FP32 (`cand_stack8d.py:15178-15182,15218`), whereas the judge uses FP32 (`reference.py:341-343,653`). Thus this is mathematically the requested formula, not a bit-for-bit reproduction of the judge's rounding sequence. No concrete threshold misclassification from that rounding distinction was established in this source-only delta review.

- **F2 predicate refactoring is equivalent.** With `v2=True` or non-None `gate`, both versions reject O1. Otherwise `_np_o1_static` at `cand_stack8d.py:15109-15119` contains exactly the old remaining state/T predicates, including `_np_rr_use(state,T,False)`, and `_np_o1_use` applies the unchanged per-call stream checks at `cand_stack8d.py:15122-15128`. The helpers read but do not mutate the selection state. The `[path]` line uses that same static predicate per T at `cand_stack8d.py:14676-14679` and now explicitly distinguishes the FA3 consumer fallback.

- **The new path-string assignment has all names defined and does not alter kernel selection.** `T`, `gate`, and `o1` are defined at `cand_stack8d.py:15309-15320`; final `rr` is defined at `cand_stack8d.py:15348-15401`. The assignment at `cand_stack8d.py:15402-15403` is diagnostic only; no candidate code reads `np_last_path`. F3 concerns which state object receives it on one fallback, not an undefined name or a kernel-path side effect.

## Other harness checks — no additional finding

- `problems/decode_layer/stack/repro/judge_soak.py:38-39,108` allocates `65536 x 1024` FP32 values (256 MiB), reduces dimension 0 into the correctly shaped 1024-element sink, and queues the reduction on the current stream. The b2b loop at `judge_soak.py:104-116` contains no host synchronization; its synchronization and checks are after the loop at `judge_soak.py:117-121`.
- The gate prerequisite at `problems/decode_layer/stack/s8d_jobs.sh:30` still matches the new line: both `O1 ON at T [...]` and `O1 OFF` retain the exact `[path] T <= 8: O1 ON/OFF` prefix. The new smoke mode checks process status, tracebacks, and its final `JUDGE SOAK b2b ALL OK` marker at `s8d_jobs.sh:55-58`; no smoke-specific false pass was found.
