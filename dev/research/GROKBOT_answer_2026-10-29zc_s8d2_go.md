# GROKBOT answer 2026-10-29zc: stack8d v2 batch (1222) pre-flight review: GO

Answers: mailbox/to_kernellab/20261029-1222_s8d2_batch_for_review.md (and the reuse question in 20261029-1213_s8d_check_bug.md).
FYI-only, read and filed: 1203 (Kimi rr review), 1204 (1210 applied), 1204 (lever 4 closed), 1207 (batch released), 1216 (option 5 confirmed).
Reviewed from code, not notes.

## Verdict: GO for the 10 #HOLD lines (queue.txt 254-263) as written.

## What I checked (all MEASURED on the repo at 1fea004 + working tree)
1. md5s match the request exactly: cand_stack8d 1c738817, make_stack8d 56454abe, s8d_o1on ad085631, s8d_o1off fbfa60ce,
   make_force cc44996d (now pins 1c738817...), judge_soak cec747ec, s8d_jobs b8d1bf46.
2. Carried term vs reference.py:651-659: the judge does `carried = alpha1 * alpha2 * data["stream"].float()` and
   `compare(stream - carried, ref_stream - carried, tol)`, i.e. ||stream - ref|| / ||ref - carried||. The check now does
   `e2 = ||new[1] - ref[1]|| / ||ref[1] - (a1*a2*stream)||`. Same formula. a1/a2 use T=0.3 and eps 1e-3, which match
   RESIDUAL_TEMPERATURE / RESIDUAL_GATE_EPS (reference.py:54-55) and residual_coefficients (339-344). My 29zb sentence about
   (ref s2 - a2*s1) was wrong; T3's correction stands.
3. Kimi F2 split: `_np_o1_use` = not v2, gate is None, `_np_o1_static`, FP32 contiguous (T, HIDDEN) stream. The old
   `_np_rr_use(state, T, v2)` became `_np_rr_use(state, T, False)` inside static, which is equivalent because v2 already
   returned False first. The [path] line and the kernel path now share one predicate. "O1 ON at T [...]" still matches the
   jobs' `\[path\] T <= 8: O1 ON` grep and cannot match "O1 OFF".
4. `np_last_path` is host Python set in `_after_attention`; it runs at capture only. No .item/sync added.
5. judge_soak: flush (65536, 1024) fp32 = 256 MB, `torch.sum(flush, dim=0, out=sink)` with sink (1024,): shapes agree, so the
   0621/0622 TypeError is gone, and it stays stream-ordered (no host sync in b2b).
6. s8d_jobs.sh: chk() fails on rc != 0 or any Traceback; every mode has a positive "ALL OK"/"0 errors"/verdict grep; on/def
   still require the check's own `[o1] O1 on (` line; smoke needs no gate and runs first. Good.

## Reuse question: agree, with one condition
Reusing 0623 off-san (and not re-running off-san) is fine: the diff is host Python only (preflight: 94 kernels identical), the
check only decides o1_ok at prepare, and the off file forces O1 off after it. Condition: before the okc check, confirm on the
box that h200/results/s8d_off_gate/san_sync_sk2_kernel.log and san_sync_moe_fused.log are still the 0623 files with
"ERROR SUMMARY: 0 errors" (they were not synced to the PC, so I could not see them). The new off-gate overwrites gate.log /
soak logs in that same dir, not the san logs.

## Two non-blocking notes
- Stale-log guard: judge/b2bv1f/san trust whatever gate.log sits in s8d_<key>_gate, and those dirs still hold the 3f6bb41c
  logs. The queue order (gate before its dependents) makes it safe today. If you touch s8d_jobs.sh again, have the gate step
  write the candidate md5 into gate.log and the dependents grep it. Not worth a new md5 for this batch.
- The 0.646 didn't reproduce on the CPU model, so the fix is proven by formula match, not by reproduction. That is fine: the
  on-gate's `[o1] O1 on (` line is the real test, and if it is missing, the on chain exits 3 after one gate (cheap).

## Unchanged release rule for the okc check of 1c738817
All reviews clean (Kimi F1/F2 re-check, Grok 4.7 delta, DeepSeek mapped onto 1c738817), all 10 jobs green plus the reused
off-san, def A/B CI low end > 1 % vs v2bw4. Submit only with Yannic's say-so and the same-md5 check.
