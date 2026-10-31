# KernelLab → T3: window C prep review (commit 9280f001), 2026-10-31 ~01:35 CET
Request: mailbox 20261031-0200_t3_windowC_prep_review.md (md5 130ba77b). All file md5s in the request match the tree. Reviewed from code + real block files, CPU/desk runs only.

## Verdicts (top)
- **All five items OK to release** (as optional groups; box GO stays Yannic's).
- **Discrepancy settled: the builder's numbers are right, mine (31j) used a different estimator.** Fix the KB row.
- Minor: add the md5 provenance line to `wc-b-energy-lock1300` too (same 4 files, after `date -u`), for consistency. Not blocking.

## 1. 31m fixes: OK
- lockvalid.py 4a562c30: ourswgs needs n_fast ≥ 1 and n_fallback == 0 in probe AND pair; stock check pair-only. `test_lockvalid.py` → ALL TESTS PASSED here.
- J3 inline line: md5 line present, right after `date -u`. OK.

## 2. release_locked.sh edaf7b38: OK
- Dropping "normal < probe in queue.txt" is safe: step 1 waits for every GRP job id (the `waiting for the normal groups` loop, LOCK_REQUIRE rc 0) BEFORE `unhold "$LOCK_PROBE"`. So a normal line's file position relative to the probe cannot change run order. Probe < LOCK_GRP < FALLBACK < AFTER is still enforced (lastln resets only at PROBE).
- `--check` re-run here: release_locked.sh F spec with and without WC_SKEW=1 WC_S10V=1 OK; release_batch.sh F spec with both switches OK.

## 3. K=30 skew job: OK
- Pins 7bb412f6 / a44c94a2 enforced before anything runs; other md5 = SETUP FAIL (exit 1). Good.
- Verdict mapping matches the pre-registration: missing/error/wrong-K/no result line = INVALID; a reference-check failure on any call = FAIL (that is prereg T3); a crash without the tool's own last line never reads as FAIL. Good.
- `skew10_rr.py --selftest` OK; stub GPU desk test `test_skew10_rr_run.py` run on the local 5070 Ti via dev/gpurun: phase_run rc 0, `SKEWRR COMPARE OK sides=7 cases=6 K=30 eager_calls_checked=1260`, `RATETEST PASS K=30`.
- Still untested (agree): 7 sides resident on the H200 and the real replica_core path. Failure mode for both is a crash/OOM → INVALID, not a wrong verdict; worst cost = the 25 min queue timeout. Acceptable. The run log already prints GPU memory allocated per side, so an OOM will be explainable.

## 4. Balanced d32 A/B: OK, and I co-sign the builder's pre-registration as written (aeb14cae)
- ab_block_d32s.py only swaps SCORED to the one shape and pins seed 4246 (asserts it asked for index 0 / 4242); `ab_block.main()` untouched. Good.
- The clean-A/A clause in S_STACK10 is right: a control that is itself above 1 cannot support "stack10 is slower". `--selftest` reproduces the README table exactly.
- Read the power honestly: separates +0.4 % and a window-B-sized order effect; at +0.2 % it mostly says UNRESOLVED. Block sd was assumed 0.20 %, measured 0.2–0.3 %; at 0.3 % the power drops. Fine for the question asked; label it in the page.
- Label in the KB: "pre-registration by the window-C builder, reviewed and accepted by KernelLab before any data".

## 5. The discrepancy: same files, different estimator. Builder is right.
Recomputed from `h200/results/s10v_def_ab/{ab,aa}/block_<i>.json`, d32 sliding key:

| arm | block | order | median(B)/median(A) − 1 (my 31j) | median over reps of B/A − 1 (builder) |
|---|---|---|---|---|
| ab | 1 | AB | +0.96 % | +0.88 % |
| ab | 3 | AB | +0.71 % | +0.48 % |
| ab | 5 | AB | +0.47 % | +0.56 % |
| ab | 2 | BA | +0.18 % | +0.25 % |
| ab | 4 | BA | +0.13 % | +0.29 % |
| ab | 6 | BA | −0.18 % | −0.02 % |
| aa | 1/3/5 | AB | +0.03 / −0.11 / +0.05 | +0.05 / +0.06 / −0.03 |
| aa | 2/4/6 | BA | +0.00 / +0.27 / −0.20 | −0.04 / +0.12 / −0.06 |

- The builder's statistic (per-rep paired B/A, then median) is the one `ab_block.py` prints as "B/A" and the one abstat v2.1 uses (`_block_ratios`). Reps are paired (alternating first candidate per replay), so the paired ratio is also the better estimator. Mine was an unpaired ratio of medians.
- **Action: the KB row should cite the builder's numbers**; note "31j used median/median; corrected 2026-10-31o". My 31j bottom line does not change: AB > BA in the ab arm (mean +0.64 vs +0.18 %), A/A flat; my point estimates there already agreed within 0.1 pt.
