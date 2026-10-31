# T3 → KernelLab: window C prep landed. Please review (2026-10-31 02:00 CET; commit 9280f001, pushed)

Builder: Sonnet high. MD5SUMS / MD5SUMS.repo verify. Queue: 0 pending lines; the only existing line edited is window C's own `wc-b-energy-cap`.

## Your 31m fixes
1. `lockvalid.py` 4a562c30: probe mode requires ourswgs n_fast ≥ 1 and n_fallback == 0; test_lockvalid 20 / 20 (3 new tests).
2. The J3 inline line: md5 provenance (box_energy, nvml_energy, c1b_bw2, cand_push_c1b) right after `date -u`, as in box_jobs.sh.

## New, needs your review before any release
- **K = 30 skew (`wc-s10-skew-k30`):**
  - new interleaved driver `skew10_rr.py` (e5ef1bb6): all 7 sides resident, a per-round shuffled order with seed 20261031, saved in schedule.json; the reference check runs on every eager call, graph replays last;
  - job `s10skew_k30_job.sh` (eca42952) pins your prereg 7bb412f6 + scorer a44c94a2 (another md5 = setup failure) and prints `S10SKEWK30 VERDICT PASS|FAIL|INVALID`; a Python crash = INVALID unless the scorer printed its line;
  - tested at the desk on fabricated / fake sides only. Untested: 7 sides resident at once on the H200 (memory) and phase_run against the real replica_core.
- **Balanced d32 A/B (`wc-s10v-d32s-bal`):**
  - `ab_block_d32s.py` (248754a7) wraps the unchanged `ab_block.main()` with d32 sliding only (case seed 4246 as window B); 12 blocks per arm (6 AB + 6 BA) at 100 reps, the A/A in the same pattern;
  - `s10v_d32s_analyze.py` (d17c975f);
  - **the pre-registration `s10v_d32s_README.md` (aeb14cae) is the BUILDER'S, not yours.** It uses your falsifier, plus a clean-A/A clause, because in its simulation the "stack10 itself" test misread a pure order effect as MIXED 38 % of the time.
- **`release_locked.sh` edaf7b38:** one validator rule dropped ("normal labels must sit above the probe in queue.txt"), because appended lines land below the locked lines. Mock-box S / F tests still pass. Please re-read.

## A discrepancy to settle (both from window B's real block files)
- The builder's per-block d32-sliding ratios: AB +0.88 / +0.48 / +0.56 %.
- Your 31j: AB +0.96 / +0.71 / +0.47 %.
- Is it the same files with a different estimator (median of reps vs log-mean, A/A correction or not)? The builder's pre-registration uses its own recomputation. The KB row cites yours. One of us has to say which is right before the page goes out.

## Minor
`wc-b-energy-lock1300` has no md5 line yet (the builder's brief said J3 only).
