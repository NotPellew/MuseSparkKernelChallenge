# M0e v27 box job: v26 plus the fixes of Sol's v26 QA (B1-B4), on the v2e patch eaeb7407 (NOT RUN)

## 0. Result

- **Sealed at 18:24:36 UTC (2026-11-14):** PREREG `e0b2cd080915d6551fb9541c4483b7d2`, PINS `7647a186d4522da2fecd2a12b1e89678` (53 lines), MD5SUMS `65db7d58619cb93a1adfb1b88b5b69f1`
  (80 files). v26's seals still verify (fa6d7eb6 / 917dba17 / e4dbc3c3), and v1-v25's.
- **The patch is v26's:** v2e `eaeb74070b41fcbaa84061d684799290` (180,364 B), packet MD5SUMS 4d083708, STAGE 1 PASS
  recorded in its STAGES.log (the seal reads it).
- **Runner** `tools/run_tests_v27.sh`: **exit 0, `V27_SUITES PASS (66 of 66)`**, from a private mirror (final2, 17:37:09-18:23:40 UTC), TMPDIR under `/var/tmp`.
  Logs in `tests/out/run_final/`.
- **Seal negative control** (`tests/out/seal_negative_control/`): **25/25.** The clean mirror reproduces the three md5s, a 0600 file is made a+r with the same md5s, and all 17 mutants are refused, the 6 on re-pinned or unchanged files also with the recorded diff regenerated. The first attempt, 24/25, is kept (`seal_nc_v27_attempt1_24of25.log`): M16, v26's sealed MD5SUMS edited in the mirror, crashed the seal instead of refusing, because the re-pin parsed v26's sums before the seal checked v26's seal md5s. The seal now checks them first and turns any re-pin failure into a refusal. It was resealed (PREREG and PINS unchanged, MD5SUMS 03e4b977 -> 65db7d58), and the control passed 25/25.
- **GO: none.** The H200 start needs Yannic's separate GO after Sol's QA of this sealed job. Per T3's ruling this was
  round 1 for the extension's code; a further BLOCKING finding after Sol's re-check goes to Fable 5.2.
- **Unchanged from v26:** the patch, M1 (446,595,635 / 335,880,934 B), B2's 2^-10, the cap of 60 GPU-min (worst case
  59.0; expected about 22-28, CLAIMED), the items, the deadlines and every operator file.

## 1. What changed against v26 (`tools/v26_to_v27.diff`, 1,001 lines)

| finding | fix | where |
|---|---|---|
| B1: inconsistent reference norms turned failed N1 / N3 into PASS | statistics of one reference must agree **exactly** before N1-N4, N3, K2 and B2 apply (GM / LM on M; GL / LL / every DL on L; each B record's `ref_den` and its eager A/A den); else INCOMPLETE | `box/v2e_score.py` `shared_ref`, `case_rules`, `b_rules` |
| B1 (gap found by the catalogue) | K2 had no second reading of L: the probe records `LL = pair_stats(L, L)`; `ref_den` summed row-wise as `pair_stats` sums, so it equals the eager A/A den bit for bit | `box/v2e_probe.py` |
| B2: missing digests removed the provenance gate | each stage's read set derived from the sealed configuration (`reads_num`, `reads_time`); a missing or malformed map or digest, or a read outside the set, is INCOMPLETE; a differing digest INVALID | `box/v2e_score.py` `provenance` |
| B3: SPEED GO on a wrong stock or num tree | speed / S3 run the extension's `stage_checks` on stock and num (identity, configuration with every key present, completion, num's provenance) with their own book; speed stays independent of N1-N5 | `box/v2e_score.py` `stage_checks`, `common_problems` |
| B4: memory PASS on impossible peaks | E1 (P2e peaks = P2's), E2 (max_allocated <= max_reserved <= total); the scope sentence; NVML's own total recorded and printed with the diagnostics | `box/mem_report.py`, `box/mem_probe.py` |
| N1 / N2 (notes) | the image wording made exact; the nsys trace and NVTX ranges retained for the post-run reader | PREREG 0.N, SESSION_DIFF section 27 |

Tests: `tests/fixtures_v2e_score.py` (158 cases), `tests/mutation_v2e_score.py` (11,203 mutants, 0 false PASS, 0 false GO, 0 crashes), `tests/fixtures_mem_report.py`
(100 cases), `tests/mutation_mem_report.py` (9,693 mutants, 0 false PASS, 0 crashes); the runner adds two fail-first controls on v26's sealed scorer and
report. Re-pinned: PREREG section 0 and the runner (`tools/repin_v27.py`).

## 2. Fail-first: Sol's controls on v26's sealed bytes and on v27's (MEASURED)

| control | v26 | v27 |
|---|---|---|
| SOL1 B1: N1 fails, then only `GM.den` set to 4e6 | PASS / SPEED GO | INCOMPLETE / SPEED GO |
| SOL2 B1: N3 not caught, then only the shifted defect's `DL.den` / 100 | PASS / SPEED GO | INCOMPLETE / SPEED GO |
| SOL3 B2: the loaded maps removed from num and the three timing blocks | PASS / SPEED GO | INCOMPLETE / SPEED INCOMPLETE |
| SOL4 B2: only `num.loaded.m_L59.r0_16384_U` removed | PASS / SPEED GO | INCOMPLETE / SPEED INCOMPLETE |
| SOL5 B2: a stock input changed and the loaded proofs erased | PASS / SPEED GO | INCOMPLETE / SPEED INCOMPLETE |
| SOL6 B3 `dispatch_from_stock_tree` | INVALID / SPEED GO | INVALID / SPEED INVALID |
| SOL7 B3 `stock_stage_has_patch_tree` | INVALID / SPEED GO | INVALID / SPEED INVALID |
| SOLM1 B4: v2d P2e `max_reserved` and `nvml_used` swapped | memory PASS | INCOMPLETE |
| SOLM2 B4: v2d P2e `max_allocated` + 1 | memory PASS | INCOMPLETE |
| SOLM3 B4: v2d P2e `max_reserved` + 1 | memory PASS | INCOMPLETE |
| SOLM4 B4: v2d P2e `max_reserved` = 10^15 | memory PASS | INCOMPLETE |

Speed stays independent of N1-N5: SOL1 and SOL2 leave SPEED GO, and an N1 or N5 failure alone gives EXTENSION FAIL / SPEED
GO (fixtures Q7, Q8). The runner checks this table's v26 column itself: `ff_v26_v2e_score_sol_controls` (7/7 PASS or GO)
and `ff_v26_mem_report_sol_controls` (4/4 PASS), both refused as required.

## 3. Evidence

- **Local dry run on the real v2e tree** (judge image, this PC's RTX 5070 Ti, synthetic slices, stand-in kernel;
  plumbing only; dry1, 16:41-16:50 UTC): all six probe stages exit 0 (stock 125.8 s, num 132.0 s, timing blocks
  35.8-38.1 s, nsys 21.1 s). There are **0 unexpected INVALID / INCOMPLETE findings**, so the real probe reads exactly
  the scorer's derived read sets: no missing digest and no read outside them. The only FAILs are the stand-in's expected
  N3 and M1 ones. SPEED is INVALID only from this PC's unlocked clocks (P4).
- **B1 holds exactly on real records:** in every case of both items and in K2, `GM.den == LM.den`; `GL`, `LL` and every
  `DL` have one `den`; `LL` is a self-comparison (num 0, bits equal). B1 and B2 at 8,192 have `ref_den[i] == eager_aa[i].den`
  for all three inputs.
- **The nsys trace is retained:** `v2e.nsys-rep` 429,959 B and `v2e.sqlite` 1,343,488 B (local), far below the 200 MB
  per-file cap of the results fetch.
- **Not tested before the box:** the real WGS kernel (sm_90a, only on the H200), H200 timing and clocks, M1 with the
  real kernel, the extension's fetch against the bucket, and NVML on the H200 (pynvml in the judge image: its readings
  are diagnostics only).

## 4. Decisions I made (also in `DECISIONS.log.t3`)

- **B1 is exact, not a tolerance.** It needed two small probe changes: the `LL` pair, and `ref_den` summed the way
  `pair_stats` sums. The mutation catalogue found that K2 had no second reading of L (`GL.den` x 4 read PASS) and that a
  one-ulp difference would pass a tolerance.
- **B2:** a read outside a stage's derived set is INCOMPLETE as well as a missing one; a malformed digest is INCOMPLETE.
- **B3:** the record's identity fields must be present; absent is not the sealed None. The catalogue found a deleted
  `config_file`, `stopped` or None-valued `cfg` key reading PASS / GO.
- **The memory mutation test's PASS-record judging:** every counter mutant that changes an input of the three lines is
  judged. The exception is one equivalent within the report's own pre-registered 32-MiB tolerance (every derived value
  within it, the hook medians unchanged); those are listed and counted, never hidden.
  - There are 14: 12 move nothing (P0 / P1 `reserved` swapped with `max_allocated`, consistent, read by no line) and 2
    move SGLang's number by 1 MiB (v2d P1 / P2e `free` swapped; the fixture's two values are 1 MiB apart).
  - The stricter alternative, if T3 or Sol prefer it: move those two fixture values apart and judge with zero tolerance.
- **Found by the first full runner:** v24's fail-first control crashed on the new equivalence check, because v24's
  report derives no per-arm total. The test now compares only the values both reports derive. On v24's report it again
  shows its false PASSes (202, refused as required), and on v27's it shows 0.

## 5. Suites (`tests/out/run_final/`)

| suite / control | pass line |
|---|---|
| fixtures_v2e_score | `M0E_V2E_SCORE_FIXTURES 158/158 OK` (v26: 115; SOL1-SOL7, R1-R15, P1-P9, Q1-Q10 new) |
| mutation_v2e_score | 11,203 mutants, 0 false PASS, 0 false GO, 0 crashes (v26: 5,934) |
| fixtures_mem_report | `M0E_MEM_REPORT_FIXTURES 100/100 OK` (v26: 91; SOLM1-SOLM4, E2a, K0d, D1, D2, C3 new) |
| mutation_mem_report | 9,693 mutants, 0 false PASS, 0 crashes; 14 PASS-record input mutants equivalent within the 32-MiB tolerance, listed |
| ff_v26_v2e_score_sol_controls (new) | `SOL_ON_V26 7/7 PASS or GO` (refused, as required) |
| ff_v26_mem_report_sol_controls (new) | `SOLM_ON_V26 4/4 PASS` (refused, as required) |
| ff_v24_mem_report_counter_mutants | v24's report: counter false PASS 202 (refused, as required) |
| v2e_dryrun_local | `V2E_DRYRUN_LOCAL OK`: 6/6 stages, 0 unexpected INVALID / INCOMPLETE |
| test_ext_section / test_mem_section / dryrun_flow | `13/13` / `15/15` / `38/38` |
| v2_stage1 | `STAGE1_SUITES PASS (23 of 23)` (the v2e packet's own stage 1) |
| all others | v26's suites, unchanged results (`tests/out/run_final/SUMMARY.txt`, 66 rows) |

The first full runner (final1, 16:50-17:35 UTC) failed 1 of 66, `ff_v24_mem_report_counter_mutants` (section 4); its
log is in `first_attempt_final1/`. final2 ran on the final bytes: before the seal its mirror's packet files equalled the
real packet's, except DECISIONS.log.t3 and REPORT.md, which are outside the seal. After the seal every file it read
verifies against MD5SUMS_m0e, except `tools/seal_v27.py` (the seal-only fix above; the runner does not read it) and the
PINS file the seal writes.
