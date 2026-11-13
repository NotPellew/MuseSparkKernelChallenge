# M0e v25 box job: v24 plus the memory report's raw-snapshot consistency fix (Sol's v24 QA, B1) (NOT RUN)

## 0. Result

- **Sealed at 05:15:09 UTC (2026-11-13):** PREREG `251a51ecec3f658e5622027c8213c7e3`, PINS `b7c3c603b5d18257373962a6b1207fd1` (48 lines), MD5SUMS `4fddb5130481be1856bdc2005f105180` (70 files). v24's
  seals still verify (e51fe962 / 8f56bd5b / 9220fa05), and v1-v23's. The patch is v24's, unchanged: the v2d patch
  `11cb23e8d49abd6c166fbf2f553a08b0`; its STAGE 1 PASS (`serving/m0e_v2d_20261113/STAGES.log`, 02:18Z) was read by
  the seal.
- **Runner** `tools/run_tests_v25.sh`: **exit 0, 55 of 55**, from a private copy of the repo paths with TMPDIR under
  `/var/tmp` (04:44:14-05:14:42 UTC); the copy's packet files verify against this MD5SUMS_m0e. Only the run logs and the mirror
  script were copied into `tests/out/run_final/`.
- **Seal negative control** (`tests/out/seal_negative_control/`): **21/21**. The clean mirror reproduces the three md5s,
  a 0600 file is made a+r with the same md5s, and all 13 mutants are refused; the 6 on re-pinned or unchanged files also
  with the recorded diff regenerated.
- **GO:** carried over under the standing rule (`DECISIONS.log.t3`; PREREG section 0): the same md5 11cb23e8 and the
  same conditions; the only open start condition is Sol's review of this sealed job. Round cap: if it is FIX FIRST
  again, Fable 5.2 decides.
- **GPU-min:** unchanged from v24: expected about 17-20 (CLAIMED), bound 59.0, cap 60.

## 1. What changed against v24 (`tools/v24_to_v25.diff`, 613 lines)

- **`box/mem_report.py`** (the fix): before any value is derived, every raw snapshot of every arm must be consistent,
  else the arm is unusable (INCOMPLETE, never PASS or FAIL). Only raw readings are checked; nothing derived is read or
  clamped.
  - Each snapshot in itself:
    - every reading a non-negative integer (nvml_used an integer or null);
    - 0 <= allocated <= reserved;
    - 0 <= free <= total, total > 0;
    - reserved <= total - free;
    - peaks >= current values, and peak allocated <= peak reserved;
    - 0 <= inactive_split_bytes <= reserved - allocated;
    - nvml_used null or >= reserved.
  - Across the arm's phases:
    - total the same everywhere, and in every arm;
    - peaks non-decreasing;
    - P0 allocated > 0 (cuBLAS's workspace: MEASURED 32 MiB on torch 2.14.1+cu130);
    - residency: P1 - P0 allocated >= the arm's rank slices of its layers in the sealed plan;
    - memory outside the allocator never shrinks by more than 32 MiB through P0 -> P1 -> P2 -> P2e;
    - P2e allocated = P2's, P2e reserved <= P2's, P2e free >= P2's.
- **`tests/fixtures_mem_report.py`** (91 cases):
  - fabricated snapshots that are consistent, and bound setters that rebuild them;
  - K1-K25: each rule broken once, INCOMPLETE;
  - K0a-K0c: the edges that still PASS (residency exactly at the bound, nvml null, 31 MiB of driver noise);
  - M23-M25: Sol's three cases.
- **`tests/mutation_mem_report.py`**: part 2, the counter mutants. Every counter of every snapshot of every arm is
  zeroed, negated, swapped with each other counter of its snapshot, and swapped with the same counter of each other
  phase:
  - on four non-PASS baselines (line 2a FAIL, line 2b FAIL, line 3 FAIL, line 1 not shown), none may read PASS;
  - on the PASS records, none may crash.
- **`tests/mem_dryrun_local.py`**: hands its synthetic plan to the report, so the checks run on real CUDA readings.
- **Re-pinned** (`tools/repin_v25.py`): PREREG section 0 (the fix; the corrected status sentence, Sol's N1; the GO
  carry-over) ahead of v24's text; `tools/run_tests_v25.sh` (55 = v24's 53 + 2 fail-first controls on v24's report).
- **Everything else is v24's bytes**: the launcher, the probe, the scorers, the operator files, the stop plan, the
  deadlines.

## 2. Evidence for the fix (MEASURED)

| check | v24's report | v25's report |
|---|---|---|
| M23 Sol: v2d P2e reserved zeroed on a line-2b FAIL record | PASS | INCOMPLETE |
| M24 Sol: v2d P2e free = 10^15 on a line-2a FAIL record | PASS | INCOMPLETE |
| M25 Sol: P1 allocated = reserved = 0 in every arm | PASS | INCOMPLETE |
| fixtures_mem_report (91) | 63/91 (28 fail) | 91/91 |
| counter mutants (5,340) | 66 false PASS | 0 false PASS, 0 crashes |
| all mutants (8,606) | 495 false PASS | 0 false PASS, 0 crashes |

- Found while building: the first counter catalogue on the fixed report still had 2 false PASSes (v2d free swapped
  P1 <-> P2e on a line-2a FAIL record). The fix: memory outside the allocator must not shrink across ANY phase, not only
  while loading.
- K25 found that an unreadable plan fell back to the default plan; it now counts as unreadable.
- **Real readings:** the local GPU dry run (sm_120, the three real trees, stand-in hook) passes every check, so all
  three records are usable. Memory outside the allocator stayed exactly 2,101 MiB through all four phases in every
  arm. NVML is untested on real data (no pynvml in the local venv; CLAIMED safe, since the check only requires used >=
  this process's reserved).

## 3. Suites (MEASURED, `tests/out/run_final/`)

| suite / control | pass line |
|---|---|
| fixtures_mem_report | `M0E_MEM_REPORT_FIXTURES 91/91 OK` |
| mutation_mem_report | 8,606 mutants (5,340 counter mutants), 0 false PASS, 0 crashes |
| ff_v24_mem_report_sol_b1 (new) | `SOL_B1_ON_V24 3/3 PASS, not INCOMPLETE` (refused, as required) |
| ff_v24_mem_report_counter_mutants (new) | v24's report: counter false PASS 66 (refused, as required) |
| test_mem_section / mem_dryrun_local | `15/15`; 3 arms usable on real CUDA readings, counts 0/12/0, 12/0/12, 12/0/11 |
| v2_stage1 | `STAGE1_SUITES PASS (18 of 18)` |
| ff_b2_symlink_on_v18 | refused (v18 34/35), TMPDIR under /var/tmp |
| all others | v24's suites, unchanged results (`tests/out/run_final/SUMMARY.txt`) |
