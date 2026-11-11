# M0e v22: v21 with default-deny creation records, and a sync list without tests/out

Written 2026-11-11 (`date -u` 10:15 UTC) by the implementation sub-agent (Opus 5.5) for T3. Sol's re-check of v19 to
v21 (`serving/m0e_20261110_v21/REVIEW_v21_sol.md`) was FIX FIRST on one item. T3 added the sync-list item. v22 = v21 +
those two only. The sealed files of v17 to v21 are unchanged. No VM, no vmctl, no okc, no git write, no operator prep, no
image pull, no GPU. CPU work ran in dev-job `20261111T094055-m0e-v22-build-85982b1008ed`. The full runner ran from a
private copy of the repo's paths, so this packet's files were not touched. MEASURED = run or read here (file named);
CLAIMED = inferred (basis given).

## 0. Result

- **Sealed at 10:14:55 UTC:**
  - PREREG `966f8b8c41846e80d40972e4b07ff3e8`
  - PINS `dd4cdd9a0083aa9e2f9bdeffff50e467` (43 lines; `rp_lib.sh` still 229f9acb)
  - MD5SUMS `1d77fc909cbde220bca1ded2531dafc1` (57 files)

  The seals of v17 to v21 still verify.
- **Runner** `tools/run_tests_v22.sh`: **exit 0, 36 of 36**, from a private copy of the repo paths (finished 10:14:25 UTC).
  The packet's own files stayed unchanged: its tested bytes equal the copy's, and the generated JSON outputs stayed in the
  copy; only the run logs were copied into `tests/out/run_final/`. The mutation test has 0 mutants passing outside the
  whitelist and 0 crashes (unchanged counts).
- **Seal negative control** (`tests/out/seal_negative_control/`): **19/19**.
  - The clean mirror reproduces the three md5s.
  - All 10 mutants are refused: an empty record counted as resolved, an unreadable record ignored, the records not
    compared, the launcher's copy not compared, no watchdog `none` record, no last-start container check, the whole packet
    synced again, a sealed test file not synced, an undeclared file, and an edited diff.
  - 8 of them are refused again with the diff regenerated.
- **GO:** carried over under the standing rule (same md5 79ee7d9d, same conditions; recorded in PREREG section 0 and
  `DECISIONS.log.t3`). The start waits for Sol's QA of the sealed v22 packet and the operator prep.
- **GPU-min ceiling: unchanged** at 86.17; no deadline moves.
- **First runner attempt:** the private copy lacked h200 evidence files that `fixtures_cpu` reads (the gate run's L59
  item). It stopped and was rerun after those files were copied in; that is a copy-completeness fix, not a test change.

## 1. B1: default-deny creation records (`box/run_m0e.sh`)

- **"No start yet" is a record.**
  - `:155` writes `CREATE_STATE=none` to the watchdog's state file before the watchdog is forked (`:156`). It also starts
    the launcher's own copy of the sequence, `CREATE_SEQ`.
  - `:222` writes `none <utc> session` as the first line of `create_state.txt`, right after CNAME is recorded and before
    any start.
- **`create_state`** (`:111`) appends to both records, then to `CREATE_SEQ`. v21's sticky check, which read both records
  through masking reads, is gone: the sequence rules below make `unresolved` final.
- **`create_resolved BY`** (`:114-130`) is the only gate on verified cleanup. It checks, in order:
  1. Both records are present and readable. Each is read once (`grep` / `cat`); a failed read returns unresolved, and
     there is no `|| true` on any read.
  2. Every line has its exact format.
  3. Both state sequences are identical and match `none (pending resolved)*`. A trailing `pending` is incomplete, and one
     `unresolved` anywhere is final.
  4. For the launcher, the sequence equals its own copy.
  5. The container of the last recorded start is the receipt's container.
  6. The receipt's inputs are known (CNAME in the launcher's scheme, SCRATCH, DOCKER). This covers the shared `wd_get`
     (`rp_lib.sh:124-127`), whose failed read becomes an empty value. `rp_lib.sh` is not edited (pin 229f9acb).

  Anything else is unresolved, for the launcher and the watchdog alike.
- **Unchanged:** `rp_verify_cleanup` (`:140`) still writes `"verified": false`, `"container_absent": null` and no
  `.cleanup_done` when the gate refuses. The best-effort removals, the three starts through `create_run`, cleanup(),
  batch_env, the stage logic and the stop path are v21's (the seal checks each).
- **Limit (CLAIMED):** a coordinated rollback of BOTH files to an earlier valid prefix is caught on the launcher's path
  (G6, through its own copy). A watchdog whose launcher is gone cannot catch it: it has nothing else to compare with.

## 2. Sync list (`box/operator/SYNC_FILES.txt:3-33`)

The line `serving/m0e_20261110_v22/` is replaced by these packet entries:
- the top-level files `PREREG_m0e.md`, `PINS_m0e.md5`, `MD5SUMS_m0e`, `REPORT.md`, `patch.diff`, `PR_DESCRIPTION.md` and
  `DESIGN_m0e_selftest.md`;
- the directories `box/`, `manifest/`, `offline/` and `tools/`;
- the 16 `tests/*` files, one by one.

So `tests/out/` (fixtures_cpu.json, dryrun_probe_cpu.json, run logs) is no longer synced. Nothing on the VM reads it: the
VM runs only `box/`, and its pins check (`check_pins.template.sh`) reads `PINS_m0e.md5` and `MD5SUMS_m0e`, whose files are
all listed. The seal expands these lines as the operator's prep does (directories = every file under them) and requires
exactly MD5SUMS_m0e's files plus `MD5SUMS_m0e` and `REPORT.md`. The dependency lines are unchanged.

## 3. Fail-first (MEASURED; `tests/out/run_final/test_helper_cleanup.log`, `ff_b1_records_on_v21.log`)

| case | v21 | v22 |
|---|---|---|
| G1 one record deleted after the start resolved | FAIL: verified + marker | OK: not verified, no marker |
| G2 one record unreadable (mode 000) after it resolved | FAIL | OK |
| G3 both deleted after an rc-124 start | FAIL | OK |
| G4 both unreadable after rc 124 | FAIL | OK |
| G5 both truncated to nothing after rc 124 | FAIL | OK |
| G6 both rolled back to their resolved prefix after rc 124 | FAIL | OK (the launcher's own copy) |
| G7 an rc-124 start, then a forged `resolved` in both | FAIL | OK |
| **R5 Sol's launcher path** (stage 2b start, create held 14 s past 8 s, records lost before cleanup) | **FAIL: exit 20, verified, marker, late C2B listed, watchdog skipped** | OK: exit 6, receipt false, no marker, late C2B listed, watchdog acts, its receipt false |
| **R6 Sol's watchdog-only path** (25-s hold, records lost before the watchdog acts) | **FAIL: watchdog verified + marker, late C2B listed after it** | OK: watchdog receipt false, no marker |
| G0 / G8 controls (intact resolved; left pending) | OK / OK | OK / OK |
| **N1 / N2 no false failure** (a normal session's 4 starts all resolved; launcher cleanup / watchdog after a killed launcher) | OK / OK | **OK / OK: verified, marker, nothing left** |

I stated these expectations in the test's docstring before running. Every labelled container was force-removed afterwards
and its absence checked (0 left).

## 4. Suites (MEASURED, `tests/out/run_final/`, run from the private copy)

| suite | result |
|---|---|
| patch / check_patch / make_tree / base manifests / fixtures_cpu 93/93 / dryrun_probe / schema / device proof | pass |
| fixtures_scorer / fixtures_stage2b / mutation_scorers | 126/126 / 115/115 / **0 outside the whitelist, 0 crashes** |
| test_stage2b_arm / dryrun_flow / test_stop_plan / test_idle_guard / test_operator_paths | pass (as v21) |
| test_image_section / image_dryrun (real image, CPU) | 17/17 / 6/6 |
| **test_helper_cleanup** (real docker, real watchdog) | **26/26** (H1-H9, S1-S4, G0-G8, R5, R6, N1, N2) |
| **fail-first `ff_b1_records_on_v21`** | **refused: `4/13 failed=G1,G2,G3,G4,G5,G6,G7,R5,R6`; R5 `launcher_verified=True launcher_marker=True late_listed=True watchdog_skipped=True`; R6 `watchdog_verified=True watchdog_marker=True late_listed_after_watchdog=True`** |
| fail-first on v20 / v19 / v18 / v17 | refused (as v21's runner) |
| other fail-first controls (v16 pins, one CUDA byte, B2) / syntax / ruff / qualify_offline | pass |

## 5. Deadlines, cap, GPU-min: unchanged

- `stop_plan.py` is v17's bytes. Rows a-e are 78.25 to 84.67 GPU-min, and the last local command by S+5,170 is **86.17
  GPU-min**. Expected use is 21.4 to 32.4 GPU-min (CLAIMED, v17's estimate).
- The gate reads two small files; there are no new docker calls.
