# Report-only packet v3: suites on the final bytes (MEASURED, `suite_summary.tsv`, 2026-11-09 18:03:46-18:15:14 UTC)

**Where:** dev-job session `20261109T175004-m0e-reportonly-v3-build-cf69606156ba`, runner `tests/run_suites.sh`, CPU only,
`-I -B` and `PYTHONDONTWRITEBYTECODE=1`.

**Memory and disk:** MemAvailable was at least 17 GiB at every heavy suite's start (the rule is 10 GiB). About 27 GB was
free on the disk.

**Unchanged across the run:** this packet (57 files), v1 (82 files; its MD5SUMS verifies), v2 (96 files; its MD5SUMS
verifies) and the main job's results (118 files).

| suite | result |
|---|---|
| syntax / ruff | 43 sh + py files / All checks passed |
| test_stop_plan_ro / test_operator_ro / test_idle_guard | 28/28 / 47/47 / 105/105 |
| test_ro_lib | **334/334**: 34 scenarios (K1-K13), 15 fail-first mutants, all caught |
| test_summary | **88/88**: 87 fixtures, plus the mutation test (below) |
| test_deadlines | **15/15**: F1-F8 fake clock, S1 / S1b / S2 real processes |
| dryrun_ro_probe_cpu / desk_margins / inventory | OK / OK / OK |
| sol_v1_repros_on_v1 / on_v3 | rc 1, as required (0/11 hold) / 11/11 hold |
| fail_first_v2_mutants (M15-M22 on v3's code) | 10/10 |
| **sol_v2_repros_on_v2 / on_v3** | rc 1, as required (**0/7 hold**) / **7/7 hold** |
| fail_first_v3_mutants (M25-M32) | 8/8 |
| old broken-summary controls | fail 13 and 3 named fixtures, 0 tracebacks |
| hygiene | 0 `__pycache__`; all files and directories world-readable |

**The mutation test** (test_summary):
- 1,192 mutations;
- 1,053 change the status or the findings;
- 139 allowed, with 10 named reasons; the producer done list and the raw ledger are no longer exempt;
- 0 crashes, 0 uncaught.

**Z1, the cleanup with every reachable command at its cap:** 81 fake seconds in this run (70 in a development run; the fake
clock is shared by concurrent stub processes, so the value varies). The analytic worst case is 137 s against the 290-s
reserve.

**After the run:**
- **The seal** (18:15:30 UTC): 47 relations OK; `--check` OK.
- **On the sealed bytes:** Sol's v2 reproductions 7/7 hold, v1's 11/11 hold, and a drifted config makes `check_pins`
  return 1.
- **The prepare_ops dry run** (into scratch): 0 problems. 5,605 sync files and 657 directories, all o+r / o+rx;
  `check_pins` ALL_PINS_VERIFIED; the sync sha256 list verifies; no DECISIONS, REPORT, tests/out, h200/results, v1 or v2
  entry in the sync list.
