# Companion packet: suites on the final bytes (MEASURED, `suite_summary.tsv`, 2026-11-09 19:23:09-19:25:29 UTC)

**Where:** dev-job session `20261109T185205-m0e-companion-build-70e1ea30ce17`, runner `tests/run_suites.sh`, CPU only,
`-I -B`, `PYTHONDONTWRITEBYTECODE=1`, umask 022.

**Memory and disk:** MemAvailable was 19-20 GiB at each heavy suite's start (the rule is 10 GiB). 161 GB was free on
the disk.

**Unchanged across the run:** v16, report-only v1 / v2 / v3, the companion packet (their own MD5SUMS), and v16's run
records (`h200/results/m0e_20261109T130658Z`, `m0e_ops_20261109T130658Z`).

| suite | result |
|---|---|
| stage1 (check_patch selftest, check_patch, make_tree) | 3/3 rc=0, CLEAN |
| syntax (bash -n / ast.parse) | 9 sh / 24 py OK |
| ruff (F401, F821, F823, UP037, E9) | All checks passed |
| dryrun_flow | 8/8 |
| test_stop_plan | 28/28 |
| test_operator_paths (v16's file, path only) | 22/22 |
| test_idle_guard (v16's file, one marker) | 105/105 |
| test_desk_companion | 74/74: 44 fixtures, 23 mutants, property P, CLI, fail-first V |
| dryrun_launcher | 27/27: E1-E10 (22 checks) and 5 launcher mutants |
| prep1_permissions | 5,625 synced files and 666 parent dirs; missing 0, without o+r 0, without o+rx 0 |
| test_seal_rules | 16/16 (NC0 passes, NC1-NC15 refused) |
| seal_rules | 8 changed files proven |
| integrity | 5 packets verify; v16 run records unchanged |
| hygiene | 0 `__pycache__`, 0 files without o+r, 0 dirs without o+rx |

**A first full run, 19:19:47 UTC, found two defects:**
- ruff: an unused import in `tests/test_desk_companion.py`;
- prep1: 27 files and 3 dirs without o+r / o+rx, because dev-job's umask is 077 (the v13 lesson).

Both were fixed (the import removed; umask 022 in `run_suites.sh`, `record_real_pytest.sh` and the seal tool; chmod),
then the run above.

**After the run:**
- **The seal** (19:25:38 UTC): SEALED; `--check` OK.
- **The prep rehearsal** (`post_seal_check_pins.log`): `check_pins.sh`, made from the template with the seal md5s and
  run from a mock ops dir, prints ALL_PINS_VERIFIED; with a drifted ops copy of `stop_plan.py` it returns 1.
