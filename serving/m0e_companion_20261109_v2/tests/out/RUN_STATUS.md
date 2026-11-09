# Companion v2: suites on the final bytes (MEASURED, `suite_summary.tsv`, 2026-11-09 20:12:01-20:15:13 UTC)

**Where:** dev-job session `20261109T195354-m0e-companion-v2-360633e42fa8`, runner `tests/run_suites.sh`, CPU only,
`-I -B`, `PYTHONDONTWRITEBYTECODE=1`, umask 022.

**Memory and disk:** MemAvailable was 19-20 GiB at each heavy suite's start (the rule is 10 GiB). 174 GB was free on
the disk.

**Unchanged across the run:** v16, report-only v1 / v2 / v3, the companion source packet and companion v1 (their own
MD5SUMS), and v16's run records.

| suite | result |
|---|---|
| stage1 (check_patch selftest, check_patch, make_tree) | 3/3 rc=0, CLEAN |
| syntax (bash -n / ast.parse) | 9 sh / 25 py OK |
| ruff | All checks passed |
| dryrun_flow | 8/8 |
| test_stop_plan (fake clock; `run_group` replaced by the fake world) | 28/28 |
| test_operator_paths | 22/22 |
| test_idle_guard | 105/105 |
| **test_operator_procs** (new; real processes, v1 vs v2) | **17/17** |
| **test_desk_companion** | **110/110**: 68 fixtures, 34 mutants, property P, CLI, V1 and V15 fail-first |
| dryrun_launcher (real launcher, stub docker) | 27/27 |
| prep1_permissions | 5,628 synced files and 666 parent dirs: missing 0, without o+r 0, without o+rx 0 |
| test_seal_rules | 24/24 (NC0, NC0b pass; NC1-NC22 refused) |
| seal_rules | 9 changed files proven |
| integrity / hygiene | 6 packets verify; v16 run records unchanged / 0 `__pycache__`, all o+r / o+rx |

**Found while building:**
- **The new `cmd()` hunk** first passed `label=` to `event()`, whose first parameter is `label`. It would have crashed the
  session on its first survivor. `test_operator_procs` caught it, and the keyword is now `command=`.
- **The PC's `timeout`** is uutils coreutils 0.10.0. Its `--kill-after` KILLs only the direct child (MEASURED), so the fuse
  does not rely on it.

**After the run:**
- **The seal** (20:15:27 UTC): SEALED; `--check` OK.
- **`post_seal_check_pins.log`:** `check_pins.sh` from the template, with the seal md5s, prints ALL_PINS_VERIFIED. With a
  drifted ops copy of `session.py` it returns 1.
