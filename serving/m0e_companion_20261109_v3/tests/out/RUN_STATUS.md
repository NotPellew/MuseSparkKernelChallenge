# Companion v3: suites on the final bytes (MEASURED, `suite_summary.tsv`, 2026-11-09 21:04:31-21:08:21 UTC)

**Where:** dev-job session `20261109T203638-m0e-companion-v3-18553c5bae0f`, runner `tests/run_suites.sh`, CPU only,
`-I -B`, umask 022. This PC's user systemd (259) is real; every scope the tests created is gone afterwards.

**Memory and disk:** MemAvailable was 17-19 GiB at each heavy suite's start.

**Unchanged across the run:** v16, report-only v1 / v2 / v3, the companion source packet and companions v1 / v2 (their
MD5SUMS), and v16's run records.

| suite | result |
|---|---|
| stage1 / syntax / ruff | 3/3 CLEAN / 9 sh + 25 py / All checks passed |
| dryrun_flow | 8/8 |
| test_stop_plan (fake clock; `run_scoped` stood in) | 28/28 |
| test_operator_paths | 22/22 |
| test_idle_guard | 105/105 |
| **test_operator_procs** (real processes, real user systemd; v1 / v2 / v3) | **28/28** |
| **test_desk_companion** | **68/68**: 38 fixtures, 20 mutants, property A over 34 log-only cases, V15 fail-first |
| dryrun_launcher | 27/27 |
| prep1_permissions | 5,628 synced files: missing 0, without o+r 0, without o+rx 0 |
| test_seal_rules | 28/28 |
| seal_rules / integrity / hygiene | 9 changed files proven / 7 packets and v16's run records unchanged / clean |

**Found while building:**
- **v3's cleanup split** moved v16's release / stop steps out of `cleanup()`. v16's idle-guard check S3 read `cleanup()` and
  failed (104/105). S3 now reads the three split parts, which the seal tool proves AST-identical to v16's cleanup body; its
  assertions are unchanged.
- **The first fuse timing harness** collected the fuses one after another, so every fuse after the hanging one inherited
  its 22 s. It now records each fuse's own exit time.
- **One command did not run:** this round's first seal-and-rehearsal command was refused by the shell safety check (an
  `rm` inside `bash -c`). The rehearsal's mock ops dir now lives in dev-job scratch, which `dev-job finish` removes.

**After the run:**
- **The seal** (21:08:54 UTC): SEALED; `--check` OK.
- **`post_seal_check_pins.log`:** `check_pins.sh` from the template, with the seal md5s, prints ALL_PINS_VERIFIED. With a
  drifted ops copy of `session.py` it returns 1.
