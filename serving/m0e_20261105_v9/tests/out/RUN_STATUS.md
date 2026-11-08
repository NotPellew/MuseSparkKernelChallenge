# v9 suite runs (MEASURED; dev-job session 20261108T143910-m0e-v9-build-c67563b61f0f, CPU only, -B on every Python run)

- **Full run** `tests/out/run_suites_v9.sh`, 14:55:57-15:08:29 UTC, every suite one at a time; MemAvailable 17-18 GiB
  before each heavy suite (`suite_summary.tsv`).
- **One finding:** ruff F401, an unused `import stat` in the new `tests/test_d_interleave.py`. That line was removed.
- **Code md5 snapshots** of every packet file outside `tests/out/`, before the run and after it
  (`artifacts/v9_code_before.md5`, `v9_code_after_run.md5`): only that test file differs. `REPORT.md` also differs; it is
  not code, no suite reads it, and MD5SUMS excludes it.
- **Rerun** `tests/out/rerun_after_ruff_v9.sh`, 15:09:00-15:09:01 UTC, on the final bytes: the suites that read the
  changed file (`test_d_interleave` on v9, and on v8 for fail-first), then the syntax check and ruff. No other suite
  imports or reads it.
- No `__pycache__` or `.pyc` in the packet after either run.

| suite | result |
|---|---|
| stage 1 (`check_patch.py` selftest + CLEAN + applies to a55ab7d5) | 3/3 rc=0, CLEAN, 245,128 B |
| fixtures_cpu | 89/89 |
| prove_device_code | IDENTICAL |
| dryrun_probe_cpu | DRYRUN OK, defects 10/10, mixed True |
| schema_vs_dryrun | 8/8 |
| test_finalizer | 21/21 |
| fixtures_scorer | 111/111 (v8: 108 + L5-L7) |
| fixtures_stage2b | 112/112 (v8: 96 + H1-H12 + L1-L4) |
| mutation_scorers | stage 3: 87,298 mutations, 428 whitelisted PASS, 0 other PASS, 0 crashes; stage 2b: 7,112, 214, 0, 0 |
| test_stage2b_arm | 14/14 |
| dryrun_flow | 28/28 |
| test_stop_plan | 27/27 |
| test_idle_guard | 92/92 (v9; R12 printed as a residual, not counted) |
| test_d_interleave | 8/8 (v9; rerun on the final bytes) |
| test_operator_paths | 22/22 |
| Kimi's scripts on v9 | adversarial 15 cases, extra 2 cases, 0 contract failures; post-watch 86.153 min, STOPPED; price gate 12/12 |
| fail-first: test_d_interleave on v8 | 3/7, exit 1: X1, X3, X4, X5 fail; X6 N/A (rerun on the final bytes) |
| fail-first: test_idle_guard on v8 | 74/74; E1-E10 and S1a N/A (they need v9's private directory and hooks) |
| fail-first: fixtures_stage2b on v8 | 104/112, exit 1: H1, H6-H12 fail |
| fail-first: fixtures_scorer on v8 | 111/111 (L5-L7 already hold on v8: the record's mixed bound was already display only) |
| rehearsal 3 rescore | RESCORE_R3 OK: v9 findings = v8's exactly; 0 schema violations; real caps 600.0 / 60.0 / 90.0 pass the sealed limits; receipts unchanged (75 files) |
| syntax | 7 sh ok, ast.parse ok 33 (rerun) |
| ruff | All checks passed (rerun; the full run found the one F401) |

Sol's own scripts rerun on a v8 copy before the build (`tests/out/fail_first/sol_v8_rerun/`; scripts' md5s identical to
Sol's): every attack reproduced on v8.
