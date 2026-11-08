# v10 suite run (MEASURED; dev-job session 20261108T180444-m0e-v10-build-b63831835833, CPU only, -B on every Python run)

- **Full run** `tests/out/run_suites_v10.sh`, 18:11:21-18:20:34 UTC, every suite one at a time; MemAvailable >= 17 GiB
  before each heavy suite (`suite_summary.tsv`).
- **Code md5 snapshots** of every packet file outside `tests/out/`, before and after the run
  (`artifacts/v10_code_before.md5`, `v10_code_after_run.md5`): no code file changed. Only `REPORT.md` differs; it is not
  code, no suite reads it, and MD5SUMS excludes it.
- No rerun was needed. No `__pycache__` or `.pyc` in the packet after the run.

| suite | result |
|---|---|
| stage 1 (`check_patch.py` selftest + CLEAN + applies to a55ab7d5) | 3/3 rc=0, CLEAN, 245,128 B |
| fixtures_cpu | 89/89 |
| prove_device_code | IDENTICAL |
| dryrun_probe_cpu | DRYRUN OK, defects 10/10, mixed True |
| schema_vs_dryrun | 8/8 |
| test_finalizer | 21/21 |
| fixtures_scorer | 111/111 |
| fixtures_stage2b | 112/112 |
| mutation_scorers | stage 3: 87,298 mutations, 428 whitelisted PASS, 0 other PASS, 0 crashes; stage 2b: 7,112, 214, 0, 0 |
| test_stage2b_arm | 14/14 |
| dryrun_flow | 28/28 |
| test_stop_plan | 27/27 |
| test_idle_guard | 78/78 (v10); 7 OUT OF SCOPE (decision E) rows printed, not counted |
| test_operator_paths | 22/22 |
| Kimi's scripts on v10 | adversarial 15 cases, extra 2 cases, 0 contract failures; post-watch 86.153 min, STOPPED; price gate 12/12 |
| s6_negative_control | 2/2: S5/S6 do not pass on v9's guard (raises at S5) or v8's (S5, S6 FAIL) |
| rehearsal 3 rescore | RESCORE_R3 OK: v10 findings = v9's exactly; 0 schema violations; real caps 600.0 / 60.0 / 90.0; receipts unchanged (75 files) |
| syntax | 7 sh ok, ast.parse ok 32 |
| ruff | All checks passed |
