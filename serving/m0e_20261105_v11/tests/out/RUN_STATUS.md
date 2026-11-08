# v11 suite run (MEASURED; dev-job session 20261108T184917-m0e-v11-build-1ad0ea8b4412, CPU only, -B on every Python run)

- **Full run** `tests/out/run_suites_v11.sh`, 18:53:16-19:01:29 UTC, every suite one at a time; MemAvailable >= 17 GiB
  before each heavy suite (`suite_summary.tsv`).
- **Code md5 snapshots** before and after the run (`artifacts/v11_code_before.md5`, `v11_code_after_run.md5`): no code
  file changed. Only `REPORT.md` differs; it is not code, no suite reads it, and MD5SUMS excludes it.
- No rerun was needed. No `__pycache__` or `.pyc` in the packet after the run.

| suite | result |
|---|---|
| stage 1 | 3/3 rc=0, CLEAN, 245,128 B |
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
| test_idle_guard | 87/87 (v11; v10's 78 + D6b x7 + D11 x2); 7 OUT OF SCOPE (decision E) rows printed, not counted |
| test_operator_paths | 22/22 |
| Kimi's scripts on v11 | adversarial 15 cases, extra 2 cases, 0 contract failures; post-watch S+5,169.2 s = 86.153 min (one measured scenario; arithmetic ceiling S+5,170 s = 86.167 min); price gate 12/12 |
| fail-first: test_idle_guard on v10 | 79/87, exit 1: D6b x6 and D11 x2 fail; D6b "a duplicate with extra fields" holds on v10 too |
| s6_negative_control | 2/2 |
| rehearsal 3 rescore | RESCORE_R3 OK: v11 findings = v10's exactly; 0 schema violations; receipts unchanged (75 files) |
| syntax | 7 sh ok, ast.parse ok 32 |
| ruff | All checks passed |
