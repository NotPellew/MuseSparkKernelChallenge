# v12 suite run (MEASURED; dev-job session 20261108T191801-m0e-v12-build-f4d6e69c6388, CPU only, -B on every Python run)

- **Full run** `tests/out/run_suites_v12.sh`, 19:21:23-19:29:03 UTC, every suite one at a time; MemAvailable >= 17 GiB
  before each heavy suite (`suite_summary.tsv`).
- **Code md5 snapshots** before and after the run (`artifacts/v12_code_before.md5`, `v12_code_after_run.md5`): no code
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
| test_idle_guard | 105/105 (v12; v11's 87 + D6c x15 + D12 x3); 7 OUT OF SCOPE (decision E) rows printed, not counted |
| test_operator_paths | 22/22 |
| Kimi's scripts on v12 | adversarial 15 cases, extra 2 cases, 0 contract failures; post-watch S+5,169.2 s = 86.153 min (one measured scenario; arithmetic ceiling S+5,170 s = 86.167 min); price gate 12/12 |
| fail-first: test_idle_guard on v11 | 92/105, exit 1: 12 D6c cases (Sol's 8, CR, CRLF, trailing space, 21 digits) and D12c fail |
| s6_negative_control | 2/2 |
| rehearsal 3 rescore | RESCORE_R3 OK: v12 findings = v11's exactly; 0 schema violations; receipts unchanged (75 files) |
| syntax | 7 sh ok, ast.parse ok 32 |
| ruff | All checks passed |
