# v8 test status (final bytes, `date -u` 2026-11-08 13:45:08-13:57:34 UTC; CPU only, CUDA_VISIBLE_DEVICES empty; `-B` on every Python run; one at a time; MEASURED)

- **Runner:** `run_suites_v8.sh` (beside this file) in dev-job session `20261108T133750-m0e-v8-build-9c06ca784e3e`.
  MemAvailable was 17-18 GiB before each heavy suite, all at least 10. Raw rows: `suite_summary.tsv`.
- **No `__pycache__` or `.pyc` in the packet after the run** (`find`, last row of `suite_summary.tsv`).
- **No code byte changed after the run started** (the md5 of all 48 non-doc files equals the snapshot).

| suite | result | exit |
|---|---|---|
| stage 1: `check_patch.py --selftest`; `check_patch.py patch.diff`; `tests/make_tree.sh` | PASS; CLEAN, 245,128 / 409,600 B; applies | 0, 0, 0 |
| `fixtures_cpu.py` (full) | 89/89 | 0 |
| `prove_device_code.py` | IDENTICAL | 0 |
| `dryrun_probe_cpu.py` | OK: path problems [], defects 10/10 caught, mixed True | 0 |
| `schema_vs_dryrun.py` | 8/8 | 0 |
| `test_finalizer.py` | 21/21 | 0 |
| `fixtures_scorer.py` (stage 3) | 108/108 | 0 |
| `fixtures_stage2b.py` | 96/96 | 0 |
| `mutation_scorers.py` | stage 3: 87,298 mutations, 0 PASS outside the whitelist (428 whitelisted), 0 crashes; stage 2b: 7,112, 0 (214), 0 | 0 |
| `test_stage2b_arm.py` (local-loopback fake server) | 14/14 | 0 |
| `dryrun_flow.py` | 28/28 | 0 |
| `test_stop_plan.py` | 27/27 | 0 |
| `test_idle_guard.py` (with decision D's D1-D10) | 79/79 | 0 |
| `test_operator_paths.py` | 22/22 | 0 |
| Kimi's scripts (`kimi_scripts/on_v8/`) | 17/17 contract_ok; post-watch last command S+5,169.2 = 86.153 min; price gate 12/12 | 0 each |
| fail-first for D on v7's guard (`fail_first/F8_test_idle_guard_on_v7.log`) | 67/69: D1 and D1b fail; D7-D9 N/A | 1 (expected) |
| rehearsal 3 rescore (`rescore_rehearsal3/`) | 0 schema violations on 11 real records; v8 = v7 exactly in every arm and the final score; minus 6 copy-path findings = original | 0 |
| `bash -n` (7 files), `ast.parse` (32 files) | no error | 0 |
| ruff 0.16.8 `check --isolated --select=F401,F821,F823,UP037 --exclude tests/out` | All checks passed | 0 |
