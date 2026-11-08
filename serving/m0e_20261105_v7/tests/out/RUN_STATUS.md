# v7 test status (final bytes, run 2, `date -u` 2026-11-08 13:19:29-13:30:01 UTC; CPU only, CUDA_VISIBLE_DEVICES empty; one at a time; MEASURED)

- **Runner:** `run_suites_v7.sh` (beside this file) in dev-job session `20261108T120906-m0e-v7-build-fd84721211bd`.
  MemAvailable was checked before each heavy suite: 17-19 GiB, all at least 10. Raw rows: `suite_summary.tsv`; one log per
  suite beside it.
- **Why a run 2.** Run 1 (13:04:22-13:15:29 UTC) gave the same results, but a stray
  `box/__pycache__/strict_schema.cpython-314.pyc` was in the packet while it ran. It was written at 13:02:59 UTC by a dev
  run of `tests/dryrun_flow.py`, which starts `box/stage2b_score.py` as a subprocess without `-B`; the scorer loads
  `strict_schema.py` beside it, so Python cached its bytecode. The source had not changed since 12:31 UTC, so the cache
  matched it, and run 1's own dryrun_flow would have written one too. Fix (test-only): `-B` on dryrun_flow's six
  subprocesses. The cache was removed, then every suite was rerun (run 2) with no cache present.
- **Run 2 wrote no `__pycache__` or `.pyc`** (`find`, after the run), and no code byte changed after run 2 started (md5 of
  every non-doc file equals its snapshot). Only docs (PREREG's two run figures, REPORT, this file) were written afterwards.

| suite | result | exit |
|---|---|---|
| stage 1: `check_patch.py --selftest`; `check_patch.py patch.diff`; `tests/make_tree.sh` | PASS; CLEAN, 245,128 / 409,600 B; applies | 0, 0, 0 |
| `fixtures_cpu.py` (full) | 89/89 | 0 |
| `prove_device_code.py` | IDENTICAL | 0 |
| `dryrun_probe_cpu.py` | OK: path problems [], defects 10/10 caught, mixed True | 0 |
| `schema_vs_dryrun.py` (new) | 8/8 | 0 |
| `test_finalizer.py` | 21/21 | 0 |
| `fixtures_scorer.py` (stage 3) | 108/108 | 0 |
| `fixtures_stage2b.py` | 96/96 | 0 |
| `mutation_scorers.py` (new) | OK: stage 3 87,298 mutations, 0 PASS outside the whitelist (428 whitelisted), 0 crashes; stage 2b 7,112, 0 outside (214), 0 crashes | 0 |
| `test_stage2b_arm.py` (local-loopback fake server) | 14/14 | 0 |
| `dryrun_flow.py` | 28/28 | 0 |
| `test_stop_plan.py` | 27/27 | 0 |
| `test_idle_guard.py` (rewritten) | 61/61 | 0 |
| `test_operator_paths.py` | 22/22 | 0 |
| Kimi's scripts on v7 (`kimi_scripts/on_v7/`) | adversarial_scorers 15/15 and extra_scorers 2/2 contract_ok; post_watch last command S+5,169.2 = 86.153 min, under 90; price gate 12/12 ok | 0 each |
| fail-first on v6's bytes (`fail_first/F7_*`) | guard 25/36 (11 contract FAIL, 8 N/A); scorer 90/108; stage 2b 76/96; mutation: stage 3 16,321 PASS outside the whitelist + 6,060 crashes, stage 2b 1,256 + 386 | 1 each (expected) |
| rehearsal 3 rescore (`rescore_rehearsal3/`) | 0 schema violations on 11 real records; v7 = v6 as multisets; minus 6 copy-path findings = original | 0 |
| `bash -n` (7 files), `ast.parse` (32 files) | no error | 0 |
| ruff 0.16.8 `check --isolated --select=F401,F821,F823,UP037 --exclude tests/out` | All checks passed | 0 |
