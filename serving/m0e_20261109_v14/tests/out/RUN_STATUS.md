# v14 suites on the final bytes (MEASURED, `suite_summary.tsv`, run 2: 2026-11-09 10:35:36-10:51:29 UTC)

**Where:** dev-job session `20261109T091344-m0e-v14-build-f2665dd01c9f`, runner `tests/out/run_suites_v14.sh`, CPU only
(`CUDA_VISIBLE_DEVICES` empty), `-I -B` on every Python run.

**Memory:** MemAvailable was 13-16 GiB before every heavy suite. The rule is at least 10 GiB; the runs waited until
then.

**Packet md5s:** unchanged from before run 2 to after it (every file outside `tests/out/`, REPORT.md and the two seal
outputs; 54 files).

**Run 1 (10:20:07-10:34:41 UTC, `run1_suite_summary.tsv`):** the same results, with one scaffolding defect. On a scorer
without `report_only` (the fail-first runs), case Z12 raised AttributeError, so those runs ended early instead of
counting every case. Z12 and Z13 were changed to fail cleanly instead; the expected verdicts are unchanged. Run 2 re-ran
every suite on the final bytes.

| suite | result (run 2) |
|---|---|
| stage 1 (`check_patch --selftest`, `check_patch`, `make_tree` on a55ab7d5, the pinned `test/pytest.ini` vs `git show a55ab7d5:`) | 4/4 rc 0: selftest PASS; CLEAN, 156,623 / 409,600 B; applies; pytest.ini md5 1bbb1cdb equal |
| fixtures_cpu (v4 tree) | 91/91 OK |
| prove_device_code (v4 tree) | IDENTICAL (CUDA b3a158ce, tag 738f2613, the SASS evidence chain, compiled input v4 = v3) |
| the same on v12's tree / v13's tree (negative controls) | DIFFERENT / DIFFERENT (exit 1, as required) |
| dryrun_probe_cpu (real probe code, stand-in kernel) | DRYRUN OK: path ok, defects 10/10 caught, mixed True, selftest True (37 launches), **decode rows True** |
| schema_vs_dryrun | 11/11 OK (incl. `decode_rows_schema()` on the real record and 2 rejected mutants) |
| fixtures_scorer | **142/142 OK** (124 + Z1-Z14: 18 report-only cases) |
| fixtures_stage2b | 112/112 OK |
| mutation_scorers | s3: 83,129 mutations, 74,103 not PASS, 9,026 PASS whitelisted, **0 PASS not whitelisted**, 0 crashes; **report-only 8,802: 8,662 verdict PASS and summary.json byte-identical, 140 duplicate-key INCOMPLETE (the parse-layer exception), 0 changed**. s2: 7,112, 6,898, 214, 0, 0 |
| test_stage2b_arm / dryrun_flow / test_stop_plan | 14/14 / **33/33** / 27/27 |
| test_idle_guard (this packet's guard, label "v12") / test_operator_paths | 105/105 / 22/22 |
| test_companion (companion.sh + companion.py, stub docker and pytest) | **43/43 OK** |
| companion_sync_perms | 1/1: 12 files o+r, 17 parent dirs o+rx, the sync line = the 8 pinned files |
| Kimi's scripts (on_v14) | adversarial 15 cases, 0 contract failures; extra 2, 0; post-watch under 90 GPU-min (last command 86.15); price gate all_ok |
| fail-first: v14 fixtures on v13's scorer | 43/142 (exit 1, as required) |
| fail-first: on the builder's v4 copy | not informative: that copy has no `manifest/`, so every case errors (0/140, then an uncaught error in Z13) |
| fail-first: broken scorer F14a (no strip) | 45/142 (exit 1) |
| fail-first: broken scorer F14b (decode rows schema-checked into the verdict) | 140/142 (Z5, Z6 fail); its mutation run: **7,640 report-only mutations changed the verdict, MUTATION_TEST FAIL** (exit 1, as required) |
| s6 negative control / seal comments-and-marked-blocks negative control | 2/2 / 18/18 |
| rescore of rehearsal 3 (stage 2b scorer) | RESCORE_R3 OK: v12's findings kept, only identity findings added, 0 schema violations, receipts unchanged |
| syntax / ruff (F401, F821, F823, UP037) | 8 sh + 32 py parse; All checks passed |
| pycache after the run / files without o+r | 0 / 0 |
