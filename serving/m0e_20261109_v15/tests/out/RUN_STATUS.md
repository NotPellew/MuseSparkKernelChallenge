# v15 suites on the final bytes (MEASURED, `suite_summary.tsv`, 2026-11-09 11:47:51-12:02:04 UTC)

**Where:** dev-job session `20261109T113751-m0e-v15-build-de192630f220`, runner `tests/out/run_suites_v15.sh`, CPU only
(`CUDA_VISIBLE_DEVICES` empty), `-I -B` on every Python run.

**Memory:** MemAvailable was 15 GiB before every heavy suite (the rule: at least 10 GiB).

**Packet md5s:** unchanged from before the run to after it (every file outside `tests/out/`, REPORT.md and the two seal
outputs; 56 files).

| suite | result |
|---|---|
| stage 1 (`check_patch --selftest`, `check_patch`, `make_tree` on a55ab7d5, the pinned `test/pytest.ini` vs `git show a55ab7d5:`) | 4/4 rc 0: selftest PASS; CLEAN, 156,623 / 409,600 B; applies; pytest.ini md5 1bbb1cdb equal |
| fixtures_cpu (v4 tree) | 91/91 OK |
| prove_device_code (v4 tree) / on v12's and v13's trees | IDENTICAL / DIFFERENT, DIFFERENT (exit 1, as required) |
| dryrun_probe_cpu (real probe code, stand-in kernel) | DRYRUN OK: path ok, defects 10/10, mixed, selftest (37 launches), decode rows |
| schema_vs_dryrun | 11/11 OK |
| fixtures_scorer | **146/146 OK** (124 + Z1-Z18) |
| fixtures_stage2b | 112/112 OK |
| mutation_scorers | s3: 84,370 mutations, 73,963 not PASS, 10,407 PASS whitelisted, **0 PASS not whitelisted**, 0 crashes; **report-only (25_decode/, 40_companion/) 10,043: all 10,043 verdict PASS and summary.json byte-identical, 0 changed**. s2: 7,112, 6,898, 214, 0, 0 |
| test_stage2b_arm / dryrun_flow / test_stop_plan | 14/14 / **33/33** / 27/27 |
| test_idle_guard (this packet's guard, label "v12") / test_operator_paths | 105/105 / 22/22 |
| test_companion (report_only.sh + companion_tree.sh + companion.py, stub docker and pytest) | **51/51 OK** |
| companion_sync_perms | 1/1: 14 files o+r, 17 parent dirs o+rx, the sync line = the 8 pinned files |
| **test_report_only_isolation (Sol's two reproductions as fixtures)** | **8/8 OK on v15** |
| Kimi's scripts (on_v15) | adversarial 15 cases, 0 contract failures; extra 2, 0; post-watch under 90 GPU-min; price gate all_ok |
| fail-first: the isolation fixtures on v14's code | **4/8: D1 crash, D2 hang, D3 CUDA error, R1 Sol's reserve case FAIL** (exit 1, as required); D0, R0, R2, R3 pass on v14 too |
| fail-first: v15's scorer fixtures on v14's / v13's scorer | 130/146 / 43/146 (exit 1, as required) |
| fail-first: broken scorer F15a (the decode exit code in the verdict) | 144/146 (Z8, Z15 fail); its mutation run: **5 report-only mutations changed the verdict, MUTATION_TEST FAIL** (exit 1, as required) |
| s6 negative control / seal comments-and-marked-blocks negative control | 2/2 / 17/17 |
| rescore of rehearsal 3 (stage 2b scorer) | RESCORE_R3 OK |
| syntax / ruff (F401, F821, F823, UP037) | 9 sh + 33 py parse; All checks passed |
| pycache after the run / files without o+r | 0 / 0 |
