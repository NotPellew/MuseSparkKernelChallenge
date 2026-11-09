# v16 suites on the final bytes (MEASURED, `suite_summary.tsv`, 2026-11-09 12:41:36-12:50:09 UTC)

**Where:** dev-job session `20261109T124132-m0e-v16-build-0a0dc595aec0`, runner `tests/out/run_suites_v16.sh`, CPU only
(`CUDA_VISIBLE_DEVICES` empty), `-I -B` on every Python run.

**Memory:** MemAvailable was 14-16 GiB before every heavy suite (the rule: at least 10 GiB).

**Packet md5s:** unchanged from before the run to after it (50 files outside `tests/out/`, REPORT.md,
REPORT_ONLY_JOB_PLAN.md and the seal outputs).

| suite | result |
|---|---|
| stage 1 (`check_patch --selftest`, `check_patch`, `make_tree` on a55ab7d5) | 3/3 rc 0: selftest PASS; CLEAN, 156,623 / 409,600 B; applies |
| fixtures_cpu (v4 tree) | 91/91 OK |
| prove_device_code (v4 tree) / on v12's and v13's trees | IDENTICAL / DIFFERENT, DIFFERENT (exit 1, as required) |
| dryrun_probe_cpu (the builder's copy, real probe code, stand-in kernel) | DRYRUN OK: path ok, defects 10/10, mixed, selftest |
| schema_vs_dryrun | 8/8 OK |
| fixtures_scorer | 124/124 OK |
| fixtures_stage2b | 112/112 OK |
| mutation_scorers (v13's bytes) | s3: 74,327 mutations, 73,963 not PASS, 364 PASS whitelisted, **0 PASS not whitelisted**, 0 crashes; s2: 7,112, 6,898, 214, 0, 0 |
| test_stage2b_arm / dryrun_flow / test_stop_plan | 14/14 / 29/29 / 27/27 |
| test_idle_guard (this packet's guard, label "v12") / test_operator_paths | 105/105 / 22/22 |
| Kimi's scripts (on_v16) | adversarial 15 cases, 0 contract failures; extra 2, 0; post-watch under 90 GPU-min; price gate all_ok |
| fail-first: v16's scorer fixtures on v13's scorer | 42/124 (exit 1, as required) |
| s6 negative control / seal rules negative control (`seal_rules_nc.py`) | 2/2 / 52/52 |
| rescore of rehearsal 3 (stage 2b scorer) | RESCORE_R3 OK |
| report_only_removed (`list_removed.py`) | 10 files, 558 v14 lines removed or shortened, 4 files removed (`report_only_removed.txt`) |
| syntax / ruff (F401, F821, F823, UP037) | 7 sh + 30 py parse; All checks passed |
| pycache after the run / files without o+r | 0 / 0 |
