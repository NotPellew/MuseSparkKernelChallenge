# v13 suite runs (MEASURED; dev-job session 20261109T004506-m0e-v13-build-dfc1078c198d, CPU only, -I -B on every Python run)

- **Attempt 1** (`run_suites_v13.sh`, 01:08:31-01:12:32 UTC; summary kept as `artifacts/suite_summary_attempt1.tsv`): three
  failures, all in my own test scaffolding, none in the box code:
  - `fixtures_cpu` crashed at import: it uses helpers (`m0d_module_text`, `M0D_PATCH`) of `tests/prove_device_code.py`,
    which my rewrite had dropped;
  - the negative control `prove_device_code_on_v12_tree` crashed (v12's build API) instead of reporting DIFFERENT;
  - `rescore_rehearsal3` expected only the patch-md5 finding; the re-pinned 14-file inventory also, necessarily, adds
    the inventory and patched-file md5 findings for rehearsal 3's old-patch records (no v12 finding disappeared, 0 schema
    violations).

  Fixes: the helpers restored in `prove_device_code.py`, which now records a per-family error as DIFFERENT; the rescore
  rule became "every v12 finding stays, every new finding is an identity finding (the patch md5, the inventory, a
  patched file's md5 against tree_m0e)".
- **Attempt 2, the final bytes** (01:13:31-01:18:54 UTC): every suite as below. Code md5 snapshots before and after the run
  (`artifacts/v13_code_before2.md5`, `v13_code_after2.md5`) are identical. MemAvailable >= 12 GiB before each heavy suite.
  No `__pycache__` or `.pyc`. Afterwards `chmod -R o+rX` on the packet (the operator-prep lesson): 0 files without o+r.

| suite | result |
|---|---|
| stage 1 (`check_patch.py` selftest, the patch CLEAN, `make_tree.sh` applies to a55ab7d5) | 3/3 rc=0; 155,107 / 409,600 B (37.9 %), CLEAN |
| fixtures_cpu (the builder's adapted copy) on the 1f448599 tree | 89/89 |
| prove_device_code (v13 identity proof) | IDENTICAL: CUDA 2a541f34, sha1 2f21aa7a, the three families' defines / names / flags / entry point, the build child, the scorer and probe pins, the builder's SASS records |
| negative control: the same proof on v12's two-build tree | DIFFERENT (exit 1), as required |
| dryrun_probe_cpu (v13 probe and scorer) | DRYRUN OK: path problems [], defects 5/5 caught, mixed True |
| schema_vs_dryrun | 8/8 |
| fixtures_scorer | 114/114 |
| fixtures_stage2b | 112/112 |
| mutation_scorers | stage 3: 31,831 mutations, 324 whitelisted PASS, 0 other PASS, 0 crashes; stage 2b: 7,112, 214, 0, 0; whitelist unchanged |
| test_stage2b_arm | 14/14 |
| dryrun_flow | 29/29 |
| test_stop_plan | 27/27 |
| test_idle_guard | 105/105 (byte-identical to v12's apart from the path, so it still prints "v12") |
| test_operator_paths | 22/22 |
| Kimi's scripts on v13 | adversarial 15 cases, extra 2 cases, 0 contract failures; post-watch S+5,169.2 s = 86.153 min (one measured scenario; ceiling S+5,170 s = 86.167 min); price gate 12/12 |
| fail-first: fixtures_scorer on v12's scorer | 37/114, exit 1 |
| fail-first: fixtures_scorer on the builder's CPU-test scorer copy | 37/114, exit 1 |
| s6_negative_control | 2/2 |
| rehearsal 3 rescore (stage 2b scorer, real records) | RESCORE_R3 OK: 0 schema violations; every v12 finding kept; the new findings are identity findings only (2, 2, 11 and 13 per arm / final); receipts unchanged |
| syntax | 7 sh ok, ast.parse ok 30 |
| ruff | All checks passed |
