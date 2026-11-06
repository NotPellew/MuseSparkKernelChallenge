# v4 test status (final bytes, `date -u` 2026-11-06 09:09:52-09:15:36 UTC; CPU only, CUDA_VISIBLE_DEVICES empty; one at a time; MEASURED)

Runner: one shell script, each suite after the previous one; logs beside this file; `suite_summary.tsv` has the raw rows.
Sealed afterwards at 09:16 UTC by `tools/seal_v4.py`: PREREG 6206b30d..., PINS 8635dda4..., MD5SUMS 40bde761...

| suite | result | exit | v3 |
|---|---|---|---|
| stage 1: `check_patch.py --selftest`; `check_patch.py patch.diff`; `tests/make_tree.sh` | PASS; CLEAN, 245,128 / 409,600 B; applies | 0, 0, 0 | same |
| `fixtures_cpu.py` (full) | 89/89 in 75 s | 0 | 89/89 |
| `prove_device_code.py` | IDENTICAL | 0 | IDENTICAL |
| `dryrun_probe_cpu.py` | OK: path problems [], defects 10/10 caught, mixed True (203 s) | 0 | OK, 10/10 |
| `test_finalizer.py` | 21/21 | 0 | 13/13 |
| `fixtures_scorer.py` (stage 3) | 75/75 | 0 | 53/53 |
| `fixtures_stage2b.py` | 60/60 | 0 | 47/47 |
| `test_stage2b_arm.py` | 14/14 | 0 | 10/10 |
| `dryrun_flow.py` | 28/28 | 0 | 28/28 |
| `test_stop_plan.py` | 27/27 | 0 | 18/18 |
| `test_idle_guard.py` | 33/33 | 0 | 24/24 |
| `test_operator_paths.py` (new in v4) | 22/22 | 0 | - |
| `bash -n` (8 files), `ast.parse` (28 files) | no error | 0 | 8 / 27 |
| ruff 0.15.1 `check --select=F401,F821,F823,UP037` (28 files) | All checks passed | 0 | 4 unused imports |

`fail_first/` holds every new fixture's run on v3's code (md5s shown) and after the fix; `rescore_rehearsal3/` the
rescoring of rehearsal 3's real receipts; `setproctitle_image_probe/` the judge-image probe.
