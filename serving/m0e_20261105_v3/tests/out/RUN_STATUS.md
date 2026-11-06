# v3 test status (final bytes, `date -u` 2026-11-06 07:32-07:36 UTC; CPU only, CUDA_VISIBLE_DEVICES empty; MEASURED)

Every suite ran one at a time on the final bytes, after the rehearsal's B3 fix and the recording of Yannic's decisions.
Sealed at 07:37 UTC by `tools/seal_v3.py`: PREREG 454716ed..., PINS dc2c27b2..., MD5SUMS 7ea24060.... The earlier
06:57 UTC seal was withdrawn.

| suite | result | exit |
|---|---|---|
| stage 1: `check_patch.py --selftest`; `check_patch.py patch.diff`; `tests/make_tree.sh` | PASS; CLEAN, 245,128 / 409,600 B; applies | 0, 0, 0 |
| `fixtures_cpu.py` (full) | 89/89 in 78 s | 0 |
| `prove_device_code.py` | IDENTICAL | 0 |
| `dryrun_probe_cpu.py` | OK, 10/10 defects | 0 |
| `test_finalizer.py` | 13/13 | 0 |
| `fixtures_scorer.py` (stage 3) | 53/53 | 0 |
| `fixtures_stage2b.py` | 47/47 (Z0 and Z1 assert STAGE 2 PASS with the label; CF and CF1 FAIL; N6f third package) | 0 |
| `test_stage2b_arm.py` | 10/10 (A3 now also: a venv file is not recorded) | 0 |
| `dryrun_flow.py` | 28/28 | 0 |
| `test_stop_plan.py` | 18/18 | 0 |
| `test_idle_guard.py` | 24/24 | 0 |
| `bash -n` (8 files), `ast.parse` (27 files) | no error | 0 |

`local_rehearsal/` holds the one local rehearsal of stage 2b, which is NOT a stage 2b pass (its README has the result).
