# Companion test PR for the Muse Spark WGS patch v3 (cc8c9b82)

Written 2026-11-09 by the implementation sub-agent (Opus 5.5) for T3. This is the v2 companion
(`../m0e_reshape_20261109_v2_companion/`, not edited), rebased onto patch v3 (`../m0e_reshape_20261109_v3/patch.diff`,
md5 `cc8c9b820aedbd78ac27927826dec95f`). It answers Sol's FIX FIRST item 1 (`../m0e_reshape_20261109_v2/REVIEW_final_sol.md:9-21`).

MEASURED means run here; CLAIMED means inference. SGLang's conventions with citations are in `CONVENTIONS.md`,
unchanged from v2.

## What the companion PR contains

The files sit at their SGLang paths under `test/`. They form a separate PR because `check-no-registered-tests-in-package`
forbids registered tests inside `python/sglang/`.

| file | registration | cases | covers |
|---|---|---|---|
| `test/registered/unit/layers/moe/muse_spark_wgs/test_packing.py` | CPU, `base-a-test-cpu`, est 10 s | 5 | packer and inverse tables; round trip for both bank formats; corrupted banks seen; scale predicates |
| `.../muse_spark_wgs/test_selftest_stats.py` | CPU, est 8 s | 10 | block statistics and bounds, the documented blind spot, the mixed-route statistic and batch |
| **`.../muse_spark_wgs/test_selftest_launches.py`** (new in v3) | CPU, est 8 s | 4 | the self-test's launch plan, pinned (details below) |
| `.../muse_spark_wgs/test_admission.py` | CPU, est 8 s | 9 | one layer's fault policy: success owns the banks, build-failure latch, rejection, damage, `AcceleratorError`, mixed failure sticks, EP and serving-mode preconditions |
| `.../muse_spark_wgs/test_runner_dispatch.py` | CPU, est 8 s | 19 | chunking at widths 0..16,384 on the one build; misaligned ids; source assembly; build switches |
| `.../muse_spark_wgs/test_lifecycle.py` | CPU, est 8 s | 11 | across layers and model loads in one process (details below) |
| `test/registered/unit/layers/quantization/test_muse_spark_nvfp4_moe_fast_moe.py` | CPU, est 10 s | 14 | the real quantization hook (details below) |
| `test/registered/kernels/ops/moe/test_muse_spark_wgs.py` | CUDA, `stage="base-b-kernel-unit", runner_config="1-gpu-large"` (H100), est 360 s | 141 | the kernel on SM90 (details below). **NOT RUN** (`GPU_RUN.md`) |

- **`test_selftest_launches.py`:**
  - the launch plan is T8 and T40 empty routes, iso1024 as 32 calls of 32 rows, then one call (384 / 384 / 256);
  - the summary carries `t1024` and `t32`;
  - a defect only the 32-row calls see is rejected, and so is one only the one call sees, and a nonzero T8 output.
- **`test_lifecycle.py`:**
  - the mixed check and the build run once per scale format;
  - a failed check or build stays latched across a reload;
  - a reload reuses the build and the scratch and frees the previous model's banks;
  - the rank summary;
  - the watchdog is cancelled after every outcome.
- **`test_muse_spark_nvfp4_moe_fast_moe.py`:**
  - the switch and the device decide whether the fast path may run;
  - switch off keeps stock Marlin and allows updates;
  - an admitted layer frees the checkpoint layout;
  - a rejected layer keeps stock and still refuses updates;
  - ranks with mixed admissions refuse updates identically, through the real `WeightUpdater`;
  - preparation errors keep stock or stop loading;
  - the forward takes the fast path only for an admitted layer.
- **GPU file (LUT, PRMT and SC6):**
  - the reference at 18 widths;
  - decode T = 1..8 with 1, 3 or 8 live local routes;
  - graph replays checked every 25th replay, and new inputs between replays;
  - a negative control;
  - banks and checkpoint unchanged after all launches.

Every file ends in `if __name__ == "__main__": sys.exit(pytest.main([__file__, "-v"]))`.

### Changes against the v2 companion

- **New:** `test_selftest_launches.py`.
  - It pins the self-test checks that patch v3 restored (Opus's FIX FIRST item 1, Yannic's decision): the T8
    empty-route launch and the 32 iso1024 calls of 32 rows. Without such a test, a later cleanup could drop them
    silently again, as the one-build reshape did.
  - The kernel, the FP64 reference and the norm known-answer check are stubbed with one cheap model, so it runs on CPU
    in about a second.
- **Tools** point at the v3 patch (`tools/assemble_tree.sh` checks md5 `cc8c9b82…`).
- **`tools/planted_defects.py`** has two more defects: iso1024 as one call instead of 32 (the v2 behaviour), and
  `_EMPTY_TOKENS` back to `(40,)`.
- **The other seven test files are byte-identical to the v2 companion's.** v3 changed no code path they reach. The
  admission log tokens they could read are not asserted anywhere.

## Evidence (MEASURED, CPU only, `CUDA_VISIBLE_DEVICES` empty, dev-job session `20261109T085636-m0e-v3-companion-32b74a865e31`)

**The tree** (`tools/assemble_tree.sh`): a55ab7d5 with patch v3 applied, a55ab7d5's CI code and configs, all 2,332
upstream registered files, plus the 8 companion files. None overwrote an upstream file.

**Pinned CI collection** (`tools/ci_collect.py`, Python 3.12.14; `evidence/ci_collect.json`, verdict PASS):
- `collect_tests(sanity_check=True)` over 2,340 files: no error, 2,857 registrations.
  - Each companion file has a main entry and one enabled registration.
  - The five v2 drafts still raise `ValueError`.
- `run_suite.py` `main()`, with execution replaced by a recorder:
  - `--hw cpu --suite base-a-test-cpu` selects 824 files, including all seven CPU files;
  - the kernel-unit suite in two partitions puts the GPU file in partition 0 (108 files);
  - every run exits 0.
- `check-registered-tests`, `check-no-bare-pytest-main` and `check-no-registered-tests-in-package` return rc 0. The
  generic file hooks are clean.

**Real pytest** (9.2.0, Python 3.14.4, torch 2.15.0, `-B`, `-p no:cacheprovider`):
- 213 cases collected;
- **72 passed, 141 skipped** (GPU: "the WGS kernel is sm_90a only"), rc 0;
- run as CI's fork worker runs a file (`sys.argv = [file, "-f"]`, `__main__`): each of the 8 files rc 0
  (`evidence/as_ci.log`);
- a copy without the T8 launch exits 1 through the same path (`evidence/as_ci_mutant.log`).

**Planted-defect control** (`tools/planted_defects.py`, `evidence/planted_defects.json`): each of the 12 single defects
fails at least one test. See `evidence/planted_defects.log` for the per-defect counts.

**Format and lint:**
- ruff 0.16.8 (SGLang pins 0.15.1): `format --check` clean;
- `--select F401,F821,F823,UP037` clean;
- `--select I` with `known-first-party=sglang` clean (`evidence/ruff.log`).

## Mapping to Sol's item 1 (unchanged from v2, plus the restored checks)

| Sol asked | status |
|---|---|
| main entry, pinned CI collection, real invocation | done, MEASURED |
| real-hook lifecycle (success frees natives, rejection keeps stock, mixed admissions refuse updates uniformly) | done on CPU, MEASURED with local stand-ins for modules outside the tree |
| T=1 live local route and empty-route case; LUT / PRMT explicit; main at small widths | written in the GPU file, **NOT RUN** |
| GPU tests executed under an authorized SM90 job | **NOT DONE** (`GPU_RUN.md`; T3 decides) |
| 200 replays are not the 2,000-replay qualification | stated in the GPU file |
| (v3) the restored self-test launches are covered | `test_selftest_launches.py`, MEASURED on CPU; the dry run in `../m0e_reshape_20261109_v3/` also runs the real `run_selftest` on its stand-in kernel |

## Behaviour pinned for T3 (MEASURED on CPU, unchanged from v2)

- After a reload in the same process, the rank summary counts both loads.
- A failed build or mixed check from the first load keeps later loads on stock.
- The device scratch (about 165 MB per device, CLAIMED from `runner.py`), the loaded extensions and `_MIXED` live for
  the whole process.

## Unverified

- **The GPU test has never run.** No CUDA context was created in any run here.
- **The CPU tests ran against local stand-ins.**
  - 16 sglang modules outside the assembled tree were replaced (`evidence/pytest_run.log`).
  - SGLang's CI loads the real ones. `GPU_RUN.md` gives the seconds-long judge-image command that closes this gap.
  - Import order in the real package and patching the inherited `restore_weights_before_loading` are CLAIMED.
- **Toolchain:**
  - Python 3.14 for pytest and 3.12 for collection, against CI's interpreter;
  - ruff 0.16.8 against 0.15.1;
  - isort itself, codespell and a full `pre-commit run` were not run.
- **CI's live CPU partitioning** was not reproduced.
- **est_time values and the GPU runtime:** CLAIMED.

## Files

- `test/`: the PR content.
- `CONVENTIONS.md`, `GPU_RUN.md`.
- `tools/`: local verification only.
- `evidence/`.
- `MD5SUMS`.
