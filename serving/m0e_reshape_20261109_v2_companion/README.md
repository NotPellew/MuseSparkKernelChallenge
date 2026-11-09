# Companion test PR for the Muse Spark WGS patch 1f448599

Written 2026-11-09 (`date -u` 01:33 UTC) by the implementation sub-agent (Opus 5.5) for T3, as the fix for Sol's
FIX FIRST item 1 (`../m0e_reshape_20261109_v2/REVIEW_final_sol.md:9-21`).
- **The serving patch is untouched:** `../m0e_reshape_20261109_v2/patch.diff` is still md5
  `1f44859940ceed1bb555e70858339aac`, 155,107 bytes, and `../m0e_reshape_20261109_v2/MD5SUMS` verifies 50 of 50
  (`evidence/patch_unchanged.txt`).
- MEASURED means run here; CLAIMED means inference.

## What the companion PR contains

The files sit at their SGLang paths under `test/`. They form a separate PR because `check-no-registered-tests-in-package`
forbids registered tests inside `python/sglang/`. SGLang's conventions, with citations, are in `CONVENTIONS.md`.

| file | registration | cases | covers |
|---|---|---|---|
| `test/registered/unit/layers/moe/muse_spark_wgs/test_packing.py` | CPU, `base-a-test-cpu`, est 10 s | 5 | packer and inverse tables; one-expert round trip for both bank formats; corrupted banks seen; scale predicates |
| `.../muse_spark_wgs/test_selftest_stats.py` | CPU, est 8 s | 10 | block statistics, bounds, the documented blind spot, mixed-route statistic and batch |
| `.../muse_spark_wgs/test_admission.py` | CPU, est 8 s | 9 | the fault policy of one layer: success owns the banks, build failure latches, rejection, damage, `AcceleratorError`, mixed failure sticks, EP and serving-mode preconditions |
| `.../muse_spark_wgs/test_runner_dispatch.py` | CPU, est 8 s | 19 | chunking for widths 0..16,384 on the one build; misaligned ids; source assembly; build switches |
| **`.../muse_spark_wgs/test_lifecycle.py`** (new) | CPU, est 8 s | 11 | across layers and model loads in one process: the mixed check and the build once per scale format; a failed mixed check or build stays latched across a reload; a reload reuses the build and the scratch and frees the previous model's banks; the rank summary; the watchdog cancelled after every outcome |
| **`test/registered/unit/layers/quantization/test_muse_spark_nvfp4_moe_fast_moe.py`** (new) | CPU, est 10 s | 14 | the real quantization hook: the switch and the device decide; switch off keeps stock and updates; an admitted layer frees the checkpoint layout; a rejected layer keeps stock and still refuses updates; ranks with mixed admissions refuse updates identically, through the real `WeightUpdater`; preparation errors; the experts forward takes the fast path only when admitted |
| `test/registered/kernels/ops/moe/test_muse_spark_wgs.py` (completed) | CUDA, `stage="base-b-kernel-unit", runner_config="1-gpu-large"` (H100), est 360 s | 141 | per scale format LUT, PRMT and SC6: reference at 18 widths; decode T = 1..8 with 1, 3 or 8 live local routes; graph replays checked at every 25th replay; new inputs between replays; negative control; banks and checkpoint unchanged after all launches. **NOT RUN** (`GPU_RUN.md`) |

Every file ends in `if __name__ == "__main__": sys.exit(pytest.main([__file__, "-v"]))`, the ending that
`collect_tests` and `check-no-bare-pytest-main` require (`CONVENTIONS.md`).

### Changes to the five v2 files (`../m0e_reshape_20261109_v2/companion_tests/`, not edited)

- **All five:** add the main entry; format with ruff-format; split multi-statement lines. No assertion was removed or
  loosened.
- **`test_admission.py`:**
  - `_patched` now wraps `unittest.mock.patch.object`, the upstream idiom;
  - an autouse fixture resets `_GIVE_UP`, `_MIXED` and `_LEDGER` around each test, replacing the per-test `_reset()`.
- **`test_runner_dispatch.py`:** pytest's `monkeypatch` and `tmp_path` replace the hand-rolled patching and
  `tempfile`.
- **`test_selftest_stats.py`:** the random draws keep their old order, so the data is identical.
- **`est_time`:** set from the measured runtimes (3.2 s for all 68 CPU cases here); CLAIMED as CI budgets.
- **GPU test, changed from the draft:**
  - registered in `base-b-kernel-unit`, which 203 of SGLang's kernel-op tests use. It runs on any PR touching
    `test/registered/kernels/**`;
  - the LUT, PRMT and SC6 builds are explicit, each with an assertion that the loader's predicates pick it;
  - T=1 keeps its empty-route case and gains live-route cases;
  - replays are checked at intermediate points, not only after the last one;
  - a new-inputs graph test;
  - the negative control first checks that the clean block is within the bounds, so the control must flip;
  - a post-run integrity check.

### Item 3 of the brief: lifecycle coverage

| wanted | tests |
|---|---|
| backend enabled or disabled | `test_fast_path_may_run_only_with_the_switch_on_an_sm90_device` (on, default on, off, no CUDA, SM80, SM100); `test_switch_off_keeps_stock_marlin_and_allows_online_updates` |
| admission accepted or rejected per layer | `test_admitted_layer_takes_the_fast_path_and_frees_the_checkpoint_layout`; `test_rejected_layer_keeps_stock_marlin_and_still_refuses_updates`; `test_ranks_with_mixed_admissions_refuse_online_updates_alike` |
| fallback to stock | the rejected and switch-off tests (the Marlin repack runs on the checkpoint aliases); `test_preparation_errors[unexpected]`; `test_forward_takes_the_fast_path_only_for_an_admitted_layer[False]`; the admission build-failure and rejection tests |
| the mixed check once per build per process | `test_mixed_check_and_build_run_once_per_scale_format_per_process`; `test_a_failed_mixed_check_keeps_its_build_on_stock_for_the_whole_process`; `test_admission.py::test_mixed_check_runs_once_per_build_and_a_failure_sticks` |
| teardown and reuse across model reloads | `test_a_reload_reuses_build_and_scratch_and_frees_the_previous_model`; `test_a_build_failure_keeps_every_later_layer_on_stock_including_reloads`; `test_the_rank_summary_is_logged_once_per_load_and_counts_every_load`; `test_the_watchdog_is_cancelled_after_every_outcome` |
| GPU-only checks | the GPU file, skipped by `pytestmark = pytest.mark.skipif(not SM90, ...)`, SGLang's own pattern |

**Behaviour these tests pin, for T3 and Sol's later-cleanup item on module-global state (MEASURED on CPU, current
patch):**
1. After a second model load in the same process, the rank summary counts both loads: "6 experts layers prepared"
   after two loads of 3.
2. A failed build or a failed mixed check from the first load keeps the second load on stock. Neither is retried.
3. The device scratch, the loaded extensions and `_MIXED` outlive the model. The previous model's banks and fast
   states are freed.
   - CLAIMED, from `runner.py:14-42`: the scratch is about 165 MB per device and is held for the process lifetime.

None of this changes the patch; it documents what a maintainer would see.

## Mapping to Sol's item 1

| Sol asked (`REVIEW_final_sol.md:13-21`) | status |
|---|---|
| main entry in each file; pinned CI collection and real test invocation | **done, MEASURED** (below) |
| real-hook lifecycle: success frees natives, rejection keeps stock, mixed admissions refuse updates uniformly | **done on CPU, MEASURED** against the real hook, admission and `WeightUpdater`. Modules outside the tree were local stand-ins (Unverified) |
| T=1 with a live local route, and an empty-route case | **written, NOT RUN** (GPU) |
| LUT / PRMT coverage explicit | **written, NOT RUN** (GPU) |
| GPU numerics, negative control and graph tests executed on the reshaped build under an authorized SM90 job, results retained | **NOT DONE**: no GPU in this task. Command and estimate in `GPU_RUN.md`; T3 decides |
| 200 replays acknowledged as not the 2,000-replay qualification | stated in the GPU file's docstring and here; the soak stays in the box packet |
| main-at-small-width cases before scored endorsement (`:61`) | written (widths 1..33, decode 1..8 on the one build), NOT RUN |
| CI location and style housekeeping | taxonomy and kernel-unit stage done; ruff-format and the pinned ruff rules pass; isort approximated; codespell not run |

## Collection evidence (MEASURED, dev-job session `20261109T010205-m0e-companion-fix-0a31dc6b903f`, CPU only)

The session finished with status "failed". Its last run was the deliberate defective-copy run, which must exit 1
(`evidence/as_ci_mutant.log`). The scratch is kept for 48 hours; the artifacts are kept.

**The tree** (`tools/assemble_tree.sh`):
- a55ab7d5's files touched by the patch, with `1f448599` applied (v12 `make_tree.sh`);
- a55ab7d5's `test/run_suite.py`, `python/sglang/test/ci/`, the lint hooks and configs;
- all 2,332 registered files at a55ab7d5, plus the 7 companion files. None overwrote an upstream file.

**Pinned CI collection** (`tools/ci_collect.py`, Python 3.12.14; `evidence/ci_collect.json`, verdict PASS). It runs
a55ab7d5's own code:
1. `collect_tests(sanity_check=True)` over all 2,339 files: no error, 2,856 registrations.
   - Each companion file has a main entry and one enabled registration.
   - The five v2 files still raise `ValueError`, so the check tells old files from new.
2. `run_suite.py` `main()`, with only `run_unittest_files` replaced by a recorder:
   - `--hw cpu --suite base-a-test-cpu` selects 823 files, including the six CPU files;
   - `--hw cuda --suite base-b-kernel-unit-test-1-gpu-large --auto-partition-size 2`, as the kernel-unit workflow
     runs it, puts the GPU file in partition 0 (108 files). Partition 1 has 107 files and not this one.
   - Every run exits 0.
3. Hooks: `check-registered-tests` (the whole suite), `check-no-bare-pytest-main` and
   `check-no-registered-tests-in-package` each return rc 0. The generic file hooks are clean.

**Real pytest** (pytest 9.2.0, Python 3.14.4, torch 2.15.0 CPU, `CUDA_VISIBLE_DEVICES` empty, `-B`,
`-p no:cacheprovider`):
- `--collect-only`: 209 cases (`evidence/pytest_collect.log`);
- run: **68 passed, 141 skipped** ("the WGS kernel is sm_90a only"), rc 0 (`evidence/pytest_run.log`);
- run as CI's fork worker runs a file (`sys.argv = [file, "-f"]`, `runpy` as `__main__`): every file rc 0
  (`evidence/as_ci.log`). A defective copy gives rc 1 through the same path (`evidence/as_ci_mutant.log`).

**Planted-defect control** (`tools/planted_defects.py`, `evidence/planted_defects.json`). Each of 10 single
defects, planted in a copy of the patched sources, fails at least one test:
- update refusal only on admitted layers;
- checkpoint layout kept;
- switch ignored;
- mixed check on every layer;
- watchdog never cancelled;
- build failure not latched;
- banks pinned by module state;
- extension rebuilt per layer;
- scratch reallocated per call;
- forward never fast.

**Format and lint:**
- ruff 0.16.8 (SGLang pins 0.15.1): `format --check` clean;
- `--select F401,F821,F823,UP037` clean;
- `--select I` with `known-first-party=sglang` clean (`evidence/ruff.log`).

## Unverified

- **The GPU test was never run.** No CUDA context was created in any run here.
- **The CPU tests ran against local stand-ins.**
  - Sixteen sglang modules outside the assembled tree were replaced (list in `evidence/pytest_run.log`). Examples:
    `modelopt_quant`, `runtime_context`, `muse_spark_expert_tp`, and `weight_updater`'s loader and platform imports.
  - In SGLang's CI the real modules load. Upstream CPU tests already import the same modules
    (`test_derived_weight_cache.py`, `test_modelopt_nvfp4_moe_dispatch.py`,
    `test_muse_spark_helion_megakernel_integration.py`), so import on CPU is CLAIMED to work.
  - Not shown:
    - the import order in the real package (guarded with `# isort: off`, as upstream does);
    - patching the inherited `restore_weights_before_loading` on the real `ModelOptNvFp4FusedMoEMethod`.
  - `GPU_RUN.md` gives a seconds-long CPU command for the judge image that closes this gap.
- **Toolchain differences:**
  - Python 3.14 here for pytest and 3.12 for collection, against CI's interpreter;
  - ruff 0.16.8 against the pinned 0.15.1;
  - isort itself, codespell and the full `pre-commit run` were not run.
- **The CPU partition with the live partition model** was not reproduced: CI's partition count comes from the
  check-changes job.
- **est_time values and GPU runtime:** CLAIMED.

## Files here

- `test/`: the companion PR content.
- `CONVENTIONS.md`: step 1, the conventions with citations.
- `GPU_RUN.md`: the command and the estimate for the GPU run.
- `tools/`: local verification only, not part of the PR:
  - `assemble_tree.sh`;
  - `run_pytest_local.py`, real pytest with sglang mapped onto the tree;
  - `ci_collect.py`;
  - `planted_defects.py`.
- `evidence/`: logs and JSON.
- `MD5SUMS`.
