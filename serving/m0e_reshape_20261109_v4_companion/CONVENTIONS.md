# SGLang test conventions at a55ab7d5

Read with `git -C serving/sglang show a55ab7d5:<path>` or from an archive of it, never from the working tree. Every
reference below is a55ab7d5 `path:line`.

## How a registered test file must end

- **CI runs each file as a script.** `run_unittest_files` starts `python3 <file> -f`
  (`python/sglang/test/ci/ci_utils.py:295-321`).
  - The kernel and CPU workflows use the fork worker instead: `sys.argv = [file, "-f"]`,
    `runpy.run_path(file, run_name="__main__")`, and the `SystemExit` code is the file's result
    (`python/sglang/test/ci/fork_test_worker.py:34-46`).
  - A file whose `__main__` block runs nothing therefore "passes" without running a test.
- **Collection refuses such a file.**
  - `collect_tests(files, sanity_check=True)` raises `ValueError` for a file that has an enabled registration but no
    `if __name__ == "__main__":` block containing a call (`python/sglang/test/ci/ci_register.py:411-435`).
  - The check itself is `_is_main_block_with_call` (`:323-343`), applied to top-level statements only (`:345-354`).
  - The error message names the two accepted endings: `unittest.main()` for `unittest.TestCase` files, and
    `sys.exit(pytest.main([__file__, "-v"]))` for pytest-style files (`:429-435`).
- **The exit code must reach CI.** The pre-commit hook `check-no-bare-pytest-main` rejects `pytest.main(...)` in a
  `__main__` block unless `sys.exit(...)` or `raise SystemExit(...)` propagates its exit code
  (`scripts/lint/check_no_bare_pytest_main.py:101-130`, message at `:144-147`; hook at `.pre-commit-config.yaml:110-114`).
- **TestCase files** must also call `unittest.main` or `pytest.main` in `__main__`
  (`scripts/lint/check_registered_tests.py:45-55`, error text at `:183-195`).
- **Upstream pytest-style endings:**
  - `test/registered/unit/layers/moe/test_moe_runner_extensions.py:380-381` and
    `test/registered/unit/models/test_muse_spark_helion_megakernel_integration.py:317-318`:
    `sys.exit(pytest.main([__file__, "-v"]))`;
  - `test/registered/kernels/ops/gemm/test_nvfp4_marlin.py:99-100`: the same with `"-s"`.
  - The unittest form is in `test/registered/unit/README.md:58-59`.
- **File hygiene (pre-commit).** These hooks apply to every new file:
  - `end-of-file-fixer` (exactly one final newline) and `trailing-whitespace` (`.pre-commit-config.yaml:10-11`);
  - `check-ast` (`:19`) and `debug-statements` (`:26`).

## How CI collects and registers tests

- **Discovery.**
  - `test/run_suite.py:394-402` globs `test/registered/**/*.py` and skips `conftest.py` and `__init__.py`.
  - `:405-408` runs `collect_tests(files, sanity_check=True)`. Any broken file fails the whole run.
  - `validate_all_suites` (`:266-279`) rejects suite names that do not belong to the backend.
  - `filter_tests` (`:282-308`) then keeps the requested backend, suites and nightly flag.
- **The registration marker.** `register_cpu_ci(...)` and `register_cuda_ci(...)` are runtime no-ops that CI reads
  from the AST (`python/sglang/test/ci/ci_register.py:66-89`). Only a top-level call statement counts (`:345-351`).
  - The suite is `f"{stage}-test-{runner_config}"` when `stage=` and `runner_config=` are given, else `suite=`
    (`:59-63`).
  - CUDA tests must use the `stage=` / `runner_config=` form; only `stress` suites may keep the legacy `suite=`
    (`scripts/lint/check_registered_tests.py:19-22,132-147,157-182`).
- **Suites.**
  - CPU per-commit suites: `base-a-test-cpu`, among others (`test/run_suite.py:34-41`).
  - CUDA: `base-b-kernel-unit-test-1-gpu-large`, among others (`:72-108`, that name at `:79`).
- **Where files go.**
  - CPU-only component tests, which start no server, load no weights and need no accelerator, go under
    `test/registered/unit/`, mirroring `python/sglang/srt/` (`test/registered/unit/README.md:1-14`).
  - Register them at the top with `register_cpu_ci(est_time=..., suite="base-a-test-cpu")` (`:15-19`).
  - GPU operator tests go under `test/registered/kernels/ops/<group>/` (`:4-5`). The hook enforces both:
    kernel tests must sit under `kernels/{ops,benchmark}/<group>/`, and unit tests may not call
    `popen_launch_server` (`scripts/lint/check_registered_tests.py:69-90`).
- **Rules for unit tests** (`test/registered/unit/README.md:90-97`):
  - no server or `Engine`, and no model weights;
  - mock only where the assertion still checks a result, a state transition, an output or an error.
- **GPU skip marker.** pytest's own marker, in the file. Upstream examples:
  - `pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason=...)`
    (`test/registered/kernels/ops/moe/test_fused_swiglu_epilogue.py:26`);
  - per-test `@pytest.mark.skipif(not (is_sm80_supported() or is_sm90_supported() ...))`
    (`test/registered/kernels/ops/gemm/test_nvfp4_marlin.py:26-29`).
  - Neither SGLang nor `test/` defines a pytest configuration or a `conftest.py`.
- **Time budgets.**
  - `est_time` is the LPT partitioning weight (`ci_register.py:372-408`). A live partition model overrides it once
    CI has statistics (`run_suite.py:350-376`; `.github/workflows/_pr-test-stage-cpu.yml:140-159`).
  - The per-file limit defaults to 1,200 s (`run_suite.py:476-481`). `--timeout-from-est-time` (`:482-489`) derives it from
    `est_time` instead.
  - The CPU stage runs `run_suite.py --hw cpu --suite base-a-test-cpu --auto-partition-id N --auto-partition-size S
    --partition-model-file ... --fork-worker-batch-size 20` (`_pr-test-stage-cpu.yml:157-159`), with a 15-minute
    run limit (`pr-test.yml:327-340`).
- **The kernel-unit workflow.**
  - Runs `run_suite.py --hw cuda --suite base-b-kernel-unit-test-1-gpu-large --auto-partition-id {0,1}
    --auto-partition-size 2 --fork-worker-batch-size 20`, with a 60-minute step limit
    (`.github/workflows/pr-test-jit-kernel.yml:55-62,109-112`).
  - `1-gpu-large` runs on `1-gpu-h100` (`scripts/ci/runner_configs.yml:22`).
  - The workflow runs when a PR touches `test/registered/kernels/**` (`.github/workflows/_pr-test-check-changes.yml:153-157`),
    and on scheduled runs (`pr-test.yml:278-287`).
  - 203 of the kernel-op registrations use `stage="base-b-kernel-unit", runner_config="1-gpu-large"` (count over
    `test/registered/kernels/ops` at a55ab7d5).

## What the pre-commit hooks enforce on test files

| hook | `.pre-commit-config.yaml` | rule |
|---|---|---|
| trailing-whitespace, end-of-file-fixer, check-ast, debug-statements, check-added-large-files (1,500 kB) | 5-27 | generic |
| isort | 28-32 | `profile=black`, `known_first_party=sglang` (`.isort.cfg`). `# isort: off/on` guards are used where import order matters (`test_modelopt_nvfp4_moe_scales.py:31-35`) |
| ruff | 33-51 | only `F401, F821, F823, UP037`, with `--fix`, on `test/` among other paths |
| ruff-format | 52-53 | default style, line length 88 (no ruff configuration in the repository) |
| codespell | 54-58 | `.codespellrc` word list |
| check-no-bare-pytest-main | 110-114 | `pytest.main` must propagate its exit code |
| check-registered-tests | 115-120 | every `test/registered/**/*.py` has a registration; TestCase files run in `__main__`; taxonomy; CUDA uses `stage=`/`runner_config=` |
| check-no-registered-tests-in-package | 121-126 | no CI-registered test inside `python/sglang/` (this is why the tests ship in a separate PR) |
