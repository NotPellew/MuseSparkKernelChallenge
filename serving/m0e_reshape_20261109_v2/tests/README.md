# Adapted CPU tests for the one-build patch (v2)

These are copies of `../../m0e_reshape_20261109/tests/` (themselves copies of v12's), adapted to one build. Edits are
marked `RESHAPE-V2`. An expectation changed only where it was about the removed small build; each change is below.
Run them with `../tools/run_tests_v2.sh <tree>`. Results are in `../evidence/tests/`.

## Changed expectations

| test | before (v1, two builds) | v2 | reason |
|---|---|---|---|
| `fixtures_cpu.py` J7 | "SMALL_T keeps (4, 32) with a comment that names no causal basis" | "one build: no `SMALL_T`, no `SMALL_BLOCK_BOUNDS`, no `module_defines`, no `EAGER_RELEASE`, no `ext_small` / `exts`" (package sources and added patch lines) | the check was about the small-build dispatch, which is removed |
| `dryrun_probe_cpu.py` | defects planted through `("main", "small")`, `len(defects) == 10`, caught-map with `…/small` keys | through `("main",)`, `len(defects) == 5`, `…/main` keys only | no small build to plant on |
| `dryrun_probe_cpu.py`, via `box/m0e_score.py` `SEQUENCE` | 32 × `["small", 32]` then `["main", 384], ["main", 384], ["main", 256]` | `["main", 384], ["main", 384], ["main", 256]` | the 32-row small-build iso calls are gone from the probe's production-order path record, as from the self-test |
| `dryrun_probe_cpu.py`, via `box/m0e_score.py` `path_problems` / `expected_builds` | two define lists (main, then main + `-DWGS_EAGER_RELEASE=0`), two names | one define list, one name | one build |
| `schema_vs_dryrun.py` D1, D2 | `path_schema`: `defines` / `names` `n=2`, sequence choices `{small, main}`; `defects_schema(("main", "small"))` | `n=1`, choices `{main}`; `defects_schema(("main",))` | one build. The D2 mutations (record 0's dose, record 4's row) still exist among 5 records |

## Unchanged expectations

- All other 88 fixtures. The fixture M1-M3 checks pass unchanged; their detail strings now show one `load` call per
  admission and a `(device, defines)` mixed key.
- The dry run's clean main statistics, its five main-build defect records and its mixed record: equal to v1's value
  for value (`../evidence/tests/v1_vs_v2_host_compare.json`).
- The schema checks' rules.

## Identity edits (not expectations)

Patch paths; `CUDA_SHA256` `2a541f34…`; `CUDA_SHA1_TAG` `2f21aa7a`; `EXPECTED_PATCH_MD5` = the v2 patch itself; the
probe copy's `build_fast` / `run_build` / `path_record`, which use `fast.ext` (one module).

## Dropped

`test_finalizer.py`, its helper `fixtures_scorer.py` and `tools/finalize_bounds.py`. The finalizer's only job was to
rewrite `SMALL_BLOCK_BOUNDS: Optional[tuple] = None` into the calibrated tuple. That line does not exist in v2, so the
finalizer has nothing left to write (`../BOXJOB_HANDOFF.md` §4).

## Companion tests (`../companion_tests/`)

| test | before | v2 | reason |
|---|---|---|---|
| `test_runner_dispatch.py::test_chunking_and_one_build_for_every_width` (was `…_and_build_choice`) | chunks of 4..32 tokens expected on `small`, others on `main` | every chunk on `main`; chunk sizes unchanged | one build |
| `test_runner_dispatch.py::test_misaligned_ids_are_copied_to_an_aligned_buffer` | `[("small", 8)]` | `[("main", 8)]` | one build |
| `test_runner_dispatch.py::test_build_switches_and_names` | `(main, small)` with `small == main + ("-DWGS_EAGER_RELEASE=0",)`, 2 names | one define tuple of strings per scale family; no `runner.SMALL_T`, no `build.module_defines` | one build |
| `test_admission.py::test_mixed_check_runs_once_per_build_and_a_failure_sticks` (was `…per_build_pair…`) | | name only; assertions unchanged | the mixed check is keyed per build |
| GPU draft `test_muse_spark_wgs.py` | built two extensions | builds one | one build; still a draft, NOT RUN |
| planted-defect control (`../tools/run_tests_v2.sh`) | defect 1 swapped the small / main dispatch | defect 1 shortens every chunk by one token (`CHUNK_TOKENS - 1`); the bit-table and damage-check defects are unchanged | the dispatch it planted into no longer exists |
