# One-build patch (v2): report

Written 2026-11-09 (`date -u` 00:45 UTC) by the implementation sub-agent (Opus 5.5) for T3. It applies Yannic's four
decisions of about 00:15 UTC:
1. SMALL_T option (b): drop the small build;
2. keep the private JIT build;
3. keep the waits unbounded and document them in comments;
4. keep the modification notice without the team name.

Base: `../m0e_reshape_20261109/patch.diff` (md5 8faf6202), which was not edited. MEASURED = run here; CLAIMED =
inference.

## Result

| | v1 (8faf6202) | **v2 `patch.diff`** |
|---|---|---|
| md5 | `8faf6202c17c53bdb68a417c6647518a` | **`1f44859940ceed1bb555e70858339aac`** |
| sha256 | `d57fab22…391b50` | `367d4c3412bce4cdec24c32bb8c2e77debbace02f2167c8d3500bd8e8d21ace2` |
| size | 155,117 B | **155,107 B** (37.9 % of 409,600) |
| added lines | +2,888 | +2,869 (the removals outweigh the waits comments by 19 lines) |
| `check_patch.py` | CLEAN | **CLEAN** (`evidence/check_patch.log`): 14 files, longest line 367, no non-ASCII, CR, forbidden token or trailing whitespace |
| applies to a55ab7d5 (`git apply --whitespace=error-all`, base from `git archive a55ab7d5`) | yes | **yes**: the applied tree equals the edited tree (`diff -r`) |
| builds per scale family | 2 | **1** |
| assembled CUDA sha256 | `9956de6d…` | `2a541f3405c19f8a09da6bca6407dd7f4b99b2bd67ec5c11d5c0c62350d344d7` |

## What changed, and why

**Code** (each change is removal or comment, except where marked):

| file | change | reason |
|---|---|---|
| `runner.py` | `SMALL_T` and the second extension removed; `FastMoe(ext=…)` holds one module; every chunk calls it | decision 1: one build for every width |
| `build.py` | `kernel_defines(prmt, sc6)` returns one define tuple; `module_defines` and `-DWGS_EAGER_RELEASE=0` removed | the second build's only difference was that flag |
| `csrc/wgs_common.cuh`, `csrc/wgs_pipeline.cuh` | the `WGS_EAGER_RELEASE` switch removed. Its default (1) was the main build; its `#else` branch (deferred release) was compiled only into the small build. The kept eager code is the main build's code, byte for byte after preprocessing | no build compiles the deferred branch any more |
| `admission.py` | one `load_kernel` call instead of two; the mixed-check key `(device, defines)` instead of `(device, main defines, small defines)`; the message "failed earlier for this build" instead of "… build pair"; fault-policy docstring | one build. The mixed check still runs once per (device, scale format) and process: the same count as once per pair |
| `selftest.py` | `SMALL_BLOCK_BOUNDS`, its `None` guard and the 32-row small-build gate in `_check_blocks` removed; `typing.Optional` import removed (unused); the one-element gate loop written out as straight code with identical expressions and messages | the gate, its bounds and its calibration existed only for the small build |
| `selftest.py` | `_EMPTY_TOKENS` (8, 40) → (40,) | T8 was the empty-route check's small-build launch ("one small-build and one main-build launch"). T40 is its main-build launch, unchanged. Per the instruction, the small-build-only case goes |
| `selftest.py` | `_MIXED_TOKENS = 784` kept; comment only | its chunks 384 + 384 + 16 used to run main → main → small. The check's meaning, mixed routes with a short tail after two full chunks on one scratch set, is kept, now on the main build only |
| `__init__.py` | one change-list bullet added | Apache §4(b) modification notice. The upstream NOTICE is verbatim; the team name is still absent (decision 4) |
| comments (decision 3) | `wgs_common.cuh` head: a "Waits" section. It lists the four wait kinds (mbarrier, cross-CTA flag spins, final-pass counters, named barriers); why there is no timeout (cooperative co-residency is guaranteed by the launch, and a per-poll timer in the wgmma pipeline could only end in a context-losing trap); and how a hang is still bounded (the admission watchdog at load, and SGLang's `--watchdog-timeout` of 300 s, which crashes the server on a stuck forward batch). One-line pointers at `mbar_wait`, at each cross-CTA spin, at the final-pass spin and at the cooperative launch attribute | comments only |

**Not changed:**
- `MAIN_BLOCK_BOUNDS = (0.130, 2.70e-3)`: its name, its comparison, its message "main build, local expert …" and its
  log token `main:b…/e…`;
- `MIXED_BOUND`, every precondition, the numerics, the fallback and fault policy, `packing.py`, the model and
  quantization hooks.

**Self-test consequence (for Yannic).** With the 32-row gate gone, the load-time self-test no longer gates the T = 32
work split on real weights. The block gate covers 384 + 384 + 256-token launches, the mixed check a 16-token tail
launch, and the empty-route check a 40-token launch. Adding a main-build gate at T = 32 would be a new gate needing its
own calibration, so it is not added (instruction: no main-build gate changes).
- Ordering: the main iso1024 run used to follow the 32 small calls on the shared scratch; it now runs first. The
  kernel resets its per-launch flags by launch parity, so its output does not depend on earlier launches. This is
  CLAIMED from the protocol, plus M0d's bit-repeatability soak.

## SASS proof (MEASURED)

**Method.** Same pipeline and normalisation as v1 (`tools/sass_build.py`, `tools/sass_compare.py`, copied from v1 and
adapted to the one-build `kernel_defines` and a label filter):
- judge compiler nvcc 13.0.88 (`~/.local/cuda13.0/nvcc13`), sm_90a, `-cubin`;
- torch 2.14.1's exact flag list and load_inline's CUDA file;
- `cuobjdump -sass` and `-res-usage` from 13.4;
- compiled from the tree made by applying `patch.diff` to a55ab7d5;
- 3 nvcc runs, rc 0, one at a time, MemAvailable ≥ 12.7 GiB before each (`evidence/sass/nvcc_receipts.jsonl`).

| main build | instructions | REG / STACK / SHARED / CONSTANT[0] | vs v1 8faf6202 main build (no normalisation at all) | vs original b40bb0c6 `moe_fused<false>` and `<true>` (only the two old mangled names mapped to `_ZN8muse_wgs16fused_moe_kernelENS_6ParamsE`, 6 matches each) | SASS sha256 (16 hex) |
|---|---|---|---|---|---|
| LUT | 31,928 | 96 / 8 / 1024 / 808 | IDENTICAL | IDENTICAL ×2 | `3e1520150242f8a4` |
| PRMT | 29,872 | 96 / 0 / 1024 / 808 | IDENTICAL | IDENTICAL ×2 | `77364cdbd372168a` |
| SC6 | 30,208 | 96 / 0 / 1024 / 808 | IDENTICAL | IDENTICAL ×2 | `40113cf94aa91e04` |

- Records: `evidence/sass/cmp_v2_vs_v1.json`, `evidence/sass/cmp_v2_vs_original.json`, the resource lines in
  `evidence/sass/v2_res/`.
- The kernel arguments the SASS reads are the same set as v1's; no `unused_*` field is read
  (`evidence/sass/params_read_v2.json`).
- Raw SASS: dev-job artifacts `sass_v2/` (session below), `sass_final/` (v1) and `sass_before/` (original), all
  retained.

## Tests (MEASURED)

dev-job session `20261109T001829-m0e-reshape-v2-f3bf2a67641a`, CPU only, `-I -B`, on the tree made from `patch.diff`
(`tools/run_tests_v2.sh`; logs in `evidence/tests/`):

| suite | v1 (two builds) | v2 |
|---|---|---|
| `tests/fixtures_cpu.py` | 89/89 | **89/89**. Same 89 names except J7 (changed, below); the mixed-route margins are equal to the last digit |
| `tests/dryrun_probe_cpu.py` | DRYRUN OK, defects 10/10 | **DRYRUN OK: path problems [], defects 5/5 caught, mixed True** |
| `tests/schema_vs_dryrun.py` | 8/8 | **8/8** |
| `tests/test_finalizer.py` | 21/21 | **dropped**: the finalizer has nothing left to write (no `SMALL_BLOCK_BOUNDS`) |
| companion CPU tests | 43/43 | **43/43** |
| planted-defect control | 22 of 43 fail | **12 of 43 fail**: all three defects caught (chunk length 6, inverse bit table 4, damage check 2) |

**Changed expectations.** Each one was about the removed build; the full table with reasons is in `tests/README.md`:
1. fixture J7 now asserts the small build, its dispatch, bounds and switch are absent;
2. the dry run expects 5 defect records (main) instead of 10;
3. the dry run expects the launch sequence 384 / 384 / 256 instead of 32 × small 32 first;
4. the dry run expects one define list and one library name;
5. the schema test uses `n=1` paths and `defects_schema(("main",))`;
6. companion tests: every chunk on main; one define tuple per scale family; one test renamed; the GPU draft builds one
   extension;
7. the control's first planted defect is now a chunk-length defect: the old small/main dispatch swap no longer
   exists.

**Main-build host results equal v1's** (`evidence/tests/v1_vs_v2_host_compare.json`, verdict "MAIN-BUILD HOST
BEHAVIOUR UNCHANGED"): the dry run's clean main statistics, its five main-build defect records and its mixed record
are equal value for value. The stand-in kernel ignores the build, so this compares host logic only.

## For the box job

`BOXJOB_HANDOFF.md`:
- identities: patch md5, CUDA sha256, define tuples, extension names, `tree_m0e.md5`;
- the pin locations in the v12 box packet;
- the expected admission log lines;
- the removed Part A and finalizer steps;
- the Part B record and field changes;
- stage 2b: its log lines are unchanged; its patched-file inventory changes.

## Unverified

- **Not run:** GPU execution, stages 2-4 and the soak.
  - The v2 builds' device code is identical to the stage-3-qualified bytes', but the T = 32 width now runs the main
    build, where it used to run the small one. That path was timed in M0d's qualification (`m0d_on`), but never
    numerically gated on real weights.
- **Toolchain:** the same local-compile caveat as v1 applies (device-only `-cubin`, header shim; not the judge image's
  full build).
- **Not run:** pre-commit (no ruff, isort, codespell or clang-format here), and real pytest (the companion tests ran
  under the stand-in). The box packet is not adapted; only the CPU-test copies are (`BOXJOB_HANDOFF.md`).
- **Session status:** `20261109T001829-m0e-reshape-v2-f3bf2a67641a` finished "succeeded"; scratch removed,
  artifacts retained. The planted-defect run's expected failure is recorded in `evidence/tests/rc.txt`.
