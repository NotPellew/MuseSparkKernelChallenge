# Companion test PR for the Muse Spark WGS patch: proposal

Written 2026-11-09 for T3 / Yannic, updated for the one-build patch (v2). This is a proposal: the files are not part of `../patch.diff`.

**Why a separate PR:**
- the serving patch may only touch `python/sglang/`;
- SGLang's pre-commit hook `check-no-registered-tests-in-package` (a55ab7d5 `.pre-commit-config.yaml:121-126`,
  `scripts/lint/check_no_registered_tests_in_package.py`) rejects CI-registered tests inside the package;
- `test/registered/unit/README.md` puts CPU-only component tests under `test/registered/unit/` and GPU operator tests
  under `test/registered/kernels/ops/<group>/`.

## Files (paths as in the SGLang tree)

| file | runner | covers | status here |
|---|---|---|---|
| `test/registered/unit/layers/moe/muse_spark_wgs/test_packing.py` | CPU (`register_cpu_ci`) | packer and inverse tables agree; one-expert round trip for both scale formats; the inverse sees a flipped code nibble, a flipped SC6 scale bit, swapped warpgroup pieces and swapped code words; scale-format predicates; SC6 plane round trip | **RUN, all pass** (below) |
| `test/registered/unit/layers/moe/muse_spark_wgs/test_selftest_stats.py` | CPU | `block_stats`: exact → 0, a dense shift and a wrong block scale exceed the bounds, nonfinite / zero-energy rejects, the documented blind spot (balanced one-step errors pass); `mixed_batch` structure; `mixed_statistic`: empty rows must be exact zeros, a dropped route is caught | **RUN, all pass** |
| `test/registered/unit/layers/moe/muse_spark_wgs/test_admission.py` | CPU (build, packing and checks stubbed) | success registers non-persistent buffers that alias the banks; build failure latches; a numeric rejection is per layer; bank damage (also after a rejection) and `torch.AcceleratorError` raise `FastMoeIntegrityError`; the mixed check runs once per build pair and a failure sticks; EP block precondition; refused concurrent-MoE modes | **RUN, all pass** |
| `test/registered/unit/layers/moe/muse_spark_wgs/test_runner_dispatch.py` | CPU (stub extension) | chunking at 384 tokens with one build for every chunk, widths 0..16384; misaligned ids are copied; empty input; source assembly refuses a part without its header line and a missing part; build switches and names | **RUN, all pass** |
| `test/registered/kernels/ops/moe/test_muse_spark_wgs.py` | GPU, SM90 (`register_cuda_ci`, 1-gpu-large) | the kernel against the FP64 reference (mixed routes, 18 widths covering every chunk shape and tail); exact zeros without local routes; 200 CUDA-graph replays bit-identical to eager at 6 widths (scratch reuse, tails); negative control: a corrupted bank must fail the block check | **DRAFT, NOT RUN** (no SM90 GPU here) |

## Local verification (MEASURED, 2026-11-09)

`tools/run_local_cpu.py` runs the four CPU files without pytest or an installed SGLang. It provides a pytest
stand-in and namespace stubs, and it is not part of the proposal. Both runs used the reshaped tree (`make_tree.sh` of
`../patch.diff`), CPU only, in dev-job session `20261109T001829-m0e-reshape-v2-f3bf2a67641a`:
- `COMPANION_CPU 43/43 OK` (`../evidence/tests/companion_cpu.log`);
- **negative control:** the same tests on a copy with three planted defects fail 12 of 43 cases
  (`../evidence/tests/companion_cpu_mutant.log`). The defects were every chunk one token short in `runner.run`, one entry
  of the inverse's bit table swapped, and the post-kernel damage check disabled.

## What the PR description should say

- **What the CPU tests cover:** host behaviour only. They do not test the kernel's arithmetic; the GPU file does.
- **The GPU test** needs an H100 / H200 runner. It builds one extension (about 65 s, cold; MEASURED on H200 for
  this source's predecessor) and packs one synthetic 32-expert layer (about 0.9 GB of banks).
- **Not covered by either:**
  - TP8 / EP8 multi-GPU serving;
  - real checkpoints: the load-time self-test and the stage 3 evidence cover these;
  - every routing occupancy.
- **Before upstreaming, run the drafts under real pytest** in SGLang's CI image. The stand-in supports only what these
  files use: `raises`, `mark.parametrize`, `mark.skipif`. Real pytest collection, fixtures and the CI registration
  were not exercised.
