<!-- Draft, 2026-11-09, for the one-build patch md5 8c74d628c594bf6cc44854312005b360. Not submitted. -->

## Motivation

On SM90 with `--moe-runner-backend marlin`, Muse Spark Open's NVFP4 routed experts run on stock Marlin, followed by a
separate post-expert norm and top-8 weighted sum.

This PR adds a fused path for one EP rank (32 local experts): an SM90 WGMMA NVFP4 W4A16 kernel that runs GEMM1, SiLU,
GEMM2, the weight-first post-expert norm and the top-8 weighted sum in one cooperative launch.
- **Numerics:** it keeps stock Marlin's BF16 rounding points (gate/up, the SiLU product and down are rounded where Marlin
  rounds them). Weights are repacked losslessly after load into one bank per layer; codes and block scales are never
  requantized.
- **Load-time checks:** every layer is checked against an FP64 reference before it uses the fused path. A layer that
  fails keeps stock Marlin.

## Modifications

- **`srt/layers/moe/muse_spark_wgs/`, a new package:**
  - `csrc/`: the kernel source in four `.cuh` / `.cu` parts plus the C++ declaration (`wgs_api.h`). `build.py` joins
    them into one source and compiles it with torch's `load_inline`.
  - `build.py`:
    - source assembly; one define tuple per layer scale format (LUT, PRMT, SC6);
    - the build runs in a child process under a 1,200-s deadline, then the module is imported;
    - extension names carry a hash of the CUDA text.
  - `packing.py`: the bank layout, plus an independent inverse that proves the repack is a lossless bijection of the
    native bytes. It does not prove that the GPU reads that layout correctly; only the arithmetic checks test that.
  - `runner.py`: the forward, in chunks of at most 384 tokens on a shared scratch. It refuses to run if the layer's
    bank buffers were replaced after admission; a device move or offload is not supported.
  - `selftest.py`: the load-time checks (below).
  - `admission.py`: preconditions, the fault policy, orchestration, and one summary log line per rank.
- **`layers/quantization/muse_spark_nvfp4_moe.py`:**
  - the Marlin branch tries the fused path first; an import or preparation failure keeps stock;
  - detected damage stops loading;
  - online weight updates are refused, with the same decision on every rank (below).
- **`layers/muse_spark_fp4_moe.py`:** `fast_moe` dispatch in `_forward_marlin`, and a count of Marlin experts layers for
  the summary line.
- **`srt/environ.py`:** `SGLANG_ENABLE_MUSE_SPARK_FAST_MOE` (default on; `0` disables the path).

**One build per scale format.** The same compiled kernel serves every token count. The kernel adapts its schedule to
the token count with two heuristics, both kept from the upstream kernel this code derives from
(`keell0renz/muse-open-kernel-challenge`, `kernels/muse_moe_w4a16.py` at commit 34352903):
- **Weight-ring pacing at `p.M <= 64` tokens.** At 64 tokens or fewer, stage n of the weight ring is issued only once
  stage n - 2 has landed: no three-stage burst at the start. This is upstream's pacing, from its experiments E371 /
  E372, unchanged (comment in `csrc/wgs_pipeline.cuh`).
- **The per-stage cost tables.** They decide where stream-K splits the work between CTAs. Upstream fitted them to
  measured per-CTA phase times at 96..256 tokens per launch. It then took the phase-A table from a tuner run, which its
  comment reports as faster at 32, 128 and 256 tokens per launch. Both tables are copied unchanged and not refitted for
  serving widths.

**Weight lifecycle:**
- The banks, the derived global scales and the norm weight are non-persistent buffers of the experts layer.
- The checkpoint-layout parameters are freed after packing, as stock frees them after its Marlin repack.
- **Online weight updates are refused, and every rank decides the same way.** Whenever the fused path may run on the
  setup (switch on, CUDA, compute capability 9.0), the quantization hook sets `_derived_weight_cache_error` on every
  Marlin experts layer.
  - It does this before local admission, so it holds whether that rank's layer ends up fused or stock, and even if the
    import or the build fails.
  - SGLang's existing guard therefore refuses identically on every rank.
- `restore_weights_before_loading` refuses under the same condition.
- On setups that can never take the fused path, nothing changes.

**Load-time checks, per layer** (details in the design note):
- preconditions: device, shapes, EP rank / size / offset, norm, server mode;
- the inverse repack, before and after the kernel runs;
- a norm known answer against stock's own finalize;
- exact zeros for rows without local routes, at T = 8 and T = 40;
- per-expert block gates on a 1,024-token isolation batch (signed bias and excess against an FP64 reference). The
  batch runs twice: as 32 runner calls of one expert's 32 rows (decode-width launches), and as one call (384 + 384 +
  256). Both runs use the same bounds, (0.130, 2.70e-3);
- once per build and process, a loose mixed-route check: T = 784 (384 + 384 + 16), rows with 0 to 3 local routes, and
  a threshold of 2^-4. A failed check is never repeated: later layers of that build keep stock, with the reason.

**Faults:**
- A failed check keeps stock for that layer.
- Detected memory damage, or a CUDA error that PyTorch raises as `torch.AcceleratorError`, stops loading. Other CUDA
  failures, such as a launcher check raised as a plain `RuntimeError`, keep stock for that layer.
- A device hang during load exits the process after the deadline plus 300 s.
- The kernel's waits have no timeout (documented at the top of `csrc/wgs_common.cuh`):
  - the cooperative launch guarantees that every CTA is resident;
  - a hang after load is bounded by SGLang's `--watchdog-timeout`.

**License:** the CUDA and the files derived from upstream carry Apache-2.0 derivation notices; the full upstream NOTICE
and the list of changes are in the package's `__init__.py`.

## Accuracy Tests

- **Unit level, CPU:** 91 fixtures outside this diff. They cover:
  - packing round trips and mutants;
  - statistics equal to the reference definitions;
  - fault injection and the once-per-build mixed check;
  - the weight lifecycle and update refusal through SGLang's real guard, on simulated fused, partial-stock and
    all-stock ranks.

  A CPU dry run with a stand-in kernel also checks the load-time launch order: T8, T40, 32 x 32 rows, then
  384 / 384 / 256.
- **Where the tests go:** registered tests belong under `test/registered/`, which this change does not touch. A
  companion PR with registered tests (72 CPU cases pass under pytest; the GPU cases need an SM90 GPU) is the plan.
- **Blind spots of the load-time checks:**
  - an error confined to one row (for example four grid steps on its largest channel);
  - balanced one-step errors;
  - token widths not run at load;
  - anything the kernel and the FP64 reference get wrong in the same way (global scales, rounding points).

  They are listed in the design note.
- **Real-weight checks: pending for this version.** On one H200, a run of 20 held-out (layer, EP rank) items will check:
  - no false fallback;
  - every planted block defect caught by both iso1024 runs;
  - every mixed-route negative control caught.

  It is the first real-weight run of the 32-row calls on the one build. End-to-end agreement with stock at serving
  scale is not measured yet.

## Speed Tests and Profiling

- **Pending:** a full TP8 / EP8 serving run with TTFT at each load, and a startup measurement over 60 layers and 8 ranks.
- **The compiled kernel is the earlier tested kernel:** its SASS is identical in a local compile with nvcc 13.0.88.
  Its earlier operator timings are not repeated here.
- **Startup per rank:** one build per scale format; the first build of the SC6 library took 68 s on one H200 (measured
  on the earlier version). The layer checks add an estimated 0.6 to 1.2 s per layer.

## Checklist

- [x] Python formatted per pre-commit's ruff selection for the changed files (lint F401, F821, F823, UP037). clang-format
  is disabled by a header line in the CUDA parts, because it would change the compiled text. codespell was not run.
- [ ] Add unit tests (companion PR; CPU fixtures exist outside the diff).
- [ ] Update documentation.
- [ ] Provide accuracy and speed benchmark results (pending, above).
- [x] Follow the SGLang code style guidance for the new Python: files under 2k lines, keyword arguments, no new
  dataclasses. Deviations: module-level registries for the shared scratch, the build latch, the mixed-check states and
  the summary ledger.

**Later work** (each changes GPU code or build inputs):
- move to `kernels/jit` and `load_jit`;
- restructure the CUDA parts into standalone headers;
- refit the cost tables at serving widths, if measurements call for it.
