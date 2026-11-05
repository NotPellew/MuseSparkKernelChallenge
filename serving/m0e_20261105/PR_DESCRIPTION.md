<!-- Draft, 2026-11-05. Not submitted. Numbers are MEASURED (named record) or CLAIMED (estimate). -->

## Motivation

Muse Spark Open's routed experts run on stock Marlin under `--moe-runner-backend marlin` on SM90.
- This PR adds an SM90 WGMMA NVFP4 W4A16 MoE kernel for one EP rank (32 local experts). It fuses GEMM1, SiLU, GEMM2, the
  weight-first post-expert norm and the top-8 weighted sum into one cooperative launch.
- It keeps stock Marlin's BF16 rounding points: gate/up, SiLU product and down are rounded where Marlin rounds them.
- Weights are repacked losslessly after load into one bank per layer; codes and block scales are never requantized.

**Single-H200 operator measurements** (synthetic board weights; CLAIMED for serving):
- M0d/stock MoE time is 0.53 / 0.61 / 0.37 / 0.34 at T8 / 32 / 128 / 256.
- With every layer fast, a modeled MoE share puts the step gain at about 1.17x to 1.44x.
- A full-node serving measurement does not exist yet.

## Modifications

- `srt/layers/moe/muse_spark_wgs/`, a new package:
  - `csrc/`: the kernel source in four `.cuh` / `.cu` parts plus the extension declarations, compiled as one source with
    torch's `load_inline` in a bounded child process. The compiled text is byte-identical to the version qualified on
    the H200 (SHA256 `2db4a3d2...ec527`).
  - `build.py`: source assembly, define tuples, the bounded build and import.
  - `packing.py`: the lossless bank layout and an independent inverse.
  - `runner.py`: the forward (chunks of 384 tokens).
  - `selftest.py`: the load-time checks against an FP64 reference with stock's rounding points.
  - `admission.py`: preconditions, fault policy, orchestration, and a per-rank summary log line.
- `layers/quantization/muse_spark_nvfp4_moe.py`:
  - the Marlin branch tries the fast path first; any import or preparation failure keeps stock;
  - detected damage stops loading;
  - `restore_weights_before_loading` refuses fast layers.
- `layers/muse_spark_fp4_moe.py`: `fast_moe` dispatch in `_forward_marlin`, plus a count of Marlin experts layers for the
  summary line.
- `srt/environ.py`: `SGLANG_ENABLE_MUSE_SPARK_FAST_MOE` (default on; `0` disables).
- **Weight lifecycle:**
  - the banks, the derived global scales and the norm weight are non-persistent buffers of the experts layer;
  - the layer sets `_derived_weight_cache_error`, so online weight updates are refused;
  - the checkpoint-layout parameters are freed after packing, as stock frees them after its Marlin repack.

**Admission, per layer at load:**
- preconditions: device, shapes, EP rank / size / offset, norm, server mode;
- the inverse repack (before and after the kernel runs);
- a norm known answer against stock's own finalize;
- exact zero without local routes;
- iso1024 expert-block gates (signed bias, excess) on both builds;
- once per process, a loose mixed-route check over all slots and a main -> main -> small chunk handoff.

**Faults:** a failed check keeps stock for that layer; detected memory damage or a CUDA error stops loading; a device hang
past the deadline exits the process.

## Accuracy Tests

- Unit-level, CPU (78 fixtures): packing round trips and mutants, statistics equal to the qualified definitions, fault
  injection, weight lifecycle, EP checks.
- **Not in this diff:** the challenge allows changes under `python/sglang/` only, so registered tests under
  `test/registered/` would be an upstream companion PR.
- **Blind spots (MEASURED on retained real-weight data):**
  - a four-step error on one row's largest channel and balanced one-step errors across a block both pass the block
    gates;
  - a dense one-step error on one row is not separable from legitimate rounding (1.05x);
  - errors shared by kernel and reference (global-scale column, rounding model) are invisible to any self-test.
- **Agreement with stock: not measured end to end yet.** On operator proxies, the M0d-vs-stock bit share median is 0.990
  (MEASURED). M0d flips the dominant element 2.13x as often as stock does against an FP64 reference (MEASURED).

## Speed Tests and Profiling

Pending: a full TP8 / EP8 serving run with TTFT at each load, and a startup measurement over 60 layers and 8 ranks.
Startup adds CLAIMED 40 to 70 s per rank (layer checks), plus a first build of 168 s (MEASURED for the two libraries on
one H200).

## Checklist

- [ ] Format your code according to pre-commit. Done: ruff format and the selected ruff lint (0.16.8, not the pinned
  0.15.1). Not run: clang-format is disabled by a header line in the CUDA parts, because it would change the compiled
  text; codespell.
- [ ] Add unit tests (upstream companion; CPU fixtures exist outside the diff).
- [ ] Update documentation.
- [ ] Provide accuracy and speed benchmark results (pending, above).
- [x] Follow the SGLang code style guidance for the new Python (file sizes under 2k lines, keyword arguments, no new
  dataclasses). Deviations: module-level registries for the shared scratch, the build latch and the summary ledger.

**Later stage (each changes GPU code or build inputs):**
- prune the 609 CUDA code lines inactive in every build (MEASURED, preprocessor only);
- rename `OKC_*` / `okc::` (330 lines);
- move to `kernels/jit` and `load_jit`;
- drop or justify the second scheduling build for 4..32-token chunks;
- restructure the CUDA parts into standalone headers.
