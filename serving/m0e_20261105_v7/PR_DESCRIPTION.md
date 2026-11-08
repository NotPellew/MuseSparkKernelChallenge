<!-- Draft v2, 2026-11-05. Not submitted. Numbers are MEASURED (named record) or CLAIMED (estimate). -->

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
  - `csrc/`: the kernel source in four `.cuh` / `.cu` parts plus the extension declarations. They are compiled as one
    source with torch's `load_inline`, in a bounded child process. The compiled text is byte-identical to the version
    qualified on the H200 (SHA256 `2db4a3d2...ec527`).
  - `build.py`: source assembly, define tuples, the bounded build and import.
  - `packing.py`: the bank layout, and an independent inverse that proves the repack is a lossless bijection of the
    native bytes. It does not prove that the GPU interprets that layout correctly; only the arithmetic checks touch that.
  - `runner.py`: the forward (chunks of 384 tokens). It refuses to run if the layer's banks were replaced after
    admission (a device move or offload is unsupported).
  - `selftest.py`: the load-time checks against an FP64 reference with stock's rounding points.
  - `admission.py`: preconditions, the fault policy, orchestration, and a per-rank summary log line.
- `layers/quantization/muse_spark_nvfp4_moe.py`:
  - the Marlin branch tries the fast path first; an import or preparation failure keeps stock;
  - detected damage stops loading;
  - online weight updates are refused rank-uniformly (below).
- `layers/muse_spark_fp4_moe.py`: `fast_moe` dispatch in `_forward_marlin`, plus a count of Marlin experts layers for the
  summary line.
- `srt/environ.py`: `SGLANG_ENABLE_MUSE_SPARK_FAST_MOE` (default on; `0` disables).

**Weight lifecycle:**
- The banks, the derived global scales and the norm weight are non-persistent buffers of the experts layer.
- The checkpoint-layout parameters are freed after packing, as stock frees them after its Marlin repack.
- **Online weight updates are refused, and the decision is the same on every rank.** Whenever the fast path may run on
  the setup (switch on, CUDA, SM90), the quantization hook sets `_derived_weight_cache_error` on every Marlin experts
  layer. It does this before local admission, so it holds whether that rank's layer ends up fast or stock, and even if
  the import or the build fails. SGLang's existing guard therefore refuses identically on every rank.
- `restore_weights_before_loading` refuses under the same condition.
- On setups that can never take the fast path, nothing changes.
- The derived banks are not refreshed; that is why updates are refused.

**Admission, per layer at load:**
- preconditions: device, shapes, EP rank / size / offset, norm, server mode;
- the inverse repack, before and after the kernel runs;
- a norm known answer against stock's own finalize;
- exact zero without local routes;
- iso1024 expert-block gates (signed bias, excess) on both builds;
- exactly once per build pair and process, a loose mixed-route check over all slots and a main -> main -> small chunk
  handoff:
  - a failed check is never repeated, and later layers of that pair keep stock with the reason;
  - a per-layer failure before the check does not count as an attempt.

  Its threshold, 2^-4, is an engineering threshold set from measurements, not a derived bound.

**Faults:**
- A failed check keeps stock for that layer.
- Detected memory damage, or a CUDA error that PyTorch raises as `torch.AcceleratorError`, stops loading. Other CUDA
  failures, such as a launcher check raised as a plain `RuntimeError`, keep stock for that layer.
- A device hang past the deadline exits the process.

## Accuracy Tests

- **Unit level, CPU:** 89 fixtures outside this diff. They cover packing round trips and mutants, statistics equal to
  the qualified definitions, fault injection, the exactly-once mixed policy, and the weight lifecycle and update refusal
  through SGLang's real guard on simulated fast, partial-stock and all-stock ranks.
- **Where the tests go:** registered tests belong under `test/registered/`, which this change cannot touch. Inside
  `python/sglang/`, the pre-commit hook `check-no-registered-tests-in-package` rejects CI-registered tests. An
  unregistered file there ships in the wheel, and `run_suite.py` never collects it. A companion PR with registered tests
  is therefore the plan.
- **Blind spots (MEASURED on retained real-weight data):**
  - a four-step error on one row's largest channel, and balanced one-step errors across a block, both pass the block
    gates;
  - a dense one-step error on one row is not separable from legitimate rounding (1.05x);
  - errors shared by kernel and reference (global-scale column, rounding model) are invisible to any self-test.
- **Agreement with stock: not measured end to end yet.** On operator proxies, the M0d-vs-stock bit share median is 0.990
  (MEASURED). M0d flips the dominant element 2.13x as often as stock does against an FP64 reference (MEASURED).
- **Calibration:** the small-build block bounds are frozen from a box calibration run. The pre-run patch rejects every
  layer until a deterministic one-line finalization sets them.

## Speed Tests and Profiling

Pending: a full TP8 / EP8 serving run with TTFT at each load, and a startup measurement over 60 layers and 8 ranks.
Startup adds CLAIMED 40 to 70 s per rank (layer checks), plus a first build of 168 s (MEASURED for the two libraries on
one H200).

## Checklist

- [x] Format your code according to pre-commit, for the Python part:
  - ruff 0.15.1 (the pinned pre-commit version): `ruff format` and the hook's lint selection (F401, F821, F823, UP037)
    are clean on all 9 changed Python files (MEASURED).
  - Not run: clang-format, which a header line disables in the CUDA parts because it would change the compiled text;
    codespell.
- [ ] Add unit tests (upstream companion; CPU fixtures exist outside the diff).
- [ ] Update documentation.
- [ ] Provide accuracy and speed benchmark results (pending, above).
- [x] Follow the SGLang code style guidance for the new Python (file sizes under 2k lines, keyword arguments, no new
  dataclasses). Deviations: module-level registries for the shared scratch, the build latch, the mixed-check states and
  the summary ledger.

**Later stage (each changes GPU code or build inputs):**
- prune the 609 CUDA code lines inactive in every build (MEASURED, preprocessor only);
- rename `OKC_*` / `okc::` (330 lines);
- move to `kernels/jit` and `load_jit`;
- drop or justify the second scheduling build for 4..32-token chunks;
- restructure the CUDA parts into standalone headers.
