# Moving the private load_inline build to SGLang's own JIT: options (not implemented)

Written 2026-11-09, `date -u` 00:05 UTC, by the implementation sub-agent (Opus 5.5) for T3. Sources: Opus review M4,
Sol review issue 3 (`serving/m0e_final_20261108/REVIEW_final_*.md`). All a55ab7d5 citations were read with
`git show a55ab7d5:<path>`. MEASURED = read in source or measured here; CLAIMED = estimate or inference.

## Today's build path (MEASURED, reshaped `build.py`)

- `build.load_kernel(defines)` starts a child Python process. The child runs `build.py` by path and calls torch's
  `load_inline`, which writes `main.cpp` / `cuda.cu`, runs ninja and imports the module. The child prints the library
  path.
- The parent checks the module name against this source's hash, then imports the library **import-only**
  (`ExtensionFileLoader`): no ninja, no build lock, no `load_inline` in the server process.
- The child runs under the per-layer deadline (`BUILD_TIMEOUT_S` = 1200 s); on timeout its process group is killed. A
  build or load failure keeps every later layer on stock (latched).
- The binding is pybind (torch extension), taking `torch::Tensor` arguments. nvcc flags are torch's (`-std=c++20`,
  `-D__CUDA_NO_HALF_OPERATORS__`, `-D__CUDA_NO_HALF_CONVERSIONS__`, `-D__CUDA_NO_BFLOAT16_CONVERSIONS__`,
  `-D__CUDA_NO_HALF2_OPERATORS__`, `--expt-relaxed-constexpr`) plus ours (`-O3`,
  `-gencode=arch=compute_90a,code=sm_90a`, `-lineinfo`, the scale and readiness switches). This packet reproduces that
  list exactly (`tools/sass_build.py`).
- Cold build time: 67.7 s for the first extension, 64.2 s more for the second, on one H200 (MEASURED,
  `h200/results/m0e_20261108T210612Z/raw_results/01_warm/run/stage_warm.json`). With 8 ranks, torch's FileBaton
  serializes identical builds in the shared extension cache (CLAIMED; not measured at 8 ranks for this patch).

## SGLang's JIT at a55ab7d5 (MEASURED, source)

- **Entry point:** `sglang.kernels.jit.utils.load_jit` (`python/sglang/kernels/jit/utils/compile/loader.py:48-188`).
  - It takes a `BuildSpec` with `cuda_files` resolved against `kernels/jit/csrc/`, and `cuda_wrappers` =
    `[(export_name, "Kernel<...>::run")]`.
  - The cache key is computed over the generated ninja text.
  - One `flock` per module variant: "N tensor-parallel ranks starting together into one compile plus N-1 cache hits",
    measured upstream at 8 ranks as 14.0 s vs 9.0 s (loader.py:150, 206-211).
  - It builds into a staging directory and publishes it with an atomic rename.
  - `SGLANG_CRASH_ON_JIT_COMPILE` and `SGLANG_JIT_FORCE_RECOMPILE` switches.
- **Binding:** `tvm_ffi` (`_load` → `tvm_ffi.load_module`, loader.py:228-231). The C++ side takes
  `tvm::ffi::TensorView` and uses SGLang's `sgl_kernel/*.h` helpers (`RuntimeCheck`, `LaunchKernel`, PDL helpers).
  Example: `kernels/ops/moe/_jit_situ_and_mul_quant.py` with `kernels/jit/csrc/kimi_k3/situ_and_mul.cuh`.
- **Default flags:** `-std=c++20 -O3` (paths.py:31), plus `arch.jit_flag`, `-std=c++20`, `-O3`,
  `--expt-relaxed-constexpr` (arch.py:114-137), plus `extra_cuda_cflags`. There are **no** `__CUDA_NO_*` defines and no
  `-lineinfo`, and the arch is given through `arch.jit_flag`, not our `-gencode` string.
- **Layout rules** (`python/sglang/kernels/README.md`):
  - callable kernels live under `sglang.kernels.ops.<group>`, sources under `kernels/jit/csrc/`;
  - model-specific implementations go inside the logical group (`moe`);
  - runtime integration that owns model dispatch stays in `srt`.

## What a port needs (CLAIMED estimates)

1. **Files.**
   - Sources: `csrc/*.cuh` → `python/sglang/kernels/jit/csrc/moe/muse_spark_wgs/`.
   - A thin op module: `python/sglang/kernels/ops/moe/muse_spark_wgs.py`, with `load_jit` plus a cached
     per-define-tuple loader (about 40 lines).
   - `admission` / `runner` stay in `srt/layers/moe/muse_spark_wgs/`.
   - Everything is still under `python/sglang/`, so it is allowed by the patch rules.
2. **Host launcher** (`wgs_launch.cu`, about 70 lines). Rewrite it for tvm_ffi:
   - `TensorView` arguments;
   - the current stream through SGLang's helper;
   - `RuntimeCheck` instead of `TORCH_CHECK`;
   - a `struct WgsMoe { static void run(...); }` export.
   Device code is untouched. The five weight tensors and three scratch tensors become separate arguments, or one
   `Array<TensorView>`.
3. **Flags.** Either pass torch's four `__CUDA_NO_*` defines and `-lineinfo` as `extra_cuda_cflags`, or drop them.
   Dropping them changes which `cuda_bf16.h` operators are visible. The kernel uses explicit intrinsics, so it should
   still compile (CLAIMED). SASS identity is an open question either way.
4. **Startup bound.** `load_jit` compiles in-process, under a file lock, with no timeout.
   - To keep today's guarantees (a hung nvcc or a held lock costs at most the deadline, then stock), call `load_jit`
     inside the existing child and load the published library in the parent with `tvm_ffi.load_module(path)`. This
     keeps the import-only parent. Otherwise the 1200 s bound and the kill-the-process-group path are lost.
   - About 60 of `build.py`'s 204 lines would stay (child, deadline, import); the source assembly, naming and cache
     handling go to `load_jit`.
5. **Requalification.** The build path, the binding and possibly the flags change, so stages 1-4 run again. Box
   tools that read extension names or define tuples need updating (`box/m0e_score.py`, `box/m0e_probe.py`).

## Binary identity (CLAIMED until measured)

This can be settled locally before any box time. Extend `tools/sass_build.py` with a second flag profile:
- SGLang's `load_jit` list (`arch.jit_flag`, `-std=c++20 -O3 --expt-relaxed-constexpr`, our switches), once with and
  once without the `__CUDA_NO_*` defines and `-lineinfo`;
- compile the six builds;
- run `tools/sass_compare.py` against `evidence/sass/before`.

Expected outcome (CLAIMED):
- with the same defines, SASS identical, since only the host binding differs;
- without them, identical or nearly so: `-lineinfo` does not change code generation, and the `__CUDA_NO_*` macros only
  hide operator overloads.

Any difference is a finding, as in this reshape. Cost: about 15 compiles, about 5 minutes on this PC.

## Options

- **(a) Keep the private child + `load_inline` for the first scored run; port afterwards.** No change and no
  requalification cost now. The PR text names it as a known follow-up.
- **(b) Port now, keeping the child process** (`load_jit` inside the child, `tvm_ffi.load_module` in the parent).
  - Gains: reviewer-friendly layout, SGLang's cache and lock, one compile across ranks.
  - Costs: about 1 day (CLAIMED) plus the local SASS proof plus a full requalification (stages 1-4) and box-tool
    updates.
  - Risk: new startup failure modes (tvm_ffi load, cache permissions). The latched stock fallback catches them, but
    they are new code at startup.
- **(c) Port now and drop the child** (`load_jit` in-process). The simplest code, but it loses the build deadline and
  the import-only parent; Opus M4 asks for both the port and dropping the `os._exit` watchdog. Not recommended until
  SGLang's JIT has a timeout of its own: a hung compiler would then hang server start with no bound (the scheduler
  watchdog only covers forward batches).

## Recommendation

**(a) now, (b) next.**
- (a): the port changes the build path and the binding, so it cannot reuse any stage evidence, and it buys nothing for
  the score.
- Do (b) as the next reshape step. Start with the local SASS comparison under SGLang's flag profile, which is cheap
  and settles binary identity. Run its requalification together with the SMALL_T change (`SMALL_T_OPTIONS.md` (b)), so
  the box qualifies once.
