# G3 short B3 confirmation — Sol

**Verdict: CLEAN (OK to check). No remaining blocker found in the requested delta and cuBLASLt-path audit. B3 is closed.**

Reviewed 2026-11-02 11:53:01 UTC. This is a pre-check review, not a submit or runtime qualification.

**MEASURED identity:** `cand_keell_p3.py` md5 `d997b0aee485658610991c730b0e0f7c` matched before review, before compilation, and after the CPU/diff checks. P2 remains `2b77b9f3e6aa7a54971d25bbc1beac4d`. All candidate line references below are to p3.

## 1. B3 closure and alternate paths

The new `uint32_t` preference at `cand_keell_p3.py:2727-2728` sets `CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK` to `CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE` **before** the sole explicit `cublasLtMatmulAlgoGetHeuristic` call (`:2731`). It applies to every shape, output dtype, and all four layouts; there is no conditional bypass.

The authoritative local header documents this preference as a filter on returned configurations (`/usr/local/cuda-13.4/include/cublasLt.h:2240-2247`). COMPUTE_TYPE is value 2 and stores intermediates in the compute type; INPLACE is 1 and OUTPUT_TYPE is 4 (`:2058-2078`). Thus the mask excludes both output-type split-K schemes. NONE is the unsplit mode, value 0; OR-ing NONE into the mask would change no bits and is unnecessary. The descriptor's compute type remains `CUBLAS_COMPUTE_32F` (`cand_keell_p3.py:2707`). No additional Python-side filter is necessary to close B3 when the library honors this documented preference.

The source paths are closed as follows:

- **Raw heuristics in small-m or shallow tuning:** `_tune` enumerates `lt_algos(..., lay=0)` and immediately validates/times those codes (`:2863-2869`). `lt_algos` obtains the list only through the now-restricted `ltplan` (`:2736`). The `LTSEARCH=False` and missing-transpose branches use this same restricted list.
- **Raw heuristics in deep tuning:** `_ltsearch` enumerates the first entries of `lt_algos` for each layout (`:2918-2921`), again from the restricted producer. Every code passed to `tryc`, `ok`, and `run` through this branch therefore has the same reduction restriction before its first prepare-time launch.
- **`lt_caps` / AlgoInit:** `lt_caps` initializes a temporary algorithm only to read capabilities (`:2737-2755`). It neither appends that algorithm nor launches it. Capability-derived sweeps, `_LTSEED`, and refinements all go through `addc` → `lt_add` (`:2908-2915`, `:2922-2953`).
- **Manually constructed configurations:** `lt_add` sets configuration attributes, rejects split count >1 unless reduction is COMPUTE_TYPE, checks FP32 accumulator/no TF32 flags, and calls AlgoCheck before appending (`:2762-2777`). Seeds and the initial tile sweep are unsplit/NONE; explicit split refinements request reduction 2 (`:2948-2949`). Configurations read back from a leader and modified for custom/cluster/stage tuning still re-enter this guard. `lt_cfg` itself is read-only (`:2779-2788`), not an alternate plan producer.
- **Cached `g_plans`:** the cache is a static, initially empty map (`:2697`). Its sole insertion is `ltplan` after the restricted heuristic query (`:2734`). Its only subsequent algorithm insertion is guarded `lt_add` (`:2776`); no source path overwrites existing entries, imports serialized algorithms, or hydrates p2 plans. Reusing a cached plan therefore preserves the restriction. A later `lt_algos` count can include previously appended manual configs, but those passed the same guard.
- **Runtime `lt_mm`:** it retrieves an entry from that same shape/dtype/layout plan (`:2790-2799`). The only chenwainuo saved-code producers are `_tune`/`_ltsearch` (`:2869`, `:2871`), starting from an empty `st["lt"]` (`:3026`). Both BF16 and FP32 `_v12` consumers use those saved codes (`:4891-4907`). `lt_mm` cannot create an independent unfiltered algorithm.
- **Separate AG pinned plans:** these do not use `ltplan`, but are safe from B3 independently. `cfg_of` fixes `splitk=1`, `red=0` (`:11320-11321`). Both ordinary pin preparation (`:11337`) and nearby-shape `extra_plan` (`:11378`) call `Lt.plan` with that configuration. `Lt.plan` explicitly sets both attributes after AlgoInit, checking each setter's status (`:11289-11306`). Runtime uses the resulting algorithm unchanged (`:11308-11318`). No caller supplies another split/reduction configuration.

The whole-file search found one explicit heuristic-query site and three AlgoInit sites: `lt_caps`, guarded `lt_add`, and the explicitly unsplit AG plan builder. No remaining INPLACE/OUTPUT_TYPE split-K admission path was found among these producers and their prepare/runtime consumers. Ordinary PyTorch matmul fallbacks are unchanged baseline-style paths; this confirmation does not claim new control over PyTorch's internal algorithm selection.

## 2. Host C++ compile — PASS

**MEASURED:** AST-extracted `LTCPP` without importing the candidate, concatenated the unchanged `run`/`run2`/`run3` declarations from `_ext().load_inline`, and generated its eight normal pybind bindings using the installed Torch `wrap_pybind_function` convention. Compiled the complete host translation unit to an object against the real Torch/Python/CUDA headers, with no mocked headers.

- Compiler: `/usr/bin/g++`, Ubuntu 15.2.0; `-std=c++20 -O0 -fPIC -D_GLIBCXX_USE_CXX11_ABI=1`, compile-only `-c`.
- CUDA headers: `/usr/local/cuda-13.4/include`, the local `/usr/local/cuda` target. Torch: `2.11.0+cu128`; Python 3.12 headers.
- Launched through `dev/gpurun` with its shared lock and default 8 GB/no-swap cap, `MAX_JOBS=1`, `OKC_SKIP_STALE_LOCK_CLEANUP=1`. **MEASURED MemAvailable immediately before the compiler: 17,709,560 kB**, above 10 GiB. The shared lock serialized this job after another job; it was not bypassed.
- **MEASURED result:** return code **0**, **6.433 s** compiler wall time, object **2,435,768 bytes**, zero stdout/stderr bytes. Actual compiler counts: **one g++**, **zero nvcc**. No linking, extension loading, or GPU execution.

Retained local evidence: `/tmp/keell_p3_host_review.gBZuVL/compile_host.py`, `main.cpp`, `main.o`, `start.json`, `receipt.json`, `compile.stdout`, and `compile.stderr`. Reproduce with:

```bash
MAX_JOBS=1 OKC_SKIP_STALE_LOCK_CLEANUP=1 OKC_GPU_MAX_S=180 OKC_GPU_STALL_S=0 \
  dev/gpurun .venv/bin/python /tmp/keell_p3_host_review.gBZuVL/compile_host.py
```

Extracted `LTCPP` SHA256: `7691fc7eef90517d3f140f9062142ca2a478dd6d28cd480041449406abfabc63`.
Full compiled host-source SHA256: `8385e11435a230bdd3ba7ad91cd35419c387d2ce188aacdc3b146f7ee14c0ca3`.

This directly covers the host translation unit omitted by the earlier device-only preflight; it is not a claim that every candidate extension was rebuilt.

## 3. P2 → p3 diff — exact stated change only

**MEASURED:** one textual hunk, three added lines, zero removed lines, 290 added bytes, at `:2726-2728`: the explanatory comment, the `uint32_t rmask` definition, and the preference setter. Removing this exact insertion from p3 reproduces p2 **byte-for-byte**. AST comparison also found exactly one changed string literal: `LTCPP`. Python parsing passes for both files.

Therefore the prior B1/B2 closures, generated inventories, dispatch, router fixes, and every other device/host-source fragment remain unchanged from p2. The original→p3 diff and `AUDIT_sonnet.md` were also read for the inherited attribution/portability context; this short review confirms the B3 repair rather than repeating the entire previous review.

## Residual risks

- Actual H200 heuristic metadata/selections, numerical correctness, judge speed, and prepare/whole-run deadlines remain **UNKNOWN** for this md5. The narrower heuristic set may change performance or favor the existing fallback.
- The valid preference setter's return status remains unchecked, like the surrounding descriptor/preference setup. This compile-only review establishes API/type compatibility and documented filtering, not a runtime receipt of the active preference. Checking status/readback would be optional hardening.
- Inherited async/mbarrier/counter replay safety remains unqualified. The required 2,000-replay soak is still a pre-submit gate, not a missing pre-check gate.
- Existing p2 residual risks, including router selftest-disable handling, are unchanged. This CLEAN verdict does not replace other submission gates or convert the previously recorded preflight FAIL into a whole-candidate PASS.

## Scope

Read the G3 brief, TASK.md rules, AGENTS.md instructions, builder audit, p2 review, original/p2/p3 source deltas, explicit LT producers/consumers, wrapper rules, and local API headers. Only this report was written in the repository; compilation artifacts are in the isolated `/tmp` directory above. No candidate import, GPU execution, okc, Git, box operation, install, or child agent was used.
