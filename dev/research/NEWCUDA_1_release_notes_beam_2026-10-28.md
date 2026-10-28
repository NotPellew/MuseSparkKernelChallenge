# Newer CUDA (13.1–13.4) release-note sweep for sm_90a

Scope: CUDA Toolkit 13.1/13.2/13.3/13.4 (and their updates), PTX ISA 9.1–9.4 "Changes" sections, CCCL/libcu++ 3.3–3.4, CUDA Math API, cuBLAS/cuBLASLt notes. Target: H200 (sm_90a), judge toolchain CUDA 13.0 (nvcc/ptxas 13.0, torch 2.14.1+cu130, driver 580.x). Read-only web research; every point below is **CLAIMED (from docs)** until compiled. URLs are primary sources.

Hot paths: W4A16 NVFP4 MoE GEMMs (TMA + mbarrier rings, wgmma/mma.sync), FP8-KV decode attention (softmax-bound), BF16 GEMV/GEMM split-K, PDL chains in CUDA graphs, cross-CTA counters with release/acquire, per-call fences.

## Ranked table (gain × feasibility)

| Rank | Change | Applies to sm_90a? | CUDA 13.0 can express same effect? | Gain×Feasibility | Status |
|---|---|---|---|---|---|
| 1 | PTX 9.4: `fence.proxy.async::generic` + `.sync_restrict::shared::cluster::read` (read-only proxy fence) | Yes (Hopper cluster) | Yes — emit nothing (measured NOP on sm_90a) | 5×5 | CLAIMED |
| 2 | PTX 9.3: `mma_throughput` pragma | Yes | No | 4×4 | CLAIMED |
| 3 | CUDA 13.3: ptxas WGMMA A/B register copy-propagation fix | Yes | No (bug in 13.0) | 4×5 | CLAIMED |
| 4 | PTX 9.4: packed `add/sub/mul/fma` with `.f16x2/.bf16x2/.f32x2` and FP8/FP6/FP4 x4 | Yes (verify arch gating) | Partial — 13.0 has fewer packed forms | 4×4 | CLAIMED |
| 5 | PTX 9.4: `ld` + `.proxy::readonly` | Yes | Partial — plain `ld` loses proxy semantics | 3×4 | CLAIMED |
| 6 | PTX 9.1: `cvt` `.f16x2/.bf16x2` src → FP4/FP6/FP8 dst | Yes | No | 3×4 | CLAIMED |
| 7 | PTX 9.4: `.multicast::cluster::32b` on mbarrier/cp.async.bulk/tcgen05.commit | Yes (cluster) | No (13.0 has narrower multicast) | 3×3 | CLAIMED |
| 8 | PTX 9.4: `.level::eviction_priority` on cp.async.bulk.prefetch(.tensor) | Yes | No | 3×4 | CLAIMED |
| 9 | PTX 9.4: `.report_mechanism` on cp.async.bulk(.tensor) | Yes | Partial — mbarrier tracking only | 3×3 | CLAIMED |
| 10 | PTX 9.3: `.sem`/`.scope` on cp.async.bulk/reduce/multimem | Yes | Partial — defaults only | 3×3 | CLAIMED |
| 11 | PTX 9.3: mbarrier `.phase_type::*`, `reportPredicate`/`reportValue` operands | Yes | No | 3×3 | CLAIMED |
| 12 | PTX 9.2: `.ignore_oob` on cp.async.bulk | Yes | No | 2×4 | CLAIMED |
| 13 | PTX 9.2: `cvt` `.bf16x2` destination from FP8/FP6/FP4 | Yes | No | 2×4 | CLAIMED |
| 14 | PTX 9.2: `.u8x4/.s8x4` for `add/sub/min/max/neg` | Yes | No | 2×4 | CLAIMED |
| 15 | PTX 9.2: `add.sat.{u16x2/s16x2/u32}` | Yes | No | 2×4 | CLAIMED |
| 16 | PTX 9.4: `.noftz` with `.f32` on atom/red/cp.reduce/multimem.reduce | Yes | Partial — ftz default differs | 2×4 | CLAIMED |
| 17 | PTX 9.4: `.valid_addr` and `.L1::32B` on `prefetch` | Yes | No | 2×4 | CLAIMED |
| 18 | PTX 9.4: `ldmatrix` `.s8.s4` for `.m8n16` | Yes | No | 2×3 | CLAIMED |
| 19 | PTX 9.4: `fence.proxy` `.acquire/.release` with `.alias` | Yes | No | 3×3 | CLAIMED |
| 20 | PTX 9.4: `.override::global_address`/`.override_attribute` on tensor cp.async | Yes | No | 2×3 | CLAIMED |
| 21 | PTX 9.4: `.rz` rounding for `cvt` to FP4/FP6/FP8 dsts | Yes | No | 1×3 | CLAIMED |
| 22 | PTX 9.4: `.ue5m3x2` type and `.scaled::n1::ue8m0` for `cvt` | Yes (verify) | No | 2×3 | CLAIMED |
| 23 | PTX 9.1: `.s2f6x2` type for `cvt` | Yes | No | 2×3 | CLAIMED |
| 24 | PTX 9.1: `.volatile` with `.local` for `ld/st` | Yes | No | 1×4 | CLAIMED |
| 25 | PTX 9.3: `clmad` instruction | Yes | No | 1×4 | CLAIMED |
| 26 | PTX 9.3: mbarrier `.layout` + `mbarrier.check_layout` | Yes | No | 1×4 | CLAIMED |
| 27 | PTX 9.4: `applypriority.async.bulk(.tensor)` | Yes | No | 1×3 | CLAIMED |
| 28 | PTX 9.4: `.im2col_no_offs::w` on tensor cp.async/reduce | Yes (conv only) | No | 1×3 | CLAIMED |
| 29 | PTX 9.4: `.b128`? (PTX 9.2 `st.async` `.b128`) | Yes | No | 1×3 | CLAIMED |
| 30 | PTX 9.4: `.pzo` qualifier for `cvt` | Yes (verify) | No | 1×2 | CLAIMED |
| 31 | CUDA 13.4 Math: `__nv_fp8_ue5m3` + conversions in `cuda_fp8.h` | Yes | No (13.0 lacks type) | 2×4 | CLAIMED |
| 32 | CUDA 13.3 Math: `__mul24()` UB fix | Yes | No (buggy in 13.0) | 1×5 | CLAIMED |
| 33 | CUDA 13.0 Math: sinh/cosh/acosh/asinh, cbrt, ldexp, modf speedups | Yes | Same API, slower in 13.0 | 2×5 | CLAIMED |
| 34 | CUDA 13.2 Math: `expm1f`, `erff` speedups | Yes | Same API, slower in 13.0 | 2×5 | CLAIMED |
| 35 | CUDA 13.3 cuBLAS: SYMV TMA acceleration on Hopper (up to 27% geomean) | Yes | No (new kernel) | 3×5 | CLAIMED |
| 36 | CUDA 13.3 cuBLAS: TF32 TN GEMM on Hopper +11% | Yes | No (new kernel) | 2×5 | CLAIMED |
| 37 | CUDA 13.2 cuBLAS: syrk/herk on Hopper | Yes | Partial — 13.0 has baseline | 2×5 | CLAIMED |
| 38 | CUDA 13.2: host tasks spin-wait dispatch (`cudaLaunchHostFunc`, graph host nodes) | Yes (runtime) | No (13.0 blocks on interrupt) | 2×4 | CLAIMED |
| 39 | CUDA 13.3: `cuStreamBeginRecaptureToGraph` | Yes (runtime) | No | 2×4 | CLAIMED |
| 40 | CUDA 13.0 U1: cuBLAS PDL support on sm_90+ | Yes | No (needs 13.0 U1) | 2×5 | CLAIMED |
| 41 | CUDA 13.1: `CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE` (batched memcpy) | Yes (runtime) | No | 1×4 | CLAIMED |
| 42 | CUDA 13.3: compiler thread-reconvergence correctness fix | Yes | No (bug in 13.0) | 1×5 | CLAIMED |
| 43 | CUDA 13.3: Green Contexts optional default stream | Yes (runtime) | No | 1×4 | CLAIMED |
| 44 | PTX 9.4: `fence.proxy` `.to_proxykind::from_proxykind_fabric` (13.3) | No (fabric/multi-GPU) | No | 0×1 | CLAIMED |
| 45 | PTX 9.3: `multimem.st.async` / `multimem.red.async` | No (multi-GPU) | No | 0×1 | CLAIMED |

## Evidence (exact quotes + URLs)

1. PTX 9.4 — fence read-only proxy  
   Quote: "Adds support for `.sync_restrict::shared::cluster::read` qualifier for `fence.proxy.async::generic` instruction."  
   URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.1 Changes in PTX ISA Version 9.4)  
   Measured lowering: dev/kb/infra.md §Fence lowering (local): `fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster` → no instruction on sm_90a; full `fence.proxy.async.shared::cta` → `MEMBAR.ALL.CTA + FENCE.VIEW.ASYNC.S`.

2. PTX 9.3 — mma throughput  
   Quote: "Adds support for `mma_throughput` pragma."  
   URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.2 Changes in PTX ISA Version 9.3)

3. CUDA 13.3 — WGMMA copy-propagation  
   Quote: "Fixed Data Race in WGMMA A/B Register Copy Propagation … `ptxas` could incorrectly copy-propagate across `wgmma.wait_group.sync.aligned N` and eliminate those `mov` instructions."  
   URL: https://docs.nvidia.com/cuda/archive/13.3.0/cuda-toolkit-release-notes/index.html (§2.4.2 CUDA Tools)

4. PTX 9.4 — packed arithmetic  
   Quote: "Adds support for `add`, `sub`, `mul` and `fma` instructions with `.f16x2`/`.bf16x2`/`.f32x2` types." and "Adds support for `add`, `sub`, `mul` and `fma` instructions with FP8/FP6/FP4 x4 packed types."  
   URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.1)

5. PTX 9.4 — readonly proxy ld  
   Quote: "Adds support for `.proxy::readonly` qualifier for `ld` instruction."  
   URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.1)

6. PTX 9.1 — cvt from packed FP16/BF16 to FP4/FP6/FP8  
   Quote: "Adds support for `.f16x2` and `.bf16x2` source types for `cvt` instruction with destination types `.e2m1x2`, `.e2m3x2`, `.e3m2x2`, `.e4m3x2`, `.e5m2x2`."  
   URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.4 Changes in PTX ISA Version 9.1)

7. PTX 9.4 — 32b cluster multicast  
   Quote: "Adds support for `.multicast::cluster::32b` qualifier for `mbarrier.expect_tx`, `mbarrier.complete_tx`, `mbarrier.arrive`, `mbarrier.arrive_drop`, `cp.async.bulk`, `cp.async.bulk.tensor` and `tcgen05.commit` instructions."  
   URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.1)

8. PTX 9.4 — eviction priority on bulk prefetch  
   Quote: "Adds support for `.level::eviction_priority` qualifier for `cp.async.bulk.prefetch` and `cp.async.bulk.prefetch.tensor` instructions."  
   URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.1)

9. PTX 9.4 — report mechanism on bulk copy  
   Quote: "Adds support for `.report_mechanism` qualifier for `cp.async.bulk` and `cp.async.bulk.tensor` instructions."  
   URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.1)

10. PTX 9.3 — sem/scope on bulk copy  
    Quote: "Adds support for `.sem` and `.scope` qualifiers for `cp.async.bulk`, `cp.reduce.async.bulk`, `multimem.cp.async.bulk` and `multimem.cp.reduce.async.bulk` instructions."  
    URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.2 Changes in PTX ISA Version 9.3)

11. PTX 9.3 — mbarrier phase/report  
    Quotes: "Adds support for `.phase_type::*` qualifier for `mbarrier.test_wait` and `mbarrier.try_wait` instructions." and "Adds support for `reportPredicate` and `reportValue` operands for `mbarrier.test_wait` and `mbarrier.try_wait` instructions."  
    URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.2)

12. PTX 9.2 — ignore_oob  
    Quote: "Adds support for `.ignore_oob` qualifier for `cp.async.bulk` instruction."  
    URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.3 Changes in PTX ISA Version 9.2)

13. PTX 9.2 — bf16x2 cvt dest  
    Quote: "Adds support for `.bf16x2` destination type for `cvt` instruction with `.e4m3x2`, `.e5m2x2`, `.e3m2x2`, `.e2m3x2`, `.e2m1x2` source types."  
    URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.3)

14. PTX 9.2 — u8x4/s8x4 integer ops  
    Quote: "Adds support for `.u8x4` and `.s8x4` instruction types for `add`, `sub`, `min`, `max`, `neg` instructions."  
    URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.3)

15. PTX 9.2 — add.sat  
    Quote: "Adds support for `add.sat.{u16x2/s16x2/u32}` instruction."  
    URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.3)

16. PTX 9.4 — noftz  
    Quote: "Adds support for `.noftz` qualifier with `.f32` type for `atom`, `red`, `cp.reduce.async.bulk`, and `multimem.cp.reduce.async.bulk` instructions."  
    URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.1)

17. PTX 9.4 — prefetch qualifiers  
    Quote: "Adds support for `.valid_addr` and `.L1::32B` qualifiers for `prefetch` instruction."  
    URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.1)

18. PTX 9.4 — ldmatrix s8.s4  
    Quote: "Adds support for `.s8.s4` types for `ldmatrix` instruction for `.m8n16` shape."  
    URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.1)

19. PTX 9.4 — fence.proxy acquire/release alias  
    Quote: "Adds support for `.acquire` and `.release` qualifiers with `.alias` qualifier for `fence.proxy` instruction."  
    URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.1)

20. PTX 9.4 — tensor cp.async overrides  
    Quote: "Adds support for `.override::global_address` and `.override_attribute` qualifiers for `cp.async.bulk.tensor`, `cp.reduce.async.bulk.tensor`, `cp.async.bulk.prefetch.tensor` instructions."  
    URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.1)

21. PTX 9.4 — cvt .rz to FP4/FP6/FP8  
    Quote: "Adds support for `.rz` rounding mode for `cvt` instruction with `.e4m3x2`, `.e5m2x2`, `.e2m3x2`, `.e3m2x2`, `.e2m1x2` destination types."  
    URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.1)

22. PTX 9.4 — ue5m3x2 / scaled ue8m0  
    Quotes: "Adds support for `.ue5m3x2` instruction type for `cvt` instruction." and "Adds support for `.scaled::n1::ue8m0` qualifier for `cvt` instruction."  
    URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.1)

23. PTX 9.1 — s2f6x2  
    Quote: "Adds support for `.s2f6x2` instruction type for `cvt` instruction."  
    URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.4 Changes in PTX ISA Version 9.1)

24. PTX 9.1 — volatile local  
    Quote: "Adds support for `.volatile` qualifier with `.local` state space for `ld` and `st` instructions."  
    URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.4)

25. PTX 9.3 — clmad  
    Quote: "Adds support for `clmad` instruction."  
    URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.2)

26. PTX 9.3 — mbarrier layout  
    Quotes: "Adds support for `.layout` qualifier for mbarrier instructions and support for `mbarrier.check_layout` instruction."  
    URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.2)

27. PTX 9.4 — applypriority.async.bulk  
    Quote: "Adds support for `applypriority.async.bulk` and `applypriority.async.bulk.tensor` instructions."  
    URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.1)

28. PTX 9.4 — im2col_no_offs::w  
    Quote: "Adds support for `.im2col_no_offs::w` qualifier for `cp.async.bulk.tensor` and `cp.reduce.async.bulk.tensor` instructions."  
    URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.1)

29. PTX 9.2 — st.async .b128  
    Quote: "Adds support for `.b128` type for `st.async` instruction."  
    URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.3)

30. PTX 9.4 — cvt .pzo  
    Quote: "Adds support for `.pzo` qualifier for `cvt` instruction."  
    URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.1)

31. CUDA 13.4 Math — ue5m3  
    Quote: "Added new FP8 scaling factor type `__nv_fp8_ue5m3` and corresponding conversion operations in `cuda_fp8.h`."  
    URL: https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html (§3.5.1 CUDA Math: Release 13.4)

32. CUDA 13.3 Math — mul24 UB fix  
    Quote: "Fixed an issue where silent data corruption could occur when the CUDA Math API `__mul24()` intrinsic was called with compile-time constant inputs due to undefined behavior from compiler optimizations applied to overflowing signed integer multiplication."  
    URL: https://docs.nvidia.com/cuda/archive/13.3.0/cuda-toolkit-release-notes/index.html (§3.5.1)

33. CUDA 13.0 Math — perf improvements  
    Quote: "Single and double precision math functions received targeted performance and accuracy improvements through algorithmic simplifications, reduced branching, and tighter approximations." with `sinhf/coshf/... up to 50% speedups`, `cbrtf 15% faster`, `ldexpf up to 3x faster`.  
    URL: https://docs.nvidia.com/cuda/archive/13.1.0/cuda-toolkit-release-notes/index.html (§3.5.1 CUDA Math: Release 13.0)

34. CUDA 13.2 Math — expm1f/erff  
    Quote: "`expm1f()`: up to 20% faster, with minor accuracy improvements." and "`erff()`: 5% to 10% faster, with minor accuracy improvements."  
    URL: https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html (§3.5.1 CUDA Math: Release 13.2)

35. CUDA 13.3 cuBLAS — SYMV TMA  
    Quote: "Improved SYMV performance with TMA-based acceleration for Hopper, Blackwell, and Blackwell Ultra kernels with up to 27% geomean speedup."  
    URL: https://docs.nvidia.com/cuda/archive/13.3.0/cuda-toolkit-release-notes/index.html (§3.1.1 cuBLAS: Release 13.3)

36. CUDA 13.3 cuBLAS — TF32 TN on Hopper  
    Quote: "Improved TF32 TN matrix multiplication performance on Hopper GPUs by a geometric mean of 11% across a wide range of problems, with up to 40% speedup for some small problems."  
    URL: https://docs.nvidia.com/cuda/archive/13.3.0/cuda-toolkit-release-notes/index.html (§3.1.1)

37. CUDA 13.2 cuBLAS — syrk/herk on Hopper  
    Quote: "Improved performance of `cublas[SCDZ]syr[2]k` and `cublas[CZ]her[2]k` on Hopper GPUs when dimension `N` is large."  
    URL: https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html (§3.1.4 cuBLAS: Release 13.0 Update 2)

38. CUDA 13.2 — host tasks spin-wait  
    Quote: "Host tasks now support a new spin-wait dispatch mode, which can reduce execution latency, in addition to the existing mode that blocks on an interrupt from the GPU. This feature is available via `cudaLaunchHostFunc()` and graph host nodes created with `cudaGraphAddNode()`."  
    URL: https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html (§2.3 New Features)

39. CUDA 13.3 — recapture to existing graph  
    Quote: "Added the `cuStreamBeginRecaptureToGraph()` API, which allows applications to initiate stream capture into an existing source graph."  
    URL: https://docs.nvidia.com/cuda/archive/13.3.0/cuda-toolkit-release-notes/index.html (§2.3 New Features)

40. CUDA 13.0 U1 — cuBLAS PDL on sm_90+  
    Quote: "Programmatic Dependent Launch (PDL) is now supported in some cuBLAS kernels for architectures `sm_90` and above, decreasing kernel launch latencies when executed alongside other PDL kernels."  
    URL: https://docs.nvidia.com/cuda/archive/13.1.0/cuda-toolkit-release-notes/index.html (§3.1.3 cuBLAS: Release 13.0 Update 1)

41. CUDA 13.1 — memcpy overlap flag  
    Quote: "`CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE` / `cudaMemcpyFlagPreferOverlapWithCompute` is now supported on non-Tegra platforms for the batched memcpy APIs"  
    URL: https://docs.nvidia.com/cuda/archive/13.1.0/cuda-toolkit-release-notes/index.html (§2.3.1 General CUDA)

42. CUDA 13.3 — thread reconvergence fix  
    Quote: "Fixed a compiler issue, present since CUDA 12.8, that could cause compiler-inserted thread reconvergence to fail and leave stale or corrupted values in registers."  
    URL: https://docs.nvidia.com/cuda/archive/13.3.0/cuda-toolkit-release-notes/index.html (§2.4.1 CUDA Compiler)

43. CUDA 13.3 — Green Contexts  
    Quote: "Updated Green Contexts so that creation of the default, or NULL, stream is no longer required through the `CU_GREEN_CTX_DEFAULT_STREAM` flag."  
    URL: https://docs.nvidia.com/cuda/archive/13.3.0/cuda-toolkit-release-notes/index.html (§2.3 New Features)

44/45. Excluded (not applicable): PTX 9.3 fabric fence and PTX 9.3 multimem async  
    Quotes: "Adds support for `fence.proxy.to_proxykind::from_proxykind_fabric` qualifier for `fence` instruction." and "Adds support for `multimem.st.async` and `multimem.red.async` instructions."  
    URL: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (§13.2)

## Excluded / not applicable to sm_90a hot paths

- Blackwell/Rubin-only: `tcgen05.*`, `.kind::ti16`, `UE5M3` scale type for `tcgen05.mma`, `.decompress::lut::b`, `.collector::b::*`, `.sync_restrict::shared::read::mma::a`, `sm_107/sm_110`, CUDA Tile `mmaf_scaled`, `.exclusive` tcgen05 alloc.
- Multi-GPU fabric/multimem paths: `fabric.*`, `multimem.cp.async.bulk`, `multimem.st.async`, `multimem.red.async`, `createpolicy.range.fabric`.
- Sparsity/compression: `spcompress`/`spdecompress`, `.spcompress` on `tcgen05.ld` (Blackwell tcgen05).
- CCCL 3.3/3.4: no PTX-facing changes beyond regenerated `cuda::ptx` wrappers; performance gains are in CUB/Thrust (scan, reduce) not our hand-written kernels. `cuda::ptx` remains one-to-one with PTX 9.4.

## Notes for adoption on CUDA 13.0 toolchain

- Emit nothing at read-only fence sites (rank 1) — already measured identical to 13.4 output.
- Gate newer PTX spellings with `#if __CUDA_ARCH__`/toolchain macros; 13.0 ptxas rejects unknown modifiers.
- Compile with 13.4 locally to capture SASS for any adopted spelling, then verify on judge image.
- `mma_throughput` pragma and WGMMA copy-prop fix require 13.3+ compiler; judge has 13.0, so these are research-only unless judge toolchain changes (it will not). Track for upstreaming.
