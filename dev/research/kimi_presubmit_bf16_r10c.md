NEEDS FIX

# Independent pre-submit review: `cand_r10_c.py`

Reviewed artifact: `dev/r10/cand_r10_c.py`, MD5 `ded9848d99c32f427bbe23f660283c27`, SHA-256 `857b4cbd3b06990ed24e768f9d813a3482444002eceb42709c69e3ea795711e2`. The hash was unchanged after review. I did not invoke `okc` or modify any pre-existing file.

The complete diff against `dev/cz7/cand_cz7_f3.py` contains the documented window guard, lzk addition, frozen-table changes, and frozen cuBLASLt module, with no unrelated base-kernel edits. The supplied H200 check `1adda86368324533` passed 9/9 at 1.350x with prepare 83.6 s; its existing log confirms all nine compressed entries and all three Lt algorithms were adopted.

## Issues

### 1. Medium: an lzk failure does not restore the cz7_f3 board path

**Locations:** `dev/r10/cand_r10_c.py:4132-4161`, `dev/r10/cand_r10_c.py:4165-4172`, `dev/r10/cand_r10_c.py:4203-4216`; board entries at `dev/cz7/cand_cz7_f3.py:3394-3404`.

**What is wrong:** the final `LSKC_TABLE` retains only qkv16 before lzk is applied. If `_lzk_build()` fails, `_lzk_post()` simply returns. A per-entry lzk rejection likewise keeps the pre-lzk incumbent. Consequently, seven of the eight compressed board entries are not restored on an lzk failure:

- pooler m=1/8/16/32 become L0/L1/L4/L5 rather than board C132/C102/C138/C108;
- qkv m=1/8 become plain L0 rather than board C132;
- unpooler m=16 becomes `cublas_t` rather than board C104.

Only qkv16 retains its board C138 configuration. This violates the requested “fallbacks go to the board path” behavior. It is a robustness/performance issue, not a numerical-correctness issue in the normal path.

**How confirmed:** I injected a failure only for `load_inline(name="okc_lzk")` with normal finite seed-778 weights. Prepare returned normally in 0.8 s with warm caches, but a direct comparison against the board module's `LSKC_TABLE` found **7/8 board compressed entries missing**. See `dev/research/r10c_review_work/lzk_failure.log` and `lzk_failure_results.json`.

**Fix:** keep the full cz7_f3 `LSKC_TABLE` (all eight entries) as the pre-lzk table rather than narrowing it to qkv16. `_lskc_post()` will then build and retain every board pack, `_lzk_apply()` can override those entries after its own checks, and `lz_inc`/the build-failure path will naturally preserve the board configurations. Alternatively, explicitly install and pack the embedded board table on every lzk failure; do not import the board or reference modules. Recheck prepare time and rerun the failure injection after the change.

### 2. Low: one stale comment still describes FP32 exception storage

**Location:** `dev/r10/cand_r10_c.py:3429` (`RECW` comment).

**What is wrong:** the comment says `fp32 value bits [64]`, but this candidate actually stores each exception's original BF16 bit pattern in the low 16 bits of an int32 slot, as the correct comment at `dev/r10/cand_r10_c.py:3451-3452` and encoder at `dev/r10/cand_r10_c.py:3960` show.

**How confirmed:** independent record decoding and upper-16-bit checks on every real and adversarial record found no wide/FP32 exception values.

**Fix:** change the comment to `BF16 bit patterns [64]`. No code change is needed for this nit.

## Checks that passed

### 1. Lossless formats and window guards

I used my own decoder, reconstructing logical coordinates directly from plane bytes and independently expanding lzk CSR records and lskc per-geometry entry/offset records. It does not call `_lskc_decode_mirror`, `_lzk_verify`, `_lzk_frag`, or the CUDA decode kernel.

- **Real weights:** every element of qkv_gate, o, pooler, and unpooler was decoded through **both** formats on seeds 5151 and 1234. That is 94,371,840 elements per format per seed, **377,487,360 total decodes**, with zero final-bit, in-window-plane, placeholder, record-coordinate, or CSR mismatches. This includes every matrix compressed by the final table, plus o as extra coverage.
- **Every finite BF16 pattern:** a 16,384 x 4,096 matrix contained all **65,280 finite BF16 patterns**, including signed zeros, subnormals, and exponent/mantissa extremes. Independent reconstruction through each format covered **134,217,728 decodes** with zero mismatches. It had 61,184 out-of-window records, hit lzk's exact 64-exception block limit, and used lskc geometry (32 rows, split 4) with cap 32.
- **BF16 exception storage:** lskc's source values are BF16 and entries are `column << 16 | original_BF16_bits` (`dev/r10/cand_r10_c.py:3067-3069,3096-3103`). Lzk value slots hold the original 16-bit pattern (`dev/r10/cand_r10_c.py:3954-3962`). All tested lzk slots had zero upper 16 bits. No FP32 exception values were present. Real representations remained smaller than BF16, at approximately 12.025–12.313 stored bits/weight including tested record overhead.
- **Guard boundaries:** both encoders rejected q=1 (-125), q=13 (-101), q=64 (+1), and q=119 (+111), accepted q=14 (-100) and q=63 (-1), and rejected +Inf, -Inf, and NaN. A full prepare with qkv at q=74 (+21) retained no compressed qkv state and used plain-BF16 fallbacks.

Evidence: `dev/research/r10c_review_work/format3.log` and `format_results.json`.

### 2. PDL ordering and SASS

The only instantiated PDL consumer in the frozen artifact is Triton `_tmap_kernel`; its wait immediately precedes output atomics at `dev/r10/cand_r10_c.py:2324-2325`, and it launches with PDL at line 2340. Native `rk_kernel` has the analogous wait at line 2024, but `RK_VARIANTS` is empty at lines 2169/2203, so that GEMM template is not instantiated in this file.

- I compiled all four frozen Tmap configurations and disassembled them with CUDA 13.4. Each had exactly one PTX `griddepcontrol.wait`, lowered to one SASS `ACQBULK`. All 16/32/64/64 output `REDG` instructions, respectively, came after `ACQBULK`; no predecessor-output read occurs before it.
- Native `rk_zero` was compiled for **both sm_90 and sm_90a**. In each, SASS `PREEXIT` preceded the output-zeroing `STG`, matching `griddepcontrol.launch_dependents` at `dev/r10/cand_r10_c.py:1867-1870`.
- Triton promotes these TMA kernels to `.target sm_90a` even when target 90 is requested. Thus their inspected cubins are sm_90a; native zero-fill SASS covers both requested architectures.

Evidence: `dev/research/r10c_review_work/pdl3.log`, `pdl/pdl_results.json`, and `pdl/*.sass`.

### 3. cp.async barriers and sanitizers

For lzk GM1, the per-thread `cp.async.wait_group 0` at `dev/r10/cand_r10_c.py:3698` is immediately followed by `__syncthreads()` at line 3699 before any thread reads gathered values or records written by other threads. The native rk ring similarly places `__syncthreads()` after its waits at lines 1973, 1998, and 2006-2007.

Using the candidate's own modules and an adversarial 128 x 2,048 matrix with 210 finite exceptions, I ran every lzk variant at splits 1/2/3/4/6/8 and both eviction modes wherever `_lzk_ok`, plus frozen lskc C138/S4, at **m=1, 8, 16, 32**. Each tool covered 304 launches and every launch's relative error and exact probe row passed:

- racecheck: **0 hazards, 0 errors, 0 warnings**;
- memcheck: **0 errors**;
- synccheck: **0 errors**.

Evidence: `dev/research/r10c_review_work/racecheck2.log`, `memcheck.log`, and `synccheck.log`.

### 4. Frozen cuBLASLt module

- Frozen algorithms are rebuilt and checked with `cublasLtMatmulAlgoCheck` (`dev/r10/cand_r10_c.py:4317-4343`). Adoption requires finite BF16 output, error bounded against F.linear, and exact synthetic probe rows in prepare (`dev/r10/cand_r10_c.py:4436-4458,4469-4492`).
- `_run()` permits an Lt call only when `x.shape[0]` equals the frozen m; all other m values and noncontiguous inputs use the saved incumbent (`dev/r10/cand_r10_c.py:4407-4419`).
- The 32 MiB workspace is allocated once in prepare and checked against AlgoCheck's requirement (`dev/r10/cand_r10_c.py:4353-4359,4496-4505`). Descriptors and Lt handles are created/warmed in prepare; exact-m timed calls perform map lookups, not descriptor insertion. Matmul uses `at::cuda::getCurrentCUDAStream()` and the other native launches use the current Torch stream. I found no timed host synchronization or host allocation.
- Existing H200 check logs confirm all three algorithms were adopted and passed the judge's graph-timed calls. Prepare-time errors versus F.linear were: pooler128 `9.9e-05 / 2.1e-04`, pooler256 `2.1e-04 / 2.1e-04`, qkv128 `9.4e-05 / 1.3e-04` (`dev/r10/checkC1.log:17-21`).

### 5. Judge-like graph replays

For fresh seed-1234 weights, `kernel_fn` was captured **once per shape**, then run 20 times with newly seeded inputs copied into the captured buffer, a 256 MiB cold-L2 flush before every replay, synchronization, and the actual `reference.check_implementation` on every replay. Normal and outlier distributions were both included.

Coverage was all five layers at scored m = 1, 8, 16, 32, 128, 256 and every requested nearby m = 2, 3, 7, 9, 15, 17, 31, 33, 64, 127, 129, 255, 257: **95 shapes, 1,900/1,900 checks passed**. Output shapes and dtypes were also checked. All nine frozen compressed entries were adopted; I bypassed only the local all-clusters co-residency performance filter, not correctness checks or kernel code.

Evidence: `dev/research/r10c_review_work/replay.log` and `replay_results.json`.

### 6. Rules and frozenness

- Final `LSK_TUNE`, `SK_TUNE`, `FIN_TUNE`, `RK_TUNE`, and `LSKC_TUNE` assignments are false (`dev/r10/cand_r10_c.py:828,1058,1796,2383,4203`). Earlier true assignments are overridden; the remaining `_graph_time` calls are in disabled sweeps. Lt is a fixed three-entry table at line 4539.
- Dispatch depends on config, shapes, layout/alignment, and prepared state, not host examination of activation values. No input-derived output caching or replay was found.
- BF16 projections stay BF16 through the required paths; compression is lossless. Router FP32 uses the permitted BF16 hi+lo representation with FP32 accumulation.
- I found no timing/harness patch, harness-frame or harness-I/O access, reference import, loaded-module edit, explicit process/network creation, or secret access. Custom native CUDA/C++ is built with `load_inline`; no NVRTC or CuPy path exists.
- Graph capture succeeded throughout the 95-shape matrix and the separate fallback matrix. Device output allocation through Torch's graph pool is unchanged from the normal incumbent pattern; no timed host sync was found.

### 7. Prepare time and other fallbacks

- Supplied cold H200 prepare: **83.6 s**, below 300 s.
- With entirely cold local build directories and an injected failure confined to the final Lt build, the three native builds plus prepare accounted for **44.0 s** (45.6 s wall including harness work), below 300 s. No Lt state survived, and all 50 graph replays covering qkv's window fallback and the Lt incumbents passed. See `fallback_cold.log` and `fallback_results.json`.
- The only fallback defect is the lzk-to-board mismatch listed above.

## What remains uncovered locally

Local execution used `dev/gpurun`, `.venv-judge/bin/python`, CUDA 13.4, and an RTX 5070 Ti (sm_120). It is not an H200 performance measurement.

- All three frozen Lt algorithms rejected on sm_120, so their actual algorithm executions, workspace requirements, and graph paths were not independently run here. Their local incumbent fallbacks passed all 1,900 replays; actual Lt evidence is static inspection plus the supplied H200 judge run.
- The frozen router m=32 Tmap configuration requires 172,096 bytes of shared memory versus this card's 101,376-byte limit, so its local execution/sanitizer probe was unavailable. Its sm_90a SASS ordering passed, and the other Tmap configurations ran in the graph matrix. Sanitizers otherwise ran on sm_120, not sm_90a.
- Native `rk_kernel` has no frozen instantiation, so there is no candidate SASS for that template; its source ordering was inspected. Triton's TMA cubins are sm_90a, as explained above.

No other losslessness, correctness, graph-safety, race, frozenness, or challenge-rule defect was found.
