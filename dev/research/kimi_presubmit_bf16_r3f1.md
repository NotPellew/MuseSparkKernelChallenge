CLEAN

# Independent second-opinion pre-submit review: `cand_r3f1_frozen.py`

## Issues

None found. There are no severity/`file:line`/fix entries because I found no correctness, memory-ordering, graph-replay, precision, frozenness, or challenge-rule defect in the submitted artifact.

The reviewed file is `dev/r5/cand_r3f1_frozen.py`, SHA-256 `c5f0b7512088cfe2d0769e4b487889b173a2e2033f31df53ff16ba743d2e6f7d`. It is byte-identical to `dev/r3/cand_r3f1.py`. Its first 1,817 lines are byte-identical to all of `dev/r2/cand_r2g.py`; the remaining 768 lines are appended. I did not read another model's pre-submit review and did not invoke `okc`.

The supplied judge result is check `b5810d1e483e47f4`, 9/9 at 1.277x; I did not rerun it. Local execution used `dev/gpurun` and `.venv-judge/bin/python` on RTX 5070 Ti/sm_120 (PyTorch 2.14.1+cu130, Triton 3.8.0), with CUDA 13.4 tools. I also compiled the exact Triton configurations for sm_90 and inspected their PTX/SASS.

## PDL zero-fill/atomic ordering: proved safe

### Source and launch protocol

- `rk_zero` executes `griddepcontrol.launch_dependents` before its grid-stride `float4` zero stores (`dev/r5/cand_r3f1_frozen.py:1861-1865`). `_tmap` launches this fill immediately before the GEMM (`dev/r5/cand_r3f1_frozen.py:2327-2334`), and the GEMM has `launch_pdl=True`.
- Triton 3.8's launcher maps `launch_pdl=True` to `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION` (`.venv-judge/lib/python3.12/site-packages/triton/backends/nvidia/driver.c:1004-1009`). CUDA's guide explicitly supports this mechanism in stream-captured CUDA graphs.
- The GEMM reads only `x`, `router_hi`, and `router_lo` while computing. Its FP32 accumulator and two BF16 dots are at `dev/r5/cand_r3f1_frozen.py:2295-2309`. Output-pointer arithmetic is not a memory access. The only output operation is the FP32 atomic add at line 2319, immediately after `tl.extra.cuda.gdc_wait()` at line 2318.

### Why the early trigger includes the later stores

The early trigger is a scheduling hint, not a memory-release guarantee. NVIDIA's [PTX `griddepcontrol` specification](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-griddepcontrol) says that `.wait` waits until all prerequisite grids have **completed** and **all their memory operations are performed and made visible to the current grid**. It specifically requires `.wait` when the prerequisite used `.launch_dependents`.

The [CUDA C++ Programming Guide, Programmatic Dependent Launch](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#programmatic-dependent-launch-and-synchronization) independently describes `cudaGridDependencySynchronize()` as blocking until the primary kernels have completed and flushed results to global memory. It warns only that the secondary can start before primary data is visible, so result consumption must be preceded by this synchronization.

Therefore the order is:

1. The fill may release the GEMM early; the GEMM may perform only independent work.
2. Every GEMM thread reaches an unconditional `griddepcontrol.wait` before any output atomic.
3. That wait includes the entire fill grid, including stores executed after the early trigger, and makes those stores visible.
4. Relaxed FP32 atomic RMWs then accumulate onto visible zeros. Their relaxed ordering with respect to other GEMM CTAs does not weaken the completed-grid wait.

A release fence before the early trigger would be necessary if the secondary consumed results merely at its early start. This candidate does not do that; it waits for full primary completion and visibility first.

### PTX/SASS confirmation, including exact Hopper configurations

I compiled all four frozen configurations for sm_90 with unchanged tiles, stage counts, swap flag, and `launch_pdl=True`:

- m=32 bucket: `(32,64,128,split=16,warps=4,stages=5,swap=1)`; PTX wait at `dev/research/r3f1_review_artifacts/tmap_sm90_m32.ptx:683`, first output atomic at line 716. SASS `ACQBULK` at `tmap_sm90_m32.sass:1127`, first `REDG` at line 1303.
- m=64 bucket: `(64,64,64,split=33,warps=4,stages=4,swap=0)`; PTX wait at `tmap_sm90_m64.ptx:670`, first atomic at line 818. SASS `ACQBULK` at `tmap_sm90_m64.sass:969`, first `REDG` at line 1499.
- m=128 and m=256 buckets: `(128,64,64,split=33/16,warps=4,stages=4,swap=0)`; PTX wait at `tmap_sm90_m128.ptx:944` / `tmap_sm90_m256.ptx:944`, first atomics at line 1080 in each. SASS `ACQBULK` at line 1103 in each, first `REDG` at line 2281 in each.

Across these four sm_90 artifacts, all 176 `atom.global.gpu.relaxed.add` instructions follow the wait, and all 176 corresponding SASS `REDG` instructions follow `ACQBULK`. There are no ordinary `ld.global` or `st.global` instructions in these GEMMs; the global output accesses are the post-wait atomics. The waits/`ACQBULK` instructions are unconditional.

The sm_120 build has the same ordering in all nine dumped specializations: 92 PTX output atomics and 92 SASS `REDG` instructions, all after the wait/`ACQBULK`. The fill itself compiles to `PREEXIT` before its first `STG.E.128` on both sm_90 (`dev/research/r3f1_review_artifacts/rk_source_sm90.sass:22,44`) and sm_120 (`rk_module_sm120.sass:24,44`), confirming the intended early trigger rather than an accidental end-of-kernel trigger.

The fill covers all `m*n` FP32 values: `_tmap` requires `(m*n)%4==0` at lines 2344-2345, `n=256` already guarantees this, and `rk_zero_launch` uses a grid-stride loop even if its block count is capped (`dev/r5/cand_r3f1_frozen.py:2183-2187`). No stale output element remains.

## Precision and atomic-order robustness

- BF16 projection weights remain BF16 in contiguous/transposed/packed storage (`dev/r5/cand_r3f1_frozen.py:387-407,782-792`). The appended RK packing also permutes BF16 values only (`dev/r5/cand_r3f1_frozen.py:2445-2455`). No FP32 copy of a BF16 weight is used for computation.
- The original router weight is FP32. Its expressly allowed BF16 `hi`/`lo` split is created at `dev/r5/cand_r3f1_frozen.py:388-395`. `tmap` loads both BF16 tensors and dots them into the same FP32 accumulator (`dev/r5/cand_r3f1_frozen.py:2295-2309`). sm_90 SASS contains BF16 `HGMMA...F32` instructions; output is FP32.
- The output atomics are not promised to be bitwise deterministic, but bitwise determinism is not the checker contract. Fresh normal and outlier inputs, probe rows, and changing atomic schedules all left very large accuracy margins.
- Across all 1,536 graph replays described below, the worst whole-output relative L2 error was `2.959e-6` versus the `1e-4` limit, the worst row error was `3.559e-6` versus the effective `5e-4` limit, and the worst probe error was `3.2e-6` versus `1e-3`. Every output had the required `[m,256]` FP32 shape and passed the finite check.

## Dispatch and nearby shapes

- `kernel_fn` still buckets only on shape/config (`dev/r5/cand_r3f1_frozen.py:454-468`). It never branches on input values.
- m=1–16: no `RK_TABLE` key touches these buckets (`dev/r5/cand_r3f1_frozen.py:2580-2584`), and the r2g implementation is unchanged. The appended prepare code only adds new state or applies router buckets 32/64/128/256. Thus the previously reviewed 1–16 paths remain intact.
- m=17–32 uses the m=32 `tmap`; m=33–64 uses m=64 `tmap`; m=65–128 uses m=128 `tmap`; m=129–256 uses m=256 `tmap`. Each is admitted only after a real launch and correctness checks at the bucket maximum and a smaller bucket m (`dev/r5/cand_r3f1_frozen.py:2424-2442,2517-2543`). Failure keeps the r2g entry.
- m>256 bypasses the bucket table. `_default_choice` selects `two_mm`, and `_run` computes two BF16 hi/lo GEMMs with FP32 output accumulation (`dev/r5/cand_r3f1_frozen.py:219-231`), not an FP64/reference fallback. The m=300 replay tests passed.
- TMA handles partial m-tiles by its OOB-fill semantics, and the explicit output mask suppresses padded rows (`dev/r5/cand_r3f1_frozen.py:2310-2319`). Tested irregular values include 17, 24, 100, and 200.

## Frozen state, dormant code, and rule audit

- Final tuning flags are `LSK_TUNE=False` (line 822), `SK_TUNE=False` (line 1052), `FIN_TUNE=False` (line 1790, overriding the earlier `True`), and `RK_TUNE=False` (line 2377). Every `_graph_time` call is inside a sweep whose only call site is guarded by one of these flags. In particular, `_rk_sweep` is called only under `if RK_TUNE` at lines 2555-2558.
- `RK_VARIANTS(X)` is empty at line 2163 and `RK_VARS={}` at line 2197. `RK_TABLE` contains only four `tmap` entries. Consequently no RK GEMM variant can be selected or instantiated; the compiled module's only device entry symbol is `rk_zero`, with no `rk_kernel`. The dormant RK sweep/candidate functions have no active call path during `prepare()` or `kernel_fn()`.
- `_rk_packs` does run in prepare, but only makes temporary BF16 permutations; unused `rkp`/`rkb` state is then removed at lines 2563-2566. `_rk_apply` performs correctness checks, not timing-based tuning.
- The weight-descriptor cache contains weights only (`dev/r5/cand_r3f1_frozen.py:1489-1495`). `_tmap` creates the activation descriptor from the current `x` and a fresh FP32 output on every call (`dev/r5/cand_r3f1_frozen.py:2322-2334`). Every replay re-executes the fill and GEMM; no input-derived output is cached or replayed.
- The timed path has no host synchronization, `.item()`, `.cpu()`, tensor printing, reference import, harness-frame/timing access, network use, or explicit background process. `cudaGetLastError` and stream/pointer queries are non-synchronizing launch metadata operations. Standard `load_inline` compilation and all `torch.cuda.synchronize()` calls are in prepare/build/check code, not the timed path.

## Required dynamic checks

### Fresh-input, cold-L2 CUDA-graph replays

Harness: `dev/research/review_r3f1.py`; full result: `dev/research/r3f1_review_artifacts/replay_summary_3064685.json`.

For each shape I captured `kernel_fn` once, then performed 128 replays. Every replay generated a new seeded input (64 normal and 64 outlier cases per shape), copied it into the captured input buffer, read a 128 MiB buffer to cold L2 (local L2 is about 48 MiB), replayed the graph, synchronized, and called the actual `reference.check_implementation` against its FP64 reference.

- Exact frozen file and its actual local dispatch: 9 shapes x 128 = **1,152/1,152 passed** at m=17,24,32,64,100,128,200,256,300.
- Additional small-m PDL coverage: 3 shapes x 128 = **384/384 passed** at m=17,24,32 using only an in-memory `num_stages=3` version of the same m=32 `tmap`, needed for sm_120's shared-memory limit. The candidate file was never changed.

The exact local m=17/24/32 runs used the r2g skinny fallback; exact local `tmap` ran at m=64/100/128/200/256, and m=300 used `two_mm`. The additional 384 runs exercised the new PDL fill+GEMM protocol at the small-m tile/masking boundary.

### Sanitizers

I ran both tools on eager fill+GEMM pairs and a captured graph replay at m=17,64,128,256, with reference checks after execution:

- `compute-sanitizer --tool racecheck`: **0 hazards, 0 errors, 0 warnings**.
- `compute-sanitizer --tool synccheck`: **0 errors**.

The m=17 sanitizer case used the disclosed local three-stage m=32 `tmap`; m=64/128/256 used exact frozen configurations. Racecheck primarily addresses shared-memory hazards, so it is supporting evidence, not the basis for the global-memory PDL conclusion; that conclusion rests on the CUDA semantics and the emitted PTX/SASS above.

### Local resource caveat, not a candidate defect

sm_120 offers 101,376 bytes of opt-in shared memory per block. The frozen five-stage m=32 `tmap` requests 172,096 bytes there, so the exact candidate's launch guard correctly retains its r2g fallback locally. The three-stage test requests 90,144 bytes and runs. The exact frozen sm_90 compilation requests 204,840 bytes, within the H200 opt-in limit, and the supplied H200 judge check passed the exact artifact. No source or table was modified for the submitted candidate.

No nearby-shape H200 performance claim is made from the sm_120 runs; they were used for correctness, graph replay, machine-code, and sanitizer verification only.
