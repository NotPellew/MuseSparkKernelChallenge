CLEAN — no correctness, weight-precision, CUDA-graph, PDL/DFL ordering, forward-progress, synchronization, or prepare-fallback blocker found in `problems/moe_w4a16/cand_r19_fc.py`.

## Issues

None. Local coverage limitations are listed separately below and are not observed source defects.

## Identity and scope

- Reviewed the exact workdir candidate: MD5 `7e0bf974e0e6c79fbde194302c82d191`, SHA-256 `3e05a4f4fca5910eb1aa1664b9292adc71c20486ab743884c32d4f8d6d6c8fce`. `r19/cand_r19_fc.py` has the same MD5.
- Supplied exact-file judge check `5b993804feaf4d88`: **1.928x, 5/5, prepare 105.2 s**. Its log has all four mkw buckets `[256, 512, 1024, 2048]` passing self-tests, worst relative error `5.13e-4`, with no bucket fallback lines.
- This was an independent review: no `PRESUBMIT_*` or `REVIEW_*` file was read, no `okc` command was run, and no existing source file was edited. GPU/build jobs used `dev/gpurun`, `.venv-judge/bin/python`, and CUDA 13.4. Queue-only timeouts were rerun; no timeout is counted as a test pass.

## 1. Exact delta from r18_fc

The complete r18_fc file is a byte-identical prefix of r19_fc: **127,091 bytes / 2,687 lines**. The diff is exactly **1,006 insertions and zero deletions**. Consequently all board CUDA is unchanged. Independently regenerating the board source gave SHA-1 `d543598aca1c` and SHA-256 `f95c3609f65faa68a2fee07fcf74510b81acaae0bad1eedd5f82010c1192e535`, matching the previously audited board build.

The FC table changes only bucket 256's cold side to the existing bucket-128 a2 DFL3 kernels (`r19/table_fc_post.py:5-12`). Buckets 512/1024 retain their a4 cold pair, and `KW_BIG` selects W128 for the one-pass path.

The local FC twin differs from the candidate only by `MKW_LOCAL_S=4` and compiled-out review hooks. The sanitizer twin's mkw template is byte-identical to the FC twin's template. These are emulation aids, not alternate algorithm implementations.

## 2. Lossless mkw weight copy and storage width

I wrote an independent inverse for `_mkw_repack_one` (`cand_r19_fc.py:3382-3409`). It derives each output bit position from the four dequant equations, reverses the fragment/natural-k mapping, reverses gated row order, and reconstructs packed input bytes and scale bytes without calling the candidate's `POS` table or `_row_order`.

- All 32 real W13 and all 32 real W2 matrices passed: **805,306,368 packed-code bytes and 100,663,296 scale bytes recovered exactly**.
- Zero-scale groups did not occur in these real weights. Two synthetic random matrices with zero-scale groups also passed value-lossless inversion; only those don't-care codes are canonicalized to zero.
- For every matrix, `q.nbytes == w.nbytes` and `s.nbytes == sf.nbytes`. Each int32 still contains eight 4-bit codes and scales remain uint8. The second copy totals **905,969,664 bytes** (about 0.906 GB), with no BF16/FP32 dequantized weight bank.
- Global scales remain FP32 as in the board path. Decoded values exist only in registers during the GEMM; activations remain BF16/FP32 at the existing interfaces.

## 3. sm_90a SASS, PDL/DFL ordering, counters, and progress

The exact generated mkw source hashes to `moe_mkw_3d7a23a2fbac`; the on-disk generated CUDA matched it byte-for-byte. I rebuilt/dumped its sm_90a binary with CUDA 13.4. Both W128 K1/K2 use **139 registers, zero stack and zero local bytes**.

Inline-aware SASS annotation distinguished `issue_x` from `issue_w` call sites rather than guessing from register offsets (`cand_r19_fc.py:2998-3007`).

- In all four NTC prologues of both kernels, first-task weight copies precede `ACQBULK` and every first-task `inter` copy follows it. Later-task and steady-state copies inherit the first task's wait on the PDL K2 path. Plain K1 reads only the external hidden input, not a predecessor's output.
- Both kernels emit early `PREEXIT`. Both exits occur after the task loop: `pdlx==0` exits directly; `pdlx!=0` executes `ACQBULK` before `EXIT` (`:3117-3157`). This covers empty-task CTAs too.
- A review-only specialization of the unchanged board source with the actual hybrid settings `pdl=1, dflow=17` showed all **72/72** dependent cold-a2 K2 async reads after acquire/PDL ordering on every CFG path. Both selected cold K1 forms retain `STG < BAR.SYNC 0 < MEMBAR.ALL.GPU < REDG` on every path.
- In `moe_combine<true>`, all 16 dependent y loads and the scalar DFL reset follow `ACQBULK`, matching `:1606-1607`.
- Normal hybrid calls pass `nrdy=32` only when the cold DFL pair ran. The mkw per-bucket and outer prepare exception handlers synchronize and clear `rdy` before board fallback (`:3618-3629`).

Forward progress follows from occupancy-sized fixed grids and early dependent-launch triggers in every kernel. A dependent grid can start only after every predecessor CTA has started, so waiting cold K2, hot mkw, or combine CTAs cannot strand an unstarted producer. Hot/cold output rows are disjoint. A completed cold K2 implies every required cold expert release occurred; the final combine runs only after the hot chain and resets counters after all releases.

## 4. Device-only hot/cold split and combination

`mkw_split` counts distinct tokens per expert on device and masks every route whose count exceeds the threshold (`:3162-3186`). `build_routing` independently applies the same count and first-slot rule to the hot side (`:2824-2897`). Host grids and Python branches depend only on shapes, configuration, and prepare-time occupancy (`:3244-3267`, `:3444-3451`, `:3643-3678`). There is no timed `.item()`, `.cpu()`, `.tolist()`, `.numpy()`, host synchronization, or input-value branch.

Hot and cold experts are complementary. Each local token/expert has one first-slot output row, and the unchanged combine credits all duplicate routing weights to that row (`:1585-1600`). No-local, hot-only, cold-only, mixed, and duplicate routes are covered by the replay/poison suites below.

## 5. cp.async / proxy / wgmma ordering and sanitizers

mkw uses cp.async groups, not mbarriers; no mbarrier opcode appears in its SASS. With S=8, P=6:

- Each step performs `cp.async.wait_group 5`, `fence.proxy.async.shared::cta`, then full CTA `__syncthreads` before current-stage reads or refills (`:3022-3025`). All eight inlined step bodies per kernel have the corresponding SASS `DEPBAR.LE 5 < MEMBAR.CTA/FENCE.VIEW.ASYNC.S < BAR.SYNC` sequence.
- The wfirst commit accounting makes the group containing stage k complete at step k. A refill targets slot `(k+6)%8 = (k-2)%8`; the preceding step's `wgmma.wait_group 1` has completed the old group before reuse. Eight wait-1 and four final wait-0 sites per kernel cover the inline bodies.
- A final wgmma wait and cp.async wait precede the epilogue. The next task's entry barrier prevents stage reuse before every warp has finished the prior task (`:2954-2957`, `:3080-3103`).

On sm_120 the same source uses the `MKW_HOPPER=0` mma.sync emulation path with S=4:

- racecheck: **0 hazards / 0 errors / 0 warnings** on HD4, skewed HD16, hot-only H0, and reduced one-pass cases.
- memcheck: **0 errors** on those cases plus direct skewed W128 bs300.
- synccheck: **0 errors** on the same four cases.
- Removing the per-step barrier produced **3 displayed hazards**, proving sensitivity to the intended ring race. Removing the per-task barrier produced zero hazards; that barrier is redundant by the preceding drain/wait order and is retained as margin.
- Native positive controls fired: **128 synccheck errors, 257 memcheck errors, and 100 displayed / 1024 total racecheck hazards**.

Native Hopper wgmma and async-proxy behavior is not dynamically sanitized on sm_120; it is covered by the SASS audit and the supplied H200 check, not claimed as locally executed.

## 6. Fresh-input graph replays and poison tests

Every graph was captured once per case. Every replay copied in fresh hidden states, top-k IDs, and top-k weights, read a 256 MiB cold-L2 buffer, replayed, synchronized, ran the full reference check (exact zero for no-local), and checked `rdy==0` afterward.

- **252/252** FC-twin replays passed: all requested sizes `1, 8, 16, 32, 128, 129, 256, 257, 384, 512, 700, 1024, 1100, 1536, 2048`, each normal and skewed, plus hot1/hot4/all8/dup/sparse1/nolocal adversarial cases. Six fresh inputs per case; counters were zero after every replay.
- **60/60** reduced-capacity hybrid/one-pass replays passed at 8/16/32/128 and 1025/1100/1300, including all8 and duplicates.
- **24/24** additional reduced one-pass replays passed at 1536 normal/skewed/dup and 1600 all8.
- Slow-producer poison with both board K1 and mkw K1 delayed: **0/40 poisoned**, counters zero after every call. NOPOLL control: **12/12 poisoned**. Removing both mkw PDL waits: **8/12 poisoned**.

Additional boundary and exception results are appended below.

## 7. Prepare time and SGLang JIT reachability

- Supplied judge prepare is **105.2 s**, with the board and mkw builds taking 57.5 s and 47.6 s including repack/self-tests.
- An injected mkw build failure after 45 s completed prepare in **47.5 s** locally, kept `mode=fused`, left `kw=[]` and `rdy=0`, and produced correct board outputs at bs1/33/257/1100.
- A separate late board-build failure completed in **45.0 s** with a mocked SGLang repack return. It entered SGLang prepare once, never entered mkw prepare, and never reached a Marlin GEMM entry.
- Every mkw build/repack/self-test exception is caught inside `_mkw_prepare`; these paths keep the fused board implementation and cannot enter SGLang. The r19 wrapper calls mkw only when r18 returned `mode=fused` (`:3636-3640`).
- The decode-observed ~217 s `moe_wna16_marlin_gemm` JIT is **not reachable during r19 prepare**. The two GEMM calls occur only in `_sgl_kernel` (`:2409-2437`), never in either prepare function. If the board itself fails, `_sgl_prepare` can invoke SGLang's separate Marlin repack helper (`:2386-2406`), but there is no prepare-time Marlin GEMM warm-up. Actual cold SGLang/H200 repack timing was not measured locally because SGLang is unavailable here.

Additional fallback results are appended below.

## sm_120 coverage limitations (informational)

The local card cannot execute native wgmma and has 101,376 bytes of opt-in shared memory per block. Literal W128/S=8 needs about 176 KiB at bs256, so exact-file mkw cannot run locally; S=4 twins are required. The FC twin runs bucket 256 through bs484, while buckets 512/1024 and KW_BIG fall back because a4 cold kernels and the one-pass W128 configuration do not fit.

Therefore the following remain **judge-only from this review's perspective**: native wgmma execution, a4 cold hybrids at 512/1024, and literal W128/S=8 one-pass execution through 2048. The supplied H200 prepare self-tests covered all four entries, including one-pass 1025 and 2048 and graph replay at 2048. Reduced local Wm64 one-pass tests cover the same host/scheduling logic through 1600, but are not represented as literal W128/S=8 or 2048 execution.

## Final addendum

- **20/20** additional FC bucket-256 hybrid replays passed at 181, 300 normal/skewed, and 362 normal/duplicate, covering the local selection range through its upper edge; counters were zero after every replay.
- A crafted 32/33-distinct-token threshold case produced the exact expected device mask. An expert with 32 pairs on 31 distinct tokens stayed cold, while 33-distinct-token experts ran hot. The full FC graph replay passed with relative L2 `2.557e-3` and `rdy=0`.
- An exception injected after the DFL cold pair and before hot mkw/combine observed **`rdy=1280`**; the bucket handler reset it to **0**, left `kw` empty, and passed subsequent board-fallback checks at bs257 and bs1100.
- Injected repack and self-test failures completed prepare in **2.5 s** and **3.1 s**, respectively. Both kept `mode=fused`, `kw=[]`, and `rdy=0`, and all four board-fallback outputs at bs1/33/257/1100 passed.

All requested checks and positive controls completed. The verdict is **CLEAN**.
