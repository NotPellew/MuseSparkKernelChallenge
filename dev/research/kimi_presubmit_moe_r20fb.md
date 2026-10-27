CLEAN

## Issues by severity

No high-, medium-, or low-severity correctness, guard, deadlock, fallback, sanitizer, or regeneration issue was found in the FA -> FB delta or the FB -> FC delta. The predecessor's missing T < 91 guard is fixed, and FC closes the remaining capture-time cooperative-launch refusal concern empirically for every dispatchable size.

Performance qualification, not a blocking issue: the cooperative launch mechanism itself was cost-neutral in the local probe, but this review did not obtain a paired H200 C00/C11 lab result isolating the consumer fences. The single FB judge check cannot establish strict fence-plus-launch neutrality. See the measurements below; there is no demonstrated regression that requires a code fix.

## Evidence

### (a) Exact delta and regeneration

- FA MD5: `82ac212a7957477d25e5d58366277596`.
- FB MD5: `a507374d2a208a8d97dfe4db4ca60d64`.
- FC MD5: `06c8d8f01d680730ffd6bbef7a021610`.
- FA -> FB contains only the four advertised areas: the PT/BK dormant-branch fences, the two consumer WAR fences, cooperative fused launch plus refusal handling, and WS_MINBS plus the dispatch/prepare guard changes and comments.
- FB -> FC adds only `WSK_SWEEP = 1`, the prepare sweep, and its table comment. There is no timed-kernel or dispatch-code change beyond the sweep's effect on whether a bucket is enabled.
- Reconstructing FB from its pre-FC source snapshot was byte-identical (MD5 `a507374d...`). Running the current `r20/freeze_r20.py` with `r20/table_fc_post.py` produced FC byte-identically (MD5 `06c8d8f0...`).
- FB and FC have identical board and wsk CUDA sources. Their wsk module hash is `f8dbafa35fb5`, so the FB sm_90a audit below applies directly to FC.
- No `okc check` or submit was run. The only okc operation was the permitted read-only `okc status c66627ca60e141bb --wait --json`.

### (b) Guard semantics and route coverage

`WS_MINBS = {128: 91}` is applied both in `_wsk_prepare` and in `_run_chunk`; the latter also retains the `ws_mx` upper guard. Bucket selection itself is unchanged.

| bs / range | Selected path |
|---|---|
| 64 | bucket 32, r19 |
| 65-90 | bucket 128, but below WS_MINBS, so r19 |
| 91-181 | bucket 128, wsk when enabled |
| 182-362 | bucket 256, wsk when enabled |
| 363 and the rest of bucket 512 | r19/mkw, not wsk |
| 1024 | bucket 1024, r19/mkw |
| 1025-2048 | unchanged r19 KW_BIG path when available, otherwise 1024-token chunks |
| 2049 and above | 1024-token chunks; any final small chunk follows the same already-tested bucket guards |

The local `T_FB` route checks passed at 64, 65, 89, 90, 91, 92, 128, 180, 181, 182, 256, and 362, including exact checks that wsk was or was not called as intended. An additional 25-shape fresh-input graph set passed 100/100 replays at 64/65, 90/91/92, 180/181/182/183, 361/362/363/364, 1024/1025, and 2048/2049, plus skewed, duplicate, all8, and hot4 routes. rdy was zero after every replay.

For the only active Fh variant, occupancy is queried with the actual 640-thread block and the same batch-dependent dynamic shared-memory size used at launch. `_wsk_grid` is `SMs * occupancy(bs)`. `ws_mx` is the largest positive-occupancy size, and dispatch is limited to sizes at or below it, so its `max(1, ...)` does not hide an occupancy-zero active case. The judge reported occupancy one and the exact cooperative launches at bs128/256 succeeded.

### (c) Consumer and dormant-branch fences in source and SASS

- In source, the steady consumer release executes the proxy fence in every lane after the old stage's WGMMA completion wait and before `__syncwarp` and lane 0's empty arrival. The task-end release does the same after `wgmma.wait_group<0>`. These are the two required generic-LDS -> async-TMA WAR edges.
- The exact-source sm_90a build has 88 registers, zero stack, zero local bytes, and no spill loads/stores.
- A focused SASS check found all 12 consumer empty arrivals. Every one has `WARPGROUP.DEPBAR` with limit 0 or 1, then `FENCE.VIEW.ASYNC.S`, then the empty arrival, with zero executable LDS instructions between that completion wait and the arrival. Predicated-off `@!PT LDS RZ` register-lifetime placeholders were not counted as real loads.
- The existing full A/B/C SASS protocol audit passed: DFL release ordering, inter-store/done ordering, and phase-B LDGSTS acquire ordering (with the documented expert-id != -1 assumption). Every applicable mutation control detected its mutation.
- PT now fences every reading thread before its empty arrival; BK fences every lane before the warp rendezvous and subsequent async refill. No compiled frozen variant selects PT or BK. The FA/FB comparison found all 27 board kernels' normalized SASS instruction streams identical (27/27, addresses stripped).

### (d) Cooperative launch, capture, PDL, and cost

- A cooperative launch refusal returns an error before any kernel runs; the C++ wrapper clears the launch-configuration error and Python raises `_WskRefused`. Eager dispatch can then take r19 safely. A refusal during stream capture is different: it invalidates that capture, so the runtime `try/except` is not a capture-safe fallback.
- The independent 80 KiB RTX probe confirmed this exact behavior: oversized cooperative grid -> rc 720; valid eager and captured launches -> success; a refusal inside capture -> `cudaErrorStreamCaptureInvalidated`. It also confirmed a PDL dependent after the cooperative kernel.
- In the same probe, cooperative and plain graphs both took 4.10 us per replay (reported difference +0.00 us). This supports neutrality of the launch attribute, not a claim about the consumer fences.
- FB's exact H200 judge check `c66627ca60e141bb` passed all five correctness tests and timed successfully: 1.977461x [1.947799, 2.007123], prepare 146.801 s, bs128 215.159 us and bs256 266.840 us. This is direct evidence that cooperative capture plus the PDL combine works on the judge.
- FA's separate check was 2.002545x. Cross-run comparison does not isolate the FB changes: unchanged r19 shapes and the SGLang baselines also moved by several percent. No paired H200 fence-cost lab was run in this review, so strict combined-cost neutrality is not claimed. FC itself was not separately judge-checked; its timed code and enabled normal-path configuration are FB's.

### (e) Local execution, stress, and sanitizers

The test twins were verified to contain the exact FB/FC candidate prefixes, followed only by the local MKW_LOCAL_S=4, WSK_LOCAL_S=3, and WSK_LOCAL_KPS=1 overrides. Thus local execution exercises the sm_120 mma.sync emulation and a smaller ring, not the exact H200 S4/KPS4 binary. The exact sm_90a SASS audit and H200 judge result are separate evidence.

- Independent full frozen gates on both the FB and FC twins: `ALL_SECTIONS_OK`. Each included 60/60 eager cases with three fresh-input graph replays, 20/20 judge-style shapes with six cold-L2 fresh-input replays each, real poison 0/64 with control detected 12/64, all late-failure fallbacks, and baseline memcheck/synccheck with zero errors.
- `T_FB`: all guard routes, cooperative/plain bitwise equality, four fresh-input graph replays at each of 96/128/181/200/256, and forced eager refusal with rdy zero passed.
- `T_FC`: normal prepare enabled both buckets; a refusal injected only at bs150 disabled only bucket 128 before capture, left bucket 256 active, produced correct r19 outputs, and kept rdy zero.
- A separate injected numerical mismatch at bs150 had the same result: bucket 128 disabled, bucket 256 active, correct sampled outputs, rdy zero.
- Additional delayed-CTA poison testing at 64/65/90/91/181/182/361/362/363: 0/36 poisoned, with rdy zero after every call.
- Large-edge memcheck and synccheck at 91/181/182/362: each covered four items with correct finite outputs, rdy zero, and `ERROR SUMMARY: 0 errors`.
- Final queued-replay soak with a four-graph pool and a 256 MiB L2 flush after every third replay: 12 shapes (1, 64, 65, 90, 91, 128, 181, 182, 256, 362, 363, 1025) x 400 replays = 4,800/4,800 bitwise-matching replays, zero rdy-nonzero syncs, `SOAK ALL OK`.

## fc delta

### Coverage and enablement semantics

- FC's `dsz` predicate is the dispatch predicate: `_bucket(bb) == b`, `WS_MINBS <= bb`, and `bb <= mx`, over every chunk size 1..1024. For the active table it produces exactly 91 contiguous sizes at 91-181 and 181 contiguous sizes at 182-362: 272 launches total, with no gaps.
- This also covers any small final chunk of an oversized call that can later route to wsk. Larger direct KW_BIG calls do not route to wsk.
- Every sweep iteration calls `_ws_fused` with that exact batch size, hence its exact cooperative grid, and compares its output with `_run_chunk_r19` (finite and relative L2 < 1e-2). The local worst differences were 4.2e-4 for bucket 128 and 3.1e-4 for bucket 256.
- The sweep runs after the existing eager/graph self-tests but before `state["ws_mx"][b]` and `state["ws"][b]` are assigned. A refusal, launch error, nonfinite result, mismatch, or rdy failure therefore keeps that bucket disabled before any later timed capture can contain its wsk launch.
- The per-bucket exception handler synchronizes and zeroes rdy, then continues with other buckets. It does not disable an already accepted bucket or leave a partial `ws`/`ws_mx` entry. The 272 launches do not accumulate live output references.

### Refusal, mismatch, and rdy tests

- The author's bs150 cooperative-refusal injection is outside bucket 128's old 91/128/180 self-test points, so it specifically proves the new sweep closes a previously unlaunched size. Result: only bucket 128 stayed on r19; bucket 256 completed its 181-size sweep and stayed enabled. Outputs at 100/150/181/200/362 passed and rdy stayed zero.
- My independent numerical-mismatch injection at bs150 exercised the other failure class: only bucket 128 was disabled, bucket 256 remained active, all sampled outputs passed, and rdy stayed zero.
- The eager r19 fallback remains available for a new refusal after prepare. FC's purpose is to ensure that a configuration known to be refusable is detected before the timed graph capture, where fallback cannot repair an invalidated capture.

### Prepare cost

On the same cached RTX setup, measured end-to-end prepare was 4.584108 s for FB and 5.016585 s for FC. The sweep added **0.432477 s** (about 0.43 s); the wsk-stage logs were 1.0 s versus 1.7 s. It is untimed prepare work, small relative to FB's 146.801 s H200 prepare and the 300 s prepare limit, and introduces no timed-path code.

FC delta verdict: CLEAN.
