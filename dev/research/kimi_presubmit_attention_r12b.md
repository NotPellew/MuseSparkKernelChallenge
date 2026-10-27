CLEAN

# Pre-submit review: attention_decode round-12 F-b

Candidate: `problems/attention_decode/cand_r12_frozen_b.py`

- MD5: `8b7445a0829234ed52af3668608b255f`
- SHA-256: `a38cc6e4fecf40af97f2e9f872f3ce2d22197145555a8ae45903031bda36ff98`
- Board compared against: `cand_r11_frozen_b.py`, MD5 `bdb24acdf74b8032582ddb39506dbf14`
- Supplied exact-file judge evidence: check `e36e678389fc48cf`, 2.1505x [2.118, 2.186], 16/16, content hash MATCH. The saved judge JSON/txt confirms the score and the full-decode PIPE profile.

No BLOCKER, MAJOR, or MINOR correctness, synchronization, routing, or integration issues found. No candidate change is required by this review. I did not run `okc`, modify existing source files, or run a GPU job outside `dev/gpurun`.

## Issues requiring a fix

None.

## INFO — local hardware/geometry coverage limitation (not a defect)

- The local RTX 5070 Ti is sm_120. It executes SL natively, but not WV9/wgmma. `_WV9_CU` was checked by exact source comparison and the prior R11 review; fresh native-wgmma execution and native async-proxy sanitizer coverage were not possible here.
- The local opt-in shared-memory limit changes some geometries. At full B1 ctx 80K the requested n2/c66 PIPE route runs locally as n4/c66, and at 100K as n8/c66; the H200 judge profile confirms the intended n2/c66 PIPE kernel. Sliding n16 similarly becomes n8 locally. The same template and synchronization protocol are exercised, but not every H200 geometry is reproduced locally.
- Independent sm_90a compilation was used for SASS comparison, not execution. The exact-file H200 judge result covers the real scored routes.

## 1. Exact delta and unchanged code — PASS

- The supplied generator reproduces the candidate byte-for-byte:
  `python3 problems/attention_decode/r12/mk_r12frozen.py problems/attention_decode/cand_r11_frozen_b.py /tmp/kimi_cand_r12_regen.py --push-b1 --pipe 'f1=2,0,8,66,1,1'`
  followed by `cmp`: MATCH. Regenerated MD5 and SHA-256 equal the candidate values above.
- The full unified diff was inspected. Changes are limited to the R12 marker, `_SL_CU` and its geometry/launch plumbing, the two route updates plus `_TABLE_R12A` fallback, PIPE fallback selection, and `/q` formatting.
- An AST comparison found the same 12 top-level string assignments in both files. Only `_SL_CU` changed. Every other embedded CUDA string, including `_C1_CU`, `_WV_CU`, `_WV8_CU`, `_WV9_CU`, and `_MT_CU`, is byte-identical.
- In particular, WV9's consumer-side `if (!NOFC) fence_async_smem();` at `cand_r12_frozen_b.py:6390` is present and unchanged. It has not been removed or weakened.
- Independent nvcc 13.4/sm_90a compilation and per-function SASS comparison showed byte-identical bodies for all legacy SL instantiations, `<false,8,0>`, `<false,8,3>`, `<true,8,0>`, `<true,16,1>`, and for `sl_merge`. Only the new `<false,8,0,true>` PIPE instantiation is additional. Thus non-PIPE routes execute the old SL machine code, not a source-level approximation.

## 2. PIPE synchronization — PASS

Relevant code is at `cand_r12_frozen_b.py:1969-1986`, `2210-2240`, `2276-2287`, and `2316-2337`.

- **Initialization and fence:** thread 0 initializes every tile barrier and the new-token barrier before any issue, with a CTA-wide `__syncthreads` before the first arrival. These are CTA-local barriers; the PTX init pattern permits CTA barrier ordering. The separate cluster-visible push mbarrier retains `fence.mbarrier_init.release.cluster` plus the cluster phase barrier.
- **Arrival counts:** each tile is issued by exactly one warp. All 32 lanes execute one `cp.async.mbarrier.arrive.noinc` after that lane's copies, matching `mbar_init(..., 32)`. `.noinc` suppresses the pre-increment, so the initial pending count must and does account for all 32 asynchronous arrivals. This is an arrival count, not a byte transaction count. Normally a lane issues 16 cp.async operations (K and V for eight rows); the new-token tile skips the two operations for the new row on each of the eight lanes, and the separate new-token barrier covers that row.
- **New-token barrier:** warp 0 of the sole owner CTA writes the FP8 new row with ordinary shared stores, then each of its 32 lanes performs a release CTA arrive. Consumers wait with acquire CTA on this count-32 barrier before reading the tile. The `tk == nval` issue suppression prevents a cp.async zero-fill from racing the generic new-row store; later padding rows remain covered by the tile barrier.
- **Reads after completion:** every consumer warp waits on its tile's barrier immediately before `tile<true>`. There is no earlier tile read in the PIPE path. The final `cp.async.wait_group 0` is only cleanup before the CTA-wide tile-dead barrier.
- **Phase/parity and graph replay:** barriers are per tile, not a reused ring, and each waits only initial phase parity 0. No phase advances across tiles. Each kernel launch, including every CUDA-graph replay, reinitializes fresh shared-memory barriers, so no parity or stale barrier state crosses launches.
- **Proxy visibility:** SL consumers are generic-proxy `ldmatrix`/LDS and `mma.sync`, not an async-proxy wgmma consumer. cp.async completion plus mbarrier acquire orders those reads; the new row uses release/acquire CTA ordering. No extra `fence.proxy.async` is needed here. WV9's required consumer fence is unchanged as noted above.
- **Forward progress and tails:** all tile issues precede the q CTA barrier; the owner performs the new-token arrive after that barrier and before any consumer tile wait. Producers never wait for consumers. Empty CTAs skip both loops and contribute empty partials. A CTA with fewer tiles than the warp/consumer count needs no pipeline priming or phase wrap because there is no ring. Tail and zero/one/few-tile cases were included in correctness and sanitizer runs.
- A CPU geometry model checked 5,360 context/cluster combinations: exact tile coverage, exactly one new-token owner, maximum tile counts, and all push slot maps. No overlap or missing tile was found.

## 3. Push merge ordering and replay safety — PASS

Relevant code is at `cand_r12_frozen_b.py:2137-2151`, `2372-2375`, `2415-2475`, and `2546-2582`.

- Each row owner initializes one mbarrier with arrival count 1, fences initialization at cluster scope, and arms expected bytes as `nlive * NS * 65 * 4`. A pushed partial is exactly 64 FP32 output values plus one FP32 log-sum-exp value, 65 floats/260 bytes. The slot model confirmed unique, complete slots for NS 1/2/4/8/16.
- Cluster phase 1 completes before any remote `st.async`: every destination mbarrier is then initialized and armed. Every producer sends one partial per owned row per rank. `mbarrier.arrive.expect_tx` supplies the initial arrival and expected transaction count; the `st.async ... complete_tx::bytes` operations supply exactly the expected bytes.
- The owner waits on phase 0 before reading staging. Cluster phase 2, followed by the final cluster wait, prevents any CTA's shared memory from dying while remote pushes or reads remain. Full-layer `ncl > 1` partials then go to global workspace; the unchanged `sl_merge` reads them only after `griddepcontrol.wait`.
- There are no global push flags or atomic counters to reset. The mbarrier and staging are shared-memory objects reinitialized on every launch. Host fallback/exception paths cannot leave a persistent device counter behind. This is safe under repeated CUDA-graph replay.
- A direct frozen-file comparison used identical inputs for PIPE, push, and non-PIPE pull with matched actual cluster geometry. All 20 eager variant calls passed the official checks and were raw-bitwise equal, including new cache entries. Eight cases covering full/sliding B1, ctx 10/1638/3000/9000/66399/80000/100000 then passed 60/60 cold-L2 graph replays with every replay reference-checked and every PIPE/push/pull result bitwise equal.

## 4. Routing and fallbacks — PASS

- Only sliding decode B1 changes to push at `cand_r12_frozen_b.py:3200`, and full decode B1 changes first to push and then to n2/c66 PIPE at `3200-3202`.
- Full B1/page-1/decode uses the table when `0.8 <= max_tok/83000 <= 1.25`. Runtime probes confirmed ctx 66398 falls off to the unchanged C1 route, ctx 66399 enters PIPE, ctx 103749 remains PIPE, and ctx 103750 returns to C1. Other full B1 pages, full B2+, verify, and unrelated shapes are unchanged.
- Sliding B1/page-1 enters push at the lower span boundary (ctx 1638 in the probe); shorter contexts retain the old heuristic. Other pages and batches do not acquire push from this delta.
- A forced PIPE-only geometry failure selected `_TABLE_R12A`'s n2/c132 push route. A forced all-SL failure selected the original K1 config. No tested nearby shape accidentally selected PIPE or push.
- Geometry changes from the PIPE barrier allocation are shape-derived and legal. Where PIPE and pull choose different cluster sizes locally, numerical reassociation is expected; reference checks pass, and matched-geometry comparisons above isolate the intended bitwise behavior.

## 5. Harness, nearby, and graph-replay numerics — PASS

All correctness calls below used the official `reference.check_implementation`, including output rows and new K/V entries.

- Local harness, eager plus two fresh-input graph replays per shape:
  - 16 judge tests: 32/32 PASS (16 eager + 16 graph cases).
  - 12 scored shapes: 24/24 PASS.
  - 11 nearby shapes: 22/22 PASS.
- Gate cold-L2 stress: 18 shapes x 20 fresh-input replays = 360/360 PASS. This includes full B1 80K/100K, other contexts, pages 1/16/64, kv_scale 1/64, and edges.
- Additional stress: all 12 scored shapes plus full-table boundaries 66398/66399/66400/79999/80001/103749/103750/120000 and sliding boundaries 1637/1638/79999/80001, four fresh-input cold-L2 replays each = 96/96 PASS.
- The separate matched-geometry bitwise driver added 60/60 reference-checked cold-L2 replays, as detailed above.
- Prepare/build simulation worst case: 250.2 seconds, below the 270-second admission deadline.

## 6. Sanitizers and positive controls — PASS

All ran through `dev/gpurun` on the local SL kernel.

- Normal push routes: memcheck 0 errors, synccheck 0 errors, racecheck 0 hazards; every shape also passed the official reference check.
- Normal PIPE routes: memcheck 0 errors, synccheck 0 errors, racecheck with `--racecheck-memcpy-async no` 0 hazards; every shape passed.
- Direct frozen-file `SL_SYNC_LOAD` build: five full/sliding/tail/batched cases passed, racecheck 0 hazards. This build exposes generic shared-store producer/consumer ordering to racecheck.
- Existing non-PIPE new-token barrier-removal control: racecheck reports 1 displayed hazard (two 128-access groups), proving the push sanitizer is sensitive.
- Deliberately changing the new-token mbarrier count from 32 to 31 causes an immediate unspecified launch failure at synchronization: the broken count cannot pass silently.
- Deliberately removing the PIPE new-token wait causes racecheck to report 1 displayed hazard (128 + 64 + 64 accesses), proving the PIPE protocol control is sensitive.

## Final assessment

CLEAN. The exact generator output and judge candidate match; non-PIPE CUDA and Python behavior is preserved, including WV9's consumer proxy fence. PIPE arrival counts, CTA-local ordering, new-token handling, phase lifecycle, and forward progress are sound. Push has complete transaction accounting and cluster lifetime ordering with no persistent counters. Route boundaries and fallbacks are correct. Harness, scored/nearby, fresh-input graph stress, bitwise PIPE/push/pull comparisons, sanitizers, and deliberate-failure controls all pass. The only residual is the explicitly stated local sm_120 versus H200 geometry/native-wgmma coverage limitation.
