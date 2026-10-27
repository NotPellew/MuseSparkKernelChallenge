NEEDS FIX

## Issue

- **BLOCKER — CTA-wide race between asynchronous K/V tile writes and the new-token shared-memory store** — `problems/attention_decode/cand_r3_frozen.py:2157-2159`; tile copies are at `:2103-2118`, and new-token ownership is determined at `:2073` and `:2125-2128`.
  - **What is wrong:** `cp.async.wait_group 0` at line 2157 waits only for the calling thread's async groups. The warp/lanes performing the `nown` store at line 2158 need not be the warp/lanes that issued the `cp.async` writes for that tile at lines 2117-2118. The existing `__syncthreads()` at line 2159 is after the new-token store, so it is too late: another thread's pending zero-fill/copy can overwrite `nw` in shared memory. The global cache store at line 2142 remains correct, but attention can subsequently read different K/V bytes from shared memory. This is a nondeterministic correctness failure and violates the requirement to attend the same FP8 bytes that were stored.
  - **How confirmed:** racecheck on the exact frozen file reported the new-token `STS.64` against K/V `LDGSTS` writes in both kernel instantiations: verify `0x2690` versus `0x10d0/0x1100/0x11f0/0x1240/0x1270/0x1290`, and decode `0x2210` versus `0x0c40/0x0c70/0x0f70/0x0f80`. SASS inspection maps these addresses to lines 2158 and 2117-2118 respectively. The three exercised cases produced `3 hazards displayed (2 errors, 1 warning)`. An in-memory-only variant adding one unconditional CTA barrier between lines 2157 and 2158 produced `0 hazards displayed (0 errors, 0 warnings)` and passed all three reference checks.
  - **Fix:** insert `__syncthreads()` immediately after `cp.async.wait_group 0` and before `if (nown) ...` at line 2158, and retain the existing barrier after the store. Thus every thread first waits for its own async groups, the CTA barrier completes all tile writes before any new-token overwrite, and the second barrier makes all new-token stores visible before attention. No project file was modified for this fix validation. The corrected frozen file needs its own check; queued check `916f5b4ea1d14e69` covers the racy source.

## Other review results

No additional blocker, major, or minor issue was confirmed.

- The reviewed file has SHA-256 `aef82b7aa5d7ada72a84cb6042f414aff3e15b81ddd3f599302fbc1ed29f5290`, matching `10_r3_v2_frozen.py`. The diff from the previously reviewed r2a file adds SL and its routing; full-layer kernels and table entries are unchanged.
- Apart from the race above, the same `nw` register bytes feed the global cache and shared memory (`cand_r3_frozen.py:2141-2142,2158`). Q remains FP16, K/V are exactly converted from FP8 to FP16, K scale is applied in QK at `:2179`, and V scale is applied before the output norm at `:2355-2357`.
- Tile partitioning and masks cover every cached and new key, with per-query sliding-window starts and causal verify ends (`:2094-2119`, `:2180-2195`). No sparse, top-k, or attention-weight-based skipping was found.
- The two cluster barriers protect partial publication and peer shared-memory lifetime (`:2292-2293`, `:2327-2328`, `:2382`). Clusters are independent per request, so waves do not require cross-wave synchronization.
- SL gating is restricted to TP8 geometry, q_len 1–8, sliding RoPE layers, and power-of-two pages (`:2528-2531`); other configurations use the old routes. Dispatch and geometry caches use config/shapes, not input values. `TUNE=False` and `TUNE_SL=False`, and neither sweep runs at import or in `kernel_fn` (`:41-42`, `:2904-2914`, `:3418-3446`).

## Validation context

- On the original file, 16 targeted SL cases passed eagerly and 32 fresh-input CUDA-graph replays passed: q_len 2–8, pages 1/16/64, scales 1 and 1/64, window edges, actual n4/n8 geometries, and batches 32/33. These successful numerical runs do not eliminate the confirmed race.
- Memcheck reported zero errors on three SL cases. It measured six co-resident clusters, so batch 33 genuinely exercised multi-wave scheduling and passed.
- A forced new-token-dominant test was bit-exact against the reference attending the stored FP8 bytes at both scales; error against the unrounded alternative was `0.0266801`. This confirms the intended deterministic dataflow, but the missing CTA-wide ordering still makes it unsafe.
- Local sm_120 fell back from requested n16 to n8 for the tested shapes; n16 was source-reviewed but was not independently executed in this local v2 validation.
