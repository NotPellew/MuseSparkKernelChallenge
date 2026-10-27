CLEAN

# Pre-submit review: attention_decode round-11 F-b

Candidate: `problems/attention_decode/cand_r11_frozen_b.py`

- MD5: `bdb24acdf74b8032582ddb39506dbf14`
- SHA-256: `a82bdbe38330dddb7f5d7c01a1e3d94230e84a05b805c0915e24ea0a323bd518`
- Board compared against: `cand_r10_frozen_fp.py`, MD5 `ac1e5031f1d91b619799760d2c7c4988`
- Supplied exact-file judge evidence: check `fd926a5f3cfe44fb`, 2.1218x [2.090, 2.154], 16/16, content hash MATCH.

No BLOCKER, MAJOR, or MINOR correctness, rules, or integration issues found. No candidate change is required by this review. I did not run `okc` or modify the candidate, board, generators, or other existing source files.

## Issues requiring a fix

None.

## INFO — native-hardware coverage limitation (not a defect)

- **Location:** all native wgmma paths, especially the new TS `wgmma.m64n72k32` at `cand_r11_frozen_b.py:5750` and its use at `cand_r11_frozen_b.py:6370`.
- **How confirmed:** the local card is sm_120. It runs the `WV_EMU` mma.sync implementation, not wgmma. I compiled and inspected sm_90a SASS, including `QGMMA.64x72x32.F32.E4M3.E4M3`, but did not execute native wgmma or native compute-sanitizer here. Normal racecheck also used `--racecheck-memcpy-async no`; the separate synchronous-load build supplies the sanitizer-visible producer/consumer ordering check.
- **What remains uncovered by this review:** native sm_90a execution of the B33-64 wide route and native async-proxy sanitizer behavior. The supplied H200 judge result covers the upgraded kernels on the judge tests/scored shapes, while the fresh B33-64 checks here are emulation plus SASS/source analysis. Recorded R11 native labs cover several wide shapes, but I did not rerun them.
- **Fix:** none required for the candidate. If another hardware check is desired, run the same wide-route sanitizer/replay set on an H200.

## 1. Diff and fallback identity — PASS

The full unified diff was inspected. Changes are limited to:

- the round-11 docstring;
- `_choice0`'s full-verify B33-64 route at `cand_r11_frozen_b.py:3232-3238`;
- `_WV9_CU`;
- `_R11_UP`, `_r11_up`, and `_run_wv9` plumbing at `cand_r11_frozen_b.py:6952-6994`;
- the post-init `[r11]` configuration print at `cand_r11_frozen_b.py:7431-7434`.

An AST/string comparison found 12 top-level string assignments in each file. Only `_WV9_CU` changed; every other kernel/source string, including `_MT_CU`, is byte-identical. No imports changed, and no banned candidate import was introduced.

Independent nvcc 13.4/sm_90a compilation showed:

- board configs `<64,6,2,1,0>`, `<128,4,2,0,0>`, and `<128,4,2,1,32>`: candidate SASS byte-identical to board SASS;
- `wv_merge`: candidate SASS byte-identical to board SASS;
- upgrades `<64,6,2,1,14848>`, `<128,4,2,0,4864>`, and `<128,4,2,1,15136>`: 168 registers, zero spills, no LDL/STL.

Thus a missing upgrade, a disabled LD upgrade, or another fallback to a board config executes the board's code, not a source-level approximation.

## 2. Numerics and LD bounds — PASS

### TS: E4M3-P row sum and normalization

Relevant code is the ones/zero-row initialization at `cand_r11_frozen_b.py:5901-5910`, the n72 PV at `cand_r11_frozen_b.py:6364-6385`, rescaling at `cand_r11_frozen_b.py:6500-6511`, and the epilogue at `cand_r11_frozen_b.py:6619-6642`.

The added B row is E4M3 1.0 (`0x38`); the other seven rows are zero. Column 64 therefore accumulates the sum of the exact E4M3 P bytes used by the PV numerator. `o[32]`/`o[34]` receive the same online rescale as the real output columns, and the partial stores use that same sum for both normalized `ws` and `wsl = m + log2(l) - 8`. This keeps each split's numerator, denominator, and merge weights consistent. It does not skip any key: masked/padded positions contribute zero, and every valid position contributes its E4M3 P. Queries and KV precision are unchanged; TS does not introduce a coarser query or cache representation.

Independent candidate-versus-board/reference comparisons used 12 shape families x 8 seeds = 96 paired cases, covering TU, static SYNC, wide SYNC, and BN64; full and sliding layers; soft/coherent/edges distributions; mixed/agentic/fixed lengths; pages 1/16/64; q_len 5/7/8; and kv_scale 1 and 1/64.

- All 96 candidate and 96 board outputs passed the official whole-output and row bounds against the FP32 reference attending to the candidate's own new KV entries.
- The 64 TS comparisons had effectively identical candidate/board error ratios:
  - TU, 40 cases: min 0.999989276, median 1.000000000, max 1.000004543.
  - SYNC plus wide SYNC, 24 cases: min 0.999985197, median 1.000000000, max 1.000002497.
- Largest candidate/board absolute output difference was 0.015625; there were no NaN/Inf values and new K/V bytes matched between the two implementations.
- All 32 non-TS BN64 comparisons were bit-identical to the board, independently exercising DS+TR+LD+TM.

### TM: exact maximum

`tree_max` at `cand_r11_frozen_b.py:5686-5698` and its use at `cand_r11_frozen_b.py:6435-6452` compute only exact `fmaxf` operations over the same values as the board's linear reduction. Reassociation does not round a maximum. The subsequent quad shuffles and running-max update are unchanged. The 32 bit-identical BN64 cases corroborate the proof.

### LD: 32-bit offset bound and fallback

The loader offset at `cand_r11_frozen_b.py:6080` is

```
off = (page_number << (log2(page_size) + 7))
      + ((position & (page_size - 1)) << 7)
    = 128 * physical_cache_row.
```

For a valid cache of `N` FP8 bytes composed of complete 128-byte rows, the largest row-start offset is `N - 128`; the final 16-byte chunk ends at `N - 1`. The host guard at `cand_r11_frozen_b.py:6961-6965` requires each cache's `numel() < 2^31`, so the addition cannot wrap uint32. The maximum usable whole-row allocation is 16,777,215 rows / 2,147,483,520 bytes; its last row starts at 2,147,483,392.

Concrete B64, ctx 100K, q_len 8 bounds per cache:

- fixed pool: 819,265,536 bytes, LD enabled;
- agentic-capacity pool: 880,705,536 bytes, LD enabled;
- mixed-capacity pool (400K/request): 3,276,865,536 bytes, LD disabled.

All three upgrade selectors were unit-tested at `2^31 - 1` and `2^31`: small caches select the upgrade; either cache at or above 2 GiB selects the original board config because the LD-stripped variant is not compiled. A missing compiled upgrade likewise selects the board config. A real B64/mixed/100K/page-64 case with 3,277,324,288-byte K and V caches selected `(128,4,2,0,0)` and passed the official reference check. B64/agentic/100K with LD enabled also passed graph replays.

## 3. Async, descriptor, transposer, and barrier audit — PASS

- **Descriptors:** `desc_a16` at `cand_r11_frozen_b.py:5712-5714` was compared exhaustively with `desc_sw128(a16 << 4)` for all 16,384 possible 16-byte units below `2^18` bytes. Base address, leading/stride fields, and 128-byte swizzle bits are identical. TS TU shared memory is 222,984 bytes and static TS is 214,136 bytes, both below `2^18` and the H200 opt-in limit; the descriptor precondition holds.
- **TR addressing:** the board and hoisted transposer addresses were compared for BN64/BN128, normal/TS layouts, all lanes, both transposer warps, every unit, six stage indices, and four base alignments: 6,144 layout/thread cases, zero mismatches. The identity relies on 128-byte-aligned bases and sub-128 XOR values, both satisfied.
- **V^T WAR ordering:** the loader cannot refill a stage until `empty[s]`; the transposer waits for `landed[s]` before reading V raw and writing V^T. Consumers release only after the relevant wgmma waits and register fences. TS rows 64-71 are initialized once and are never overwritten by the transposer.
- **Ring arrivals/parity:** with NLD=2 and NTR=2, `landed=64`, `full=64`, and `empty=320` (256 consumer threads + 64 transposer threads), matching `cand_r11_frozen_b.py:5890-5898`. Q barriers remain 96/256. DS only changes signed stage arithmetic to unsigned arithmetic for nonnegative flat tile indices; stage and phase values are unchanged. Wait/release logic at `cand_r11_frozen_b.py:6312-6331` is otherwise intact.
- **Fences:** TS initialization fences generic writes to the async proxy before the role-split `__syncthreads`; the transposer fences V^T writes before `full[s]`; consumers retain the full-wait proxy fence and `wgmma.fence` before QK/PV. Accumulator and P-register fences remain around wgmma waits.

Emulation sanitizer runs covered all three upgrades, TU, static and wide SYNC, BN64 full and sliding, mixed lengths, page 16, and kv_scale 1/64:

- memcheck: 0 errors;
- synccheck: 0 errors;
- racecheck: 0 hazards;
- synchronous-load racecheck on every upgraded route: 0 hazards;
- every sanitizer shape also passed its reference check.

Positive controls proved the runs were sensitive: removing the transposer's landed wait produced 25 race hazards and a wrong result; an injected out-of-bounds `wsl` write produced 458 memcheck errors; an injected divergent barrier produced 2,170 synccheck errors.

## 4. B33-64 widening and TU coverage — PASS

The new route selects static BN128 SYNC with `merge_t` only when `_mt_ok()` is true. It uses 4 splits at B33, 3 at B34-44, and 2 at B45-64. B65 and decode calls do not take this route.

Static geometry at `cand_r11_frozen_b.py:5949-5956` partitions every request's tiles across all splits, including empty trailing splits. The partial slot is `b * nsplit + split`. `merge_t<4>` covers the full nsplit=2..4 range at `cand_r11_frozen_b.py:7073-7089`; dummy loads beyond nsplit re-read split 0 with weight zero. CPU checks over B33-64 and short/long tile counts found exact tile coverage and exact, nonoverlapping merge slot ranges.

TU was separately modeled for both BN64 and BN128, every B1-32, and 250 length/window/q_len cases per batch: 16,000 cases total. Every request's tiles were covered exactly once, every CTA-owned partial slot lay in that request's `off..off+nb` range, every merge slot was written exactly once, slot allocation stayed within `nsplit + batch`, and segment count stayed within 32.

Runtime coverage used one graph capture per shape, fresh input on every replay, and reference checks throughout:

- every full-verify batch B1-64 at ctx 400, two replays each;
- eight larger/nearby cases, three replays each;
- B33/B40/B48/B64 at 100K, B36 at 80K, and B44 at 20K;
- mixed/agentic/fixed lengths, q_len 6/7/8, pages 1/16/64, soft/coherent/edges, and kv_scale 1/64;
- all 152 replays passed; B65 did not select the new wide route.

## 5. Judge-like replay results — PASS

The cold-L2 replay drivers captured `kernel_fn` once per shape, copied fresh inputs into the captured tensors, flushed 256 MiB immediately before each replay, and ran the official reference/cache checks after every replay.

- Official local harness (fresh-input graph checks without the additional L2 flush): all 16 tests + 12 scored + 11 nearby shapes passed eager and two-replay graph checks (39/39 in each mode).
- Cold-L2 stress on all 12 scored + 11 nearby shapes: 23 x 4 = 92/92 replays passed.
- B1-64 and large-route coverage above: 152/152 cold-L2 replays passed.
- Total fresh-input cold-L2 graph replays in those two drivers: 244/244 passed.
- The separate 96-seed candidate/board numerics comparison and the real over-2-GiB fallback case also passed.

## 6. PDL merge ordering — PASS

Source inspection and independent sm_90a SASS parsing covered `merge_t<4>`, `merge_t<8>`, `merge_t<16>`, `merge_tu<8>`, and `wv_merge`.

- `merge_t` reads the active gate row and v_scale before `griddepcontrol.wait` at `cand_r11_frozen_b.py:7066-7068`; `wsl/ws` loads are after it at `cand_r11_frozen_b.py:7075-7077`.
- `merge_tu` additionally reads `seq_lens` before the wait to recompute TU slots (`cand_r11_frozen_b.py:7104-7128`). This is an input, not a main-kernel output. Gate/v_scale are at `cand_r11_frozen_b.py:7141-7143`; partial loads are after the wait at `cand_r11_frozen_b.py:7153-7155`.
- In every SASS function, no `.STRONG.GPU` load occurs before ACQBULK; workspace/partial strong loads occur after it. `wv_merge` is byte-identical to the board, and the main kernel's `launch_dependents` trigger is unchanged.

## 7. Import-time build budget and late failures — PASS

This problem has no `prepare`; builds occur during `_init` at import. `_admit` and the build ordering are at `cand_r11_frozen_b.py:7363-7405`.

- The CPU fake-clock simulation charged failed builds their full late-failure cost and exercised M1, M2, both, and cascading failures at speed factors 1.0/1.12/1.15/1.30. Worst elapsed import/build time was 250.2 seconds, below the internal 270-second admission deadline (and below 300 seconds even if that budget were applied).
- Real injected M2-only and M1+M2 combined-build failures each passed all 14 scored/nearby cases in eager and graph modes. Separate builds succeeded, upgrade discovery remained correct, and merge-less fallback behavior passed.
- The new post-init configuration print executed successfully in normal and fallback builds; all three upgrades reported `ok` when compiled.

## Final assessment

CLEAN. The round-11 changes preserve the board's routing/fallback contract and numerical behavior, the new TS normalization is internally consistent and within the precision rules, the LD guard has a proven bound and a real large-cache fallback test, and the async/route/build checks found no defect. The only residual is the explicitly stated lack of fresh native-sm_90a wide-route execution and sanitizer coverage on this sm_120 machine.
