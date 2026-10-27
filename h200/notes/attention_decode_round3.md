**Orchestrator 08:20 UTC — SMEM RACE FIXED IN ALL ROUND-3 SL COPIES:** `cp.async.wait_group 0` is per-thread, so the new-token smem store could be overwritten by another warp's cp.async zero-fill of the same row (found by Kimi + Opus pre-submit reviews; judge-like B16 ctx1250 L8 sl/n4: 123/150 replays FAIL before, 0/150 after). A `__syncthreads()` now sits between the wait and the `if (nown)` store in 10–14, _r3a_v1_tune, _r3b_v2_tune_lab, src/sl*.cu and problems/attention_decode/r3/*. 10_r3_v2_frozen.py is now byte-identical to problems/attention_decode/cand_r3_frozen_sync.py (submit candidate, check 50efcfa6798c4e3a). 11/12/13/14 re-tested locally: harness_ad --set all --graph ALL OK. Any older numbers for these files from before this fix are invalid for correctness.

# attention_decode round 3 (attention agent, 2026-10-24 04:48-07:45 UTC)

Folder: `h200/candidates/attention_decode/round3/` (pinned copies; sources in `problems/attention_decode/r3/`:
`sl.cu` + `sl_host.cu` = the SL kernel, `build.py` = generator (`cand_r2a_frozen.py` + SL module + routing),
`freeze_r3.py` = TUNE_SL log -> frozen file). `src/` holds the same sources plus check 2e0dda1d's log.

## Result so far
**Check 2e0dda1dd5fd4c01 (cand_r3a.py = `_r3a_v1_tune.py`, SL v1, TUNE_SL at import) = 1.718x [1.692, 1.744], 16/16**
vs the submit candidate cand_r2a_frozen 1.562x. Sliding shapes, judge us (r2a_frozen -> R3-1): d1 10.15 -> 6.41,
d16 14.72 -> 9.90, d32 17.88 -> 16.17, v1 18.95 -> 14.44, v16 24.38 -> 22.81, v32 30.06 -> 29.98 (hyb kept). Full shapes
unchanged. SL kernel times: d1 5.8, d16 7.9, d32 14.2, v1 13.5, v16 21.3 us. Verify is SL's weak side (compute + v1's
two-round generic-load DSMEM merge).
Frozen v2 = `10_r3_v2_frozen.py` is on the judge as check 916f5b4ea1d14e69 (queued 06:29 UTC, pending at writing).

## What SL is
A compact one-launch CUDA kernel for sliding-window tp8 shapes (decode L=1 and verify L<=8; power-of-two page size;
any kv scale). Full-layer shapes keep r2a_frozen's code and table.
- grid (NS, B), thread-block cluster of NS CTAs (4/8/16) per request; the request's keys (window start of token 0 ..
  newest new token) are 32-token tiles split evenly over the cluster; every K/V tile of a CTA is issued at once
  (cp.async, 128-byte rows = both kv heads); the new tokens are the continuation of the key sequence (the owning CTA
  norms/ropes/quantizes them, stores to cache_loc, writes the same FP8 bytes into its smem tile).
- 8 warps = (kv head, quarter); verify: rows = 2 tokens x 8 heads per warp over all tiles; decode: token 0 x 8 heads,
  every 4th tile, merged in smem. QK and PV are f16 mma.sync (q in f16, finer than E4M3; K/V e4m3 -> f16 exact).
- split merge over DSMEM (no global workspace, no atomics, no second launch). v2: one DSMEM round trip per thread
  (mapa + ld.shared::cluster), staged in local smem, merged locally; shift-free e4m3 conversion; optional 16-warp
  verify (each (kv head, token pair) split over two warps by tile parity).
- SASS sm_90a (v2): decode 25.7 KB to EXIT, verify 34 KB; C1 dec_kernel 94-100 KB, ver_kernel 124 KB. <=127 regs.

## Files (all pass locally: 16 tests + 12 scored + 11 nearby, eager and graph replays with fresh inputs; test_frozen
routing OK; SL rel. error ~0.005 vs bounds 0.10-0.15; new K/V bit-identical to the reference)
| file | what | judge |
|---|---|---|
| `10_r3_v2_frozen.py` | = problems/attention_decode/cand_r3_frozen.py. SL v2, frozen check-1 table: d1 sl/n16, v1 sl/n16, d16 sl/n4, v16 sl/n4, d32 sl/n8, v32 hyb. Untuned sliding: SL for decode (any batch), verify batch <= 16; else r2a route | **916f5b4ea1d14e69 pending** |
| `11_r3_v2w16_frozen.py` | 10_ but verify on the 16-warp kernel: v1 sl/n16/w16, v16 sl/n8/w16, v32 sl/n4/w16 (SL instead of hyb) | never run |
| `12_r3_v1_frozen.py` | = cand_r3a_frozen_v1.py: the checked v1 file, TUNE_SL off, same table, verify batch <= 16 guard (fallback) | never run (TUNE twin 1.718x) |
| `13_r3_v2m3_frozen.py` | 10_ but d32 = sl/n8/m3 (decode kernel capped at 80 regs -> 3 CTAs/SM, so all 32 clusters of 8 are co-resident) | never run |
| `14_r3_v2n6_frozen.py` | 13_ plus v32 = sl/n6 (cluster of 6: 11 tiles/CTA, 88 KB -> better GPC packing than 8) instead of hyb | never run |
| `_r3a_v1_tune.py` | the checked file 2e0dda1d (TUNE_SL) | 1.718x |
| `_r3b_v2_tune_lab.py` | latest SL (13_/14_ source) + TUNE_SL (NS incl. 6/7, w16, m3 configs) + LAB (-DSL_PROF build: %globaltimer at start, seq, kvissue, newkv, qnorm, kvland, tiles, part, cbar1, merge, store, exit; `LAB slprof` lines = min/max over CTAs, median of 7 cold runs) + `[sl-occ]` (max co-resident clusters per config) + `[sl-table]` (python literal for freeze_r3.py) | never run |
10_/11_/12_ embed the pre-MINB / power-of-two-cluster source (identical code for their configs); 13_/14_/lab embed
`src/sl.cu` (any cluster size 1..16, MINB template).

Why 13_/14_: check 2e0dda1d's `[sl-occ]` shows only 30 clusters of 8 co-resident at 2 CTAs/SM (GPC packing; L1/n8/66k:30,
L8/n8/88k:30, L8/n4/152k:30), but B32 needs 32 -> the d32 and v32 SL runs took two waves (d32 kernel 14.2 us for 16.8 MB;
v32 SL 40.7 vs hyb 34.5 in-sweep). Locally a cluster of 6 packs 11 vs 6 clusters of 8 (5070 Ti).

## What to run on the H200 and what decides
1. Tournament 10_..14_ vs the incumbent (20_r2a_frozen.py). Expected 10_ ~ 12_ ~ 1.72x; 13_ adds d32 (~16 -> ~10 us
   judge if the two-wave diagnosis holds, +~1 % geo); 14_ adds v32 (hyb 30 -> SL ~22-25 us?, +~0.5 %).
   **Next submit candidate:** `10_r3_v2_frozen.py` if check 916f5b4e passes at >= ~1.70x. Replace it by 13_ (or 14_)
   if the replica shows its changed shapes faster by > 2 % each and no other load < 0.98; 11_ only if its verify
   shapes win by > 2 % each. Any replacement needs one judge check of the exact file before submission.
2. `_r3b_v2_tune_lab.py` once (H200 or a judge check, ~2.5 min import): `[tune-sl]` lines A/B every SL config vs
   r2a_frozen per sliding shape; `[sl-occ]` confirms co-residency; `LAB slprof` says where verify spends its time
   (tiles = compute; cbar1->merge = DSMEM gather; seq/kvland = DRAM chain). Freeze its winners with
   `python problems/attention_decode/r3/freeze_r3.py <log> out.py --sl-maxb "1:1 << 30,8:16"`.
3. ncu on sl_kernel<true,8,0> at v1/v16: if tensor/F2FP issue dominates, convert each K/V tile to f16 once per CTA
   (the 4 warps of a kv head now each convert the same bytes: 64 of ~375 instructions per warp-tile) and read with
   ldmatrix(.trans); if the cluster barrier (MEMBAR.ALL.GPU on arrive.release) shows up, push partials with
   st.async + mbarrier instead.

## Provenance (sha256, 2026-10-24 06:40 UTC)
```
aef82b7aa5d7ada72a84cb6042f414aff3e15b81ddd3f599302fbc1ed29f5290  10_r3_v2_frozen.py
8ec53db3a1309311d3afbbb08eda31d923755b746fa476a0108a2ae9d054dbe4  11_r3_v2w16_frozen.py
a48be0280517a4f507b6a2fae26a13125ee8d070f5dbd7899bfef1c43e5dc6e4  12_r3_v1_frozen.py
22b63add14477d9639755de9b46a39d8ebbf7d92e05d9f21f5c35eb02a295ec2  13_r3_v2m3_frozen.py
eaea3beec75b514e6ebb09f8328343199edacb8fbcd57023c39cdbf4d7532053  14_r3_v2n6_frozen.py
4befb55d11e11d405bf45a02c2eaca476cd7d3fa929e7ef731c26357d9268ee2  _r3a_v1_tune.py
7c0015eec112682ec1372e04beda7ec6d25f6bfeaa6734376fc0c0e2dc3596ff  _r3b_v2_tune_lab.py
89d89eac2bc36f631956ec8e6de31fb1e75d38ad0f80784f00953be4834aff22  src/build.py
88fe39e6a688c3c246c235e92177c9c5f3f9624ce799520c3ed5577e3735e535  src/cand_r3a.2e0dda1dd5fd4c01.log
646c3a6e6d972c934d44a7cbed05926d4b685610596d7eb004a18383c9381f7f  src/freeze_r3.py
a7aa1b79681dd984e5fac644e120b48959cb27203ade6d2d6ba993240e67283c  src/inst.cu
787e407a7104b866fbae8dca878c14f46cc29d62c52f8d58968d366953837172  src/sl.cu
c17441096bd18f51df1df3750cf9030ee1880cacb6cc9429192605f875ed5606  src/sl_host.cu
fadde4ca136b11ac93858e633aaa2c98cf3678d841a9a6c3773d728118e5dc34  src/sl_v1.cu
2ea9606d17dfc12ae77600b3aa2abceccd9d906e65958e35335e88d1c7852b55  src/sl_v2.cu
```
Check 916f5b4ea1d14e69 content_hash MATCHES 10_r3_v2_frozen.py (dev/okc_hash.py).
