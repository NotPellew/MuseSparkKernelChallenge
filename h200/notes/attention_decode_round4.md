# attention_decode round 4 (attention agent, 2026-10-24 08:21- UTC)

Folder: `h200/candidates/attention_decode/round4/` (pinned copies). Sources: `src/` = `problems/attention_decode/r4/`
(`sl.cu` + `sl_host.cu` = SL incl. the multi-cluster split ("SL-full") and `sl_merge`; `wv.cu` = WGMMA full-verify
prototype + `wv_merge`; `build.py` = generator (r2a_frozen + SL [+ WV]); `freeze_r3.py` = TUNE_SL log -> frozen file;
`stress_full.py`, `stress_route.py`, `test_wv.py` = judge-like replay tests).

## Results so far
- 50efcfa6798c4e3a cand_r3_frozen_sync.py (r3 + barrier fix) = 1.747x [1.721, 1.773] (916f5b4e pre-fix: 1.739x).
- **b3dde664e8a7471f `_r4a_tune_lab.py` (TUNE_SL, extended configs) = 1.7915x [1.765, 1.818], 16/16.** Judge us: sliding
  d1 6.19, d16 9.40, d32 13.46 (was 16.44), v1 12.36, v16 16.92 (was 21.83), v32 26.45 (was 29.47 hyb).
  Winners: d1 n16, v1 n16/w16, d16 n6, v16 n6/w16, d32 n7, v32 n7. [sl-occ]: 30 co-resident clusters of 8 at 2 CTAs/SM,
  32 of 7, 39 of 6 -> B32 fits one wave with clusters of 7. n7 beat m3 (13_) and n6 (14_) on both B32 shapes.

- **a653b762ad924f83 `_r4b_tune_lab_wv.py` = 1.8142x [1.787, 1.841], 16/16 (TUNE).** SL-full: full d1 15.86 judge (K1 19.39),
  full v1 27.65 (hyb 30.23). **WV (wgmma) correct on the H200** (err 0.0019 vs the FP8-query reference); synchronous WV:
  fB1 s132 28.86 in-sweep (hyb 33.38, SL-full 31.07) -> used for full v1 in 21_; fB16 189 / fB32 365 vs h128 164 / 298
  (latency-bound: 2.4 us per 64-key tile iteration at B16 -> the per-tile page-table load in the issue path was the
  suspect -> r4/wv.cu now prefetches page-table entries two tiles ahead).

- **bc0a28ca049a43f0 `21_r4_frozen_a.py` (FROZEN) = 1.8175x [1.790, 1.845], 16/16 PASSED; content_hash MATCH** (dev/okc_hash.py).
  Judge us: sliding d1 6.60, d16 9.89, d32 13.63, v1 12.76, v16 17.16, v32 26.19; full d1 16.33 (SL-full n2/c132),
  v1 25.09 (WV s132 sync), d16 94.9, d32 186.5, v16 160.3, v32 297.7. (Superseded by 22_.)

- **4f8f533659094838 `22_r4_frozen_b.py` (FROZEN) = 1.8462x [1.818, 1.874], 16/16 PASSED, content_hash MATCH -> BEST, submit
  candidate.** Judge us: sliding d1 7.23, d16 9.64, d32 13.44, v1 10.56 (WV s33/d/f), v16 17.20, v32 25.54; full d1 17.86,
  v1 22.17 (WV s132/d), d16 95.3, d32 187.3, v16 161.4, v32 296.9.
- Open: SL decode push on d1 / full d1 looks worse on the judge (d1 6.62, 7.23 with /p vs 6.19-6.60 without; full d1
  18.50, 17.86 with n2/c132/p vs 15.86, 16.33 with n2/c132) although in-sweep /p was 0.3 us faster. `23_r4_frozen_c_unchecked.py`
  = 22_ with d1 -> n16 and full d1 -> n2/c132 (no push), byte-identical otherwise; local final_check ALL OK; NOT judge-checked.
  First thing on the H200: A/B 22_ vs 23_ on those two shapes (graph replay, cold L2, alternating).

- **FIX stage (12:16 UTC): `24_r4_frozen_d.py` = 23_ (no push on sliding d1 / full d1) + invf(theta 0) created in
  _init (review item 2). Dropping push on full d1 also removes review item 1 (n2/c132/p needs 1 CTA/SM at ctx
  101.4K-103.75K; without push smem = 8192*maxt + 2048 fits 2/SM up to maxt 13 = the whole guard). Judge records:
  full d1 no-push raw 19.92/20.26 us vs push 22.14/21.73 (but push came with the hoisted PT loads). Check
  1c880d5cd9734ffe = 1.8639x [1.836, 1.892], 16/16, hash MATCH -> best frozen / submit candidate. Push is NOT the d1
  culprit (full d1 21.49 raw without push vs 19.9/20.3 on the R4-2/R4-3 SL source; sliding d1 11.18 vs 10.2-10.3): the
  regression came with the SL source changes (R4-3 grouped merge loop, R4-4 hoisted PT loads). H200 A/B: SL d1 / full d1
  on the R4-2 SL source (src/../r4/sl_r4b.cu era) vs current; worth ~+1.5% if confirmed.**

## Files
| file | what | judge |
|---|---|---|
| `20_r4_sl_frozen.py` | = problems/attention_decode/cand_r4_frozen_sl.py: r2a_frozen + SL (r4 source) with the R4-1 sliding winners frozen; untuned sliding heuristics updated (decode n8/n6/n7 by batch, verify n16/n8/n6w16/n6/n7, SL verify up to batch 40) | not yet run (TUNE twin 1.7915x) |
| `_r4a_tune_lab.py` | the R4-1 lab file (TUNE_SL + LAB phases) | b3dde664 1.7915x |
| `21_r4_frozen_a.py` | = problems/attention_decode/cand_r4_frozen_a.py: R4-1/R4-2 winners frozen (r4/freeze_r4.py): sliding n16, n16/w16, n6, n6/w16, n6, n7; full d1 SL-full n2/c132; full v1 WV s132 (sync); full d16/d32/v16/v32 r2a | bc0a28ca049a43f0 **1.8175x** (MATCH) |
| `_r4c_tune_lab_wv2.py` | R4-4 lab: TUNE_SL (new SL: hoisted page-table loads, grouped merge loop, decode push merge /p) + LAB phases + LAB wv (variants 0 sync / 1 DEFER / 3 DEFER+FUSE, page-table prefetch; full B1/16/32 and sliding B1/16/32) | 5e8f950e9e854692 1.7986x (TUNE) |
| `22_r4_frozen_b.py` | = problems/attention_decode/cand_r4_frozen_b.py: R4-4 winners frozen: sliding d1 n16/p, v1 **WV s33/d/f**, d16 n6/p, v16 n6/w16, d32 n7/p, v32 n7; full d1 SL-full n2/c132/p, full v1 WV s132/d; full d16/d32 C1, v16/v32 h128 | 4f8f533659094838 **1.8462x** (MATCH) |
| `24_r4_frozen_d.py` | = problems/attention_decode/cand_r4_frozen_d.py: 23_ + invf(0) pre-created in _init (FIX stage) | 1c880d5cd9734ffe **1.8639x** (MATCH) |
| `23_r4_frozen_c_unchecked.py` | 22_ with sliding d1 = sl/n16 and full d1 = sl/n2/c132 (no push merge); everything else byte-identical | NOT checked (local final_check ALL OK) |
| `_r4d_h200_lab_nofence.py` | H200-session lab (not for the judge): TUNE_SL (incl. SL verify push configs, untested on a judge) + LAB phases + LAB wv with variants /d, /d/t, /d/f/t (bit 3 "/t" = K/V rows by TMA: per-row cp.async.bulk.tensor, box 1 x 128 B, SWIZZLE_128B, per-stage mbarrier; no per-tile cp.async fence) /d/nf (bit 2 = skip BOTH per-tile fence.proxy.async: DIAGNOSTIC, may be incorrect; see the err column) and **/d/b, /d/f/b (bit 4 = BATCH: issue STAGES tiles, cp.async.wait_group 0 + one fence, compute them with nothing in flight at the V^T fences; correct by construction, overlap only via the second CTA per SM)** | - |
| `_r4b_tune_lab_wv.py` | R4-2 lab: TUNE_SL incl. full B1 SL-full configs + B1 sliding ncl>1 + LAB phases + LAB wv (WGMMA prototype: self-check + graph timing vs h128 on full verify B1/16/32) | a653b762ad924f83 1.8142x |

## New kernels (local: 5070 Ti sm_120, all judge-like replay tests pass; racecheck 0 hazards; memcheck 0 errors)
- SL-full: SL on full layers (window 0, invf = 0 => exact identity rotation); config (ns, pad, warps, ncl): the request's
  tiles split over ncl clusters x ns CTAs; per-cluster partials -> workspace -> `sl_merge` (PDL; griddepcontrol.wait
  before any workspace load, SASS checked). E.g. (4, 0, 8, 66) = 264 CTAs x 10 tiles for B1 80K.
- WV: 2 consumer warpgroups (kv heads) x M=64 (8 tokens x 8 heads), 64-key tiles, 4-stage cp.async ring with
  128B-swizzled 128-byte K/V rows; QK wgmma m64n64k32 e4m3 (SS), P f16 in registers, V -> f16 V^T per tile,
  PV wgmma m64n64k16 (RS); `wv_merge` (PDL). WV_EMU build = same layouts with mma.sync (validated locally); only
  the wgmma descriptors/instructions are H200-only.

- WV variants (config ("wv", (nsplit, variant))): bit 0 DEFER (V^T double-buffered, PV of tile k in flight until tile
  k+1's single wait), bit 1 FUSE (no pre-kernel: q norm(+RoPE)/E4M3 into the Q tile; the CTA owning a new token's tile
  norms/ropes/quantizes it, stores it at cache_loc and patches the landed smem tile). Sliding windows supported (keys
  from token 0's window start; per-row [lo_j, seq+j] masks). Page-table entries prefetched two tiles ahead.
- SL decode push merge (5th config element, "/p"): merged rows st.async'ed into the owner CTA's staging (mbarrier
  complete_tx) instead of cluster barrier + DSMEM pull.
- SL: page-table loads of a warp's first 3 tiles hoisted before any cp.async; SL merge loop grouped by 4 ranks.

- **5e8f950e9e854692 `_r4c_tune_lab_wv2.py` (lab) = 1.7986x (TUNE).** SL decode push wins in-sweep on all decode shapes
  (d1 -0.3, d16 -0.45, d32 -0.35, full d1 -0.3 us); WV: fB1 s132/d 26.0 (hyb 33.9, SL-full 30.9), sliding B1 s33/d/f
  13.9 (SL 15.9-16.1) win; fB16 175 / fB32 337 (h128 163 / 298), sliding B16 30.8 / B32 45.2 (SL 20.7 / 29.3) lose:
  ~2.2 us per 64-key iteration even with page-table prefetch + DEFER.

## Why WV is slow on long splits (hypothesis for the H200 session)
Every iteration does cp.async.wait_group(STAGES-2) -> fence.proxy.async.shared::cta -> __syncthreads. The fence
compiles to MEMBAR.ALL.CTA + FENCE.VIEW.ASYNC.S; if MEMBAR.ALL.CTA waits for the thread's still-in-flight cp.async
(tiles k+1, k+2), the 4-stage ring degenerates to one DRAM round trip per tile (~2 us = what we see). The V^T
conversion's fence (generic st.shared -> wgmma) runs every tile too, so BOTH fences matter. Test: run
`_r4d_h200_lab_nofence.py` (variants /nf): if /nf is ~3x faster on fB16/fB32 the fence is the culprit; its self-check
err tells whether the data is still correct without it (formally the cp.async (generic proxy) -> wgmma (async proxy)
handoff needs the fence). Fixes that keep the fence semantics: (a) per-row TMA (cp.async.bulk.tensor 2D box {128 B, 1
row}, SWIZZLE_128B tensor map over the [rows][128] cache: async proxy writes, mbarrier complete_tx, no proxy fence;
128 TMA ops per 64-key tile), (b) a producer warp that issues stage s, waits for exactly that stage (wait_group 0 on
its own copies only after issuing nothing newer), fences, arrives on the stage's mbarrier (FA3's paged-KV pattern),
(c) ncu stall reasons to confirm before rewriting. Note: any fix must also keep LDGSTS out of flight in the threads
that fence the V^T writes (e.g. consumers that never issue cp.async: producer warp or TMA loads).

Local (5070 Ti, WV_EMU) for the H200 lab: /t passes all 60 test_wv cases (real TMA on sm_120) and racecheck/memcheck/
synccheck, but is ~3x SLOWER than cp.async locally (fB16 1844 vs 622 emu-us: 128 TMA row ops per 64-key tile from one
warp look TMA-issue-bound), while /nf changes nothing locally (601 vs 622) -> on the H200 expect /t to lose too; /nf
is the decisive diagnostic for the fence hypothesis. Back-of-envelope for the hypothesis: in the ring, the fence of
iteration k waits for tile k+2, issued one iteration earlier -> period ~= one DRAM latency (~2 us) = the measured 2.2
us per iteration. BATCH (/b) should then cost ~L + 4 C per 4 tiles (~0.9 us per tile at L 2 us, C 0.4 us) -> fB16
~70-90 us kernel, i.e. a win over h128 (147 main); if /b is not faster, the hypothesis is wrong (ncu next).
Local emu: /b passes all test_wv cases (16 batch cases), timings equal to /d (the emulation is compute-bound).

## What to run on the H200 and what decides
0. A/B 22_ (submit candidate) vs 23_ on sliding d1 and full d1 (push merge vs pull): e.g.
   `python problems/attention_decode/harness_ad.py 22_r4_frozen_b.py --set "batch 1, ctx 80000, heads tp8, layer full,
   page 1, dist coherent" --time --base 23_r4_frozen_c_unchecked.py` (and the sliding d1 shape); the judge saw full d1
   15.9-16.3 us without push vs 17.9-18.5 with it.
1. WV is verified correct on the H200 (R4-2 self-check err 0.0019; R4-3 judge passed with WV on full v1).
   `python src/test_wv.py <file built with --wv>` re-checks all variants (full + sliding, 35 cases).
2. R4-4 (`_r4c_tune_lab_wv2.py`) LAB wv lines decide whether WV (DEFER/FUSE, PT prefetch) beats h128 on full v16/v32
   and SL on sliding verify. If WV still loses on FV16/FV32: ncu the WV kernel (stall reasons: barrier vs
   wgmma wait vs long scoreboard); next steps in order: (a) per-warpgroup pipelines (named barriers instead of the
   CTA-wide __syncthreads per tile), (b) a producer warp with mbarrier-tracked stages (FA3 style) so consumers never
   issue loads, (c) QK of tile k+1 issued before softmax k (second S buffer, needs 1 CTA/SM with 3 warpgroups).
3. SL decode: compare /p vs pull in R4-4's [tune-sl] lines; LAB slprof shows the merge phases (cbar1/merge/store).
4. Freeze: `python src/freeze_r4.py <out.py> <R4-4 log> --sl-maxb "1:1 << 30,8:40"` (picks SL and WV winners per
   shape with >2% gain), then `src/final_check.sh <out.py>` locally before any check.

## Provenance (sha256, 2026-10-24 12:00 UTC; checked files verified with dev/okc_hash.py: 21_ bc0a28ca MATCH, 22_ 4f8f5336 MATCH, _r4a b3dde664 MATCH, _r4b a653b762 MATCH, _r4c 5e8f950e MATCH; src/ = latest r4 sources (the frozen files embed their own))
```
2875b551d1ab8d4195d7ce1c4f2c84d153ef9fa8c5b4dbe728093dc9681b8d50  20_r4_sl_frozen.py
805c403d0fb109a456672c5bbfb9359dba5c7e7037536e20bb618d1ce919a43a  21_r4_frozen_a.py
c4824ba25a19f3558a9ce8a3369df4477b93a25f71932d696e4b3e8ecccdf896  22_r4_frozen_b.py
33617ea226fdaffb556e6aa69a295e69912329b145c6fb2e8804fec6dfda74ed  23_r4_frozen_c_unchecked.py
873a1ab4109f9cdf597ea0156bb5d62dcbbc5f0d818379387f1a0b788969954e  _r4a_tune_lab.py
61bc1bf1166db3a0e1f15484d13a843d0284a848ebdc9e2b65284ad91ddb8598  _r4b_tune_lab_wv.py
fee596c52ba1a8a4d73a58cdb375478d1322f81f47432c05a0ce44e3ec1888a1  _r4c_tune_lab_wv2.py
e9c0ab83593bbc1f41725a15112cb09faeb31923ad83671f04291d3ed41864bd  _r4d_h200_lab_nofence.py
bffa7f3b6cab20326a525636768de20820c17f49f8a32ce66908e5768cc4e45e  src/build.py
fea8e417ed46ba2e3e7d7811e649155a7915d9dde64c4bfc924fa0e43171d2b9  src/cand_r4_frozen_b.4f8f533659094838.log
873a1ab4109f9cdf597ea0156bb5d62dcbbc5f0d818379387f1a0b788969954e  src/cand_r4_lab.b3dde664.py
660782e02be2388028acfeff7bf41ea2601f3d47e85ec27872c261690423fac3  src/cand_r4_lab.b3dde664e8a7471f.log
68b62bc2a9e2f99c0a2dbc214b633101cadbaafa5ad6b932567f05216ff9e46f  src/cand_r4b_lab.a653b762ad924f83.log
61bc1bf1166db3a0e1f15484d13a843d0284a848ebdc9e2b65284ad91ddb8598  src/cand_r4b_lab.py
cfbf8e257d8415a52e69889fcb8c356d639e37249846043529827d3724e0c8ff  src/cand_r4c_lab.5e8f950e9e854692.log
88e683adeebcc9d4bb0d20567af23aaa622f8bd31e3a49a19b73ffbca5907ce7  src/final_check.sh
3b24a7607482ab175c3e01a8e520a4febc00cac632796a089b34bcdf21ab5e51  src/freeze_r3.py
517921639d92429627dd44d56cb468c7443c2ec714262b8814ee3e57c087eda2  src/freeze_r4.py
a7aa1b79681dd984e5fac644e120b48959cb27203ade6d2d6ba993240e67283c  src/inst.cu
4e7e0c581044b195e31c6e352f84c2e94a5b129e3e78c322ec697074f3341b45  src/sl.cu
a16f2badea4cd43eab710d8f725b0b29ab9cabfa90799061bd7d1e31f9f03866  src/sl_host.cu
26aa7eb44564966f3dccdee9f20bc0e9e2658217072e311826aa58adb9bfcfe8  src/sl_host_r4c.cu
f0d72e5e79fe68323233ccad605be165409ffcd0b0f2f7af1645572baddd9229  src/sl_r4a.cu
7f26595752f4bcf8ffad6068a54fb1b35c8ddddfd4c167f5adb6d48ec55217f2  src/sl_r4b.cu
abfcc6a0a6f430f64c7daa4de0182a2a3d02a1e90d54295e435dbcd3ee9f2b77  src/sl_r4c.cu
81700fe344d34e1eca829a1a7efc1d6d3e9eb0351c4c5040821027a9ca189cf0  src/sl_r4d.cu
d80f5a0c80946d2df63d3a3a55c35b2148da42bce93813d03e8188f3553f568b  src/stress_full.py
68e7a0db622331d9a17fb3b91adc779220e869f7ba2e0147b8753f7acb9698be  src/stress_push.py
aa6075a57d3747533eef87733d70c37230f8a1d313bf5c705dc97a4dad155db1  src/stress_route.py
3db4cac8ea30cb9e661983502341057d4301300e9323287b47f31edefcdf5d77  src/test_wv.py
ca41b6b894b68f6d040709a19893faaa98e856e6ff6445655e617d622a94734b  src/wv.cu
481986842d6160b774c8ba34e996fc0bb88c490e9b8858506adf3c118ebbad34  src/wv_r4c.cu
f01862ba19f64a03f52cc7aef71dc423e97c86a49839bcfb2a4d3deeefdb3efe  src/wv_r4e.cu
931b2135a15286b7ff5bc978c82689b86f2e7fcf4dffc0ec8351bbb2631a8ce2  src/wv_r4f.cu
f267a76ddb2dc822b19112db24375224e6f1040e2c072f24cc4a04dc2e8db027  src/wv_v1.cu
13dc76d68ef75f0c99647fc84fad99076e6f904e80ead488b301708e1e8a5ea5  src/wv_v2.cu
367415ddefcc33c027d4fa8b7e5efbd207120cbee1c5f1f3da9c5c1ad5683bdb  src/wv_v3.cu
22d7ba3f6804a1a69343089cee6684fa55e1bc72acf89bee33d9794245e43c08  src/wv_v4.cu
```

## H200 plan refresh (2026-10-24 ~14:20 UTC, plan `next`, h200/PLAN_NEXT.md)
Board file = `24_r4_frozen_d.py` (h200/BOARD.json). Next-session items: `attention.nx.nearby.board` (anchors full d1 / full v1
+ 8 nearby + 10 routing-edge shapes), `attention.nx.lab.wv_fence` (= "What to run" item 2 / the /nf /b /t diagnostic),
`attention.nx.duel_r4a_vs_board_d1` (21_ vs 24_ on shapes 0,1 = item 0's "R4-2 SL source vs current" A/B; 23_ vs 22_
is answered by 24_'s check), `attention.nx.ncu.board_multi` (indices 0,5,7,10,11), `attention.nx.ncu.wv_force_v16`.
Derived lab files (never submit):
```
e921a631f0d01ebe630260a8281e9eaad2744f3e7d3330f9f6657d5049069a3a  _r4d_wv_only_lab.py      (_r4d_h200_lab_nofence.py, TUNE_SL=False, LAB_SL=False -> import runs LAB wv only)
ff0586bf4d8afc58ea44e9d0f458de37837cc16e460f2e57042fdd44b868f68e  _r4d_force_wv16_lab.py   (labs off, FORCE=("wv", (16, 1)) on every shape -> ncu of wv_kernel at index 9)
```
