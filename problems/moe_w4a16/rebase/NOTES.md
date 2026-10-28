# MoE rebase notes

## REVIEW GUIDE (candidate `cand_vj_hard5.py`, not frozen)

The file under test is `rebase/cand_vj_hard5.py`. Do not edit `cand_vj_base.py`. Do not `okc submit` until the macro gates and one exact check pass. `cand_vj_hard3.py` is no longer the submit candidate. Its record stays below.

Yannic 06:48 UTC 2026-10-28: read-only consumer sites call `NP_READ_PROXY_FENCE`, the verbatim macro from `dev/kb/infra.md` §DECISION. Judge CUDA 13.0 emits nothing. nvcc 13.4 lowers that PTX to no instruction on sm_90a (MEASURED, Fence lowering). A generic write into the stage keeps `fence.proxy.async.shared::cta`. K6 stays.

CUDA versus decode `cand_vj_np1b.py` `MOE_CUDA_SRC`: the macro, and the six former `NP_WAR_FENCE` calls. Host: extension suffix `h5` (the load_inline name occurs once), `okc_set_coop(1)`, four `load_inline` modules with `max_workers=4`. `MID_MAX_M` stays 16. No FP32 weight cache. No M=16 routing.

Stage means the TMA weight slot between the full wait and the empty arrive or refill. Stores of partials go to `S.red`, which is not the stage.

| site | generic access to the stage | decision |
|---|---|---|
| skinny ring, first copy | uint4/uint2 loads, `mma.sync`, store `S.red` | READ-ONLY. `NP_READ_PROXY_FENCE`, then `CTA_SYNC`, then thread 0 `ring_issue` |
| skinny ring, second copy (`!OKC_NOLOAD`) | same loads, same `S.red` store | READ-ONLY. macro, then `CTA_SYNC`, then `ring_issue_all` |
| fat unit, after `fat_compute` / `fat_compute_wg` | both LDS codes and scales. The wg path wgmmas X. The mma path LDS-loads X. No store into the weight slot | READ-ONLY. macro, then `CTA_SYNC`, then `fat_issue` |
| fat nat path, just before that compute | `cp.async` stores into the x stage, then wgmma | WRITE. Full fence stays |
| WSB | uint4 loads, `mma.sync`, store `S.red` | READ-ONLY of the slot. macro, then `CTA_SYNC`, then thread 0 `ws_issue` |
| non-WSB empty arrive | uint4 loads, `mma.sync`. The `S.red` store is after the arrive | READ-ONLY. macro, `syncwarp`, lane 0 `mbar_arrive1` |
| WGS weight ring | uint4/uint2 loads of codes and scales. X is a separate wgmma pipeline | READ-ONLY. one macro on the last load group, `syncwarp`, lane 0 empty arrive of `BW_E` |
| skinny prologue and fat prologue, thread 0, before the first TMA issue | earlier generic accesses of this smem, then an async write | Producer handoff. Full fence stays |
| fat drain after `cp_wait<0>` | not a weight-ring consumer release | Full fence stays |
| `early_issue` and FAST1 | the issuing thread, before TMA issue | Full fence stays |
| K6 `NP_GLOBAL_PROXY_FENCE` | global stores, or the TMA issuer after its acquire | Writer-side global. Stays at the issuer, the xA gather, `wgs_flush` xB, and the split-unit finisher |

Also kept: K1 non-aligned `WS_JOIN`, K7 `nj == 0` in `wgs_range`, cooperative launch with a checked result.

SASS, local nvcc 13.4 sm_90a, `moe_fused<false>` only (M<64). `mbar_arrive1` already has `: "memory"` in base (line 945) and hard5 (line 1010). LDS counts match base, the judge-equivalent empty asm, and the 13.4 read-fence build: TINY 80+37×LDS.128+22×LDS.64, WGS 320+131×LDS.64+130×LDS.128. 0 spills. No C7513. WGS depbars match (256× `gsb0, 0x1`, 16× `0x0`). The 13.4 fence versus the empty asm is +32 NOP on WGS and the same opcode mix on TINY. Post-arrive LDS offsets match base, so base is not sinking a stage load that hard5 pulls back up. TINY weight `LDS.128` (example base PC `6dc0`, `[R13+0x9100]`) feeds `HMMA` and then `BAR.SYNC` (PC `8e20`) before any arrive. The WGS window (base PC `97e0` `LDS.128 [R15+UR4+0x800]`, HGMMA, `DEPBAR 0x1`, arrive PC `9b60` `[R38+0x458]`, then `LDS.64 +0x2200` / `LDS.128 +0x1000`) is the same shape in hard5. Versus base, the empty-asm hard5 cubin is still larger: TINY +96 instructions (WARPSYNC.COLLECTIVE +8, BAR.SYNC +2, IMAD.MOV +20, SHFL +6, not LDS) and WGS +208, including 20 `FENCE.VIEW.ASYNC.G` from K6. That is the np1b set, not a stage reload.

Gates, job `0271-grok-h5-macro` (2026-10-28 07:12–07:14 UTC, rc 0, 1m45s). Soak `SOAK_ALL_OK` including M=385 last row zero. `gate_m385` `GATE_OK`. Synccheck `SYNC_CLEAN`, ERROR SUMMARY 0. Block A/B vs base, 5 blocks, 24 reps: **REAL LOSS** geomean B/A 1.0115 [1.0102, 1.0128], A/A ±0.15% (geo 1.0007). bs1 1.0274, bs8 1.0292, bs16 1.0076, bs32 1.0055, bs256 1.0058 are REAL LOSS. bs128 0.9940 is a REAL WIN. JSON: `rebase/ab_hard5/h5macro_vs_base.json`. Not frozen. No exact check. The read-only macro did not bring this file to noise versus base. md5 of the measured file: `b5569bc70a0da5ef1d3fef82457d7996`.

## REVIEW GUIDE (record: `cand_vj_hard3.py`, not the submit file)


The file for the next review is `rebase/cand_vj_hard3.py` md5 `f85f44d2770cd576e65f599e93fe8400`. Do not edit it. Do not `okc submit`. `cand_vj_hard2.py` stays frozen too; Astra's three findings are fixed here, not by editing those bytes.

Check `56a1e76b67d94cb3`, finished 2026-10-28 02:28 UTC, **pass 2.2961× [2.262, 2.331]**, score_us 5857.16, baseline_us 13448.5, prepare_s **168.727**, copies 1. Content hash `7d6dcbc020fe94f5c7451b177613d73bedc39366d2484e90584009274de9a57b`. Node `n-3kdi624vo6hk5b4lbbknktvdw7`, driver 580.159.03. Versus base `8d31dd9e37164978` at 2.3283× this is **−1.38%**, inside the 2% judge band (NEUTRAL). Versus hard2 2.2984× it is −0.10%. Versus published vjeux 2.3245× it is −1.22%. The dev-box A/B is the loss test, and it is a REAL LOSS (below).

| bs | load | hard3 µs | hard2 µs | base µs | baseline µs | hard3 speedup |
|---|---|---:|---:|---:|---:|---:|
| 1 | decode 1 | 26.17 | 26.233 | 24.814 | 78.96 | 3.017 |
| 8 | verify 1 | 69.40 | 65.473 | 67.631 | 150.06 | 2.162 |
| 16 | decode 16 | 96.22 | 98.783 | 94.257 | 188.38 | 1.958 |
| 32 | decode 32 | 128.12 | 127.831 | 131.266 | 205.68 | 1.605 |
| 128 | verify 16 | 184.24 | 183.930 | 180.530 | 469.31 | 2.547 |
| 256 | verify 32 | 218.07 | 217.199 | 218.515 | 611.66 | 2.805 |

H200 `0185` (rc 0): synccheck ERROR SUMMARY 0. `soak_change` SOAK_ALL_OK, M=385 last row zero after a different call. Known block-0 bitwise class on bs 1/8/16 only, counters clean. Stacked A/B `0185`: **REAL LOSS** geomean 1.0104 [1.0084, 1.0124], A/A ±0.31%. Losses on bs1 1.0220, bs8 1.0238, bs16 1.0084, bs32 1.0060, bs256 1.0034. bs128 NOISE. JSON: `rebase/ab_hard3/hard3.json`.

Later labs are not this file. `0194` routes M=16 to WGS on the dev box (`cand_vj_h_m16b.py`, same binaries): bs16 REAL WIN 0.9767, no per-shape REAL LOSS. That routing plus a parallel compile is `cand_vj_hard4.py` md5 `7deafd58e682937d61cd27df1128295d`, check `1a097aaf87834835` **2.2856×**, and it is **not frozen**: judge bs16 speedup fell to 1.845× from hard3's 1.958×. `0196` moved the WSB fence earlier and measured NOISE, so the fence stays at the hard3 site. `0193` adds the 4-slot WGS ring and loses at bs32 (1.0146). Details are in `HANDOFF.md`. Reviews re-verify Astra's three fixes on these hard3 bytes.

What this file is, versus the unmodified base:

1. Lines 2–14. Header. Names K1, the four TMA-refill fences, the global proxy fence, and `nj == 0`. License text follows.
2. Line 506. K1. `WS_JOIN` is non-aligned `barrier.sync 2, NTL`. Credit `problems/decode_layer/rebase/make_h1.py`.
3. Lines 1247, 1549, 2147, 2352. Four `FENCE_PROXY()` sites, each immediately before a TMA refill. The two empty-arrive fences from hard2 are absent.
4. Line 2770. `FENCE_PROXY_GLOBAL()` is `fence.proxy.async.global`. Call sites: line 2870 (gather, before `xready`), line 2932 (kind-1 epilogue, before `doneAs`), line 2811 (TMA issuer, after the acquire, before `cp.async.bulk`). This is not the shared-memory fence.
5. Lines 3157, 3172, 3197. `nj <= 0` returns 0 from `wgs_stage_at` before any `S.jC` read. `nj == 0` writes zero stage ranges and returns before `wgs_prefix`. `wgs_cta_of` returns 0 when `tot == 0`. The joins and the grid barrier are outside these functions.
6. Line 4187. `load_inline` name `okc_moe_w4a16_v216h3_`.

Not in this file: cooperative launch, the FP32 `fb_w13` / `fb_w2` / `fb_norm` cache, nearby-guard fallback. `DIAG` stays false.

Per-hunk cost, each versus base, 5 blocks, job `0154` then `0179`. Required rows stay.

| hunk | geomean B/A | verdict |
|---|---:|---|
| k1 | 1.0057 | REAL LOSS. Required |
| four TMA fences | 1.0074 | REAL LOSS. Required. All six fences were 1.0077, so the two empty-arrive sites stay out |
| gfence | 1.0029 | overall NOISE, bs256 1.0066 REAL LOSS. Required |
| nj0 | 1.0016 | NOISE on every scored shape. Required. Gate `0179` `GATE_OK` |
| coop | 1.0020 | dropped. bs256 REAL LOSS, not required |
| guards | 1.0021 | dropped. Per-shape losses, and the FP32 cache violates TASK.md |

`0163` exited 0 without running Python. It is not evidence.

## Earlier status (hard2 review bytes)

Status at 2026-10-28 01:38 UTC: Astra's correctness review #2 of `cand_vj_hard2.py` is a BLOCKER on those bytes. The file reviewers had is still `rebase/cand_vj_hard2.py` md5 `4fdf3674fbad4ac4ddcbd160d08cc110`. Do not `okc submit`. Do not edit that file or `cand_vj_base.py`. `cand_vj_hard.py` is not the review file. Report: `dev/research/REVIEW_moe_hard2_correctness_astra_2026-10-28.md`.

hard3, a new file, must add `fence.proxy.async.global` on the WGS xA/xB publication (writers before the release, TMA issuer after the acquire), must treat `nj == 0` as zero stage ranges before any `S.jC` read while keeping the joins and the grid barrier, and must not store dequantized FP32 weights across calls. Lab hunks, not review files: `cand_vj_h_gfence.py` md5 `bc52fceefe03b7a8182f3bee3487dc09`, `cand_vj_h_nj0.py` md5 `fed75937368367ef10612686b196962d`. The M=385 regression input is `rebase/gate_m385.py`.

Job `0154` (01:44:58 UTC, rc 0): k1 REAL LOSS 1.0057, all-six fences REAL LOSS 1.0077, four TMA fences REAL LOSS 1.0074, coop overall NOISE with a bs256 REAL LOSS, guards overall NOISE with bs1 and bs32 REAL LOSS. hard3 keeps K1 and the four TMA fences, plus the two Astra hunks, and drops coop, the empty-arrive fences, and the FP32 guards. `cand_vj_hard3.py` md5 `f85f44d2770cd576e65f599e93fe8400` is written. Job `0179` (02:13 UTC, rc 0) passed the M=385 gate and the changing-input soak on the nj0 hunk, and measured gfence as overall NOISE 1.0029 with a bs256 REAL LOSS 1.0066, and nj0 as NOISE 1.0016 on every scored shape. The global fence stays. The stacked file was measured after this paragraph was first written: see the hard3 guide at the top. The numbered review guide below is still the guide for the hashed hard2 bytes.

Job `0115-ab-moe-h2` (2026-10-28 01:01:30 UTC): **REAL LOSS**, geomean B/A 1.0112 [1.0096, 1.0128], A/A ±0.29%. Losses on bs1 (1.0326), bs8 (1.0245), bs16 (1.0068), bs256 (1.0057). bs32 and bs128 are NOISE. This reopens the freeze only to remove avoidable cost. Non-aligned `WS_JOIN` and the consumer proxy fences stay even if they cost time. The numbered review guide below is still the guide for the hashed bytes.

## REVIEW GUIDE (frozen `cand_vj_hard2.py`)

Provenance: https://github.com/vjeux/okc-2026 commit `3fa2f6b8c529a1107581dda54cfbb0b818223437`, file `muse_moe_w4a16.py` (v216x). Apache-2.0. Copyright line and LICENSE text are at the top of the file. Unmodified tree: `h200/vjeux_cmp/vjeux/`. `DIAG`, `DIAG_VARIANTS`, and `DIAG_BW` stay false (line 4178).

Check `37b6ba05f30f4ce0`, finished 2026-10-28 00:19 UTC, **pass 2.2984× [2.264, 2.333]**, score_us 5851.36, baseline_us 13448.5, prepare_s **164.155**, copies 1, prepare_pad 2792448. Content hash `a37b4e7cf133a6f644046c91e3a76467834573a0db955a8e90f236fa12a812b0`. Node `n-3kdi624vo6hk5b4lbbknktvdw7`, driver 580.159.03, clocks.sm 1980. Versus the base reproduction `8d31dd9e37164978` at 2.3283× this is **−1.29%**, inside the 2% noise band, so NEUTRAL. Versus published vjeux 2.3245× it is −1.13%, also inside 2%. Above our board row 1.930×. `fallback_ms=none`. Every nearby guard passed (rel L2 about 2.51e-3 to 2.65e-3). Occupancy coop=1, one block per SM, on wgs/tiny/tiny2/mid.

Judge medians (`median_ns` / `baseline_ns` / official speedup), same fields as the base table below:

| bs | load | hard2 µs | base µs | baseline µs | hard2 speedup |
|---|---|---:|---:|---:|---:|
| 1 | decode 1 | 26.233 | 24.814 | 79.632 | 3.036 |
| 8 | verify 1 | 65.473 | 67.631 | 142.560 | 2.177 |
| 16 | decode 16 | 98.783 | 94.257 | 192.528 | 1.949 |
| 32 | decode 32 | 127.831 | 131.266 | 205.296 | 1.606 |
| 128 | verify 16 | 183.930 | 180.530 | 467.360 | 2.541 |
| 256 | verify 32 | 217.199 | 218.515 | 609.008 | 2.804 |

H200 gates on this exact file: synccheck `0048-moe-h2-sync` ERROR SUMMARY 0 (rc 0, 2m52s, cold prepare_s 168.635); soak `0049-moe-h2-soak` rc 0, the known block-0 bitwise class on bs 1/8/16 only, counters clean. The magnitude soak was run on `cand_vj_hard.py` (`0025`, max rel L2 5.71e-5), which has the same epilogue.

Numbered hunks in `cand_vj_hard2.py` (line numbers are this file):

1. Lines 2–14. Header. License text follows. Names the K1 change and the `v216xk1` extension tag.
2. Lines 499–501. `FENCE_PROXY()` is `fence.proxy.async.shared::cta` on sm_90+, empty otherwise.
3. Line 509. K1, from Opus `problems/decode_layer/rebase/make_h1.py` lines 44–47. `WS_JOIN` is non-aligned `barrier.sync 2, NTL`. `bar.sync` is `barrier.sync.aligned` and this barrier is reached from two PCs (compute warps in the main body, the helper warp in `ws_helper` / the WGS producers). Decode jobs 0003 (11,136 errors) vs 0004 (0) are the same fix. Call sites: 2428, 2501, 2749, 2784, 3442, 3469, 3488.
4. Lines 1250 and 1552. Skinny ring: every consumer lane fences, then the existing `CTA_SYNC`, then thread 0's TMA refill.
5. Line 2150. Fat path: fence immediately before the `CTA_SYNC` that publishes the slot consumed.
6. Lines 2355 and 2363. WSB slot release: fence, `CTA_SYNC`, thread 0 refills. Non-WSB: fence, `__syncwarp`, lane 0 arrives on `S.wse`.
7. Line 3034. WGS weight empty: after the last generic LDS, every lane fences, the warp `__syncwarp`s, lane 0 arrives on `BW_E`. The x-ring arrive on `BX_E` is not fenced.
8. Lines 3750–3771. Both templates launch through `cudaLaunchKernelEx` with `cudaLaunchAttributeCooperative`. PDL, still off, is a second attribute. No `cudaGetLastError` on the success path.
9. Lines 3782–3790 and the declaration at 4150. `okc_occ()` packs occupancy, the SM count, and the cooperative-launch flag. Exported at 4207.
10. Line 4204. `load_inline` name `okc_moe_w4a16_v216xk1_{tag}_sm{arch}`.
11. Lines 4414 and 4547. Prepare calls `_require_occupancy` then `_nearby_guards` before the `prepare_s` print. Scored M in {1, 8, 16, 32, 128, 256}, including 128-skewed, raises. Other failing M go into `fallback_ms`. `kernel_fn` (4628) uses `_fallback_dense` only for those M.

Left aligned on purpose, one PC per arrival: `CTA_SYNC` (`bar.sync 1, NT`, compute threads only), barrier 7 in `wgs_xproducer` (`bar.sync` paired with consumer `bar.arrive`), and the 128-wide warpgroup `bar.sync`. The attention page-index `bar.sync 2, NP` site is not in this file.

What to check:

- The fence sits on every lane that did a generic shared load, and the TMA refill or empty arrive happens after a warp or CTA sync of those lanes.
- `WS_JOIN` is the non-aligned form at every expansion. A return to `bar.sync 2` brings back the 11744-error synccheck failure from job 0027.
- Cooperative launch matches the in-grid spin on `p.ctr` (grid = SM count, `__launch_bounds__(NTL, 1)`). Occupancy below one block per SM, or a device that cannot launch cooperatively, raises in prepare.
- Fallback must not engage for a scored M.
- `DIAG` is false. No `setmaxnreg`, no lower precision, no cache across calls.
- Regenerating: start from `cand_vj_hard.py` (md5 `d7233cb3dd6757b52feb7f07cb1b0555`) and apply only the K1 macro, the header lines that name it, and the `v216xk1` load_inline name. `python -m py_compile`. The frozen md5 is `4fdf3674fbad4ac4ddcbd160d08cc110`.

The section "Review guide (pre-freeze...)" further down describes `cand_vj_hard.py` and is history. Review `cand_vj_hard2.py`.

## Scores so far

| file | md5 | check | result |
|---|---|---|---|
| `rebase/cand_vj_base.py` | `2143fae2660f8e11e967b66b2cff6fdf` | `8d31dd9e37164978` | **pass, 2.3283× [2.293, 2.364]**, score 5776.10 µs, H200, prepare_s **165.658**. Launched 2026-10-27 23:13:56 UTC. Content hash `4016177f…e6397a` |
| `rebase/cand_vj_hard.py` | `d7233cb3dd6757b52feb7f07cb1b0555` | none | rejected as the check file. Aligned `WS_JOIN`. See synccheck `0027` |
| `rebase/cand_vj_hard2.py` | `4fdf3674fbad4ac4ddcbd160d08cc110` | `37b6ba05f30f4ce0` | **FROZEN. pass, 2.2984× [2.264, 2.333]**, score 5851.36 µs, prepare_s **164.155**. −1.29% vs 2.3283× (inside 2%). Finished 2026-10-28 00:19 UTC |

Comparisons, same problem, different checks: vjeux public judge `13b0d9a4a61f4035` **2.3245×**; our board `9578a411f18646a5` **1.930×**; r20 `8bac3aa1cd0a4af0` **1.9754×**. The base file is **+0.16%** vs the published vjeux number, inside the 2% MoE noise band (`dev/kb/infra.md`). It is about **+21%** vs our board row. That is the unmodified kernel plus an attribution header and a `prepare_s` print.

Judge per-shape medians (`median_ns` / `baseline_ns` / official speedup). One kernel per call (`moe_fused<false>` below M=64, `<true>` at M≥64):

| bs | load | our µs | baseline µs | speedup |
|---|---|---|---|---|
| 1 | decode 1 | 24.814 | 77.264 | 3.114 |
| 8 | verify 1 | 67.631 | 149.328 | 2.208 |
| 16 | decode 16 | 94.257 | 187.600 | 1.990 |
| 32 | decode 32 | 131.266 | 212.336 | 1.618 |
| 128 | verify 16 | 180.530 | 462.544 | 2.562 |
| 256 | verify 32 | 218.515 | 613.840 | 2.809 |

Correctness cases on that check, all pass, rel L2 about 2.51e-3 to 2.55e-3 (worst row ≤ 2.78e-3): bs 4, 33, 257, 128 skewed, and bs 1 again. Tolerance is 1.5e-2, row bound 5× that.

H200 paired times in `h200/vjeux_cmp/RESULTS.md` are a different machine (vjeux bs1 22.62, bs8 49.95, bs16 106.48, bs32 140.18, bs128 193.42, bs256 196.02 µs). Do not subtract those from the judge medians.

## Review guide (pre-freeze, for the efficiency reviewer and two correctness reviewers)

Provenance: https://github.com/vjeux/okc-2026 commit `3fa2f6b8c529a1107581dda54cfbb0b818223437`, file `muse_moe_w4a16.py` (v216x). Apache-2.0. The copyright line and the full LICENSE text are at the top of both rebase files. Unmodified copy plus LICENSE and ATTRIBUTION.md: `h200/vjeux_cmp/vjeux/`. `DIAG`, `DIAG_VARIANTS`, and `DIAG_BW` stay false (`cand_vj_hard.py:4171`).

`cand_vj_base.py` changes only the header, the license comment, and one `prepare_s` print. Its judge check is the row above. Do not edit that file: the uploaded hash is the reproduction.

`cand_vj_hard.py` is that file plus the hunks below. Scored arithmetic (dequant, MMA, epilogue, combine) is untouched. No extra was adopted. r19 mkw and r20 wsk stay out until a paired in-prepare A/B prints a ratio ≤ 0.97 with numerics passing. H200 already has vjeux faster than r20 at bs256 (196 vs 240 µs), so do not assume wsk wins.

Numbered hunks in `cand_vj_hard.py` (md5 `d7233cb3dd6757b52feb7f07cb1b0555`):

1. Lines 2–8. Header states the hardening. License text follows.
2. Lines 495–497. `FENCE_PROXY()` is `fence.proxy.async.shared::cta` on sm_90+, empty otherwise.
3. Lines 1243 and 1545. Skinny ring: every consumer lane fences, then the existing `CTA_SYNC`, then thread 0's TMA refill (`cp.async.bulk`).
4. Line 2143. Fat path: same fence immediately before the `CTA_SYNC` that publishes "slot consumed", then `fat_issue`.
5. Lines 2348 and 2356. WS/WSB slot release. Scored tiny builds take the WSB side (2348): fence, `CTA_SYNC`, thread 0 refills. The non-WSB side (2356) fences, `__syncwarp`s, then lane 0 arrives on `S.wse`.
6. Line 3027. WGS weight empty barrier. After the last generic LDS of the stage, every lane fences, the warp `__syncwarp`s, lane 0 arrives on `BW_E`. The x-ring arrive on `BX_E` (wgmma / async proxy, around 3051 and 3067) is not fenced.
7. Lines 3743–3772. Both templates launch through `cudaLaunchKernelEx` with `cudaLaunchAttributeCooperative`. PDL, still off, is a second attribute. No `cudaGetLastError` on this path.
8. Lines 3775–3790 and the declaration at 4143. `okc_occ()` packs occupancy of `moe_fused<false>`, `<true>`, the SM count, and a cooperative-launch flag. Exported next to `okc_run`.
9. Lines 4407–4601. Prepare refuses the route if occupancy is below one block per SM or the device cannot launch cooperatively. It then checks M in {1,4,5,8,9,16,17,32,33,64,65,128,256,257,384,385} plus 128-skewed against an in-file FP32 reference (nvfp4.dequantize, no import of `reference.py`). A scored M (1, 8, 16, 32, 128, 256), including 128-skewed, raises. Any other failing M is added to `fallback_ms`. Three graph replays at M=1, 8, 16 only print the spread.
10. Lines 4500 and 4621. `kernel_fn` uses `_fallback_dense` only when M is in `fallback_ms`. That path is a fixed 32-expert loop, graph-safe, and slow. It is not the scored path.

What to check:

- The fence sits on every lane that did a generic shared load, and the TMA refill or empty arrive happens after a warp or CTA sync of those lanes. One fence per stage, not per k-step.
- Cooperative launch is required because `moe_fused` spins until `gridDim.x` CTAs have arrived (`p.ctr`, around the old line 3492). Grid stays at the SM count. Occupancy must be ≥ 1 or prepare raises.
- Fallback must not engage for a scored M. A 128-skewed failure aborts prepare rather than slowing the scored bs128 path.
- `DIAG` is false. No second compile, no `setmaxnreg`, no lower precision, no cache across calls.
- Regenerating: copy `h200/vjeux_cmp/vjeux/muse_moe_w4a16.py`, keep its first line as `# okc: problem=muse_moe_w4a16`, prepend the Apache-2.0 text from `h200/vjeux_cmp/vjeux/LICENSE`, then re-apply hunks 2–10. `python -m py_compile` the result. The judge nvcc is the real compile.

## Synccheck (14,912 errors) and the H200 launch failure

Job `h200/results/dev_20261027/session3/jobs/0104-vj-synccheck`: `compute-sanitizer --tool synccheck` on `moe_fused`, soak reps 2, shapes 1/8/16/32/128/256. Prepare on that box was 2.6 s because the extension was cached. Every printed error is "Barrier error detected. Divergent thread(s) in block" at `moe_fused<(bool)0>+0x5d60`, reported as `cuda.cu:3170`, module name containing `okc_tiny1`. Then `CUDA_ERROR_LAUNCH_FAILED` (719) at the first synchronize. ERROR SUMMARY: 14912 (14812 not printed). Printed threads are a sample (blocks 76 and 77 only). No Race, Invalid, or Hazard lines.

`cuda.cu:3170` is not a source bug in the WGS scan. Extracting `CUDA_SRC` gives 3500 lines; line 3170 is inside `#if OKC_WGS`, which the TINY module does not compile. The barrier a few lines above is line 3166, `WS_JOIN()` (`bar.sync 2, NTL`). nvcc `-lineinfo` drifts across that macro. TINY's `NTL` is 288: 256 compute threads plus one helper warp. The helper takes `if (tid >= NT) { ws_helper(); return; }` and the compute threads fall through. Both sides reach `WS_JOIN`. Hardware `bar.sync` only needs 288 arrivals. Synccheck reports the divergent control flow. The two joins are paired (helper entry with the first compute join, helper epilogue with the second). This rebase does not rewrite that split.

The launch failure on the unmodified file is the in-grid spin on a plain launch of one CTA per SM. Synccheck adds registers and aborts CTAs on the barrier trap, so residency drops, the counter never reaches `gridDim.x`, and the driver returns launch-failed. Memcheck job `0103-vj-memcheck` was clean: ERROR SUMMARY 0, rc 0. The same kernel passes the judge.

Re-run on `cand_vj_hard.py` (job `0027-moe-hard-synccheck`, 2026-10-27 23:51 UTC, 8 s, rc 1). Occupancy before the launch was `coop=1`, `nb_small=nb_big=1`, `sms=132` for wgs, tiny, tiny2, and mid. The host stack contains `cudaLaunchKernelExC`, so the cooperative attribute was used. The tool still reports only "Divergent thread(s) in block" at `moe_fused<(bool)0>+0x5d60`, now lineinfo `cuda.cu:3182` (the fence hunks shifted the line; the SASS offset matches 0104). All 100 printed errors are that one site, all in the `okc_tiny1` module. ERROR SUMMARY 11744. Then `CUDA_ERROR_LAUNCH_FAILED` (719) and prepare raises `guard scored M=1`. No Race, Invalid, or Hazard lines. The job dies in seconds. That 719 is the tool aborting on the divergent barrier, and it is a real defect: `bar.sync` is `barrier.sync.aligned`, which requires every participating thread to execute the same instruction. `WS_JOIN` (`bar.sync 2, NTL`) is reached from the compute warps and from the helper warp, two PCs. Cooperative launch cannot repair that.

`cand_vj_hard2.py` (md5 `4fdf3674fbad4ac4ddcbd160d08cc110`) is `cand_vj_hard.py` plus K1 from Opus's `problems/decode_layer/rebase/make_h1.py` (lines 44–47). `WS_JOIN` is now `barrier.sync 2, NTL`. The decode lane's tiny build went from 11,136 synccheck errors (job 0003) to 0 (job 0004); see `problems/decode_layer/rebase/NOTES.md` §Sanitizer. The `load_inline` name is `okc_moe_w4a16_v216xk1_...` so the H200 does not reuse the v216x cache. Other `bar.sync` sites stay aligned: `CTA_SYNC` is barrier 1 with count `NT` at one program point per arrival; barrier 7 is one `bar.sync` in `wgs_xproducer` paired with `bar.arrive` from the consumers; the 128-thread warpgroup barriers are one program point each. The attention `bar.sync 2, NP` site in make_h1.py line 223 is not in this MoE file. Do not judge-check `cand_vj_hard.py`.

H200 `0048-moe-h2-sync` (2026-10-28 00:09 UTC, rc 0, 2m52s): ERROR SUMMARY 0. Occupancy coop=1, one block per SM, on wgs/tiny/tiny2/mid. `fallback_ms=none`. Cold `prepare_s=168.635`. Two replays per scored shape, all `ref_ok=True`. `0049-moe-h2-soak` (rc 0, 40 reps): the same block-0 mismatches on bs 1/8/16, zero on bs 32/128/256, counters clean, cached `prepare_s=0.930`. Exact-file check `37b6ba05f30f4ce0` passed 2.2984× [2.264, 2.333], prepare_s 164.155, −1.29% vs 2.3283× (NEUTRAL). The file is frozen. See the review guide at the top.

## Non-determinism

Small builds atomicAdd a sum of squares from several warps. Making that a deterministic reduction would rewrite the epilogue. Not done.

H200 job `0115-vj-soak-mag` (unmodified), 400 replays, every replay still inside the 1.5% check: bs1 mismatched 190/400, max rel L2 4.25e-5; bs8 359/400, max rel L2 5.71e-5; bs16 320/400, max rel L2 1.37e-5; bs32 0 mismatches. Memcheck job 0103 (2 replays) saw the same pattern at a smaller sample and zero sanitizer errors.

Hard file, same box, 2026-10-27 23:47–23:51 UTC:

- `0024-moe-hard-soak`, 4000 reps, rc 0. bs1 1608/4000, bs8 3505/4000, bs16 2989/4000, bs32/128/256 0. `ref_ok=True` on every shape. Counter-nonzero syncs 0. Bad rows stay in 16-row block 0. `fallback_ms=none`. Every guard M in {1,4,5,8,9,16,17,32,33,64,65,128,256,257,384,385} plus 128-skewed passed, rel L2 about 2.5e-3. Cold `prepare_s=164.885` (compile plus guards). Occupancy coop=1, one block per SM, on wgs/tiny/tiny2/mid.
- `0025-moe-hard-mag`, 400 reps, rc 0. bs1 181/400, max rel L2 1.12e-5, max elementwise rel 1.94e-4. bs8 371/400, max rel L2 5.71e-5, max elementwise rel 1.25e-3 (same peaks as 0115). bs16 296/400, max rel L2 4.84e-5, max elementwise rel 2.16e-3 (0115's elementwise peak on bs16 was 5.4e-4). bs32 0. Every sampled mismatch passes `reference.check` at rel L2 about 2.5e-3. No rel L2 above 1e-4. Same block-0 class, not a new one.
- `0026-moe-hard-memcheck`, rc 0, ERROR SUMMARY 0. Same small-build mismatches on 2 reps. `prepare_s=10.817` with the extension cached. `fallback_ms=none`.

## Extras

Not measured on this rebase. Reject until a paired ratio ≤ 0.97: r20 wsk at bs ≥ 91 (H200 says vjeux already wins at bs256), r19 mkw for M above 362. Do not share scratch or generation counters with those kernels. Do not port r21 or r21k.

## Budget

This problem used its last 2026-10-27 check on `8d31dd9e37164978`. Post-midnight checks used: 1 of 6 (`37b6ba05f30f4ce0`, 2026-10-28 00:09–00:19 UTC). Five remain until 00:00 UTC 2026-10-29. One team job at a time. Never `okc submit` or `okc withdraw`. The frozen file does not need another check unless a reviewer finds a real defect.
