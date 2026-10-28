# Prefill rebase notes

Status at 2026-10-28 11:06 UTC: **FROZEN**. The file for review is `rebase/cand_vj_hard2b.py` md5 `ee8a93c75a106333db0f57da9adab355`. Do not `okc submit`. Do not edit `cand_vj_hard2b.py`, `cand_vj_hard1.py`, or `cand_vj_base.py`. Exact check `4ebcc12612794788` passed 1.8007× [1.774, 1.828], score_us 215142.32, prepare_s 54.035, 5/5. The review record is `rebase/REVIEW_hard2.md`.

hard2b is base plus `NP_READ_PROXY_FENCE`. On judge CUDA 13.0 that macro is empty and the call in `rel_sync` is a null statement. The nvcc >= 13.4 read-fence branch stays. Jobs 0366 and 0367: the whole load_inline TU matches base, 49 device functions, both scale variants (`FULLTU_CODE_IDENTICAL 1` in `rebase/sass13/fulltu_recompare.txt`). Job 0371: hard2b versus base is NOISE, geomean 1.0001 [0.9996, 1.0007], every scored shape. Job 0326 numeric, soak, and synccheck on the real file were clean. The earlier 5.2% "hard2 / hard2b" speed numbers are `vj_ab.py run` comparing base to hard1. hard1's own job 0231 (1.0525, no `AB_B_PATH`) remains a real full-fence loss, so hard1 is no longer the speed-neutral candidate.

The hard1 review below is the record of that file. It is not the current freeze.

## REVIEW GUIDE (frozen `cand_vj_hard1.py`)

Provenance: https://github.com/vjeux/okc-2026 commit `3fa2f6b8c529a1107581dda54cfbb0b818223437`, file `muse_prefill_layer.py`. Apache-2.0. Copyright line and LICENSE text are at the top of the file. Unmodified tree: `h200/vjeux_cmp/vjeux/`. Stay on that pin. `SELFTEST` and `SKINNY_TEST` stay false.

hard1 is `cand_vj_base.py` plus one device function. `rel_sync()` emits `fence.proxy.async.shared::cta` on sm_90 before the existing `MOE_SYNCWARP_RELEASE` block. Every consumer calls `rel_sync()` and then, because `MOE_ALLLANE_RELEASE` is 1, every lane arrives on the empty barrier. That is the decode K2 weight-ring WAR fence. DeepSeek and Gemini agreed on it. `MOE_PROXY_FENCE` stays 0. No cooperative launch. No attention `release_stage` fence. No extra global proxy fence. The diff against base is the header plus that fence.

Check `8ea3e7d8aeb143fb`, 2026-10-28 06:01:37Z to 06:05:25Z, **pass 1.698× [1.673, 1.724]**, score_us 228142.57, baseline_us 387403.9, 5/5, prepare_s **52.811**. Content hash `ce8cf6d3a67ba878282f4a33aa28daff646a4560f55d7aac4a86c079199ea611`. Versus base check `76bc6f9c` (1.7917×, score_us 216219.57) the score is **+5.5%** slower. Dev-box abstat on job `0231` (5 blocks, 24 reps, A/A geo 0.9996, band ±0.20%) is geomean B/A **1.0525 [1.0515, 1.0535]**, REAL LOSS on every scored shape. The fence is the whole diff, so the cost stays.

Judge medians for hard1 (`profiles/cand_vj_hard1.8ea3e7d8aeb143fb.txt`):

| shape | µs | baseline µs | speedup |
|---|---:|---:|---:|
| turn 1, batch 1, sliding, q_len 753 | 613.65 | 1070.72 | 1.745 |
| turn 1, batch 1, full, q_len 753 | 940.18 | 1444.43 | 1.536 |
| turn 4, batch 4, sliding, q_len 753 | 1922.41 | 3392.32 | 1.765 |
| turn 4, batch 4, full, q_len 753 | 3209.60 | 4849.20 | 1.511 |
| first turn, batch 1, ctx 0, full, q_len 16384 | 10086.13 | 18037.97 | 1.788 |
| first turn, batch 1, ctx 32768, sliding, q_len 16384 | 9270.44 | 16750.85 | 1.807 |
| first turn, batch 1, ctx 32768, full, q_len 16384 | 12501.19 | 20313.54 | 1.625 |
| first turn, batch 1, ctx 65536, full, q_len 16384 | 15669.44 | 24251.84 | 1.548 |

What to check:

- The only CUDA change versus `cand_vj_base.py` is `rel_sync()`.
- sm_90 kind==0 GEMM1 publish (about lines 2581–2586) and the GEMM2 acquire (about 2507–2511) already fence the async-proxy global handoff. kind==1 stores are the GEMM2 epilogue, not a later TMA source in this kernel.
- sm_90 K/V stages are wgmma operands (`issue_qk`, `issue_pv`). Generic shared readers sit in the sm80 `#else`. `release_stage` is `__syncwarp` plus a lane-0 arrive.
- `boundary_rc` MODE 1+2 is active at T≥8192. Job 0231 checked T=3012 (mode off) and T=16384 (mode on), full and sliding, against `reference.py`, on base and hard1. Both matched, including ctx 0 / 32768 / 65536 at T=16384. Errors were identical between the two files.
- Synccheck covered a small page-64 outliers case and a q_len 128 sliding launch (`SYNC_CLEAN`). It did not rerun the full batch-3 ctx-5000 q_len-200 page-64 test.

The sections below are the base-file audit from before this fence. They still describe every other line.

## Base check, no longer the freeze

Check `76bc6f9c3f55495d`, 2026-10-28 00:49:30 UTC to 00:53:11 UTC, pass 1.7917× [1.765, 1.819], score_us 216219.57, baseline_us 387403.9, 5/5, prepare_s 54.248. Content hash `332df5dc7ee7d066476fac8602cfb328a51d29dd5afc842037609f5d96bce3e4`. Versus published vjeux 1.798× that was −0.35%. The missing consumer fence unfroze it.

Judge medians (`median_ns` / `baseline_ns` / official speedup). The `weight` column is the judge's per-shape weight, for a later `abstat.py` run:

| shape | µs | baseline µs | speedup | weight |
|---|---:|---:|---:|---:|
| turn 1, batch 1, sliding, q_len 753 | 583.552 | 1097.120 | 1.880 | 46 |
| turn 1, batch 1, full, q_len 753 | 917.788 | 1487.856 | 1.621 | 16 |
| turn 4, batch 4, sliding, q_len 753 | 1810.584 | 3378.688 | 1.866 | 46 |
| turn 4, batch 4, full, q_len 753 | 3196.112 | 5100.016 | 1.596 | 16 |
| first turn, batch 1, ctx 0, full, q_len 16384 | 9241.433 | 16655.904 | 1.802 | 16 |
| first turn, batch 1, ctx 32768, sliding, q_len 16384 | 9048.303 | 17117.647 | 1.892 | 138 |
| first turn, batch 1, ctx 32768, full, q_len 16384 | 12583.749 | 21188.544 | 1.684 | 16 |
| first turn, batch 1, ctx 65536, full, q_len 16384 | 15430.442 | 24810.624 | 1.608 | 16 |

Numbered hunks. There is no kernel, launch, or numeric change.

1. Lines 2–8. Attribution header. The Apache-2.0 text follows. Names the source commit and says the kernel is unmodified.
2. Lines 436–437. `prepare()` records `_okc_t0` at entry.
3. Lines 512–514. One `prepare_s=...` print immediately before `return st`.

Barrier audit, summarized below: the 34 `named_bar_sync` calls are not the two-PC aligned-barrier defect. No K1 edit. The persistent MoE kernel is a work queue, not a grid-wide spin, so no cooperative launch was added.

What to check:

- The scored math matches `muse_prefill_layer.py` at `3fa2f6b` apart from the header, the license comment, and the prepare timer.
- `SELFTEST` and `SKINNY_TEST` are false.
- Regenerating: copy that file, add the header and license, and add the two timer lines. `python -m py_compile`. The frozen md5 is `9a3884c8f5ac016e35815c6e7c337851`.

The sections below are the working audit. Review `cand_vj_base.py`.

## Base file

`rebase/cand_vj_base.py` md5 `9a3884c8f5ac016e35815c6e7c337851`. Source: https://github.com/vjeux/okc-2026 commit `3fa2f6b8c529a1107581dda54cfbb0b818223437`, file `muse_prefill_layer.py`. Apache-2.0 text is in the header. Versus that commit the kernel is unmodified: attribution header, license comment, and one `prepare_s` print. `SELFTEST` and `SKINNY_TEST` stay false. This file is not the freeze. hard2b is. Do not edit this file.

## Barrier audit (34 call sites)

`named_bar_sync` is `__device__ __forceinline__` (line 956, definition line 1078), so each call is its own `bar.sync` and an aligned barrier is undefined if the same id and count are reached from two program counters.

The 34 calls are not that pattern.

- MoE persistent kernel (`__launch_bounds__(384)`). Producers are `threadIdx.x < 128` and return before the consumer barrier. Consumers (`threadIdx.x >= 128`, 256 threads) hit `named_bar_sync(1, 256)` at one line (2141). The sm_80 producer path hits `named_bar_sync(3, 128)` twice in sequence (2104, then 2106); every one of those 128 threads hits both lines. The epilogue barriers (`named_bar_sync(1, 256)` in `consumer_item`) sit in `if constexpr (GATED)` or in a CTA-uniform `if (pubq)` / `if (done)`. One program counter per arrival.
- Attention consumers. `named_bar_sync(1, 128 * NWG)` is the consumer warpgroups only. The producer warpgroup returns first (around 5477 and 5850) and is not in the count. The merge pair at 5622 and 5629 is two successive barriers, each taken by every consumer thread.
- Exp2 turn-taking. `named_bar_sync(4 + cx.wg, 256)` is one barrier id per warpgroup. The other 128 arrivals are `named_bar_arrive` from the previous warpgroup, which is the same shape as MoE barrier 7 (one `bar.sync`, participants that only arrive). The several source lines (4212, 4541, 4597, 4687, 5092) are constexpr or `need_mask` paths. `need_mask` is computed from the tile and the shared context, so a warpgroup does not split across those lines.
- sm_80 PV staging. `named_bar_sync(2 + cx.wg, 128)` at 4311/4327 and 4757/4773 is one warpgroup, two successive barriers, not compiled on the H200 path (`__CUDA_ARCH__ >= 900` uses wgmma instead).

No K1 change is applied. A later synccheck that prints "Divergent thread(s) in block" on one of these ids would reopen that call. `__syncthreads` sites are the plain CTA barrier (barrier 0, one program counter) and are not the role-paired `segment<>` pattern from attention.

## In-grid waits

The persistent MoE kernel claims work with `atomicAdd` on a global counter and waits on mbarriers. That is a queue, not a spin until `gridDim.x` CTAs arrive. It does not need `cudaLaunchAttributeCooperative` for the reason the MoE rebase did. No cooperative-launch edit in the base file.

## Next

The base file is frozen. No second check, and no hard file. Job `0211` (2026-10-28 05:28 UTC, rc 124 at 45 minutes) syncchecked sliding q_len 300 and full q_len 753: both `SYNC_DONE ok=True`, no divergent barrier printed. The page-64 outliers launch did not finish. FlashAttention's own `+0xc670` barrier showed up only in prepare's validator (`0208`) and is not a K1 site. Extras, if any, go through `dev/tools/vj_ab.py` and `abstat.py`: adopt a REAL WIN only when no shape is a REAL LOSS. Post-midnight checks used: 1 of 6.
