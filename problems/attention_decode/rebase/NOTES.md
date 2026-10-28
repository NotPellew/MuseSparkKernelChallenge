# Attention rebase notes

Status at 2026-10-28 00:43 UTC: **FROZEN**. The file for review is `rebase/cand_vj_hard.py` md5 `87b4ea6fd6bf4c6d5d80642be7d4565b`. Do not `okc submit`. Do not edit the frozen file. The header still says "Not frozen" because those bytes are the checked file.

## REVIEW GUIDE (frozen `cand_vj_hard.py`)

Provenance: https://github.com/vjeux/okc-2026 commit `3fa2f6b8c529a1107581dda54cfbb0b818223437`, file `muse_attention_decode.py`. Apache-2.0. Copyright line and LICENSE text are at the top of the file. Unmodified tree: `h200/vjeux_cmp/vjeux/`. Base copy `cand_vj_base.py` md5 `5c05547772c26067c09f69a5276f0a09`, check `8b38dff903be45ae` at 2.5530× [2.515, 2.603]. This file has no `prepare()`.

Check `300271652ea243a0`, started 2026-10-28 00:36:38 UTC, finished 00:42:22 UTC, **pass 2.5678× [2.529, 2.606]**, score_us 1466.75, baseline_us 3766.3, 16/16, no `prepare_s`. Content hash `b910d597b36f544ccf386076265ce1d7c09e5f3f1f04a5e48d20693de8589bd5`. Node `n-a7mrueimlxikptbjpbpxdclo6z`, driver 580.159.03, clocks.sm 1980. Versus the base reproduction this is **+0.58%** (base speedup 2.55297×), inside the 2% noise band, so NEUTRAL and slightly better. Versus published vjeux 2.5810× it is −0.51%, also inside 2%. Above our board row 2.2469× by about 14%.

Judge medians (`median_ns` / base `median_ns` / `baseline_ns` / official speedup):

| shape | hard µs | base µs | baseline µs | speedup |
|---|---:|---:|---:|---:|
| decode 1 sliding | 5.319 | 5.273 | 20.832 | 3.917 |
| decode 1 full | 12.163 | 11.096 | 31.952 | 2.627 |
| decode 16 sliding | 7.944 | 8.187 | 26.704 | 3.362 |
| decode 16 full | 86.446 | 86.819 | 200.240 | 2.316 |
| decode 32 sliding | 9.928 | 10.127 | 30.928 | 3.115 |
| decode 32 full | 166.223 | 166.175 | 384.880 | 2.315 |
| verify 1 sliding q=8 | 6.902 | 6.872 | 22.912 | 3.319 |
| verify 1 full q=8 | 14.259 | 14.218 | 36.256 | 2.543 |
| verify 16 sliding q=8 | 11.770 | 11.835 | 29.200 | 2.481 |
| verify 16 full q=8 | 100.752 | 100.452 | 205.808 | 2.043 |
| verify 32 sliding q=8 | 14.739 | 15.029 | 34.144 | 2.317 |
| verify 32 full q=8 | 184.005 | 183.993 | 389.776 | 2.118 |

Decode-1 full is +9.6% on the median versus the base check. The H200 paired timing of that shape was 0.9949 (12.40 µs vs 12.46 µs). Treat the judge move as one-check noise on an ~12 µs launch. Do not drop K3 to chase it. The other eleven shapes are inside about 3%.

H200 gates on this exact file: synccheck `0063-attn-h-sync` rc 1 is the upstream role-split barrier only (`attn_kernel<8, true, 0>`, 6752 errors, batch-1 shapes `SYNC_DONE` ok, 0 warpgroup lines, 0 launch refusals, host frame `cudaLaunchKernelExC`). Soak `0069-attn-h-soak2` rc 0, 12/12 reference checks at 2000 replays, `SOAK_ALL_OK`. Paired ratios 1.0135, 0.9949, 1.0098, 0.9958. Bitwise drift with a passing reference is the known class (peak_rel ≤ 5.7e-5).

Numbered hunks in `cand_vj_hard.py` (line numbers are this file). Credited to Opus `problems/decode_layer/rebase/make_h1.py` K2 and K3. K5 from that script is not applied.

1. Lines 2–17. Header. Names K2, K3, the `v298k23` tag, and why K5 is absent. License text follows. The sentence "Not frozen" is inside the checked bytes.
2. Lines 2143–2145. K2. Inside `if constexpr (TMAPG_ON)`, `fence_proxy_async()` immediately before `bar.sync 2, NP` (slot `x % PS` free for tile `x + PS`). `OKC_TMAPG` defaults on and `OKC_TMAPG8` defaults off, so this site is compiled for q_len 1 only. The other `fence_proxy_async()` calls in the file are upstream.
3. Lines 4873–4875. `g_np_coopl`, set from `run()` and read by `launch()`. Both functions are outside the anonymous namespace.
4. Lines 4971–5009. K3. `coopl` is `g_np_coopl && q.coop && !cl`. That path uses `cudaLaunchKernelEx` and adds `cudaLaunchAttributeCooperative`. Cluster and PDL launches still use the same config. Every other grid stays on the triple-chevron at line 5008. `cudaGetLastError` runs only when the extended launch returns an error (lines 5002–5005).
5. Line 5127. `g_np_coopl = major >= 9 ? 1 : 0` in `run()`, before `launch<1>` / `launch<8>`.
6. Line 5155. `load_inline` name `okc_attn_v298k23{tag}_{arch}`.

Left as upstream on purpose: the three role-paired `__syncthreads` in `segment<>`. Segment start line 1961 (then `if constexpr (ROLE == 1)` at 1963), producer end-of-segment line 2160, consumer reuse line 4168 (`else __syncthreads()` paired with `csync<WS, NT>()` at 4167). These are different instantiations, so barrier 0 is two PCs in the flat kernel. Decode jobs 0041 and 0050 showed that a non-aligned `barrier.sync 0` replaces that report with warpgroup MMA PC mismatches. `make_h1.py` dropped K5. This file has no `asm volatile("barrier.sync 0`.

What to check:

- The K2 fence is on the producer page-index refill only, and only when `TMAPG_ON` is true.
- K3 does not turn on `q.coop`. It only changes the launch API for grids that already set it, and not for clusters. A refused cooperative launch would have failed the judge check; `0063` took `cudaLaunchKernelEx` and this check passed.
- K5 is absent. Re-introducing it is the defect jobs 0041 and 0050 measured.
- No `prepare()`. No merge rewrite. `OKC_DBGON` stays 0. No lower precision, no cache across calls, no host sync on the timed success path.
- Regenerating: start from `cand_vj_base.py` (md5 `5c05547772c26067c09f69a5276f0a09`) and apply only the header, the one K2 fence line, the K3 launch attribute, and the `v298k23` name. `python -m py_compile`. The frozen md5 is `87b4ea6fd6bf4c6d5d80642be7d4565b`.

The sections below this guide are the working notes. Review `cand_vj_hard.py`.


## Base file

`rebase/cand_vj_base.py` md5 `5c05547772c26067c09f69a5276f0a09`. Source: https://github.com/vjeux/okc-2026 commit `3fa2f6b8c529a1107581dda54cfbb0b818223437`, file `muse_attention_decode.py`. Apache-2.0 text is in the header. The only change from that commit is the attribution header and the license comment. There is no `prepare()` in vjeux's file, so this copy does not add one: a new `prepare()` would move the first `load_inline` out of `kernel_fn` and would no longer be unmodified. `prepare_s` will be the judge setup record.

Check `8b38dff903be45ae`, launched 2026-10-27 23:25:55 UTC, finished 2026-10-27 23:31:39 UTC (log), `okc check` (not submit). **Passed 2.5530× [2.515, 2.603]**, score_us 1475.26, baseline_us 3766.3, 16/16 tests, rc 0. H200 node `n-mcawtvyff5ndtc5n7rfc5engrq`, driver 580.178.04, clocks.sm 1980. Content hash `bdf27cde8819345d2e692a2d481dc3a76533532dc9d97637f0b88fadb935a7e9`. No setup record and this file has no `prepare()`, so there is no `prepare_s`. Published vjeux attention check was 2.5810× (withdrawn from the board): this run is −1.09%, inside the 2% noise band. Our board row is 2.2469×.

Scored medians (median µs / raw µs / baseline µs / speedup). One `attn_kernel` per call:

| shape | median | raw | baseline | speedup | kernel |
|---|---:|---:|---:|---:|---|
| decode 1 sliding | 5.273 | 9.248 | 20.320 | 3.854 | `<1,false,13>` |
| decode 1 full | 11.096 | 15.040 | 30.944 | 2.789 | `<1,false,11>` |
| decode 16 sliding | 8.187 | 12.400 | 26.288 | 3.211 | `<1,false,1>` |
| decode 16 full | 86.819 | 90.560 | 199.520 | 2.298 | `<1,true,0>` |
| decode 32 sliding | 10.127 | 14.224 | 31.168 | 3.078 | `<1,false,1>` |
| decode 32 full | 166.175 | 169.744 | 381.680 | 2.297 | `<1,true,0>` |
| verify 1 sliding q=8 | 6.872 | 10.688 | 22.752 | 3.311 | `<8,false,15>` |
| verify 1 full q=8 | 14.218 | 18.304 | 35.328 | 2.485 | `<8,false,11>` |
| verify 16 sliding q=8 | 11.835 | 15.600 | 29.072 | 2.457 | `<8,false,3>` |
| verify 16 full q=8 | 100.452 | 104.464 | 203.840 | 2.029 | `<8,true,0>` |
| verify 32 sliding q=8 | 15.029 | 18.800 | 34.368 | 2.287 | `<8,false,3>` |
| verify 32 full q=8 | 183.993 | 188.512 | 385.968 | 2.098 | `<8,true,0>` |

Correctness examples (all 16 passed; bounds are wide because queries are FP8 E4M3): batch1 ctx10 sliding rel L2 5.939e-3; the long-context cases stayed under their ~0.15 bound. Nearby shapes are already inside those 16 tests. A torch fallback is not required for them.

## Audit of the atomic-then-zero workspace

Guild t/42's split-K failure is float atomics into a buffer the same kernel zeroes with plain stores, then a later graph replay atomics the same addresses. This file matches that shape, and the buffer is persistent.

`_workspace` (source line 4948) caches one FP32 buffer per device and does not zero it on later calls. The comment says the last CTA resets it. `sum_copies` (source line 1526) and `fin_nc1` load `ws_acc` / `ws_l` and plain-store zeroes. The last CTA also stores `ws_cnt[bp] = 0` (source line 3942). The cooperative path stores the counter from thread 0 (source line 3890) or, with `OKC_PARITY` (default 1), zeroes the other epoch's counter (source line 3815).

The intra-kernel order is the CUTLASS semaphore, and it is on by default: `OKC_MERGE2 1`, `OKC_MERGE3 1` (source lines 105 and 108). Producers `red_v4` / `red_f32` into `ws_acc` (source line 3725), then every consumer hits `csync`, then thread 0 does one acq_rel atomic on the counter (source lines 3757–3764). The comment says the barrier makes that atomic a release of every thread's reds. The finalizer runs only after the counter reaches `n_keys`. That is not a missing fence inside one launch.

What is still open is the cross-replay case t/42 measured at about 1 miss in 10k–20k: plain zero stores versus the next replay's atomics on a buffer that is not host-zeroed. Kernel completion on one stream should order those, and the judge's own replays of the published 2.5810× run did not reject the file. No 2000-replay soak of this copy has been run here (no H200). Do not rewrite the merge on that suspicion. A soak miss would justify per-slice slots summed in a fixed order, or a second buffer the next launch does not atomic into. Either one can change the score and needs its own check.

## In-grid waits

The spins (`__nanosleep` at the cooperative finalize, rebase lines 4006–4053 and `flat_finalize` 4196–4229) run only when `p.coop` is set. The host turns that flag off unless the launched instance's occupancy times the SM count covers the grid (`OKC_COOPGUARD`, rebase lines 4912–4953). That is a co-residency estimate, not `cudaLaunchAttributeCooperative`. When the launch is neither a cluster nor PDL, `launch()` uses the triple-chevron (line 4982) even if `q.coop` is 1. Non-coop grids take the last-CTA finalize and do not spin on the grid.

A hardening that adds the cooperative attribute only on launches that already set `q.coop` does not change which finalize runs. It can still move the score: decode-1 sliding is 5.3 µs, and a launch-API change on a coop shape near 11 µs is inside the range that a 2% noise call cannot separate. Do not spend a judge check on it until an H200 soak and a paired timing say the attribute is free. F-d nearby routes stay off this file until a paired lab ratio is ≤ 0.97.

Diagnostic macros stay at the vjeux defaults. `OKC_DBGON` is 0. Do not turn a diagnostic flag on.

## Hard file (2026-10-28, frozen)

The review guide at the top is the current description. This section is how the file was built.

`rebase/cand_vj_hard.py` md5 `87b4ea6fd6bf4c6d5d80642be7d4565b`. Copy of the base plus two scored-math-neutral launch/fence edits. The base file is unchanged.

K5 is not in this file. Decode HANDOFF (00:13 UTC) records that both forms failed on the H200: job 0041 (plain non-aligned `barrier.sync`) and job 0050 (`__syncwarp` on both sides) removed the role-split barrier report and added warpgroup MMA PC mismatches that the unmodified kernel does not have. `problems/decode_layer/rebase/make_h1.py` dropped K5. The three role-paired `__syncthreads` stay at the base sites (segment start before `ROLE == 1`, the producer end-of-segment barrier, and the consumer `else __syncthreads()`).

What this file does change, credited to Opus `make_h1.py`:

1. K2. `fence_proxy_async()` immediately before the producer `bar.sync 2, NP` that frees page-index slot `x % PS`. `OKC_TMAPG` defaults on and `OKC_TMAPG8` defaults off, so this site is compiled for q_len 1 only.
2. K3. `g_np_coopl = 1` on sm_90+. `launch()` adds `cudaLaunchAttributeCooperative` only when `q.coop` is already 1 and the launch is not a cluster. Other grids stay on the triple-chevron. `cudaGetLastError` runs only when that launch returns an error.
3. `load_inline` name `okc_attn_v298k23`, so a cached v298 extension is not reused.

No `prepare()`. F-d is not in this file. The merge is not rewritten. `OKC_DBGON` stays 0.

H200 gate so far (do not `okc check` until `0069` prints `TIME_RATIO` values inside 2% of 1.0 and the reference checks still pass):

- `0063-attn-h-sync` failed rc 1, 2026-10-28 00:19:45Z–00:20:40Z. This is the expected upstream class, not a new defect. `SYNC_DONE 0` and `SYNC_DONE 1` (batch 1, q_len 1 and q_len 8, full) both `ok=True`. Shape 2 (batch 16, q_len 8, full, `attn_kernel<8, true, 0>`) aborted in the sanitizer: 40 printed "Divergent thread(s) in block" at `+0x153a0`, thread (327,0,0) block (52,0,0), `ERROR SUMMARY: 6752`. Host frame is `cudaLaunchKernelExC` from `launch<8>` in `okc_attn_v298k23_90a.so`, so K3's cooperative launch was taken. The log has 0 Warpgroup / wgmma PC-mismatch lines and 0 "attention launch" refusals. No `SYNC_DONE 2`. Do not re-apply K5. Do not re-queue this synccheck.
- `0064-attn-h-soak` failed rc 1, 00:20:41Z–00:20:54Z, after the numerics. All 12 scored shapes at ctx 80000, 2000 replays, printed `ref0=True refN=True`. Bitwise drift versus the first replay is the known class (reference still true; worst peak_rel on a passing row is about 5.7e-5). Then `load_module` of `cand_vj_base.py` raised `FileNotFoundError`: that file was not in the sync. No `TIME_RATIO` lines. Not a kernel defect.
- `0069-attn-h-soak2` rc 0, 2026-10-28 00:28:54Z–00:29:58Z, `SOAK_ALL_OK`. 12/12 scored shapes, 2000 replays, `ref0=True refN=True`. Paired `TIME_RATIO` (cand/base), all inside 2%: batch1 sliding q1 1.0135 (4.80 / 4.74 µs); batch1 full q1 0.9949 (12.40 / 12.46); batch16 full q8 1.0098 (105.87 / 104.85); batch32 full q8 0.9958 (188.67 / 189.47). Bitwise drift versus the first replay remains the known class (peak_rel ≤ 5.7e-5) with the reference still true.
- Exact-file check `300271652ea243a0` passed 2.5678× [2.529, 2.606], +0.58% vs the base reproduction. The file is frozen. Post-midnight attention cap: 6, used 1. Do not edit it. Do not submit.
