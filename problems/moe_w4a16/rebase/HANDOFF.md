# MoE rebase handoff

Updated 2026-10-28 04:10 UTC. **`cand_vj_hard3.py` md5 `f85f44d2770cd576e65f599e93fe8400` stays FROZEN.** Do not edit it. Do not submit. Do not replace it with hard4. Astra's three findings are fixed in that file. Check `56a1e76b67d94cb3` passed 2.2961× [2.262, 2.331], prepare_s 168.727, judge NEUTRAL vs base 2.3283× (−1.38%). Dev-box job `0185` synccheck ERROR SUMMARY 0, soak_change SOAK_ALL_OK including M=385, stacked A/B vs base **REAL LOSS** 1.0104 [1.0084, 1.0124] (required K1 + four TMA fences; gfence and nj0 stay). Review guide is at the top of `NOTES.md`. Reviews of the MoE stack re-verify these hard3 bytes, not hard4.

`cand_vj_hard4.py` md5 `7deafd58e682937d61cd27df1128295d` was checked and is **not frozen**. Check `1a097aaf87834835` passed **2.2856× [2.251, 2.320]**, score_us 5884.00, prepare_s **52.648**, 5/5. Versus hard3 2.2961× that is −0.46% (inside the 2% judge band, NEUTRAL, and worse). Versus base 2.3283× it is −1.83%, also NEUTRAL, and worse than hard3's −1.38%. The routed shape is the regression: judge bs16 speedup **1.845× vs hard3 1.958×** (medians 105.81 µs vs 96.22 µs; baselines 195.25 vs 188.38, so compare speedups). bs32 speedup stayed 1.605×. bs1 speedup 3.026 vs 3.017. CUDA_SRC is byte-identical to hard3. The Python delta is `MID_MAX_M` 15 and a 4-worker `load_inline` pool, extension name `v216h4`. Do not spend another check on this file. Do not edit it (the check is on these bytes).

Dev-box routing still stands and did not carry to the judge. `0194-moe-m16b` (same `v216h3` binaries, `MID_MAX_M` 15 only) bs16 REAL WIN 0.9767 [0.9733, 0.9800], no per-shape REAL LOSS. `0198-moe-h4-gate` (rc 0, 1m44s, ended 2026-10-28 03:41 UTC) vs hard3: geomean NOISE 0.9997 [0.9973, 1.0022], A/A ±0.47%. **bs16 REAL WIN 0.9715 [0.9682, 0.9748].** bs1 1.0167 and bs32 1.0065 flagged REAL LOSS; those shapes do not change kernel, and they match a fresh `v216h4` compile against the cached `v216h3` binary (0194, same binary, had both as NOISE). Judge speedups on bs1 and bs32 did not regress. JSON: `rebase/ab_hard4/hard4.json`. Cold prepare on that job was 58.130 s. Synccheck ERROR SUMMARY 0. `soak_change` SOAK_ALL_OK and SOAK_M385_LAST_ROW_ZERO. The sign of bs16 flipped between this box (driver 580.173.02) and the judge (driver 580.159.03, node `n-a7mrueimlxikptbjpbpxdclo6z`). Parallel compile is real and is not in the frozen file.

Fence-drain does not go in. `0196-moe-m16fd` (rc 0, ended 2026-10-28 03:36 UTC) moved the WSB `FENCE_PROXY()` to before `mbar_wait` and the red store. abstat geomean NOISE 1.0004 [0.9990, 1.0018], A/A ±0.71%, no REAL WIN, no REAL LOSS. Synccheck ERROR SUMMARY 0. Soak SOAK_ALL_OK and SOAK_M385_LAST_ROW_ZERO. JSON: `rebase/ab_m16fd/m16fd.json`. The fence stays where hard3 put it. NS4 stays out (0193 bs32 REAL LOSS 1.0146).

`0194-moe-m16b` detail, for the dev-box number above. `cand_vj_h_m16b.py` md5 `429808045ec0158a95a3bc5299a9e866` is hard3 plus `MID_MAX_M` 16→15, and it keeps the `v216h3` extension name so both sides run the same binaries. Five blocks, 24 reps, A = hard3. abstat geomean NOISE 0.9983 [0.9976, 0.9990], A/A ±0.55%. **bs16 REAL WIN 0.9767 [0.9733, 0.9800].** bs1, bs8, bs32, bs128, bs256 all NOISE. No REAL LOSS. Every reference check passed. JSON: `rebase/ab_m16b/m16b.json`. Not the freeze file.

`0191-moe-m16` (renamed extension, 6m42s) had the same bs16 win, 0.9684 [0.9647, 0.9722], and a bs1 REAL LOSS 1.0225 that matched the A/A rebuild of unchanged hard3 (1.021). That flag was a second TINY compile, not the dispatch. JSON: `rebase/ab_m16/m16.json`.

NS4 does not fold in. `0193-moe-m16ns4` finished 2026-10-28 03:11 UTC, rc 0, 8m09s. `cand_vj_h_m16ns4.py` md5 `27fb02bf6b85a6326767c7b326823206` is the routing plus Kimi's 4-slot ring (`OKC_WGS_NS=4`, `OKC_FT_T=32`, `OKC_MMAX=384`) for M in 16..32. A was a fresh-named hard3. abstat geomean NOISE 0.9982 [0.9952, 1.0012], A/A ±0.69%. **bs16 REAL WIN 0.9590 [0.9553, 0.9627]. bs32 REAL LOSS 1.0146 [1.0108, 1.0184]** on every block (1.0122 to 1.0198) against an A/A of 1.003 on that shape. bs1 was flagged 1.0136 and sits on the A/A rebuild (1.016). JSON: `rebase/ab_m16ns4/m16ns4.json`. Kimi's own judge of NS4-only (`9ccfcb4966f4400c`, 2.2955×) has bs32 at 133.9 µs against hard3's 128.1 µs. Their dev-box 0.9898 does not carry into this stack. Leave `rfeed/cand_rfeed_ns4_h3_m384.py` frozen as their file. Do not edit it.

Parallel `load_inline` did run. In `0193` the cold 5-module prepare was **85.0 s**. The serial 4-module prepare beside it was **184.5 s**. hard4 put the same pool on the four hard3 modules and the judge measured prepare_s 52.648. That file is not frozen (see the top). Do not edit `cand_vj_base.py`, `cand_vj_hard2.py`, `cand_vj_hard3.py`, or the hunk files.

Historical note, written before the hard3 freeze: Astra correctness review #2 was a BLOCKER on hard2 (`dev/research/REVIEW_moe_hard2_correctness_astra_2026-10-28.md`). The three fixes, measured as their own hunks:

1. Global generic-to-async fence on the WGS `p.xA` / `p.xB` publication. `cand_vj_h_gfence.py` md5 `bc52fceefe03b7a8182f3bee3487dc09` is base plus `fence.proxy.async.global` at three sites: every gather lane before the `xready` release, kind-1 epilogue lanes before the `doneAs` release, and the TMA issuer after its acquire and before `cp.async.bulk`. This is not the shared-memory `FENCE_PROXY()`.
2. Empty local-routing chunk. `cand_vj_h_nj0.py` md5 `fed75937368367ef10612686b196962d` returns zero stage ranges from `wgs_ranges` when `nj == 0`, before any `S.jC` read, and `wgs_stage_at` / `wgs_cta_of` refuse a zero input. The `WS_JOIN`s and the grid barrier stay at their call sites. `rebase/gate_m385.py` is the report's M=385 input (first 384 tokens experts 0–7, last token experts 32–39, weights 1/8, nonzero BF16 activations) after an M=32 call, then an M=64 check. `rebase/soak_change.py` changes M, seed, and routing across consecutive calls.
3. The nearby fallback that keeps dequantized FP32 weights in `fb_w13` / `fb_w2` / `fb_norm` violates TASK.md. `build_hard3` rejects the guards hunk. `cand_vj_h_guards.py` stays queued so `0154` can time it, and that result does not authorize shipping the cache.

`0154-ab-moe-hunks` finished 2026-10-28 01:44:58 UTC, rc 0, 17m10s. Five blocks, 24 reps, shared A/A band ±0.32% (A/A geo 1.0017). Every reference check passed. JSON: `rebase/ab_hunks/`.

| hunk | geomean B/A | 95% CI | verdict |
|---|---:|---|---|
| k1 | 1.0057 | [1.0037, 1.0077] | REAL LOSS. bs1 1.0187, bs8 1.0143, bs256 1.0041. bs128 0.9956 REAL WIN. bs16 and bs32 NOISE |
| fences (all 6) | 1.0077 | [1.0065, 1.0090] | REAL LOSS. bs8 1.0147, bs16 1.0133, bs32 1.0066, bs256 1.0048. bs1 and bs128 NOISE |
| fences_tma (4 refill sites) | 1.0074 | [1.0059, 1.0090] | REAL LOSS. bs1 1.0104, bs8 1.0150, bs16 1.0144, bs256 1.0044. bs32 and bs128 NOISE |
| coop | 1.0020 | [1.0011, 1.0028] | overall NOISE, bs256 1.0050 REAL LOSS. Dropped |
| guards | 1.0021 | [1.0003, 1.0038] | overall NOISE, bs1 1.0123 and bs32 1.0057 REAL LOSS, bs128 0.9934 REAL WIN. Dropped. The FP32 cache does not ship either way |

The four TMA-refill fences cost essentially the same as all six, so the two empty-arrive fences are not the loss. They are not required, and they stay out. K1 and the four TMA-refill fences stay even though they are REAL LOSS. Cooperative launch stays out (bs256 loss).

`cand_vj_hard3.py` md5 `f85f44d2770cd576e65f599e93fe8400` is base plus K1, the four TMA-refill fences, the global proxy fence, and the `nj == 0` ranges. No cooperative launch, no empty-arrive fences, no FP32 cache. Header names those fixes. It is not synced and not measured yet. `0163-ab-moe-astra` exited rc 0 in 0s and did not run Python: `bash -lc set -euo pipefail ...` only set options. Do not treat it as a pass.

`0179-ab-moe-astra2` finished 2026-10-28 02:13:04 UTC, rc 0, 7m10s. `gate_m385.py` on `cand_vj_h_nj0.py` printed `GATE_OK` and `GATE_M385_LAST_ROW_ZERO` (prior M=32, M=385, then M=64, all reference-ok). `soak_change.py` printed `SOAK_ALL_OK` and `SOAK_M385_LAST_ROW_ZERO`, including M=385 after a different call. Five blocks, 24 reps, shared A/A band ±0.39% (A/A geo 1.0015). JSON: `rebase/ab_astra/`.

| hunk | geomean B/A | 95% CI | verdict |
|---|---:|---|---|
| gfence | 1.0029 | [1.0016, 1.0042] | overall NOISE, bs256 **1.0066** [1.0036, 1.0095] REAL LOSS. Other five shapes NOISE. Required publication fence: it stays |
| nj0 | 1.0016 | [1.0002, 1.0031] | NOISE on the geomean and on every scored shape |

The global fence's bs256 loss is required safety, same rule as K1. `nj == 0` is noise on scored shapes. `0185-moe-h3-gate` finished 2026-10-28 02:23:49 UTC, rc 0, 3m50s. Synccheck `ERROR SUMMARY: 0`. `soak_change` printed `SOAK_ALL_OK` and `SOAK_M385_LAST_ROW_ZERO`. The known block-0 bitwise class is still on bs 1/8/16 only, counters clean, `ref_ok=True`. Cold `prepare` 185.9s inside the sanitizer. Stacked A/B vs base: **REAL LOSS** geomean 1.0104 [1.0084, 1.0124], A/A ±0.31%. Losses: bs1 1.0220, bs8 1.0238, bs16 1.0084, bs32 1.0060, bs256 1.0034. bs128 0.9990 NOISE. That is the required stack (K1 and the four TMA fences), not a new avoidable hunk. Exact-file check `56a1e76b67d94cb3` **passed 2.2961× [2.262, 2.331]**, score_us 5857.16, prepare_s 168.727, 5/5, content hash `7d6dcbc020fe94f5c7451b177613d73bedc39366d2484e90584009274de9a57b`. Versus base 2.3283× that is **−1.38%** (judge NEUTRAL, inside 2%). Versus hard2 2.2984× it is −0.10%. The dev-box REAL LOSS stands; the judge band is not the loss test. **Frozen.** Do not edit `cand_vj_hard3.py`. Do not submit. Review guide is at the top of `NOTES.md`.

Post-midnight MoE checks: 3 of 6 used (`37b6ba05` hard2, `56a1e76b` hard3, `1a097aaf` hard4). Three remain. Do not spend another one unless the orchestrator asks. hard4 is not a replacement for hard3.

Job `0115-ab-moe-h2` finished 2026-10-28 01:01:30 UTC, rc 0, 5 blocks, 24 reps. **VERDICT: REAL LOSS.** geomean B/A 1.0112, 95% CI [1.0096, 1.0128], A/A band ±0.29% (A/A geo 0.9989). Per shape: bs1 1.0326 REAL LOSS, bs8 1.0245 REAL LOSS, bs16 1.0068 REAL LOSS, bs32 0.9977 NOISE, bs128 1.0004 NOISE, bs256 1.0057 REAL LOSS. Correctness ok on all six shapes. JSON: `rebase/ab_hard2.json`.

Frozen file still under review: `cand_vj_hard2.py` md5 `4fdf3674fbad4ac4ddcbd160d08cc110`. Check `37b6ba05f30f4ce0` **passed 2.2984× [2.264, 2.333]**, score_us 5851.36, prepare_s **164.155**, content hash `a37b4e7cf133a6f644046c91e3a76467834573a0db955a8e90f236fa12a812b0`. The 2% judge band is not the loss test. Review guide stays at the top of `NOTES.md`.

Hunk files (new, not the review file): `cand_vj_h_k1.py`, `cand_vj_h_fences.py`, `cand_vj_h_fences_tma.py` (refill sites only), `cand_vj_h_coop.py`, `cand_vj_h_guards.py`. One batched dev-box job, 5 blocks each, shared A/A, `dev/tools/vj_ab.py hunks`.

Do not judge-check `cand_vj_hard.py` (md5 `d7233cb3dd6757b52feb7f07cb1b0555`): its aligned `WS_JOIN` is a real defect.

## Done

- `cand_vj_base.py` md5 `2143fae2660f8e11e967b66b2cff6fdf`. Unmodified vjeux kernel, Apache-2.0 header, `prepare_s` print. Check `8d31dd9e37164978` **passed 2.3283× [2.293, 2.364]**, prepare_s **165.658**. Matches published vjeux 2.3245× within noise. Beats our board 1.930×. Per-shape table is in `NOTES.md`.
- `cand_vj_hard.py` md5 `d7233cb3dd6757b52feb7f07cb1b0555`. Consumer `fence.proxy.async.shared::cta` at the six TMA-release sites, cooperative launch, occupancy refusal, nearby guards. `DIAG` false. Python-compiled only. No judge check. Local sm_120 cannot run the kernel.

## On okc-h200p (queued 2026-10-27 23:43 UTC, exclusive, behind the decode lane)

Remote md5 matched `d7233cb3dd6757b52feb7f07cb1b0555`. The idle-hold file was removed at 23:46 UTC. Do not touch `NO_IDLE_SHUTDOWN` again. Before every later sync or queue, run `bash h200/devbox_ensure.sh` (exit 0 ready, exit 3 daily cap: stop and tell the orchestrator). The box powers off after 20 idle minutes, so the next batch has to be queued before this one drains.

| id | state | result |
|---|---|---|
| `0024-moe-hard-soak` | done rc 0, 2m51s | 4000 reps. Same small-build mismatches. Counters clean. Guards pass. `prepare_s=164.885` cold |
| `0025-moe-hard-mag` | done rc 0, 3s | max rel L2 5.71e-5. No new class. bs16 elementwise peak 2.16e-3 |
| `0026-moe-hard-memcheck` | done rc 0, 17s | ERROR SUMMARY 0. `fallback_ms=none` |
| `0027-moe-hard-synccheck` | failed rc 1, 8s | 11744 divergent-barrier errors, then 719. Cooperative launch did not clear it |

Details are in `NOTES.md`. `fallback_ms=none`. Rel L2 between replays stayed ≤ 5.71e-5. Scored guards passed.

## hard2 (K1), queued 2026-10-28 00:00 UTC

`cand_vj_hard2.py` md5 `4fdf3674fbad4ac4ddcbd160d08cc110`. K1 from Opus `problems/decode_layer/rebase/make_h1.py`: `WS_JOIN` is `barrier.sync 2, NTL`. Extension name is `v216xk1` so the old cache is not reused. `CTA_SYNC`, barrier 7 (`bar.sync` + `bar.arrive`), and the 128-wide warpgroup barriers stay aligned: each arrival is one program counter.

| id | what |
|---|---|
| `0048-moe-h2-sync` | synccheck, 2 reps, shapes 1/8/16/32/128/256. Expect 0 divergent-barrier errors |
| `0049-moe-h2-soak` | plain soak, 40 reps, scored shapes |

`0048` synccheck done rc 0 in 2m52s, ERROR SUMMARY 0, `fallback_ms=none`, cold `prepare_s=168.635`. Every scored shape `ref_ok=True`. `0049` short soak done rc 0: same block-0 mismatches on bs 1/8/16, none on bs 32/128/256, counters clean, cached `prepare_s=0.930`.

Exact-file check `37b6ba05f30f4ce0` of `cand_vj_hard2.py` finished 2026-10-28 00:19 UTC: pass 2.2984× [2.264, 2.333], prepare_s 164.155. The scheduled check of `cand_vj_hard.py` was killed before it submitted. The file is frozen.

## Next

1. Orchestrator runs one efficiency review and two correctness reviews of `cand_vj_hard2.py`. This lane does not submit.
2. Extras stay unmeasured. Adopt r19 mkw or r20 wsk only with an in-prepare paired ratio ≤ 0.97. vjeux already won bs256 on the H200 pair. Do not share scratch with those kernels.
3. Attention hardening is the next problem in this lane (`problems/attention_decode/rebase/`). MoE post-midnight checks used: 1 of 6.

## Open risks

- Official score is 1.29% below the base reproduction. That is inside the 2% band. Per-shape medians moved by more than that at bs 1 (+5.7%) and bs 16 (+4.8%), and the other way at bs 8 (−3.2%) and bs 32 (−2.6%). One check cannot separate those from noise. Do not drop the fence or K1 to chase them.
- Cold prepare on the judge was 164.2 s. The guard list fits.
- Small-M outputs are not bitwise stable (rel L2 ≤ 5.71e-5, block 0, bs 1/8/16). Same class as the unmodified kernel. Documented, not rewritten.
- Synccheck `0027` is the rejected `cand_vj_hard.py`. `0048` on hard2 is ERROR SUMMARY 0.

## Checks used

| when | id | file | result |
|---|---|---|---|
| 2026-10-27 23:13 UTC | `8d31dd9e37164978` | `cand_vj_base.py` | 2.3283× pass, prepare 165.658 s |
| 2026-10-28 00:09 UTC | `37b6ba05f30f4ce0` | `cand_vj_hard2.py` | 2.2984× [2.264, 2.333] pass, prepare 164.155 s. NEUTRAL vs 2.3283× |
| 2026-10-28 02:28 UTC | `56a1e76b67d94cb3` | `cand_vj_hard3.py` | **2.2961× [2.262, 2.331] pass, FROZEN**, prepare 168.727 s. Judge NEUTRAL (−1.38% vs 2.3283×). Dev-box A/B REAL LOSS 1.0104 |

Pre-midnight MoE checks left: 0. Post-midnight used: 2 of 6, through 2026-10-29 00:00 UTC.
