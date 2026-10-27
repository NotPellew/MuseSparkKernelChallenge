# MoE rebase notes

Status at 2026-10-27 23:27 UTC: **not frozen**. The scored candidate is not chosen yet. `cand_vj_hard.py` has the correctness patch and has not had a judge check. Do not `okc submit`.

## Scores so far

| file | md5 | check | result |
|---|---|---|---|
| `rebase/cand_vj_base.py` | `2143fae2660f8e11e967b66b2cff6fdf` | `8d31dd9e37164978` | **pass, 2.3283× [2.293, 2.364]**, score 5776.10 µs, H200, prepare_s **165.658**. Launched 2026-10-27 23:13:56 UTC. Content hash `4016177f…e6397a` |
| `rebase/cand_vj_hard.py` | `d7233cb3dd6757b52feb7f07cb1b0555` | none | hardening only. Next check is after 00:00 UTC 2026-10-28 |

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

The launch failure is the in-grid spin on a plain launch of one CTA per SM. Synccheck adds registers and aborts CTAs on the barrier trap, so residency drops, the counter never reaches `gridDim.x`, and the driver returns launch-failed. Memcheck job `0103-vj-memcheck` was clean: ERROR SUMMARY 0, rc 0. The same kernel passes the judge. Cooperative launch is the fix for the residency requirement. Under synccheck it can still refuse the launch if the tool drops occupancy below one block per SM; that is a tool failure, not a silent hang. Not re-run after the patch (no H200 in this session).

## Non-determinism

Small builds atomicAdd a sum of squares from several warps. Making that a deterministic reduction would rewrite the epilogue. Not done.

H200 job `0115-vj-soak-mag`, 400 replays, every replay still inside the 1.5% check: bs1 mismatched 190/400, max rel L2 4.25e-5; bs8 359/400, max rel L2 5.71e-5; bs16 320/400, max rel L2 1.37e-5; bs32 0 mismatches. Memcheck job 0103 (2 replays) saw the same pattern at a smaller sample and zero sanitizer errors. The prepare guard prints three graph replays at M=1, 8, 16 and does not fail them for a spread of this size.

## Extras

Not measured on this rebase. Reject until a paired ratio ≤ 0.97: r20 wsk at bs ≥ 91 (H200 says vjeux already wins at bs256), r19 mkw for M above 362. Do not share scratch or generation counters with those kernels. Do not port r21 or r21k.

## Budget

This problem used its last 2026-10-27 check on `8d31dd9e37164978` (platform 20/20). After 00:00 UTC 2026-10-28, at most 6 checks until 00:00 UTC 2026-10-29. One team job at a time. Never `okc submit` or `okc withdraw`.
