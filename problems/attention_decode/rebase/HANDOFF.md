# Attention rebase handoff

Updated 2026-10-28 04:25 UTC. **Do not submit.** Do not edit `cand_vj_base.py`, `cand_vj_hard.py`, `cand_vj_hard3.py`, or `cand_vj_hard4.py`.

**Frozen now:** `cand_vj_hard4.py` md5 `fb98ce3132e2452e26600492be48f010`. Check `5d600ee2b2e44059` **passed 2.5660× [2.527, 2.604]**, score_us 1467.78, baseline 3766.3, 16/16, no prepare_s. Content hash `5d5310c27ace8c0d2cc9f8cfc3d9b6b4a19f25b1b188272bc88f4b3dc7c63b1a`. Node `n-mcawtvyff5ndtc5n7rfc5engrq`, driver 580.178.04. Versus hard3 2.5948× this is **−1.11%** (judge NEUTRAL, inside 2%). The heavy shapes match hard3 within 0.1% (decode-16 full 86.37 vs 86.34 µs, decode-32 full 166.30 vs 166.21, verify-16 full 100.28 vs 100.06, verify-32 full 183.38 vs 183.33). The short shapes moved by a few tenths of a microsecond, and decode-1 full's speedup fell 2.886× → 2.760× mostly because that shape's baseline moved (31.312 → 30.672 µs) on a different node. `cand_vj_hard3.py` stays frozen and unedited. hard4 is hard3's CUDA plus the q_len 2–7 route.

**Not adopted:** `_TUNED[(1,1,False,1)]` n_splits 264. Job `0203-attn-ns264` rc 0, 2m07s, ended 2026-10-28 04:12:32 UTC. Overall NOISE geomean 1.0060 [1.0041, 1.0080], A/A band ±1.47%. The only changed shape, batch-1 full q_len 1, is REAL LOSS 1.0387 [1.0334, 1.0440]. Its own A/A is 1.0323 (blocks 1.022–1.039) and the A/B blocks are 1.033–1.052, so 264 is not faster than the second-load artifact. 252 stays. JSON: `rebase/ab_ns264/ns264.json`.

**q_len 2–7 is in hard4.** Job `0202-attn-qlen2` rc 0. Nearby REAL WINS versus the hard3 torch fallback, both checks ok: q_len 4 full ctx 120k batch 2 **0.0042**, q_len 2 full **0.0083**, q_len 7 sliding **0.0050**. Eager `QLEN_OK` and, on the freeze file, job `0205` graph replay after `empty_cache` (`QLEN_GRAPH_OK`) plus scored soak `SOAK_ALL_OK` (bitwise drift peak_rel ≤ 3.5e-5, reference still true). The scored batch-1 full flag on 0202 (AB 1.0340 vs that shape's A/A 1.0273) is the second-load artifact. That path does not run the pad route. JSON: `rebase/ab_qlen/qlen.json`.

**Per-hunk split (job `0156`).** K2 page-index fence: overall NOISE 1.0031, batch-1 full REAL LOSS 1.0244. Required. It stays. K3 cooperative launch: REAL LOSS geomean 1.0087, batch-1 full 1.0878, batch-16 sliding 1.0207. Avoidable. Dropped. hard3 and hard4 do not add it back. K5 stays off.

`0205-attn-h4-gate` rc 1 is the classifier, not a new defect. QLEN_OK, QLEN_GRAPH_OK, SOAK_ALL_OK. Synccheck `SYNC_RC:1` is the upstream flat kernel `attn_kernel<(int)8, (bool)1, (int)0>` at `+0x153a0`, 5504 errors, `SYNC_DONE` 0 and 1 ok. The sanitizer then reports `cudaErrorLaunchFailure`, the same abort class as `0063`.

Post-midnight attention checks: 3 of 6 (`300271652ea243a0` hard, `2c03677732454b72` hard3, `5d600ee2b2e44059` hard4). Three remain. Do not re-check hard4.

Earlier status, 2026-10-28 01:53 UTC. **REAL LOSS reopens the "no regression" claim.** Do not edit `cand_vj_base.py` (check `8b38dff903be45ae`) or `cand_vj_hard.py` (check `300271652ea243a0`). Reviews are on those bytes. Argon and DeepSeek correctness are both CLEAN WITH NITS. The header "Not frozen" must stay (Argon N1, DeepSeek N1). K5 stays off. Gemini's efficiency note estimates ~0 hardening cost; job `0116` overrides that. Do not try `--use_fast_math`.

DeepSeek review: `dev/research/REVIEW_attn_hard_correctness_deepseek_2026-10-28.md`. Seven nits, none blocking. N5: `_supported` admits only `q_len in (1, 8)`, so nearby `batch 2, ctx 120000, q_len 4` (and any other q_len) takes the upstream torch `_fallback`. That path is correct and slow, and it is unchanged from base. After hard3, route q_len 2–7 onto the q_len 8 kernel, or onto the F-d nearby route, as its own extra. Adopt it only as an abstat REAL WIN with a correctness gate. Do not do it before hard3, and do not edit the frozen file to do it.

Generic-global to TMA audit of `cand_vj_base.py`, same question as the MoE WGS publication: there is no intra-kernel handoff. `bulk_load` reads `page_table`, an input. `tma_row` and `cp.async` read historical `k_cache` and `v_cache`. New KV rows are generic global stores, and this kernel copies those rows from shared `S.kn` / `S.vn` rather than TMA-loading the bytes it just stored. The merge workspace `ws_acc` is generic FP32 atomics and generic loads. The only `fence.proxy.async` is `shared::cta`. No new attention fence file.

Job `0156-ab-attn-hunks` finished 2026-10-28 01:49 UTC, rc 0, 4m48s. Five blocks, 24 reps, shared A/A band ±0.55% (A/A geo 1.0032). Every reference check passed. JSON: `rebase/ab_hunks/`.

| hunk | geomean B/A | 95% CI | verdict |
|---|---:|---|---|
| k2 (page-index fence) | 1.0031 | [0.9976, 1.0086] | overall NOISE, batch-1 full q_len 1 **1.0244** [1.0013, 1.0481] REAL LOSS. batch-1 sliding 0.9925 REAL WIN. The other ten shapes NOISE. Required ordering fence: it stays |
| k3 (cooperative launch) | 1.0087 | [1.0029, 1.0144] | REAL LOSS. batch-1 full q_len 1 **1.0878** [1.0801, 1.0955]; batch-16 sliding q_len 1 **1.0207** [1.0119, 1.0295]. Dropped |

The 0116 decode-1 full loss (1.0885) is the cooperative launch. K2 stays. K3 stays out.

`cand_vj_hard3.py` md5 `8c222e4322b21dd8276caeada0aea432` is base plus K2 only. No K3, no K5, no `prepare()`, no global proxy fence. **Frozen.** Do not edit it. Do not submit.

`0186-attn-h3-gate` finished 2026-10-28 02:27:07 UTC, rc 0, 3m17s. Synccheck `SYNC_RC:1` is the same upstream class as `0063`: divergent barrier only in `attn_kernel<8, true, 0>` at `+0x153a0`, 6080 errors, `SYNC_DONE` 0 and 1 ok, no warpgroup lines. Soak `SOAK_ALL_OK`, 12/12 at 2000 replays. Exact-file A/B: overall **NOISE** geomean 1.0058 [1.0006, 1.0110], A/A ±0.76%, with per-shape REAL LOSS on batch-1 full **1.0288** [1.0182, 1.0395] and batch-16 sliding **1.0327** [1.0094, 1.0564]. Those two stay: they are the K2 fence. K3 stays out. JSON: `rebase/ab_hard3/hard3.json`.

Exact-file check `2c03677732454b72` **passed 2.5948× [2.556, 2.634]**, score_us 1451.46, baseline 3766.3, 16/16, no `prepare_s`. Content hash `b7d6809c25149d9b1d6e155de645ebbf383f97f021691835464973961789e654`. Versus base 2.5530× that is **+1.64%** (judge NEUTRAL, inside 2%). Versus `cand_vj_hard.py` 2.5678× it is +1.05%. Versus published 2.5810× it is +0.53%. The dev-box per-shape losses stand; the judge band is not the loss test. Decode-1 full median is 10.850 µs (hard was 12.163, base 11.096).

q_len 2–7 is frozen in `cand_vj_hard4.py` (see the top of this file). n_splits 264 was measured and is not in it. The sliding verify split sweep is still an extra, only as an abstat REAL WIN. Do not edit `cand_vj_hard3.py` or `cand_vj_hard4.py` to do it.

Job `0116-ab-attn-h` finished 2026-10-28 01:04:25 UTC, rc 0, 5 blocks, 24 reps. **VERDICT: REAL LOSS.** geomean B/A 1.0076, 95% CI [1.0039, 1.0112], A/A band ±0.48% (A/A geo 1.0004). REAL LOSS shapes: batch 1 full q_len 1 **1.0885** [1.0738, 1.1035]; batch 32 sliding q_len 1 **1.0177** [1.0079, 1.0276]. The other ten shapes are NOISE. Reference checks ok. JSON: `rebase/ab_hard.json`.

Hunk files (new, not the review file): `cand_vj_h_k2.py` (page-index fence only), `cand_vj_h_k3.py` (cooperative launch only). One batched dev-box job, 5 blocks each, shared A/A. After hard3, and only as an abstat REAL WIN: `_TUNED[(1,1,False,1)]` n_splits 264 instead of 252, then a sliding verify-16/32 split sweep (132 vs 128). Not before the hunk verdict.

## Done

- `cand_vj_base.py` md5 `5c05547772c26067c09f69a5276f0a09`. Unmodified vjeux kernel, Apache-2.0 header, no `prepare()`. Check `8b38dff903be45ae` **passed 2.5530× [2.515, 2.603]**, score_us 1475.26, 16/16, no `prepare_s` (no setup record). −1.09% vs published vjeux 2.5810× (inside 2% noise). Above our board 2.2469×. Per-shape table is in `NOTES.md`. The monitor has exited.
- Atomic-then-zero audit: intra-kernel order is the CUTLASS semaphore (`OKC_MERGE2`/`OKC_MERGE3` default on). Cross-replay remains a soak question. Do not rewrite the merge unless a 2000-replay soak misses.
- In-grid spins run only when `p.coop` is set. The host drops that flag when occupancy cannot cover the grid (`OKC_COOPGUARD`). The non-cluster, non-PDL launch is still a triple-chevron, not `cudaLaunchAttributeCooperative`. Adding the attribute only on launches that already set `q.coop` does not change the finalize path. Time it on the H200 before a judge check: several coop shapes are near 11 µs.

## Hard file (frozen)

`cand_vj_hard.py` md5 `87b4ea6fd6bf4c6d5d80642be7d4565b`. Check `300271652ea243a0` **pass 2.5678× [2.529, 2.606]**, score_us 1466.75, 16/16, no `prepare_s`. **+0.58%** vs base 2.5530× (NEUTRAL). −0.51% vs published 2.5810×. Content hash `b910d597b36f544ccf386076265ce1d7c09e5f3f1f04a5e48d20693de8589bd5`.

K2 and K3 only. K5 is not applied (decode jobs 0041 and 0050). H200 `0063` showed only the upstream flat-kernel barrier class. `0069` ratios 1.0135, 0.9949, 1.0098, 0.9958, reference soak passed.

## Next

1. Orchestrator: one efficiency review and two correctness reviews of `cand_vj_hard.py`. This lane does not submit.
2. MoE `cand_vj_hard2.py` stays frozen (`37b6ba05f30f4ce0`). Do not edit it.
3. Prefill base check is next, one job, after this attention check has finished. F-d stays off until a paired lab ratio is ≤ 0.97.

## Checks used

| when | id | file | result |
|---|---|---|---|
| 2026-10-27 23:25 UTC | `8b38dff903be45ae` | `cand_vj_base.py` | 2.5530× pass, no prepare_s |
| 2026-10-28 00:36 UTC | `300271652ea243a0` | `cand_vj_hard.py` | **2.5678× [2.529, 2.606] pass**, no prepare_s. Review bytes. Header stays "Not frozen" |
| 2026-10-28 02:35 UTC | `2c03677732454b72` | `cand_vj_hard3.py` | **2.5948× [2.556, 2.634] pass, FROZEN**, no prepare_s. Judge NEUTRAL vs base (+1.64%). Dev-box per-shape REAL LOSS on the K2 fence. CUDA review bytes. Do not edit |
| 2026-10-28 04:24 UTC | `5d600ee2b2e44059` | `cand_vj_hard4.py` | **2.5660× [2.527, 2.604] pass, FROZEN**, no prepare_s. −1.11% vs hard3, judge NEUTRAL. q_len 2–7 route. n_splits 264 not included |

Post-midnight cap: 6, used 3, through 2026-10-29 00:00 UTC. The pre-midnight base check does not count. Three remain. Do not re-check hard4.
