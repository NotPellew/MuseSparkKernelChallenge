# Prefill rebase handoff

Updated 2026-10-28 11:06 UTC. **FROZEN: `cand_vj_hard2b.py`.** md5 `ee8a93c75a106333db0f57da9adab355`. Do not submit. Do not edit `cand_vj_hard2b.py`, `cand_vj_hard1.py`, or `cand_vj_base.py`. Exact check `4ebcc12612794788` passed **1.8007× [1.774, 1.828]**, score_us 215142.32, prepare_s 54.035, 5/5. Detail is in `REVIEW_hard2.md`.

hard2b is base plus the required `NP_READ_PROXY_FENCE`. On judge CUDA 13.0 the macro is empty. Whole-TU cubins match base (jobs 0366, 0367, `FULLTU_CODE_IDENTICAL 1`). Speed versus base is NOISE on every scored shape (job 0371, geomean 1.0001 [0.9996, 1.0007]). Numeric, soak, and synccheck passed on the real file (job 0326). The 5.2% figures from `vj_ab.py run` after 03:17 UTC are base versus hard1, because that tool deleted `AB_B_PATH`. hard1's job 0231 remains a real full-fence loss of 1.0525.

The sections below are the hard1 record. hard1 is no longer the freeze.

## File

- `problems/prefill_layer/rebase/cand_vj_hard1.py`
- md5 `56236d80a81850936abf15f13f369334`
- sha256 `b8fab1af881165370f54c4b489a16ad473f4d7eb64b749db67b0f6733c0656fe`
- content hash `ce8cf6d3a67ba878282f4a33aa28daff646a4560f55d7aac4a86c079199ea611`
- Check `8ea3e7d8aeb143fb`, 2026-10-28 06:01:37Z–06:05:25Z, **pass 1.698× [1.673, 1.724]**, score_us 228142.57, baseline_us 387403.9, 5/5, prepare_s **52.811**.
- Versus frozen-base check `76bc6f9c` (1.7917×, score_us 216219.57): score_us is **+5.5%**. The dev-box A/B says that cost is the fence.

## The one kernel change

`rel_sync()` emits `fence.proxy.async.shared::cta` on sm_90, on every lane, before the empty mbarrier arrive. `MOE_ALLLANE_RELEASE` stays 1. `MOE_PROXY_FENCE` stays 0. No cooperative launch.

Not added, after reading the sm_90 path:

- No GEMM1→GEMM2 global proxy fence. kind==0 writer (`cand_vj_base.py` 2581–2586) already does `cp.async.bulk.wait_group` + `fence.proxy.async.global` + `fence.acq_rel.gpu` + `atomicAdd`. The GEMM2 reader (2507–2511) does `ld.acquire.gpu` + `fence.proxy.async.global` before `bulk_g2s`. kind==1 is the GEMM2 epilogue (generic uint4 stores, `fence.acq_rel.gpu` only) and is not a later TMA source in this kernel.
- Separate observation, not a hunk: GEMM1 `!second` TMA-reads `p.xt`, which `moe_gather_kernel` wrote in a previous kernel. That reader does not emit `fence.proxy.async.global`. The two kernels use PDL. DeepSeek's cited in-kernel pair is the kind==0 path, and it is present.
- No attention `release_stage` fence. sm_90 `issue_qk` (4086–4106) and `issue_pv` (4728–4745) use wgmma descriptors. Generic `kst[]` / `vst[]` reads are in the sm80 `#else` / `emul_qk` block. `release_stage` (4787–4790) stays `__syncwarp` plus lane-0 `mbar_arrive`.

## Gates before the check

Job `0231-prefill-hard1-gate` (okc-h200p, rc 0, 05:56:54Z–06:00:07Z).

Numeric vs `reference.py`, seed 4242, base and hard1, both `ok=True`, same relative L2 on every case. `boundary_rc=0` at T=3012, `boundary_rc=1` at T=16384 (MODE 1+2, `BND_RC_MIN_T=8192`). The five correctness tests never reach T≥8192.

| case | boundary_rc | residual rel L2 | bound |
|---|---|---:|---:|
| T=3012 ctx 80000 full | 0 | 5.678e-02 | 0.140 |
| T=3012 ctx 80000 sliding | 0 | 3.986e-02 | 0.093 |
| T=16384 ctx 0 full | 1 | 2.126e-02 | 0.044 |
| T=16384 ctx 32768 sliding | 1 | 3.144e-02 | 0.069 |
| T=16384 ctx 32768 full | 1 | 5.276e-02 | 0.125 |
| T=16384 ctx 65536 full | 1 | 5.455e-02 | 0.129 |

Soak: hard1, 4 seeds, T=753 sliding ctx 4096, T=753 full ctx 3000, T=128 page-64 outliers. `SOAK_FAILS 0`.

A/B: `dev/tools/vj_ab.py run prefill --blocks 5 --reps 24`. JSON `rebase/ab_hard1/hard1.json`. abstat geomean B/A **1.0525 [1.0515, 1.0535]**, A/A geo 0.9996, band ±0.20%. **VERDICT: REAL LOSS on every scored shape** (1.0322 to 1.0739). The fence stays. It is the whole diff.

Graph reference on A/B block 0, all 8 scored shapes, base and hard1: `ok=True`.

Synccheck `SYNC_PAGE64=small`, `--kernel-name-exclude regex=flash`, tune and Flash validator skipped: page-64 outliers (batch 1, ctx 256, q_len 64) and sliding q_len 128. `SYNC_CLEAN`, `ERROR SUMMARY: 0 errors`, both `ok=True`. The full TASK.md page-64 outliers case (batch 3, ctx 5000, q_len 200) was not rerun. Job 0211 died inside that case at 45 minutes.

## Checks

| when | id | file | result |
|---|---|---|---|
| 2026-10-28 00:49 UTC | `76bc6f9c3f55495d` | `cand_vj_base.py` | 1.7917× [1.765, 1.819], not the freeze |
| 2026-10-28 06:01 UTC | `8ea3e7d8aeb143fb` | `cand_vj_hard1.py` | 1.698× [1.673, 1.724] pass. Historical. Not the freeze after hard2b. |
| 2026-10-28 11:06 UTC | `4ebcc12612794788` | `cand_vj_hard2b.py` | **1.8007× [1.774, 1.828] pass, FROZEN.** score_us 215142.32. Check, not a submit. |

No submit. Efficiency knobs (nearby T, parallel build, ATTN_PF_MAX_T / POOL_SM_RESERVE / ROUTER_SERIAL_MIN / LT_PIN) stay after this freeze, and only abstat decides them.
