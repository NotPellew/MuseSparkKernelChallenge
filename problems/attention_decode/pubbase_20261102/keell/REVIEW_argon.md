# Pre-check G3 Review: `cand_keell_p.py` (`muse_attention_decode`)

- **Reviewer:** Gemini 4 Argon (`google/gemini-4-argon`, non-Anthropic cross-vendor review for Opus 5.5 build)
- **Timestamp:** 2026-11-02 11:18 UTC (`date -u`)
- **Target:** `problems/attention_decode/pubbase_20261102/keell/cand_keell_p.py`
- **MD5:** `2426fa207b5ce607d4e329a619ec3871` (**MEASURED**, verified against `cand_keell_orig.py` `86058fd8f70886b96e9280e6f9129d21` and `make_keell_p.py`)
- **Verdict:** **CLEAN** (OK to run `okc check`)

## Blockers

None.

## Verification of Focus Areas

1. **ZhimaoL routes (`wst`, `vfg`, `vp2`), Schraudolph `exp`, and FP16 score/partial accumulation (F1, F2):**
   - `ZH_ENABLE = False` (`cand_keell_p.py:3305`) gates both `_zh_start_builds()` (`cand_keell_p.py:5785–5787`) and `_zh_route()` (`cand_keell_p.py:5831–5832`). Neither `wst` nor `vfg`/`vp2` is compiled into `_ZH` or reachable by any scored or test shape.
   - All shapes route through `_vj_kernel_fn(data)` (`cand_keell_p.py:5908`), which calls `_launch(data)` (vjeux sm_90a CUDA path) or `_fallback(data)`.
   - In `CUDA_SRC`, exponential calls use hardware `ex2.approx.ftz.f32` (`cand_keell_p.py:300–304`), and all tensor-core MMAs accumulate in FP32 (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` at `cand_keell_p.py:346` for `L == 1` QK and PV; `wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3` at `cand_keell_p.py:431, 445` and `m64n72k32.f32.e4m3.e4m3` at `cand_keell_p.py:466` for `L == 8` QK and PV). Split-K partials accumulate in FP32 in shared/DSMEM and global `ws_acc`/`ws_l`.
2. **SGLang BF16 activation boundaries (F3–F7) vs `baseline.py` and `bf16_boundary_v2`:**
   - **Q and K after RMSNorm (F3) and after RoPE (F4):** `qk_bf16_rn` (`__bfloat162float(__float2bfloat16_rn(x))`, `cand_keell_p.py:336–338`) is applied in all three native paths—`QDIR` Q (`cand_keell_p.py:1451, 1464`), generic Q (`cand_keell_p.py:1491, 1504`), and new K (`cand_keell_p.py:1556, 1569`)—matching `bf16_boundary_v2/board.py:2604, 2617, 2648, 2661, 2714, 2727` byte-for-byte. When `p.rope == 0`, the second `qk_bf16_rn` is applied to an already-BF16 float and is strictly idempotent (no double rounding). In generic `L == 8` (`WS == true`), staging completed BF16 `x` with `qsc = 1.f` through FP16 (`pack_h2`) before `pack_e4m3x4` is exact (every finite BF16 is exact in FP16).
   - **Scaled K and V before E4M3 cache write (F5):** `to_e4m3(qk_bf16_rn(x[e] * sc))` (`cand_keell_p.py:1578–1579`) rounds `k / k_scale` and `v / v_scale` to BF16 before the E4M3 cast, matching `baseline.py:100–103` (where 2D BF16 divided by 0D FP32 scale produces BF16 before `.to(FP8)`) and `bf16_boundary_v2/board.py:2736–2737`. When `kv_scale == 1.0`, `sc == 1.0f` and `qk_bf16_rn` on already-BF16 `x` is idempotent.
   - **Attention output `O` before `rms_norm_gate` (F6):** `pr8(x)` (`cand_keell_p.py:332–334`) rounds the normalized attention output `a * inv` to BF16 before the RMSNorm sum-of-squares and gate multiplication at all 5 finalize sites (`cluster_finish` `cand_keell_p.py:809`, `fin_nc1` `cand_keell_p.py:964–965`, per-request coop `cand_keell_p.py:2401`, per-request last-CTA `cand_keell_p.py:2447`, `flat_finalize` `cand_keell_p.py:2540`), matching `baseline.py:129` (`out.to(torch.bfloat16)` into `rms_norm_gate`) and decode's `stack10r2 B2`.
   - **Python `_fallback` (F7):** Rounds Q and K to BF16 after RMSNorm (`cand_keell_p.py:3242–3243`) and after RoPE (`cand_keell_p.py:3246–3247`), moves `qk_scale_factor` into the softmax scale (`cand_keell_p.py:3265`), rounds scaled K and V to BF16 before `.to(torch.float8_e4m3fn)` (`cand_keell_p.py:3254–3255`), and stores `out[b]` into a `torch.bfloat16` buffer (`cand_keell_p.py:3257, 3267`) before `_rms(out)`.
3. **`[bulk]` split-K merge async ordering and missing K2 fence:**
   - **Intra-launch ordering (`[bulk]`, `cand_keell_p.py:2269–2331`):** Active when `PADWS` (`L == 1 && !FLAT && !ONE`). Warps 0–1 write 16 rows × 72 floats into `pbuf` (`S.v`, 4,608 B, 16B-aligned, with column 64 set to `lsum * f` and columns 65–71 zeroed), followed by `fence_proxy_async()` (`fence.proxy.async.shared::cta`) and `csync` (`__syncthreads()`). Thread 0 then issues `cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32`, `cp.async.bulk.commit_group`, `cp.async.bulk.wait_group 0` (waits for global reduction completion, not `.read`), and `fence.proxy.async.global`, followed by `csync` before thread 0's `atom.acq_rel.gpu.global.add.s32` arrival on `p.ws_cnt`. The finalizing CTA(s) acquire `p.ws_cnt`, read `p.ws_acc` via `__ldcg`, and zero columns 0–63 and column 64 (`WSL`). This is properly ordered for single/synced launches and `okc check`.
   - **Missing K2 fence (`cand_keell_p.py:1170`):** In the `L == 1` flat producer loop (`TMAPG_ON`), `load_pages_t(x, pg)` loads `pg[k]` from `S.pidx[slot]` and immediately consumes `pg[k]` in the address calculation of `cp_async16` (`cand_keell_p.py:1140, 1152, 1157`) before `bar.sync 2, NP` (`cand_keell_p.py:1170`). Preflight SASS inspection (**MEASURED**, `receipts/preflight_p_vs_orig.txt`) confirms `war = 0` across all 20 kernels (consume-before-barrier holds in SASS), so it will not fail synced runs.
4. **Every key attended, Q precision, and written KV:**
   - Every key in `[max(0, p - 2047), p]` (sliding) or `[0, p]` (full) is attended across all splits/segments without pruning or top-k skipping.
   - Queries are FP8 E4M3 for `L == 8` and FP16 for `L == 1` (no coarser than E4M3).
   - New K and V are written to `k_cache`/`v_cache` at `cache_loc` (`cand_keell_p.py:1583–1588`) by the unique split per KV pair whose `[start, end)` covers `pos = seq + jj`, and staged into `S.kn`/`S.vn` for any split with `end > seq`.

## Residual Risks (Pre-Submit / Post-Check)

1. **Mandatory 2,000-replay soak before any submit (`[bulk]` + missing K2):** Under the final-push G3 rules, `okc check` may run before the 2,000-replay soak, but because `[bulk]` introduces `cp.reduce.async.bulk` mixed with generic `st.global` workspace zeroing across back-to-back graph replays and omits the K2 `fence.proxy.async.shared::cta`, the 2,000-replay queued-vs-synced soak on H200 is required before any `okc submit`.
2. **Speed vs `hard3` board row (`2.5645x` / check `2.5948x`):** Turning off ZhimaoL's `vp2` (verify-1 sliding) and `wst` (verify-16 full) via F1 likely surrenders most of `cand_keell_orig.py`'s lead over `hard3`, leaving only the `[bulk]` merge and the omitted K2 fence (minus F3–F6 overhead). One `okc check` will measure the exact per-shape delta on `decode 1 full`, `decode 16 sliding`, and `decode 32 sliding`.
3. **Unvalidated device numerics prior to judge check:** Because sm_90a kernels cannot execute locally on the RTX 5070 Ti (sm_120), the F3–F6 CUDA edits are compile- and SASS-verified (`preflight.py` PASS, 0 spills) and match `bf16_boundary_v2/board.py` + `stack10r2 B2`, with runtime numerical validation deferred to `okc check`.
4. **`L == 1` pre-scaled FP16 Q path (`qsc = sl2`):** Inherited from `vjeux`/`hard3` and preserved by `bf16_boundary_v2` (finer than FP8 E4M3, after the required BF16 boundaries).
5. **Non-cooperative host-occupancy check for `coop` finalize (`cand_keell_p.py:2896, 2918`):** Shared with `hard3`; safe on an exclusive GPU (judge), but if ported to decode/serving alongside concurrent streams, K3 (`cudaLaunchAttributeCooperative`) should be carried over as in `stack10r`.
