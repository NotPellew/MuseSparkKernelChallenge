# VJEUX (`muse_attention_decode.py`, v298, check 2.5810x) vs ours (`cand_r12_frozen_d.py`, 2.2469x) — static comparison

**Read-only source:** `/home/yannic/okc_ext/okc-2026/muse_attention_decode.py` (git `3fa2f6b`, single commit). **Ours:** `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_d.py`. No code was copied into the repo.

## 1. TL;DR

- vjeux ships **one CUDA kernel** (`attn_kernel`, warp-specialized producer/consumer, WGMMA m64n64k32 E4M3) plus a host `_plan`/`_launch`. Our row is a **multi-route dispatcher** (Triton K1, SL inline-CUDA, WV9 inline-CUDA, hybrid FA3/h128) selected by `_choice`/`_table_choice` and prepare-time tuning.
- Both are split-KV with an FP32-atomic workspace merge and a "last CTA / cooperative finalize" tail; vjeux's tail also zeroes `ws_cnt` in place (atomic-then-zero — see risks).
- vjeux's likely edge is a single, heavily tuned kernel path: FP8 PV on WGMMA (`OKC_PV8=1`), Q as hi/lo E4M3 (`OKC_QDIRECT`), cp.async 4-stage ring, cluster reductions for sliding, and per-shape `_TUNED` overrides. Our multi-path adds dispatch/launch overhead and leaves some WV9/full-verify work on the table (W1 role budget, W2 drain).
- Estimate (labelled): full-attention loads account for most of the ~0.33x gap; sliding loads are close because our SL route already wins there.

## 2. Kernels per scored call

- **vjeux:** exactly **one** `attn_kernel` launch for every scored shape (`_supported` covers q_len 1/8, tp8, page powers of two; `_fits` guards 32-bit indexing). `_launch` builds the plan and calls `run(...)`. No separate merge kernel; merge + finalize are inside the same kernel (last CTA or cooperative finalize).
- **Ours:** `kernel_fn` picks among:
  - `_run_sl` (inline CUDA `_SL_CU`) for sliding shapes (compact cluster path),
  - `_run_wv9` (inline CUDA `_WV9_CU`) for full verify / full decode at higher batch,
  - `_run_k1` (Triton) for decode,
  - `_run_hybrid` / `_run_h128` (FA3 over BF16/FP8) for shapes where FA3 wins.
  So 1 kernel usually, but sometimes FA3 + fused pre/post Triton kernels, plus a Python-side dispatch.

## 3. Load path

- **vjeux:** `cp.async` (16-byte, `cp.async.cg.shared.global`) into a 4-stage (`STAGES`) smem ring; `cp_commit`/`cp_wait`. `OKC_TMA=0` (TMA not used for KV tiles); `OKC_TMAPG=1` issues page indices by TMA in some producer modes. Scales via `__ldg`. Bulk TMA macros (`bulk_load`, `tma_load_1d`) exist but are gated off for the scored path. Page-table rows gathered by thread indexing, not bulk TMA.
- **Ours:** SL/WV9 use cp.async with mbarriers; Triton K1 uses Triton vector loads; hybrid uses FA3's own loader. Our SL PIPE variant uses cp.async mbarriers per tile.

## 4. MMA

- **vjeux:** WGMMA `m64n64k32` E4M3 (`wgmma_m64n64k32_e4m3_ss` and variants) with QK^T as SS wgmma when `OKC_QSS=1` (q in smem, 8 fewer live regs). PV is FP8 wgmma when `OKC_PV8=1` (P in E4M3, as FA3) — `PV8ON` true in non-profile builds. Also has `mma.sync` fallback for sm_80. Q is a hi/lo E4M3 pair (`OKC_QDIRECT`) for finer precision.
- **Ours:** WV9 uses WGMMA; Triton K1/C1 use `mma.sync` m16n8k32 E4M3; some paths use FP16 PV. Our error-correcting C1 decode uses a hi/lo E4M3 q pair (o12) similar to vjeux's QDIRECT.

## 5. Warp roles

- **vjeux:** 1 producer warpgroup (128 threads, `OKC_NP=128`) issuing cp.async; 2 consumer warpgroups (240 regs via setmaxnreg) running wgmma. `OKC_WGDEC=1`: the two consumer warpgroups sync separately, one per kv head. `OKC_WS=1` producer warpgroup for flat (B>1 full) kernel.
- **Ours:** WV9 similarly producer/consumer warpgroups; SL uses a thread-block cluster per request (8-16 CTAs) with no separate producer/consumer? SL is compact (threads cooperate). Triton K1 is warp-per-row style.

## 6. Split-K / split-KV and merge

- **vjeux:** 
  - Per-request splits: `n_splits` CTAs per (request, kv-pair), each takes a contiguous key range; trailing splits may get no keys and skip merge.
  - Flat mode: grid-wide equal work over all requests' keys end-to-end, with a cooperative finalize (`flat_finalize`) where every CTA normalizes a slice of all rows.
  - Cluster mode (`cs>1`) for sliding: CTAs in a cluster (size 4-16) reduce partials over DSMEM (`cluster_finish`), no workspace atomics for those.
  - Workspace merge: FP32 atomics (`ws_acc`, `ws_l`, `ws_cnt`); `OKC_MERGE2=1` one acq_rel atomic after CTA barrier; `OKC_MERGE3=1` cooperative merges with acq_rel barrier arrive. Last CTA normalizes + applies rmsnorm*sigmoid(gate) + stores, then zeroes `ws_cnt`.
  - `_TUNED` overrides: e.g. (32,8,sliding,1) n_splits=4,nc=1,coop=1; (1,1,full,1) nc=8,coop=1,n_splits=252.
- **Ours:** SL uses a cluster per request with DSMEM merge and **no workspace/atomics** (a key difference); WV9/full uses split-KV with workspace atomics and cooperative finalize; Triton K1 uses split partials to a workspace then a merge kernel.

## 7. Paged KV handling and FP8 KV dequant

- **vjeux:** page table gather: `page_table[b, pos/page] * page + pos % page`; 64-token tiles; K/V rows are 128 bytes (64 dim * 2 heads? actually per kv head 64 bytes? code uses 128). KV cache stays FP8 E4M3; dequant by `k_scale`/`v_scale` applied in MMA accumulation (`vscale` for V, QK scale for Q). New keys/values (sliding/full verify) normalized, RoPE, quantized to FP8 and stored at `cache_loc`; the kernel attends to the exact stored FP8 values from registers.
- **Ours:** same contract; our SL path treats new tokens as continuation of the key sequence and stores them; h128 path views the two 64-dim kv heads as one 128-dim head with block-diagonal q.

## 8. FA3 / cuBLAS use

- **vjeux attention:** none — it is self-contained. No FA3, no cuBLAS in this file. (The prefill file uses FA3/cuBLAS; attention decode does not.)
- **Ours:** heavy use of FA3 (`flash_attn_with_kvcache`) for full attention in hybrid/h128 paths, plus Triton pre/post kernels; SL/WV9 are hand-rolled.

## 9. PDL and graph structure

- **vjeux:** `OKC_PDL=0` by default (PDL off) in this build; macros `pdl_wait`/`pdl_trigger` exist. Host sets `use_pdl` bit in `tma` field only if requested. Graph capture: `_launch` allocates `out` and workspaces per call; no host syncs. The kernel is graph-safe (no `.item()`).
- **Ours:** PDL enabled in some paths (`_post_kernel` PDL, WV merge); our `kernel_fn` allocates outputs per call and is graph-captured by judge. We also have prepare-time tuning at import (disabled by default `TUNE=False`).

## 10. Prepare-time tuning and nearby-shape robustness

- **vjeux:** `_plan` is a deterministic host heuristic (sms, tiles, clusters). `_TUNED` hard-codes wins for 2 shapes. No runtime timing. `_supported`/`_fits` gate fallback to a PyTorch reference (slow) for unsupported shapes. Clusters keep all CTAs resident; empty splits skip merge.
- **Ours:** extensive prepare-time tuning (`_tune`, `_tune_sl`, `_tune_attn` in prefill) graph-replays configs on synthetic inputs; `_heuristic*` tables; F-d specifically widens full-layer coverage to ~141k and sliding verify to b64 for nearby robustness. Our row's robustness is a known strength (F-d nearby fixes).

## 11. Risk patterns to check (H200 tonight)

1. **Atomic-then-zero workspace (Grok-flagged):** vjeux's last CTA does `if (tid == 0) p.ws_cnt[bp] = 0;` after merge; flat_finalize resets counters. Under CUDA-graph replay with fresh inputs this is intended, but any CTA that exits early (empty split) or a non-resident grid can leave stale counts → wrong outputs or hang. Verify with `compute-sanitizer --tool racecheck` and repeated cold-L2 replays.
2. **In-grid waits without cooperative launch:** `flat_finalize` and cluster reductions spin on global counters with `__nanosleep(64)` + `SPIN_CHECK` trap. `_launch` only sets `coop=1` when `n_splits * pairs <= 2*sms`. If a shape's plan misclassifies residency, deadlock. Check `OKC_COOPGUARD` trap behavior and nsys for spin time.
3. **Missing `fence.proxy.async`:** vjeux has `fence_proxy_async()` at V^T writes and new-key stores, but some paths gate it behind `L==8` or `generic`. Confirm every `cp.async`→WGMMA handoff has `fence.proxy.async.shared::cta` (search the compiled SASS for `fence.proxy.async`).
4. **DIAG flags:** many `OKC_*` macros default to experimental values (e.g. `OKC_SPEC=1` speculative seq length verified on device, `OKC_PCHK=1` lazy max, `OKC_COOPGUARD=1`). Ensure none of the `OKC_XP_*` / `OKC_XHALFPV` / `OKC_XNOWAIT` timing-only flags are enabled (they produce wrong results). `OKC_DBGON` must stay 0.

## 12. Where vjeux's lead likely comes from (estimates)

- **Full-attention loads (batch 1/16/32, ctx 80k):** estimated +15–25% from FP8 PV wgmma + Q hi/lo pair + 4-stage cp.async ring + tuned split counts vs our WV9/FA3 h128. These dominate the gap.
- **Sliding loads:** estimated +3–8%; our SL route is already close, but vjeux's cluster reduction + DSMEM merge avoids workspace atomics and the merge tail.
- **Verify (q_len 8):** estimated +10–20% from `OKC_WGDEC` (separate consumer warpgroups per head) + lazy-max (`OKC_LAZYMAX`) + `OKC_PCHK` avoiding per-tile row-max shuffles.
- **Atomic/workspace tail:** estimated +2–5% from in-kernel merge instead of a separate merge pass.

## 13. Measurements tonight's H200 run should take

Trace these kernel names (nsys/ncu):
- `attn_kernel` (the only kernel) — per-shape duration, SM occupancy, tensor-core utilization.
- ncu metrics: `sm__throughput.avg.pct_of_peak_sustained_elapsed`, `dram__throughput.avg.pct_of_peak_sustained_elapsed`, `sm__sass_thread_inst_executed_op_ffma_pred_on.sum`, `smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct`, `l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum`, `fence.proxy.async` count.
- Workspace: track `ws_cnt` (global memory) traffic; merge tail duration.
- Compare against our SL/WV9 kernel names in our profiles (`sl_kernel`, `wv9_kernel`, `k1`).

## 14. Extras that could stack on a rebase (ours)

- Keep F-d's nearby-shape fixes (full-layer span ~141k, sliding verify b64) — port into any vjeux-derived kernel.
- WV9 config tuning (role budget W1) and SL route (PIPE merge) are still open per KB.
- NOFC fence removal is disputed (Astra) — do not ship without spec evidence.
- Atomic-then-zero workspace replacement with cluster DSMEM merge (our SL already does this) is a candidate for full path.<|end|><|start|>startup<|channel|>analysis<|message|>Now prefill markdown.<|end|><|start|>lève to=write<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name="path">
/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/VJEUX_vs_OURS_beam.md