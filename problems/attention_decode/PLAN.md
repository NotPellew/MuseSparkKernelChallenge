# muse_attention_decode: plan (PLAN stage, 0 of 4 checks used)

Target: about 2.4–2.8x geomean (leader 2.37x, median 1.37x; SGLang is 3766 us per step, a geomean over loads).
How: one fused kernel per call, replacing SGLang's 8–9 launches, and a full-layer gather
that reads each token's 128-byte K row and 128-byte V row (both KV heads) once for all 16 query heads and all L tokens.

## 1. Facts that drive the design

- Bytes per cached token: K 128 B + V 128 B (2 kv heads x 64 dims x FP8), stored as random 128 B rows (page 1,
  `randperm` over the whole pool). Page table: 4 B per token.
- KV bytes moved per call. Sliding (2048 window): B=1 0.52 MB, B=16 8.4 MB, B=32 16.8 MB.
  Full (mean ctx 80K): B=1 20.5 MB, B=16 328 MB, B=32 655 MB.
- Verify full B=32: 84 GFLOP (QK+PV). That is 85 us at the 989 TF BF16 peak, or 42 us with FP8 wgmma.
  It also needs 328 M exp2, about 85 us of MUFU at 16/clk/SM. So verify-full is close to the memory time (150–190 us)
  and needs good overlap. Decode needs 1/8 of that compute and is purely memory/latency bound.
- Tolerance is generous. The scored bound is about 0.116 (the reference's FP8-query error is about 0.04, measured locally).
  FP8 q (allowed) and FP8 or FP16 P are fine.
- No `prepare()` in this problem: `kernel_fn(data)` only. The tuning sweep must run at module import
  (TUNE=True only in check candidates, guarded by `torch.cuda.is_available()` and try/except, with a budget of 150 s or less).
  The final submission is frozen with TUNE=False.

## 2. SGLang baseline: kernel sequence and where its time goes (estimates; check 1 measures them)

Sequence per call (baseline.py, with FA3 from sgl-attn @ f89bc230, sources read under /tmp/ad_src_fa3):
1. `_qk_rms_norm_fwd_kernel` (Triton, PDL): q/k RMSNorm, plus RoPE on sliding layers. Writes q bf16 and k bf16.
2. `k.to(fp8)` (elementwise).
3. `v.to(fp8)` (strided copy + cast).
4. `store_cache` (JIT CUDA).
5. `q.to(fp8)` (elementwise).
6. FA3 `prepare_varlen_num_blocks` (skipped only on full-decode, where `scheduler_metadata` is given).
7. FA3 `flash_fwd`: PagedKVNonTMA, so it gathers **64 B per (token, kv head)** with cp.async from a producer warpgroup.
   It uses PackGQA and one MMA warpgroup on a 64x128 FP8 tile (only 8 of 64 rows are real on decode), **kStages=2**,
   and transposes V in smem for FP8. The dynamic split (blocks_per_sm = ceil(total_blocks x 1.1 x h_k / 132)) gives about 1 wave:
   full d1 57 splits (114 CTAs), d16 4 (128), d32 2 (128), v16 4 (128), v32 2 (128).
   Sliding: d1 15 splits (30 CTAs), d16 4 (128), d32 2 (128).
8. FA3 `flash_fwd_combine` (every scored shape has splits > 1).
9. `rms_norm_gate` (JIT CUDA, PDL).

That is 9 launches on sliding and full-verify, 8 on full-decode.

Estimated composition (us). The task notes about 2.3 us fixed cost for a lone kernel; each extra tiny kernel adds about 1.5–2.5 us.

| shape | KV MB | floor | SGLang non-FA3 (7 small) | FA3 main+combine | est. SGLang total | our target |
|---|---|---|---|---|---|---|
| d1 sliding | 0.5 | 0.1 | ~16–19 | ~4–6 | 20–28 | 4.5–6 |
| d16 sliding | 8.4 | 1.6 | ~16–19 | ~5–8 | 22–28 | 5–7 |
| d32 sliding | 16.8 | 3.3 | ~16–19 | ~7–11 | 24–30 | 6–9 |
| d1 full | 20.5 | 4.3 | ~13–16 | ~10–18 | 25–35 | 8–11 |
| d16 full | 328 | 63 | ~13–16 | ~115–175 (1.9–2.8 TB/s) | 130–190 | 90–115 |
| d32 full | 655 | 126 | ~13–16 | ~230–355 | 240–370 | 175–220 |
| verify (each) | same | ~same | same + 1 | +5–15% | +5–15% | +5–15% |

Consistency check: plugging totals into the 6 load sums (46 x sliding + 16 x full) gives a geomean of 3766 us only if
sliding is about 25–30 us and full B=16/32 runs at about 1.7–2.0 TB/s effective. The likely reason is FA3's 64 B gathers plus a 2-stage pipeline at one CTA per SM.
So the headroom is about 4x on sliding layers (launch count) and about 1.5–2x on full B=16/32 (gather efficiency).
**Check 1 replaces these estimates with measurements.** The judge prints SGLang's time per shape, and the import sweep times FA3 alone.

## 3. Design

### K1: single fused Triton kernel (all shapes; locally testable on sm_120, cross-compiles for sm_90)
Grid: (NSPLIT, B x Hkv/HPC). HPC is the number of KV heads per CTA (1 or 2; 2 means 128 B contiguous rows). Each CTA:
1. **Prologue.** Load its q rows from `qkv` (L x 8·HPC heads), fp32 RMSNorm.
   On sliding layers apply in-kernel RoPE: angle = fp32(pos) x inv_freq, using an inv_freq table built like the reference,
   then libdevice cos/sin. Keep q as FP8 E4M3 of the normalized q (fold 5.473·(1/8)·log2e·k_scale into the logit scale)
   or as FP16 (sweep variant). This is issued alongside the `seq_lens` and page-table loads.
2. **Split range** over cached keys [lo, seq). lo = seq-2047 on sliding (0 on full).
   chunk = cdiv(cdiv(n, NSPLIT), BLOCK_N)·BLOCK_N, computed from `seq_lens` in-kernel, so nothing is value-dependent on the host.
3. **Main loop** (tl.range, num_stages 2–4). Page-table entries feed row addresses (page 1: row = entry; page P: entry·P + pos%P).
   Gather the K tile and then the V tile (FP8), QK dot (FP8 or FP16 MMA), exp2 online softmax, PV dot.
   Decode (M=8 per head): use the K_cat trick. Treat the [N tokens x 128 B] tile as [2N, 64] and compute one M=16 dot
   (both heads' q rows), masking cross-head entries. That is mma.sync M=16 with the same waste as padding.
   Verify (M=64 per head): two per-head [64,64]x[64,N] dots, which use wgmma on Hopper (checked: sm_90 PTX shows wgmma).
   Masks are causal inside the block and per-row window start (token j sees [seq+j-2047, seq+j]). The "edges" tests check the window boundaries exactly.
4. **New tokens** are handled in-register by split NSPLIT-1. k = fp8(rope(rms(k_raw))/k_scale), v = fp8(v_raw/v_scale).
   That CTA stores them at `cache_loc` and attends to the same FP8 values as an extra 16-row tile. No other CTA reads those rows, so there is no race.
5. **Combine + epilogue.** If NSPLIT == 1, finalize directly. Otherwise store the partial (o, lse) to a static workspace, tl.debug_barrier,
   then atomic_add(counter, acq_rel). The last arriving CTA merges the splits in fixed order (deterministic). It multiplies by v_scale,
   applies per-head RMSNorm(64) x sigmoid(gate) (gate prefetched), stores bf16, and resets the counter.
   This self-resetting counter pattern is already proven on this judge (bf16 cand_tune2). The workspace and counters are allocated at import, not per call.
Launches per call: **1** (vs 8–9).

### H: hybrid fallback (where K1 loses to FA3, e.g. verify-full if compute-limited)
Fused pre-kernel (norm + RoPE + kv FP8 store + q FP8, one Triton launch; SGLang's FusedQKNorm `HAS_KV_STORE` is upstream prior art),
then FA3 `flash_attn_with_kvcache` (pass `scheduler_metadata` when given), then a fused post norm-gate.
That is 3–5 launches instead of 8–9. It is gated on `sgl_kernel` import; locally it falls back to K1.

## 4. Ranked wins

| id | win | expected gain | shapes | risk | local test | Hopper |
|---|---|---|---|---|---|---|
| W1 | K1 on sliding layers: 9 launches to 1, in-kernel combine + norm-gate | sliding 20–30 us to 4.5–9 us (3–5x). About 1.6x geomean alone (decode1/verify1 loads about 2.5–3.5x, B=16/32 loads about 1.2–1.35x) | all 6 sliding | low–med: latency chain (seq, then page table, then KV, then atomic/combine), split choice | yes (correctness, sm_90 compile) | timing/sweep |
| W2 | K1 on full layers: 2 heads per CTA (128 B rows), 3–4 stage gather pipeline, multi-wave grid | full B=16/32 1.4–1.9x (if FA3 is at about 1.8–2.5 TB/s vs about 3.5–4 achievable). Full B=1 about 2.5–3x (launch count). About 1.4x geomean on top of W1 | all 6 full | med: Triton gather pipelining efficiency; verify compute (MUFU/MMA) overlap | yes (correctness) | tuning, ncu |
| W3 | Hybrid H for any shape where K1 loses (pre-fusion + FA3 + post) | -4 to -5 launches, about 8–10 us per call: full B=1 about 1.5x, full B=16/32 +4–7% | fallback per shape | low (FA3 unchanged) | pre/post only | FA3 integration |
| W4 | Verify-full compute trims: FA4 conditional rescale (rescale only when the max grows by more than 8 in log2, exact), FP8 QK MMA, FP8 vs FP16 PV, BLOCK_N/warps, optional poly-exp2 offload | 1.1–1.3x on verify full B=16/32 if compute-bound (check 1 shows it) | v16/v32 full | med | yes | yes |
| W5 | Split/wave tuning per shape (NSPLIT x BLOCK_N x warps x stages x HPC), in-import sweep | 5–20% per shape over heuristics | all | low | no | sweep |
| W6 | Load balance for agentic +-7.5% lengths (token-proportional splits, LPT order) | 2–5% on full B=16/32 | full B>1 | low | yes | timing |
| W7 | PDL between launches (hybrid path only), split-free sliding B=32 (NSPLIT=1 skips the combine round trip) | about 0.5–1 us per boundary | hybrid / sliding B=32 | low | no | timing |

Combined target is 2.4–2.8x. If FA3 is actually near the gather ceiling, W2 shrinks to about 1.1x and we land around 2.0x.

## 5. Local verification before every check (no exceptions)
- `harness_ad.py <cand> --set all --graph` runs the 16 judge tests, 12 scored shapes and 11 nearby shapes
  (batch 8/24/48, ctx 1–120K, page 1/16/64, kv_scale 1/64, q_len 4, dp heads) through `reference.check_implementation`.
  It also replays a CUDA graph twice on fresh inputs copied into the captured tensors, which catches stale counters or workspace. Use 2+ seeds.
  Run under `flock /tmp/okc_gpu.lock`, each command under 5 minutes.
- Hopper static check: `triton.compile(ASTSource(...), target=GPUTarget("cuda", 90, 32))` for every swept config.
  Verify wgmma on the verify path, no spills (n_regs/n_spills), and the smem fit. The probe in /tmp/ad_probe works locally.
- In-sweep self-check: each config's output is compared against an fp32 torch implementation inside the candidate
  (never reference.py) before timing. Failing configs are dropped and logged.

## 6. Check plan (cap 4)
Each check is a cand_*.py that has passed section 5. The import sweep (TUNE=True) builds synthetic inputs for the 12 scored shapes
with its own generator: one shared 0.7 GB FP8 pool, random page perms, agentic lengths.
It times each candidate the way the judge does (CUDA-graph replay, a 512 MB read before each replay, median of 11+, empty-graph cost subtracted),
prints one compact table (under 8 KB), and uses the per-shape winner. Each shape's choice is independent, so per-shape rows in the judge table are separable.

1. **Check 1 (calibration + K1 v1)**, cand_fused_v1.py.
   Calibration: empty graph; pure gather-BW kernel on the d32-full pool at 64 B (1 head) vs 128 B (2 heads) rows, which is our ceiling;
   the SGLang replica sequence total and FA3-only time per scored shape (if sglang imports).
   Configs: sliding NSPLIT {1,2,4,8,16,32} x BLOCK_N {32,64} x stages {2,3}; full-decode NSPLIT so CTAs are about {1,2,4,8} x 132 waves, x BLOCK_N {64,128} x warps {4,8} x HPC {1,2};
   full-verify BLOCK_N {32,64} x warps {4,8} x PV {fp8,fp16} x HPC {1,2}; plus hybrid H. About 40 compiles, 150 s or less.
   Output: the true baseline breakdown, the gather ceiling, and a K1 vs FA3 verdict per shape.
2. **Check 2 (refine)**, cand_fused_v2.py. Narrow the sweep around the check-1 winners. Add W4 variants (conditional rescale, FP8 QK, poly-exp2 fraction)
   for verify-full, W6 balancing, W7 (NSPLIT=1 sliding, PDL in hybrid), and any fix the check-1 log demands. Every variant is timed in the sweep, so each effect is visible separately.
3. **Check 3 (frozen)**, cand_fused_v3.py: TUNE=False with the check-2 per-shape table hard-coded and a shape heuristic for unscored shapes.
   It confirms the speedup and CI with no import-time work. This is the submission candidate, copied to submission.py after backing up submission_starter.py.
4. **Check 4 (reserve)**: only for a regression or failure in check 3, or for a better kernel coming out of an H200 battery hour. Never spend it on exploration.

## 7. H200 battery (h200_battery.py, standalone; uses reference.generate_input, which is fine outside submissions)
1. Gather-BW ceiling: random rows at 64/128/256 B via the page table; Triton vs plain CUDA (ld.global.v4 vs cp.async); in-flight depth sweep.
2. ncu on FA3 `flash_fwd` (d32/v32 full): dram throughput, sector/req, warps active, long-scoreboard stalls. This confirms or kills the 64 B/2-stage hypothesis.
3. ncu on the best K1 configs: the same metrics plus MUFU (pipe_xu) and tensor-pipe utilization on verify-full; regs, smem, occupancy.
4. Verify-full compute experiments (W4): FP8/FP16 MMAs, conditional rescale, poly-exp2 split, BLOCK_N/warps.
5. FA3 knobs for H: num_splits {1..64}, pack_gqa, with/without metadata; per-kernel breakdown of SGLang's 9-kernel sequence (torch.profiler).
6. Launch cost: 1- vs 2- vs 3-kernel graphs, PDL on/off.
7. Nearby-shape perf of the frozen table (robustness for final review).
8. Plan B if Triton can't reach the gather ceiling: a CUDA (load_inline) warp-specialized cp.async gather kernel with an mma.sync e4m3 QK. This needs iteration on the H200, not checks.

## 8. Integrity guardrails
- Every key in the window or context is attended; no skipping. q is FP8 E4M3 at the coarsest; KV stays FP8; output bf16.
- Nothing cached across calls except the static workspace and self-resetting counters (no data-derived state).
- kernel_fn has no host syncs, no value-dependent allocation or branching. The sweep uses synthetic inputs only, at import, and only in check candidates.
- The submission never imports reference.py. FA3/sglang imports are gated on availability, with a local Triton fallback.
- Cross-track: K1 is exactly the attention block inside muse_decode_layer and is reusable there.

## Prior art read
- sgl-attn FA3 (hopper/heuristics.h, tile_size.h, flash_api.cpp, paged_kv.h, flash_prepare_scheduler.cu, block.h)
- SGLang a55ab7d5: kernels/ops/muse_spark_v12/{fused_qk_norm.py (HAS_KV_STORE/FP8 q path), norm_gate.py}, kvcache/kvcache.py, attention/decode_attention.py (_fwd_grouped_kernel_stage1: Triton GQA split-KV, BLOCK_H=16, FP8 dot), models/muse_spark.py gated_attention
- FlashInfer 0.7.0.post1 xqa.py / jit/xqa.py (TRT-LLM XQA: GQA-group CTAs, multi-block semaphore reduction; page 16–128 only, so not usable at page 1)
- Tencent HPC-Ops ab1a402 attention/decode (sm90 smallm FP8 split-K; head_dim 128 only, so not usable)
- FlashDecoding (split-KV), FlashDecoding++ (unified max; unsafe here for arbitrary FP8 data), FA4 (conditional rescale, poly exp2)
