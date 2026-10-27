# muse_decode_layer — PLAN (team NotPellew, decode_layer track, check cap 3)

Status 2026-10-23: plan only, 0 checks spent. Local harness `local_check.py` works (starter passes
`batch 1, ctx 10, sliding` and `batch 3, ctx 6000, full, q_len 8, outliers`; errors ~1% vs bounds
0.09-0.15). PDL (`launch_pdl=True` + `tl.extra.cuda.gdc_wait`) verified to capture/replay in a CUDA
graph locally (Triton 3.8, sm_120). Leaderboard: leader 1.864x (colinlikescode), p10 1.58x, median
1.27x, 225 teams. Sub-problem leaders: attention 2.37x, MoE 2.33x, bf16_proj 1.45x.

## 1. Baseline (SGLang a55ab7d5) kernel sequence, per call

| # | op | kernels | notes |
|---|----|---------|-------|
| 1 | qkv_gate GEMM (cuBLAS nvjet) | 1-2 | 37.7 MB |
| 2 | FusedQKNorm (Triton, PDL) | 1 | q,k norm (+RoPE on sliding). Its fused `kv_store` mode exists but is unused (and skips slot 0) |
| 3 | k.to(fp8), v.to(fp8) (v strided copy), store_cache JIT, q.to(fp8) | 4 | pure glue |
| 4 | FA3 flash_attn_with_kvcache | 2-3 | prepare_varlen (no sched-metadata) + fwd + combine (PDL) |
| 5 | FusedRMSNormGate (JIT) | 1 | |
| 6 | o GEMM | 1 | 16.8 MB |
| 7 | attn boundary FusedPostNormResidualPreNorm (JIT) | 1 | T CTAs; writes fp32 router input at T<=8 |
| 8 | side stream: router F.linear FP32 (T<=8) / 2x mm hi,lo + add (T>8); FusedMuseSparkRouting JIT | 2-4 | FP32 router = 26.3 us at T=8 -> on the critical path (pooler 21.5) |
| 9 | pooler GEMM | 1-2 | 67 MB |
| 10 | local_ids = (ids - local_start) % 256 | 2 | |
| 11 | pre_expert_norm F.rms_norm | 1 | |
| 12 | expert_map[ids], moe_align_block_size | 2-3 | |
| 13 | marlin gemm1, silu_and_mul, marlin gemm2 | 3 | W4A16 mma.sync |
| 14 | fused_post_expert_norm_weighted_sum | **14 at T<32**, 1 at T>=32 | below 32 tokens it falls back to eager torch (ge, fill, where, float, float, mul, pow, mean, add, rsqrt, mul, mul, sum, to) |
| 15 | unpooler GEMM (+ F.pad at T<=8) | 1-2 | 8.4 MB (T<=8) / 67 MB |
| 16 | ffn boundary (JIT) | 1 | |

Total ~36-38 kernels at T=1/8/16, ~22-24 at T=32/128/256. At ~2.2 us per dependent tiny kernel in a
graph, that's ~50-80 us of launch/latency at small T, more than the projections' bytes.

## 2. Where the time goes (model, calibrated to the published per-step totals)

Hard constraints (public API, per decode step = mean over loads of sum(weight * t)): layer 22620 us;
attention problem 3766 us; MoE problem 13448 us (x62/60 -> 13.9 ms); bf16_proj 4831 us, of which
router 1042 us (hidden on the side stream in the layer). Leftover glue = 1.17 ms/step ~ 19 us/layer.
So per step: **MoE ~61%, attention ~17%, projections ~17%, layer glue ~5%.**

Per shape, in us (P = measured SGLang projection times from bf16_proj checks; A, M, G = estimates
fitted to the sums above; check 1 replaces them with measurements):

| T (load) | P | A sliding | A full | M (MoE incl. its glue) | G | t_sliding | t_full | load ms |
|---|---|---|---|---|---|---|---|---|
| 1 (decode 1) | 49.8 | 24 | 33 | 70 | 17 | 161 | 170 | 10.1 |
| 16 (decode 16) | 61.6 | 31 | 122 | 175 | 18 | 286 | 377 | 19.2 |
| 32 (decode 32) | 61.7 | 36 | 222 | 170 | 18 | 285 | 472 | 20.7 |
| 8 (verify 1) | 49.4 | 26 | 36 | 165 | 24 (FP32 router) | 264 | 274 | 16.5 |
| 128 (verify 16) | 69.1 | 39 | 144 | 330 | 18 | 456 | 561 | 30.0 |
| 256 (verify 32) | 84.2 | 50 | 266 | 435 | 19 | 588 | 804 | 39.9 |

Floors (TASK.md) imply local distinct experts ~2.5 / 7.5 / 9 / 7.5 / 18 / 21 for T = 1 / 16 / 32 / 8 /
128 / 256 (28.3 MB NVFP4 per expert -> 70-600 MB). Sliding shapes carry 46/62 of every load, and
their attention is tiny (0.5-15 MB KV), so on sliding shapes the projections, glue and MoE are all
that matter. MoE dominates every load at T>=8.

## 3. Target kernel chain

T <= 32 (skinny swap-AB split-K Triton, all PDL):
1. **K1 qkv**: GEMM over q/k/v rows; last-arriver epilogue per 64-row head tile: per-head RMSNorm,
   RoPE (partner row reloaded from the split-K workspace), q -> FP8 [T,16,64], k/k_scale and
   v/v_scale -> FP8 (clamped to +-448) stored at cache_loc (slot 0 is live, page_size generic),
   zeroes the moment accumulators. Gate rows (16.8 MB) either in K1 or as a side-stream GEMM that
   overlaps attention (W7).
2. FA3 (verbatim baseline call) -> later the attention sibling's kernel.
3. **K3 o**: prologue = per-head RMSNorm(attn) * sigmoid(gate) -> bf16 -> dot; epilogue writes a
   (bf16) and atomically adds per-token moments S_aa=sum a^2, S_ss=sum a1^2 s^2, S_sa=sum a1 b1 s a,
   S_bb=sum b1^2 a^2, so ss(stream1) = S_ss + 2 r1 S_sa + r1^2 S_bb with r1 = rsqrt(S_aa/H + 1e-8).
4. **K4 pooler+router**: one launch (pid_n branch: pooler BF16 tiles | router hi/lo dual-dot FP32
   atomics). Prologue builds h = bf16((a1 s + b1 bf16(a r1)) * r_s1 * (1+w)) on the fly at T<=8
   (separate boundary kernel at T=16-32 if the sweep says L2 traffic hurts). Router last-arriver
   does sigmoid*0.1768 + bias, top-8, renormalize (/(sum+1e-15)), writes global ids (output) and
   local ids (-1 if not local, from the local_start tensor). Pooler epilogue writes p (fp32) + sum p^2.
5. pre-expert norm (1 small kernel; later folded into the MoE prologue, W9), moe_align, Marlin x2,
   silu (later: MoE sibling), **one** post-expert-norm weighted-sum kernel.
6. **K6 unpooler** (n=1024 at T<=8) + epilogue moments for the final boundary.
7. **K7 final boundary**: wide elementwise kernel (no reduction left), recomputes stream1 from s, a;
   zero columns at T<=8 handled without F.pad.
~13 kernels (vs ~37); ~9-10 after sibling kernels.

T > 32 (128/256 and nearby): cuBLAS GEMMs (skinny lost at m>=128 in bf16_proj) + our fused glue
kernels: one norm/RoPE/FP8/store kernel, our boundary, Triton hi/lo router (1.9x/1.7x at m128/256)
on the side stream, our routing with local ids, one post-norm kernel, final boundary with PDL.

Numerics to mirror (all within the 3-15% bounds, but keep the baseline's rounding points): bf16
round of post-norm branch before the residual add; (1+w) weights rounded to bf16; h bf16; router input
= bf16 h (FP32 router == bf16 h x fp32 W, so hi/lo is exact to ~2^-16); RoPE angle = fp32(pos) *
inv_freq (same torch expression) with libdevice cos/sin; post-ffn norm applies (1+w) before
normalizing and rounds that product to bf16; post-expert norm weight-first.

## 4. Ranked wins (expected geo-mean gain; ours unless marked)

| id | win | gain | shapes | risk | local test | Hopper |
|----|-----|------|--------|------|------------|--------|
| W8a | (sibling) MoE core kernel in-layer, per-T A/B vs Marlin | +20-30% | all, most at T>=8 | med (API: local ids, tensor local_start) | correctness yes | timing |
| W1 | MoE glue: one post-expert-norm kernel at all T (14->1 at T<32) + local ids in routing epilogue (3->0) | +8-10% | T=1/8/16 big, all some | low | yes | no |
| W2 | qkv GEMM epilogue: QK-norm+RoPE+q FP8+KV FP8 store+gate (6->1); T>32: one fused glue kernel (5->1) | +5-6% | all | low-med | yes | no |
| W8b | (sibling) attention kernel replacing FA3 | +5-8% | full T>=16 most | med | correctness yes | timing |
| W3 | router hi/lo dual-dot fused into the pooler launch + routing in the last-arriver | +2-3% (T=8: -10 us) | T<=32 | med | yes | no |
| W4 | norm-gate in o prologue; o-epilogue moments; boundary in pooler prologue (T<=8); pad folded into final boundary | +2-3% | T<=32 | med | yes | sweep |
| W5 | PDL on every Triton kernel (gdc_wait first, launch_dependents early; option: first W tile loaded before the wait) | +2% | all | low | yes (compiles+runs) | gain only |
| W10 | L2 prefetch (cp.async.bulk.prefetch.L2 side kernel) of o + pooler head during latency-bound sliding attention | +2-4% | sliding | med-high | correctness only | yes (battery) |
| W6 | bf16_proj tuned skinny configs, re-tuned in-layer (fused epilogues change regs) | +1.5% | T<=32 | low | yes | sweep |
| W7 | gate rows of qkv as a side-stream GEMM overlapping sliding attention | +1.5% | sliding T<=32 | med | yes | sweep |
| W9 | MoE-boundary fusions: pre-expert norm into MoE gemm1 prologue/epilogue scale; unpooler reads MoE output directly | +1-2% | all | med | yes (if Triton) | sweep |

Model (Section 2 + 2.2 us/kernel): ours-only W1-W7 ~1.23x (decode 1 1.68x, verify 1 1.39x, decode 16
1.25x, decode 32 1.11x, verify 16/32 1.04x); with sibling MoE core 2x and attention core 1.6x ~1.9x.

## 5. Check plan (cap 3; each passes local tests + nearby shapes + graph replay first)

**Check 1 — cand_glue.py** (W1-W7 with FA3 + Marlin kept verbatim), in-prepare H200 sweep (~200 s):
- (a) calibration: per scored shape on synthetic inputs, graph replay + cold L2 (512 MB read before
  each replay): SGLang baseline layer, FA3 alone, Marlin core alone, native post-norm, boundary JIT;
  our K1/K3/K4/K6/K7 alone and our whole layer. Replaces the Section 2 estimates.
- (b) tuning per T bucket: skinny configs for the fused K1/K3/K4/K6 (small sets around the
  bf16_proj winners), boundary-in-prologue vs separate at T=16/32, gate side stream on/off, PDL
  pre-wait W prefetch on/off. kernel_fn uses the winners; table printed (<16 KB).
- Separability: judge table per shape (ours vs SGLang) plus component attribution from (a).
- Expect ~1.2x (decode 1 ~1.6x). Decision: freeze the winners into a TUNED table.

**Check 2 — cand_int.py**: frozen check-1 table + sibling attention/MoE kernels that their NOTES.md
mark verified (copied into this dir, adapted to local ids / tensor local_start / pre-normed input),
with an in-prepare A/B per shape (FA3 vs sibling, Marlin vs sibling) + W9 + W10 toggle. Expect
~1.7-1.9x.

**Check 3 — cand_final.py**: TUNE=False, all tables hardcoded; reproduce the CI, then copy to
submission.py (starter backed up as submission_starter.py). Reserve: a fix if check 2 fails.

## 6. H200 battery (problems/decode_layer/h200_battery.py; imports reference.generate_*; same tables)

1. Baseline vs ours per scored shape: per-component graph timings (same as check-1 sweep (a)).
2. nsys timeline per shape: inter-kernel gaps, whether PDL overlaps in the graph, side-stream
   concurrency (router, gate GEMM vs attention).
3. ncu on K1/K4/K6: dram__throughput vs the 4.3 TB/s ceiling, split-K tail, register spills of the
   fused epilogues.
4. L2 prefetch (W10): prefetch bytes 0/8/16/32 MB during sliding attention; lts hit rate in o/pooler.
5. FA3 at page_size 1: num_splits / pack_gqa sweep on sliding shapes (or the sibling kernel).
6. Marlin per-T breakdown (align, gemm1, silu, gemm2) under the layer's routing skew.
7. Full-candidate compile time (all Triton variants) vs the 15-minute run budget.
8. Optional: co-residency of a grid-barrier o-GEMM+boundary persistent kernel (only if 1-7 are done).

## 7. Prior art read / used

- SGLang a55ab7d5 (downloaded to /tmp/dl_src_sglang, read only): fused_qk_norm.py (kv_store + FP8 q
  mode, unused by the baseline), fused_norm_residual.py (+ JIT norm_residual), fused_norm_gate.py,
  fused_muse_spark_routing.py, fused_post_expert_norm_weighted_sum_triton.py (eager fallback < 32
  tokens), router_gemm.py (FP32 split-K JIT, T<=8, PDL), gemm/hopper_bf16_gemv.py (m=1 evict-first,
  quotes the 4.3 TB/s copy ceiling), kvcache.py store_cache, moe_align_block_size, muse_spark.py
  (decoder layer, side-stream router, split2 router).
- SGLang helion_megakernels (TP4/B200 verify): attention-boundary megakernel = O-proj + all-reduce +
  norms ("moments") + pooler + router + top-8 + pre-expert quant in one persistent kernel. Design
  reference for W3/W4 (its NVFP4 activations are not allowed here).
- FA3 hopper/flash_api.cpp (sibling's download, read only): prepare_varlen + fwd + PDL combine.
- Our bf16_proj kernels: dev/cand_v2_fixed.py (1.189x; router 1.7-4.4x; BF16 small-m 3-14%), HPC-Ops
  gemm_bf16xfp32 (in image).
- Public: vLLM fused_qknorm_rope + ll_bf16 (CuTe DSL cluster split-K); TRT-LLM fusedQKNormRope,
  fused allreduce+residual+RMSNorm, tinygemm2; FlashInfer fused_add_rmsnorm; Hazy Research
  low-latency megakernel (Llama-1B, 2025) and CMU Mirage Persistent Kernel (launch-count argument).

## 8. Integrity guardrails

No caching across calls (moment accumulators and counters are zeroed inside the call); prepare only
repacks/splits weights (router hi/lo, Marlin layout) and tunes on synthetic inputs; KV stays FP8, q is
FP8 E4M3 (as FA3), every key attended; BF16 activations wherever SGLang keeps BF16; no host syncs,
no value-dependent allocation or branching; shape-bucket dispatch covers any T (fallback = baseline-
style path) so nearby shapes stay correct and not slower.
