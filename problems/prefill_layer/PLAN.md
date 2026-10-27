# muse_prefill_layer — PLAN (plan stage, 0/2 checks used)

Board: leader 1.695x (luccabb), median ~1.18x. SGLang geo-mean load time = value x speedup = **387.4 ms**
(identical across board rows). Our model below predicts 399 ms, so it is calibrated to ~3% in aggregate.

## 1. Baseline (SGLang a55ab7d5, H200) kernel sequence, prefill T > 8

| # | kernel | notes |
|---|---|---|
| 1 | qkv GEMM [T,8192]x[8192,2304] | `_bf16_gemm_dispatch_impl` -> F.linear (cuBLAS nvjet) on H200 |
| 2 | FusedQKNorm (Triton) | per-head RMS of q,k (+ interleaved RoPE on sliding) |
| 3-6 | k->FP8, v->FP8 (strided), store_cache (JIT), q->FP8 | (+2 divides if kv_scale != 1) |
| 7 | FA3 `flash_attn_with_kvcache` FP8, paged **page_size=1** | causal, window (2047,0) sliding; maybe +1 prep/combine kernel |
| 8 | FusedRMSNormGate (JIT) | per-head norm x sigmoid(gate) |
| 9 | o GEMM [T,1024]x[1024,8192] | cuBLAS |
| 10 | FusedPostNormResidualPreNorm (JIT) | reads s fp32 + a, writes s1 fp32 + h bf16 (96 KB/token) |
| 11-14 | side stream: mm(h,hi) + mm(h,lo) + add, FusedMuseSparkRouting | overlaps pooler |
| 15 | pooler GEMM [T,8192]x[8192,4096] | cuBLAS |
| 16-18 | (ids-local_start)%256 (2 kernels), expert_map gather | |
| 19 | pre-expert F.rms_norm | |
| 20-21 | moe_align_block_size (block_size_m = 64 for every prefill T) | |
| 22 | Marlin `moe_wna16_marlin_gemm` W13 (FP4 g16, mma.sync, max 64x256 tile) | |
| 23 | silu_and_mul | routes x 24 KB |
| 24 | Marlin W2 | |
| 25 | Triton post-expert-norm weighted sum | |
| 26 | unpooler GEMM [T,4096]x[4096,8192] | cuBLAS |
| 27 | FusedPostNormResidualPreNorm (JIT) | |

That is about 27-30 kernels, so roughly 65 us of fixed launch/latency cost at 2.3 us each (about 6-8% of a T=753 shape).

The busiest GPU's routes, backed out of the floors with speed_of_light_ns: **about 1.8 routes/token** (1355 @753,
5565-6307 @3012, ~29-30k @16384), with all 32 experts touched.
Per route: 100.7 MFLOP. All 32 experts' NVFP4 weights come to 906 MB (0.21 ms at 4.3 TB/s).

## 2. Estimated time split per shape (model; ASSUMED efficiencies, check 1 measures them)

The model assumes: cuBLAS 430/600/680 TF at T=753/3012/16384; Marlin FP4 ~250-280 TF; FA3 FP8 ~450 TF;
elementwise bytes/3.6 TB/s + 2.3 us/kernel.

| shape | T | wt | floor | dense | router | MoE | attn | ew+launch | total us | MoE% | attn% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| t1 sliding | 753 | 46 | 257 | 331 | 24 | 546 | 15 | 127 | 1042 | 52 | 1 |
| t1 full 80k | 753 | 16 | 497 | 331 | 24 | 528 | 551 | 126 | 1559 | 34 | 35 |
| t4 sliding | 3012 | 46 | 1036 | 947 | 70 | 2003 | 56 | 315 | 3392 | 59 | 2 |
| t4 full 80k | 3012 | 16 | 1992 | 947 | 70 | 2263 | 2204 | 321 | 5806 | 39 | 38 |
| ft full ctx0 | 16384 | 16 | 5518 | 4548 | 337 | 10779 | 1222 | 1423 | 18308 | 59 | 7 |
| ft sliding 32k | 16384 | 138 | 5663 | 4548 | 337 | 10779 | 305 | 1423 | 17392 | 62 | 2 |
| ft full 32k | 16384 | 16 | 7710 | 4548 | 337 | 10779 | 6108 | 1423 | 23195 | 46 | 26 |
| ft full 64k | 16384 | 16 | 9848 | 4548 | 337 | 10366 | 10995 | 1413 | 27659 | 37 | 40 |

Load shares: t1 = dense 28% / MoE 46% / attn 13% / ew 11%; t4 = 24/52/15/8; ft = 24/57/10/8.

Scenario model (geo-mean): MoE at 450/350 TF gives 1.23x; at 600/500 TF gives 1.38x. Adding attention x1.15,
elementwise x1.3 and about 14 kernels gives 1.48x. MoE 650/550 TF with attention x1.3 gives 1.58x. **The MoE is the lever.**

## 3. Ranked wins

1. **W1 MoE at large T (3012, 16384): BF16-wgmma grouped GEMM instead of Marlin.** Two implementations, and the sweep picks per T:
   - (a) A fused Triton NVFP4 grouped GEMM: in-kernel exact e2m1 to bf16 decode (fp16-bit trick x scale, exact because the result has at most 6 significand bits),
     the per-expert global scale in the epilogue, a persistent tile loop over the device-side padded route count (graph safe, no dead CTAs),
     swap-AB (weights as the LHS, RS-wgmma, as quack gemm_w4a16 does) and non-swap variants, SiLU*up fused in the GEMM1 epilogue
     (gate/up rows interleaved per BN/2 in prepare, which is a lossless row permutation), and lo/hi nibbles split per K-chunk (a lossless repack) so no join/reshape is needed.
   - (b) Per-call dequant of all 32 experts to a BF16 scratch buffer (about 3.2 GB written, ~0.8-1 ms) followed by DeepGEMM `m_grouped_bf16_gemm_nt_contiguous`
     (SM90) or `torch._grouped_mm` (CUTLASS SM90). This is robust but only pays at T=16384. There is precedent: vLLM AWQ dequantizes and runs a plain matmul at >= 256 tokens.
   - Expected: ft load x1.25-1.45, t4 load x1.2-1.35, so **+15-30% geo**. Risk: Triton's Hopper codegen for the dequant dot is unproven; (b) costs 3.2 GB of scratch traffic.
2. **W2 MoE at T=753: the same fused Triton kernel (BM=64, weight-streaming).** The floor is max(0.21 ms of weight reads, 136 GFLOP). Expected t1 load x1.1-1.25, so **+4-8% geo**.
3. **W3 attention on full-context shapes.** FA3 knob sweep (num_splits 1/2/3/4/8, pack_gqa T/F) plus "gather KV to contiguous + FA3 non-paged (TMA path)"
   (page_size 1 forces FA3's non-TMA paged loader; the gather costs about 25-40 us per 80k context). Expected **+2-5% geo** (full shapes are 26-40% attention).
4. **W4 fewer launches and less traffic in the small kernels.** (i) One Triton kernel for QK-norm+RoPE+q->FP8+k,v->FP8 (/scale)+paged store (replaces 5);
   (ii) one routing kernel: hi+lo add, sigmoid, bias, top-8, renorm, local remap, histogram/offsets (replaces ~6, incl. moe_align);
   (iii) SiLU in the GEMM1 epilogue (saves routes x 24 KB, about 0.17 ms at T=16384); (iv) drop dtype-cast kernels. Expected **+2-4% geo** (mostly T=753).
5. **W5 dense/router GEMM path choice.** cuBLAS vs a Triton persistent TMA matmul (M=753 has wave quantization: qkv has only 54 tiles of 128x256), router
   2xmm vs N-concat [T,512] fp32 single GEMM vs hpc.gemm_bf16xfp32. Expected **+1-3% geo**.
6. (stretch) Recompute stream1 in boundary 2 from s+a (saves 16 KB/token) and fuse the pre-expert norm into the MoE gather. Expected +1%.

Plausible total: 1.35-1.55x.

## 4. Check plan (cap 2; nothing gets spent before full local correctness)

Before each check: dev_harness.py `--cases all` (5 TASK tests + 6 nearby shapes: page 64, kv_scale 1/64, mixed/agentic spread,
odd T) must PASS locally; a T=16384 smoke run of our kernels (no reference) for memory/graph-capture.

- **Check 1 — cand_sweep1.py (measure + first wins).** kernel_fn is a per-(T-bucket, layer, ctx-bucket) dispatch whose default is
  **baseline-identical** (SGLang kernels, copied call-for-call from baseline.py). prepare() (budget-guarded at about 220 s):
  1. Self-validates every alternative against our own torch FP32 path on synthetic data; failures (including graph-capture failures) are excluded.
  2. **S1 baseline breakdown**: each SGLang component timed alone (graph replay, 512 MB cold-L2 read) at T = 753/3012/16384
     plus the 8 attention configs. This is the real version of the table in section 2.
  3. **S2 MoE**: Marlin (bm 16/32/48/64) vs fused Triton (about 8 G1 and 8 G2 configs: BM 64/128, BN 128/256, BK 64/128, warps 4/8, stages 3/4,
     swap 0/1) vs dequant + DeepGEMM vs dequant + torch._grouped_mm. Synthetic Zipf-skewed top-8 ids with about 1.8 routes/token and 32 experts.
  4. **S3 attention**: FA3 knobs and the contiguous-gather variant per attention config.
  5. **S4** routing/qk-post fused kernels vs SGLang; router 2xmm / cat / hpc.
  6. Winners need >= 3% over baseline-equivalent. The run prints compact tables (< 12 KB).
  Per-shape separable: each scored shape has its own table entry, so the judge's per-shape speedups attribute cleanly.
- **Check 2 — cand_v1.py (freeze + round 2).** TUNE=False table from check 1, the T thresholds for nearby shapes taken from check-1 crossovers,
  plus refinements only where check 1 showed headroom: a second MoE config round around the winner (tile order / L2 grouping,
  warp_specialize, BM=256 at T=16384), the W4 fusions, and W5. A small verify-only sweep at most. This is the submission candidate.

## 5. H200 battery (h200_battery.py; standalone; for the one rented hour)

The same sweep functions as check 1, but with more reps and larger config spaces; inputs come from reference.generate_* (the battery may import reference).
Hopper-only debugging goes here and **not into checks**:
- Dump the Triton TTGIR/PTX/SASS for the fused MoE kernel: is the dot WGMMA, is the operand RS or SS, any spills? ncu: tensor pipe %, smem/LSU, stall reasons.
- Try Triton `tl.range(warp_specialize=True)` and the num_ctas/maxnreg knobs on that kernel.
- ncu on Marlin FP4 at T=753/16384 to get the real baseline efficiency.
- FA3 paged page_size=1 vs contiguous: ncu, num_splits and pack_gqa heuristics.
- DeepGEMM / quack JIT compile time and graph-capture behaviour; is the torch._grouped_mm SM90 path graph safe?
- nsys of the whole pipeline under graph replay: kernel gaps, side-stream overlap.
- If time remains: a CuTe-DSL grouped W4A16 prototype modelled on quack gemm_w4a16, with a varlen/grouped tile scheduler.

## 6. Integrity notes

Dequant happens inside kernel_fn on every call; no BF16 weight copies are stored or cached. Repacks in prepare are lossless permutations
(gate/up row interleave, nibble order, quack-style blob order). Tuning uses synthetic inputs only. Q -> FP8 E4M3 as FA3 does;
KV stays FP8; every key in the window/context is attended. Router: BF16 hi+lo with FP32 accumulation. There is no reference import in the candidates.
No allocation or branching on input values: grids come from T and the persistent loops read the device-side counts.

## 7. Files

- dev_harness.py: local correctness (tests + nearby) and optional CUPTI timing (sanity only, never for tuning).
- (to write) cand_sweep1.py, cand_v1.py, h200_battery.py, NOTES.md (results log).
- Sources read (untrusted, read-only): /tmp/pf_sglang_a55ab7d5 (SGLang), /tmp/pf_deepgemm_cbe1727, /tmp/pf_quack.
