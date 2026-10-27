# muse_prefill_layer: how the 1.70–1.75× teams get there (hypotheses for the H200 session)

Written 2026-10-24 by Opus. Read-only analysis: no checks or submits. [V] = verified (our judge runs, source we read, or arithmetic on them). [I] = inferred.

## Summary (10 lines)
1. Board [V]: nl-alonso is first at **1.745×**; 27 teams are at ≥1.60× and the median is 1.27×. Our cand_f1_nw scores **1.215×** (t1 load 1.021, t4 1.157, ft 1.517).
2. The geo-mean weights the three loads equally, so the cheap T=753 load counts as much as the 16K load. **t1 is stuck at 1.02× because Marlin still runs there (712–747 µs, 70% of the shape).**
3. Arithmetic [V]: if t1 stays at 1.02×, reaching 1.745× needs t4 × ft ≈ 5.2 (for example 2.3 × 2.3). That is close to the floor-limited maximum, so **every ≥1.7× entry almost certainly runs a T=753 MoE path of ≲ 300–370 µs** [I].
4. MoE alone, at good-kernel targets of 250 / 950 / 4300 µs (T = 753 / 3012 / 16384), gives **1.648×**. Adding glue −25%, attention −10% on full layers and dense −5% gives 1.71–1.77×. So the leader is reachable within the rules, and nothing on the board needs rule-bending [I].
5. Top hypothesis H1: the leaders run a **fused NVFP4→BF16 in-register-decode, swap-AB RS-wgmma grouped MoE** (tokens on wgmma N ≤ 256, TMA weights, warp-specialized) at every T. That kernel kills Marlin at 753 and our dequant scratch at 3012/16384.
6. **quack 0.6.5 is in the judge image** [V Dockerfile, per attention_opus.md:383]. It ships `gemm_w4a16` with an exact NVFP4 format on SM90: TMA + RS-wgmma, weights decoded in registers, also runs on SM120 [V source]. It is dense only (no varlen on the token side). Its decode/layout machinery is the fastest route to H1.
7. Cheap side bets: (a) `humming` (SGLang's own NVFP4 W4A16 MoE runner, pinned in SGLang's deps) may be importable, which would give a quick T=753 win. (b) Hide the 0.6–0.76 ms dequant under the pooler GEMM on the router side stream (≈ +4% geo if the overlap works, uncertain because cuBLAS fills the SMs).
8. Attention [V arithmetic]: FA3 FP8 hdim64 on the long full shapes reaches **~60% of the MUFU (exp) bound**, while the tensor cores are 33% busy. It is exp-bound. FA4-style polynomial exp2 offload could cut 20–30% (+2–3% geo), but that is a multi-day kernel.
9. Glue [V]: the boundary pair costs 849 µs at T=16384 (3.8 TB/s on 24 B/elt). Recomputing s1 brings it to 22 B/elt and better bytes-in-flight to ~4.3 TB/s, so the target is ~690 µs. Folding the norms in too gives ≈ +1.5–2% geo.
10. H200 tests, top 5 (§5): T1 quack W4A16 NVFP4 per-expert throughput with a judge-like grouped estimate · T2 humming probe · T3 BF16 grouped alternatives plus side-stream dequant overlap · T4 ncu FA3 MUFU vs tensor · T5 boundary micro-bench. Each test has go/no-go numbers.

---

## 1. Reverse-engineering the score

### 1.1 Score definition [V TASK.md]
Per load L, ratio_L = Σ_shapes(w·t_SGLang) / Σ_shapes(w·t_ours). Score = (ratio_t1 · ratio_t4 · ratio_ft)^(1/3).
Loads: t1 = {753 sliding ×46, 753 full ×16}; t4 = {3012 sliding ×46, 3012 full ×16}; ft = {16384 ctx0 full ×16, s32k ×138, f32k ×16, f64k ×16}.

Our run f389dcd49df14791 (cand_f1_nw) [V]:
- t1 = (46·1089.5 + 16·1485.9) / (46·1064.3 + 16·1463.2) = 73,889 / 72,370 = **1.021**
- t4 = (46·3269.7 + 16·5035.4) / (46·2797.2 + 16·4435.0) = 230,972 / 199,631 = **1.157**
- ft = 3,358,870 / 2,214,753 = **1.517**
- geo = (1.021 · 1.157 · 1.517)^(1/3) = 1.792^(1/3) = **1.2146** ✓ (judge: 1.2145)

### 1.2 Work per shape [V reference.py: HIDDEN 8192, D_EXPERT 4096, 32 local experts, w13 [8192×4096], w2 [4096×4096]]
- MoE per route: 2·(8192·4096 + 4096·4096) = **100.7 MFLOP**. One expert's NVFP4 bytes: 50.3M·(0.5 + 1/16) = 28.3 MB, so all 32 come to 906 MB.
- Routes on the busiest GPU (backed out of the SOL floors; ROUTING_SHARE 0.75; judge's router seed tuned to router_load ±1.5%) [V arithmetic]: T=753 ≈ 1,359; T=3012 ≈ 5,600–6,300; T=16384 ≈ 30,500 (s32k floor 5663.4 µs → MoE 2.303 TFLOP = 0.75 × 30.5k routes). That is ~1.8–1.9 routes/token. Experts touched: 11–19 (16K) and ~14 (753) on judge-like local inputs [I, PRESUBMIT].
- MoE FLOP: 137 GF / 594 GF / 3.07 TF. At 989 TF: 138 / 600 / 3104 µs; at 750 TF: 182 / 792 / 4094 µs.
- Dense (qkv 2304 + o + pooler + unpooler + router hi|lo) [V]: 148 GF at T=753 and 3.23 TF at T=16384. cuBLAS already runs at 720–790 TF.
- Attention FP8 (4·16·64 = 4096 FLOP and 16 exps per q·k pair) [V]: 64k full 1208M pairs, 4.95 TF, 19.3 G exp. MUFU at 132 SM × 16/clk × 1.98 GHz = 4.18 T exp/s, a **4.6 ms** exp floor vs FA3's **7.65 ms**. FP8 tensor floor: 2.5 ms.

### 1.3 Where our time goes (profile f389dcd4, µs, per-kernel GPU time) [V]
MoE = Marlin + act + align/sort + wsum, or dequant + `_moe_gemm` ×2 + wsum. Attention = FA3 + combine + kv_gather. Dense = all nvjet. Glue = boundary ×2, rownorm, routing, qkpost, onorm, and the "6 more" remainder.

| shape | ours (judge) | MoE | attn | dense | glue | MoE path |
|---|---|---|---|---|---|---|
| t1 s 753 (×46) | 1064 | 712 (70%) | 32 | 206 | 67 | Marlin 680 |
| t1 f 753 (×16) | 1463 | 747 (49%) | 425 | 266 | 81 | Marlin 719 |
| t4 s 3012 (×46) | 2797 | 1719 (62%) | 67 | 761 | 215 | deq 640 + GEMMs 1055 |
| t4 f 3012 (×16) | 4435 | 1821 (41%) | 1598 | 848 | 234 | deq 680 + GEMMs 1116 |
| ft ctx0 full (×16) | 11788 | 5869 (48%) | 905 | 4237 | 1105 | deq 596 + GEMMs 5140 |
| ft s32k (×138) | 10718 | 5255 (48%) | 306 | 4226 | 1101 | deq 599 + GEMMs 4534 |
| ft f32k (×16) | 15295 | 6084 (39%) | 4268 | 4233 | 1095 | deq 758 + GEMMs 5194 |
| ft f64k (×16) | 18900 | 5660 (30%) | 7655 | 4233 | 1106 | deq 676 + GEMMs 4858 |

Efficiencies [V arithmetic]:
- MoE GEMMs at 16K: 3.07 TF / 4.5–5.2 ms ≈ **590–680 TF**, plus the dequant. GEMMs at 3012: ~560 TF.
- Marlin at 753: 137 GF / 0.68 ms = **200 TF**, ~3× the T=753 MoE floor of ~230–300 µs (below).
- FA3 full: 593–646 TF FP8, **~57–60% of the MUFU bound** on every full shape (ctx0 0.51 vs 0.905 ms; f32k 2.57 vs 4.27; t4 full 0.93 vs 1.56).
- Boundary at 16K: 2 × 1.61 GB (12 B/elt) in 849 µs = 3.8 TB/s.

### 1.4 What a 1.70–1.75× entry must achieve (model: rescale our components to judge time and swap in targets; script in the appendix) [V arithmetic, I targets]

| scenario | geo | t1 | t4 | ft |
|---|---|---|---|---|
| ours (f1_nw) | 1.215 | 1.021 | 1.157 | 1.517 |
| A: MoE@753 → 250 µs only | **1.451** | 1.740 | 1.157 | 1.517 |
| B: MoE@3012 → 950 µs only | 1.336 | 1.021 | 1.539 | 1.517 |
| C: MoE@16K → 4300 µs only | 1.254 | 1.021 | 1.157 | 1.670 |
| dequant removed only (same GEMMs) | 1.333 | 1.021 | 1.452 | 1.598 |
| A+B+C | 1.648 | 1.740 | 1.539 | 1.670 |
| A+B+C, MoE@16K 3900 (750 TF) | 1.668 | 1.740 | 1.539 | 1.734 |
| A+B+C + glue −25% | 1.689 | 1.787 | 1.575 | 1.713 |
| … + attn −10% (full shapes) | **1.714** | 1.815 | 1.603 | 1.732 |
| … + attn −20% full, dense −5% | **1.772** | 1.878 | 1.660 | 1.786 |
| moderate MoE 350/1100/4600 + glue −25% | 1.563 | 1.548 | 1.481 | 1.667 |
| practical compliant ceiling (MoE 230/800/3900, attn −30%, glue −40%, dense −8%) | 1.945 | 2.03 | 1.87 | 1.94 |

The T=753 MoE time needed for a given t1 ratio (everything else as ours): t1 = 1.5 needs ≤ 366 µs, t1 = 1.75 needs ≤ 252 µs, t1 = 2.0 needs ≤ 167 µs.

Component targets for a 1.70× entry, read from the table:
- **MoE T=753 ≈ 250–300 µs.** Floor ≈ max(touched-weight read 0.4–0.9 GB / 4.3 TB/s = 93–210 µs; 137 GF / 600–700 TF = 196–228 µs) ≈ 230–300 µs. That is **2.5–3× faster than Marlin**.
- **MoE T=3012 ≈ 0.95–1.05 ms.** That means no dequant scratch (−640 µs) and GEMMs at ~650 TF.
- **MoE T=16384 ≈ 3.9–4.3 ms.** That is ~720–790 TF effective with no dequant, against our 5.25–6.08 ms.
- **Glue −25%** (boundary 849 → ~650–700 µs at 16K), **attention −10%** on full shapes, dense roughly unchanged.

The board distribution supports this [I]. It runs continuously from 1.0 to 1.75 with no single cliff, which fits teams landing at different T buckets on the same MoE plan. The 1.60–1.75 cluster (27 teams) is the "good W4A16 MoE everywhere" plateau. Rank comes from glue and attention polish plus noise (CI ±1.5%).

---

## 2. Technique hypotheses

### H1. Fused NVFP4 in-register-decode grouped MoE (swap-AB RS-wgmma, TMA, warp-specialized) at every T. Gain: geo 1.215 → 1.53–1.65 alone
- **Mechanism.**
  - Packed e2m1 weights + e4m3 scales go TMA→smem (producer WG). Consumer WGs decode to BF16 in registers (exact: prmt/lop/fma.bf16x2) and feed **wgmma A from registers**; tokens are the wgmma N dimension (up to 256 per WG, 2 WGs → 512 tokens per decoded weight tile). The expert global scale goes in the epilogue, SwiGLU into the GEMM1 epilogue.
  - Grouped scheduling: tokens pre-gathered into expert-sorted segments padded to the token tile (our align already does this), with a device-side tile list (expert, weight-row tile, token tile) under a persistent scheduler, heaviest experts first (LPT) for skew.
  - Weights cross HBM once per token tile, so at T=753 the ~14 touched experts are read about once (vs Marlin's 64-row blocks, each re-decoding) and decode cost amortizes over ≤ 512 tokens.
- **Expected effect** [I]: T=753 MoE 712 → 250–350 µs; T=3012 1720 → 950–1150 µs; T=16384 5.3–6.1 → 4.2–4.6 ms (dequant gone, GEMM at ~650–720 TF).
- **Evidence:**
  - quack v0.6.5 `gemm_w4a16` (Tri Dao) implements exactly this mainloop for NVFP4 on SM90 [V source /tmp/pf_quack, tag v0.6.5 commit 10ce505]: "packed e2m1 nibbles are TMA'd to smem, decoded to bf16 in registers (scale folded), and fed to bf16 RS-WGMMA… decode is exact". Its config rule (`pick_w4_cfg`) was "tuned against the machete faceoff" on H100: prefill tile (128, 256). https://github.com/Dao-AILab/quack (quack/gemm_w4.py, quack/blockscaled/nvfp4_utils.py, quack/operand_transform/host.py).
  - It is in the judge image [V Dockerfile line in attention_opus.md:383], with CUTLASS DSL 4.8.0.
  - Machete (same orientation): https://github.com/vllm-project/vllm/tree/main/csrc/quantization/machete.
  - humming WGMMA path (exact NVFP4, E4M3/16 scales, swap-AB): https://github.com/vllm-project/humming (include/humming/mma/wgmma.cuh).
  - TRT-LLM/flashinfer SM90 mixed-input MoE (MXFP4 only, a design reference): flashinfer `cutlass_fused_moe(use_w4_group_scaling=True)`.
  - CUTLASS ex. 69 hopper_mixed_dtype_grouped_gemm: https://github.com/NVIDIA/cutlass/tree/main/examples/69_hopper_mixed_dtype_grouped_gemm.
  - Ours [V]: our Triton fused-decode ("tri") lost badly (16K: 9.7 ms vs deq 6.6; 753: 896 vs Marlin 642). The likely cause [I] is no warp specialization, so decode serializes with the MMA. That is why a CuTe-DSL / quack-based kernel is the hypothesis, not a Triton retune. Our sweep also showed "decode is free on the H200" when it's off the MMA critical path (dev/h200_lab/RESULTS.md: exact 6-op decode at 3.88 TB/s).
- **Rule compliance:** NVFP4 stays NVFP4; decode happens in-kernel every call; activations BF16; no caching. Prepare-time repack into the quack blob/strip layout is a lossless byte permutation. CuTe-DSL JIT runs in-process [I; check that `cute.compile` doesn't spawn processes. Triton already spawns ptxas and passes].
- **Plausibility that leaders do this:** high [I]. The arithmetic in §1.4 says ≥1.7× needs a ≲300 µs T=753 MoE, and nothing in-image gives that out of the box.

### H1b. Same kernel, T=753-only "weight-stationary" variant
CTA = (expert, 128 weight rows) and loops over all of that expert's token tiles, keeping the decoded A fragments in registers across tiles where the per-expert token count is ≤ 512. Saves a re-decode per token tile and makes T=753 purely weight-stream-bound for the cold experts. Expected 10–20% on top of H1 at T=753 [I]. Same compliance.

### H2. `humming` (vllm-project/humming 0.1.12), SGLang's own NVFP4 W4A16 MoE backend, if installed. Gain: T=753 MoE ~450–500 µs → geo ~1.33 [I]
- **Mechanism:** a library swap for the 753 (and maybe 3012) bucket. INDEXED mode uses moe_align ids like Marlin, but with wgmma swap-AB and block_m up to 176 instead of mma.sync with 64.
- **Evidence:**
  - moe_opus.md §1.5 [V source]: native lossless NVFP4 schema (E4M3/16 + FP32 tensor scale). Must pass `a_dtype=bfloat16` (its SM90 default is FP8 activations, which is disallowed).
  - Vendor H200 dense INT4: M=64 28 µs vs Marlin 43; M=128 36 vs 56 → ~1.5× Marlin at our per-expert M.
  - Pinned in SGLang a55ab7d's pyproject, so it is plausibly in the image [I, never probed].
- **Compliance:** fine if `a_dtype=bf16`. JIT goes through an nvcc subprocess, so check the "starts processes" rule. That is a real risk; humming may be unusable for that reason alone.
- **Why it matters:** it is the cheapest explanation for teams at 1.3–1.45×, and a 1-day stopgap for us.

### H3. Better BF16 grouped GEMM on the dequant scratch (16K, 3012), plus cheaper or hidden dequant. Gain: +2–5.5% geo
- **(a) Faster GEMM:**
  - Options: quack `gemm` with `cu_seqlens_m` (varlen_m) + `A_idx` (gather_A), with a SwiGLU/gated epilogue [V interface in quack/gemm_interface.py L471–481]; or DeepGEMM `m_grouped_bf16_gemm_nt_contiguous` (r2f "dg", never judged).
  - Target: ≥750 TF vs our Triton 590–680 TF → −0.6–0.9 ms per 16K shape → ft 1.517 → ~1.62 (model at −0.75 ms: geo 1.241, +2%).
- **(b) Dequant off the critical path:**
  - Issue `_dequant` on the router side stream right after routing so it runs under the pooler GEMM (1.39 ms at 16K, compute-bound) while the dequant is memory-bound.
  - Risk [I]: nvjet kernels use ~full smem/regs per SM, so the dequant CTAs can't co-reside and the overlap could be ~0. Workaround: give cuBLAS an SM carve-out (`torch._C._set_sm_carveout_experimental(n)` → cuBLASLt SM_COUNT_TARGET [I, exists for async-TP in torch ≥2.6; verify in torch 2.14]).
  - Model: hiding 60% of the dequant gives **geo 1.282** (+5.5%), mostly t4.
- **Compliance:** fine (all inside the timed call). The scratch is input-independent per call but refilled every call. No BF16 weights are kept between calls.
- **Plausibility as a leader technique:** medium. It is a mid-board technique (1.3–1.5×), superseded by H1.

### H4. Glue: boundary/norm fusion and bandwidth. Gain: +1.5–2.5% geo
- **Recompute instead of store:** boundary 1 writes only h (reads s 4 B + a 2 B, writes h 2 B). Boundary 2 recomputes s1 = α1·s + β1·rmsnorm(a) from s and a, with the rms(a) row scalars saved as [T] fp32, then writes s2 and next. Total 22 B/elt instead of 24.
- **More bytes in flight:** ≥ 32 KB in flight per SM; ≥ 264 CTAs reach 4.2–4.4 TB/s [V RESULTS.md]. Today: 1 row/program, 16 warps.
- **Pre-expert norm:** apply (1+w) as a column scale in the pooler epilogue and 1/rms as a row scale in the GEMM1 epilogue (linear, exact up to BF16 rounding of the pre-norm activations). Drops `_rownorm` (113 µs at 16K).
- **Post-expert norm + weighted sum:** fold into the GEMM2 epilogue via per-route row-sumsq atomics plus a light combine. `_wsum` is 125–133 µs at 16K.
- **Expected:** glue 1.10 ms → ~0.8 ms at 16K, −50 µs at 3012 → **geo +1.8%** at −25%.
- **Compliance:** fine. Keep BF16 activations where SGLang has them: h, pn, a and f stay BF16; s stays FP32.

### H5. Attention: FP8 hdim64 prefill is MUFU-bound, so offload exp2 to FMA (FA4-style) in a custom FP8 kernel. Gain: +2–3% geo, multi-day
- **Evidence [V arithmetic]:** FA3 sits at 57–60% of the MUFU bound on all four full shapes, with the tensor pipe at ~33% of FP8 peak.
  - FA4 cubic exp2 emulation: rel. error 8.8e-5, ~9 FP32 ops, and portable to SM90 as scalar FMA (attention_kimi.md §6a [V]; https://github.com/Dao-AILab/flash-attention/blob/10b74d98fb26113b014b33d947c8bbe4e83fbf7a/flash_attn/cute/utils.py#L720-L798).
  - On Hopper an emulated exp costs ~7–9 FMA-pipe ops (≈ 16–18 exp/clk/SM), so a 25–40% offload could lift the exp ceiling ~1.3–1.5× [I].
  - FA3 paper: hdim64 FP8 is its weakest config (https://arxiv.org/abs/2407.08608).
- **Expected:** −20–30% attention on t1/t4 full and 16K full shapes (the weight-16 ones).
- **Compliance:** fine. Every key attended, P→FP8 as FA3 does, Q FP8. The approximate exp is at least as accurate as FA3's P→E4M3 rounding.
- **Plausibility for leaders:** low–medium (heavy work, small geo). It is the most likely differentiator among the top 5, though.
- **Cheaper attention knobs already tried [V NOTES]:** num_splits / pack_gqa give nothing; fa3c (contiguous KV, TMA) gives −4–6% on full shapes with context and is already in f1.

### H6. Dense and launch polish. Gain: +1–1.5% geo
- cuBLAS already runs at 720–790 TF [V].
- Remaining options [I]:
  - One GEMM for h @ [pooler; router_hi; router_lo]^T (N = 4608), which fixes wave quantization at T=753 (the qkv GEMM has only 54 tiles of 128×256). Output dtypes differ; use FP32 out for the router slice via a CuTe/quack epilogue.
  - PDL/graph-node trimming: ~0.6–1 µs per node [V RESULTS.md], about 18 nodes → ~1–2% at T=753.
- Compliance fine.

### H7. Skew-aware persistent scheduling (part of H1)
- At 753/3012 the hot expert holds ~40% of routes with 13–18 experts touched; at 16K, 8–15k of ~30k routes go to the top expert.
- Order tiles heaviest-expert-first (LPT) across a persistent grid, and keep same-weight-tile token tiles adjacent for L2 reuse (GM grouping, already in our Triton GEMM).
- Expected: 5–10% of MoE time at 753/3012 versus a naive expert-major grid [I].

---

## 3. Rule-bending check (do NOT pursue)
- **Is 1.745× possible without bending rules?** Yes per the model [I]. MoE at 250/950/4300 µs plus glue −25% plus attention −10% on full shapes gives 1.714; adding attention −20% and dense −5% gives 1.772. The compliant practical ceiling is ≈ 1.9–2.0×. No current board entry looks impossible.
- Shortcuts that would make 1.7–2.0× *easy*, all disallowed. A sudden jump past ~1.9× on the board would point to one of these:
  - **FP8 activations in the MoE.** quack ships `gemm_w4a8` with per-token FP8 activation quantization, in-image, one call [V source gemm_w4.py L161–232]. Model: MoE 180/500/2300 µs → geo **2.02**. It breaks "activations BF16 wherever SGLang keeps BF16" (SGLang's Marlin path is BF16 × W4). The judge's 3–15% tolerance would not catch it.
  - **Storing dequantized BF16 expert weights in prepare** (removes the 0.6–0.76 ms dequant). Breaks "NVFP4 stays NVFP4".
  - Dropping the router lo half (hi-only BF16 router); caching routing or outputs; skipping causal/sliding blocks beyond what masking requires; FP8 rounding of h/pn/inter.
- Our files: keep Kimi + Opus pre-submit reviews and watch the FP32-stored-norm-weight pattern (already caught once).

---

## 4. Ranking (plausibility as a leader technique × geo gain for us)

| rank | hypothesis | geo gain (alone, from 1.215) | plausibility | effort |
|---|---|---|---|---|
| 1 | H1 at T=753 (fused W4A16 grouped, ≤ 300 µs) | +17–19% | high (≥1.7× needs it) | 1–3 days (CuTe-DSL on quack) |
| 2 | H1 at T=3012 / 16384 (no dequant scratch) | +11% (on top of 1: 1.416 → 1.577) | high | same kernel, +1 day |
| 3 | H3b dequant under pooler (side stream ± SM carve-out) | +3–5.5% (shrinks to ~0 once H1 lands) | medium | hours |
| 4 | H2 humming for 753/3012 | +9% (T=753 at ~450 µs) | medium (if importable, no subprocess) | 1 day |
| 5 | H3a quack/DeepGEMM grouped BF16 at 16K | +2% | medium | 1 day |
| 6 | H4 glue fusion | +1.5–2.5% | high (top teams polish) | 1 day |
| 7 | H5 attention exp emulation | +2–3% | low–medium | 3–5 days |
| 8 | H6 dense/launch | +1–1.5% | medium | 0.5–1 day |

Combined realistic target: H1 (753:300, 3012:1050, 16K:4500) gives **1.577**. Adding H4 (glue −25%) brings it to **1.615**, and H6 (dense −5%) to **1.643**. H1 at its optimistic end (250/950/4300) plus H4 gives 1.689. Reaching ≥1.72 then needs H5 or H6 as well.

---

## 5. H200 session: top-5 tests (short block; each self-contained; graph replays with a 512 MB cold-L2 flush as the judge does; harness `h200/judge_replica.py` / `h200/common.py` ncu wrappers)

Inputs for all MoE tests: per-expert token counts from judge-like routing. Precompute locally from `reference.generate_input` + `ref_front` + `case_fields` at T = 753 / 3012 / 16384 with 3 seeds, and save the per-expert count lists as JSON so the H200 needs no reference import. Fallback: synthetic, top expert 40% at 753/3012 and ~50% at 16K, 14/16/15 experts touched, 1.85 routes/token.

### T1 (H1 feasibility, ~10 min): quack `gemm_w4a16(wformat="nvfp4")` per-expert throughput and a grouped estimate
- **Build:**
  - Repack one expert's w13 (8192×4096) and w2 (4096×4096) with `prepare_w4_weight(q, sf, "nvfp4")`. Pass the global scale as `tensor_scale`.
  - Time graph replays at M ∈ {16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384}.
  - Same M, three references: (a) cuBLAS BF16 `F.linear` on the dequantized expert (upper bound); (b) our Triton `_moe_gemm` on a BF16 scratch (1 expert); (c) Marlin `moe_wna16_marlin_gemm` with 1 expert.
  - Record µs, TF, weight-GB/s, compile time, graph-capture OK, and rel. error vs `nvfp4.dequantize` @ x (< 1e-2).
- **Grouped estimate:** sum the per-expert graph times for the judge-like count lists, G1 + G2, minus ~2–3 µs launch per extra expert. This approximates an ideal grouped kernel (a pessimistic bound on tails, optimistic on L2 sharing).
- **Confirm (go H1):** ≥ 600 TF at M ≥ 1024 (G1 shape), and a T=753 grouped estimate ≤ 350 µs (G1 + G2) with M ≤ 64 experts streaming ≥ 3.3 TB/s.
- **Refute:** < 450 TF at M ≥ 1024 or a T=753 estimate > 500 µs. Then the RS-wgmma decode isn't cheap enough on the H200 with quack's mainloop; fall back to H2/H3 and keep Marlin at 753.
- **1-day implementation if go:** CuTe-DSL kernel = quack `GemmSm90` + `TransformAW4` NVFP4 mainloop, with:
  - B = the expert-sorted, BM-padded token buffer (our `_align` output + one gather kernel), loaded by TMA;
  - a device-side tile list (expert, weight-row tile, token tile), persistent and heaviest-first;
  - per-tile A/SF pointer offset by expert;
  - epilogue α = gs[e], with SwiGLU for G1.
  - Ship at T=753 first (biggest geo per µs). Validate with f1's prepare replay guards (Marlin fallback).

### T2 (H2 probe, ~5 min): humming
- **Build:**
  - `import humming; humming.__version__`, then check whether its JIT spawns nvcc (strace-free check: monkeypatch `subprocess.Popen` to log calls during the first compile).
  - If importable: NVFP4 schema with `a_dtype=bfloat16`, `gemm_type` INDEXED and GROUPED_CONTIGUOUS.
  - Run G1 + act + G2 on the judge-like count lists at T = 753 / 3012 / 16384; compare to Marlin and our deq.
- **Confirm:** T=753 G1 + G2 ≤ 450 µs with exact output (≤ 1e-2 vs reference experts), and no subprocess at call time (prepare-time JIT is acceptable only if the rules allow it; ask before relying on it).
- **Refute:** not installed, spawns nvcc, or ≥ 600 µs at 753.
- **1-day if go:** wire it in as `("hum", cfg)` for the 753 (and possibly 3012) bucket in cand_f1_nw's plan table, plus the existing validate/fallback.

### T3 (H3, ~10 min): BF16 grouped GEMM alternatives and dequant overlap at 16K / 3012
- **(a)** On the f1 dequant scratch with judge-like counts, time G1 and G2:
  - quack `gemm(A=x_sorted or A_idx gather, B=(L,K,N) scratch view, cu_seqlens_m=…)`, with its gated/SwiGLU epilogue if the API has one in 0.6.5;
  - DeepGEMM `m_grouped_bf16_gemm_nt_contiguous` (code in cand_r2f, "dg");
  - compare to our Triton (G1 128x128x64 w8 s4 GM8 ≈ 3.0 ms, G2 ≈ 1.47 ms at the 2.5 skew).
- **(b)** Whole-layer graph replays of cand_f1_nw at shapes 5 and 2 (16K s32k, 3012 sliding), three variants:
  - (i) as is;
  - (ii) `_dequant` moved onto the router side stream after `_routing_kernel` (joins before MoE);
  - (iii) = (ii) + `torch._C._set_sm_carveout_experimental(16..32)` around the pooler GEMM, if the call exists.
  - Confirm with layer time and output equality vs (i).
- **Confirm:** (a) ≥ 10% faster G1 + G2 → swap the GEMM (1 day). (b) ≥ 300 µs saved at shape 5, or ≥ 150 µs at shape 2 → ship (hours).
- **Refute:** (a) < 5%; (b) < 100 µs, meaning no co-residency (expected if nvjet fills the SMs).

### T4 (H5 go/no-go, ~5 min): ncu on FA3 at shape 7 (16K, ctx 64K full) and shape 3 (t4 full)
- **Metrics:** `sm__inst_executed_pipe_xu` / pipe-xu utilization, tensor-pipe FP8 active %, FMA-pipe %, issue-slot utilization, top stall reasons. Use `ncu --set full -k regex:flash -c 1` with clocks locked as in the rental notes.
- **Confirm (exp-bound):** XU ≥ 55% of peak with tensor ≤ 40% and FMA ≤ 50%. That would make an exp-offload kernel worth a multi-day effort (+2–3% geo), starting from FA4's CuTe SM90 forward + scalar `ex2_emulation`.
- **Refute:** issue-bound or smem-bound (e.g. the FP8 V-transpose). Then attention stays FA3 + fa3c and the effort moves to H1/H4.

### T5 (H4, ~5 min): boundary/norm micro-bench at T = 16384 and 3012
- **Build:** standalone Triton variants on random inputs, all with bit-for-bit torch fp32 checks:
  - (i) the current `_boundary_kernel` pair (`num_warps=16`, 1 row/program);
  - (ii) 2–4 rows per program, 8/16 warps, ≥ 264 CTAs resident;
  - (iii) the recompute pair (boundary 1 writes h + rms(a)[T]; boundary 2 reads s, a, f and writes s2, next);
  - (iv) `_rownorm` and `_wsum` with the same bytes-in-flight treatment.
- **Confirm:** pair ≤ 720 µs at 16K (vs 849) and ≤ 136 µs at 3012 (vs 160): ship (1 day incl. the pooler-epilogue (1+w) fold).
- **Refute:** < 5% → leave glue alone.

Order on the H200 if the block is short: **T1 → T2 → T3b → T4 → T5 → T3a.** T1 decides the next 2–3 days. T2 and T3b are cheap ways to bank +5–9% while H1 is built.

---

## Appendix: score model (reproducible; /tmp/pfh/model.py)
For each shape, the profile components (MoE, attention, dense, glue) are rescaled by k = judge_ours / Σ components (k = 0.96–1.05). Scenario targets replace components, and per-load ratios use the judge's SGLang times from f389dcd4. Key data:

```
shape      w   sglang   ours     moe     attn    dense   glue
t1 s 753   46  1089.5   1064.3   711.6   32.1    206.1   66.7
t1 f 753   16  1485.9   1463.2   747.1   425.2   265.6   80.5
t4 s 3012  46  3269.7   2797.2   1718.6  66.5    760.6   214.6
t4 f 3012  16  5035.4   4435.0   1820.9  1597.5  847.8   234.3
ft ctx0    16  18622.9  11788.2  5869.3  905.1   4236.6  1104.6
ft s32k   138  16693.9  10717.6  5254.8  305.6   4225.5  1101.4
ft f32k    16  21766.2  15295.0  6084.3  4267.8  4232.8  1094.5
ft f64k    16  25555.7  18899.8  5659.6  7654.7  4232.9  1105.5
```
SGLang reference split (our sweep1 run f41c1f67 ≈ SGLang's pipeline) [V]: Marlin 742–819 µs at 753, 2.30 ms at 3012, 10.8–11.5 ms at 16K; act_and_mul 14 / 53 / 285–290 µs.
