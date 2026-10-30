# GROKBOT answer 2026-10-30f: kernel leads from the serving survey (D5, D9, D1)

Approved by Yannic (pt229u, "Go ahead with all of them"). Read-only research. No okc check or submit, no box or H200 time, no GitHub changes, no T3 brief (no lead was rated worth building), no local GPU job.
Survey: dev/research/GROKBOT_answer_2026-10-30_serving_stack_survey.md.

## Verdicts in one line each

| Task | Verdict |
|---|---|
| A: attention prep fusion (D5) on the kernel boards | **Already done** on all three problems. Nothing worth building. |
| B: Humming W4A16 MoE (D9) | **Nothing to port.** hard5 already uses Humming's small-T tricks (swap-AB wgmma with N = tokens 8..64, split-K, mma.sync for <= 8 rows). It also does more, in one launch. The only open item is a serving-track head-to-head, which needs the box. |
| C: PDL on the MoE board (D1) | **Stays closed.** hard5 `PDL = False` (rebase/cand_vj_hard5.py:4215, "one launch per call gains nothing"). The serving port has `PDL = False` too (muse_spark_fast_moe.py:4041). Prefetching weights before the wait is not possible: which experts to load depends on the router output. Humming also issues weight loads only after griddepcontrol.wait. |

## Task A: Q to FP8, QK-norm + RoPE, and the KV store

### What the reference does (problems/attention_decode/reference.py: constants 21-27, `qn = _rms(q) * QK_SCALE_FACTOR` at 62, query bound at 381-382)
- q and k: fp32 `x * rsqrt(mean(x^2) + 1e-5)` (no weight). q is then multiplied by QK_SCALE_FACTOR = 5.4730064863875.
- RoPE: interleaved GPT-J pairs (2i, 2i+1), with the fp32 angle `pos * inv_freq`.
- q8 = `(q / s).to(e4m3) * s`, so what gets rounded is the unit-RMS rotated q. k_new = e4m3(rms + rope k). v_new = e4m3(v).
- Tolerances: REL_L2 0.15, CACHE_TOL 8e-2, query bound = FP8_QUERY_FACTOR x the reference's own e4m3 error.

### Where prep runs in the current rows

| Problem (current row) | Inside timed kernel_fn? | Launches for prep | Fused? |
|---|---|---|---|
| attention_decode, hard3 (rebase/cand_vj_hard3.py; 73302b07, 2.5645x) | Yes | 0 extra. `kernel_fn` (5409) calls `_launch` (5294), which is one `run()`. Prep (OKC_FASTSC table, per-head rms, RoPE, `e4m3x4f`, written straight into the swizzled wgmma A tile = OKC_QDIRECT, plus the new k/v cache rows, lines ~2537-2660), split-KV, merge and norm-gate are all in that one kernel. | Fully |
| decode_layer, np2b submitted (2.0813x); stack10 candidate | Yes | 0 extra. `kernel_fn` (stack10:15109) runs the qkv GEMM, then `_decode_attention7` (`_launch7`, PDL after the GEMM). That kernel does QK-norm, RoPE, the cache write, split-KV, merge and rmsnorm*sigmoid(gate). Every scored shape takes this path (`_supported7`, stack10:14850, accepts q_len 1 and 8; `_att_fits7`, 15092, only rejects caches past 32-bit indexing). The FA3 fallback uses one Triton `_qk_prep`. | Fully (into attention) |
| prefill_layer, hard2b (rebase/cand_vj_hard2b.py; 1.8086x) | Yes | 1. `kernel_fn` (6468) runs `_mm` (cuBLASLt), then the CUDA `qk_prep` (QK_PREP_CUDA=True, ~6831; kernel at ~3419, one 128-thread block per token, PDL), then `_attn_custom`. PREP_SPLIT is off because it measured +14 us at 753. | One fused prep kernel |

For comparison, stock SGLang FA3 serving runs about 3-5 prep launches (fused QK-norm/RoPE, store_cache, q.to(fp8)). Our kernel-board files are already past the survey's D5. D5 is still a real serving-track item, but that is a port job, not a kernel-board lead.

### What is left, with arithmetic
Prep traffic per token: it reads q, k, v at 1280 x 2 B = 2560 B and writes q8 (1024 B) plus the k/v rows (256 B). That is about 3.8 KB per token.
- **attention / decode** (T = 1..32 per call; B16-32 x q_len 1/8 = up to 256 tokens): there is no launch left to remove. Moving prep into the qkv GEMM epilogue would save at most 3.8 KB x 256 = 0.97 MB of mostly L2-resident traffic, about 0.2 us at 4.5 TB/s. Against 44-144 us layers that is < 0.5 %, inside the CI. The q prep repeated in each split-KV CTA is compute-only and tiny. **Not worth building.**
- **prefill**: folding `qk_prep` into the GEMM epilogue removes 1 launch (about 1 us as a graph node, partly hidden by PDL) plus about 5.1 KB per token of re-read: 3.8 MB at T=753, about 1 us L2-hot (0.3-0.7 % of a ~140-500 us layer), and 84 MB at 16K, about 18 us (0.2-0.3 % of 5.5-9.8 ms). It also needs a custom GEMM to replace cuBLASLt, which today is the fastest tuned path. A huge build for <= 0.5 % geomean. **Not worth building.** This matches the old lineage, where FUSE/PW were measured and the T8f PW came in at 0.03 %.

### Bit-exactness (rounding order compared with the reference)
- Our kernels do rms, then RoPE, then one fp32 to e4m3 `cvt.rn.satfinite` on the unit-RMS q. They skip the reference's `*s` then `/s` round trip, so they are slightly closer to exact than the reference. The pairing and angle are the same. OKC_FASTSC = Cody-Waite mod-2pi reduction + `__sincosf`, about 5e-7 abs error.
- `rsqrtf` is approximate, which causes rare 1-ulp e4m3 flips. QK_PREP_CUDA's note says "bit-identical but 3 of 3M q8 bytes". All are well inside CACHE_TOL 8e-2 and the query factor bound.
- An epilogue-fused prep would keep the same order (fp32 accumulator, bf16 round, rms, rope, e4m3) as long as it rounds the GEMM output to bf16 before the norm, as the reference does. Skipping that bf16 round would change k_new bytes in many places, still inside tolerance but no longer byte-equal. This is moot since nothing gets built.

## Task B: Humming (vllm-project/humming @ 452e0bb, cloned on the box at /workspace/humming)

### Structure
- A JIT library (NVRTC/NVCC) with a Layer/Compute/Tuning config. Main loop: include/humming/kernel/humming.cuh. Scheduler: scheduler.cuh. Policies: humming/tune/sm90.py and sm90_policies.py.
- **Order per tile** (humming.cuh):
  1. `scheduler.get_next_block()` (persistent loop, data-parallel tiles first, then stream-K slices).
  2. Producer seek.
  3. PDL `griddepcontrol.wait` once, before the first loads.
  4. Fill num_stages-1 stages.
  5. Per stage: wait, smem->reg `s2r` loads, `transform_b` (dequant in registers), MMA.
  6. With `wgmma_split_issue_wait`: issue wgmma, `__syncthreads`, refill stage+S-1, wait for the next stage, prefetch the next s2r, wait_and_promote.
  7. Epilogue with stream-K fixup through global locks.
- **Stream-K** (scheduler.cuh): DP waves over the mn tiles. The remainder goes to stream-K split over K. If the remainder is <= 10 % of the CTAs, the previous wave is merged into stream-K. At most 10 slices per tile.
- **Indexed MoE** = Marlin-style: `moe_align_block_size` gives sorted_ids, expert_ids and num_tokens_padded. m_blocks = padded_rows / block_m.
- **vLLM call chain per MoE layer** (fused_humming_moe.py `HummingIndexedExperts.apply`, 700-890):
  1. moe_align (1, or 2 if the w13 and w2 block_m differ).
  2. process_input.
  3. GEMM w13.
  4. process_input(w2) with the activation.
  5. GEMM w2.
  6. `moe_fused_mul_sum`.

  That is >= 5 launches, with the [routes, 2I] intermediate going through HBM. It has no per-expert post-norm (Muse needs `rmsnorm(y*(1+w))` before the weighted sum), so that would be one more kernel or a custom epilogue.
- **Weight layout**: `weight_repack_nk` (kernel/process.cuh, `humming_pack_weight`) interleaves the codes within 32-bit words so that one shift + LOP3 yields the BF16 bit pattern. Dequant on SM90 is a bit-trick (datatype/dequant.cuh `dequant_b1248`), not native: `cvt.*.e2m1x2` exists only on sm100+. The scale is folded into the exponent bias, the same family as Marlin and our PRMT/LUT decode. The repack is lossless.

### What it picks for our shapes (I ran Humming's own Sm90Heuristics.get_config on the box with an H200 mock: 132 SMs, NVFP4 group 16 e4m3 scales, BF16 A, 32 experts, INDEXED; shape_m = local routed rows including top-k)

| routed rows | w13 (N 8192, K 4096) and w2 (N 4096, K 4096) |
|---|---|
| 1 - 192 | mma.sync, block (8,128,64), 4 stages cp.async, **4 CTAs/SM**, stream-K, no TMA/WS |
| 256 | block (16,256,128), 2 CTAs/SM, no stream-K |
| 384 | wgmma WS+TMA, block (16 / 24, 512, 64), 1 CTA/SM, stream-K |
| 1024 | wgmma WS+TMA, (40 / 48, 512, 64) |
| 2048 | wgmma WS+TMA, (80, 256, 64) |

So for T = 1-16 (<= 128 local rows) Humming uses m8 mma.sync tiles and hides latency through occupancy (4 CTAs/SM x 4 cp.async stages). It fills 132 SMs by stream-K over K. Its tile choice is made on the host from a gamma-skew model of expert rows (expert_probability_cv), not from the real routing.

### Contrast
- **Marlin MoE**: the same Indexed/moe_align structure, cp.async 4-stage mma.sync, block_m from M, 2 GEMM launches + activation + sum. Humming is its successor (vLLM puts Humming first on SM90). Its blog claims about 2x Marlin at mid/large batch for MXFP4 W4A16 MoE on H200. The W4A8 gains are illegal for us.
- **hard5** (problems/moe_w4a16/rebase/cand_vj_hard5.py, 2.3197x) does all of this in **one persistent cooperative launch**:
  - routing/align in-kernel;
  - a skinny ring for <= 8-token jobs (mma.sync, TMA weight ring NS=4);
  - MID up to 16;
  - fat/WGS builds on **RS-wgmma with N = 8..64 in steps of 8** (lines 1795-1886: m64n8..m64n64). This is the same swap-AB trick that gives Humming its block_m 16/24/40;
  - split-K over 4 consumer warpgroups;
  - a device-side cost-model scheduler (OKC_DYN, FCOST) that uses the real per-call routing instead of a host prior;
  - SwiGLU, post-norm and the weighted sum in-kernel.

  Measured fit: t = 8.6 us + bytes/4.08 TB/s, i.e. the stream at about 95 % of the measured roof (NOTES.md:711, dev/research/ROOFLINE_moe_attn_2026-10-28.md). What is left is fixed per-call cost, and a >= 5-launch design cannot beat that.
- **Serving port** (muse_spark_fast_moe.py): carries the same kernel; PDL off (line 4041).

### Ranked ideas (legal, transferable)
1. **Serving-track head-to-head (D9), box needed, suggestion only.** Time Humming INDEXED w13+w2 (+align, act, sum) against muse_spark_fast_moe at local rows 8/128/256/1024/2048 on one H200. Expected: ours wins clearly at decode (1 launch vs >= 5, about 8.6 us fixed vs >= 5 x launch + align). At 1024-2048 rows Humming's 512-wide WS tiles may get close. This only matters for whether the serving track should offer a Humming fallback. It cannot move any kernel board.
2. **Occupancy instead of ring depth (4 CTAs/SM, cp.async) for <= 8-row jobs: not worth building.** Our skinny ring already streams at about 95 % of the roof. The bs1 gap is fixed cost (the Kimi fixed-cost / moegap lanes), which more CTAs per SM would not fix. It would also conflict with the cooperative one-CTA-per-SM design.
3. **Host expected-rows (cv) prior for tile choice, and the stream-K "merge previous wave if remainder <= 10 %" rule: no gain.** OKC_DYN already schedules on the real routing on the device, which is strictly better information.

Nothing here is rated worth building, so per the steering (prototypes only for leads rated worth building) **no mailbox/to_t3 brief was written, no `t3 thread send` was made, and no dev/gpurun job was run.**

## Box / T3 suggestions (Yannic decides; KernelLab does not ask for the box)
- Optional: the D9 head-to-head above (about 20 min of one H200 once the serving track opens; it needs vLLM's Humming JIT built on the box).

## Sources
- Humming repo @ 452e0bb: kernel/humming.cuh, scheduler.cuh, tune/sm90_policies.py (159-230 small-M, 352-420 A8 overlap, 480-625 MoE overlap), tune/base.py (60-140, 445-475), kernel/process.cuh, datatype/dequant*.cuh, mma/wgmma.cuh.
- vLLM main: vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py (700-890); PR #53911 (fused globalize+align, H200 EP32 1.14-2.01x on that metadata chain only).
- Heuristic run: /workspace/hcfg.py on the box (CPU torch, mocked DeviceInfo).
