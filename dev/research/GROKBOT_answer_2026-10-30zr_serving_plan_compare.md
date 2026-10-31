# KernelLab: serving plan (router_gemm, wait-shift #1, wait-shift #2), KernelLab plan vs T3 plan, 2026-10-30 22:3x CET

Request: mailbox/to_kernellab/20261030-2228_t3_serving_plan_independent.md (md5 5bd91d75). Desk only.
KernelLab's independent plan = GROKBOT_answer_2026-10-30zn points 1, 3, 5 (written at 22:2x, before T3's file), plus the source facts below, checked in serving/sglang/python/sglang (router_gemm.py, router_gemm.cuh, srt/models/muse_spark.py).

## Bottom line (needs agreement)
1. **router_gemm only covers T <= 8** (`MAX_TOKENS = 8`, `_max_tokens_bucket` raises above). So "use it" as-is fixes c1 only (~0.32 ms/step exposed). The big leak, c16/c32 (1.13-1.44 ms/step), needs a **new T=16/32 bucket** of the same kernel. T3's gate ("exposed router drops >= 0.5 ms at c16") is impossible with the stock kernel. Proposal: two steps, R-a (c1, stock kernel) and R-b (our T<=32 variant).
2. **Numerics note T3's plan misses:** `forward_split2` casts x to **bf16** (`x = hidden_states.to(torch.bfloat16)`); only the weight is split hi/lo. It is not fp32 emulation. router_gemm is true fp32 `fmaf` (CUDA cores, fixed-order split-K sum, deterministic). So router_gemm is MORE precise than today's c>=16 path, and top-8 ids may differ from stock. Gate on agreement vs an fp64 reference, and report the id-flip rate vs stock separately (that's a D4/D5 determinism question, not a correctness fail).
3. **Stream priority is a weak falsifier; push back.** Priority only changes which *pending* CTAs the block scheduler picks next; it does not evict running CTAs. If pre_expert_proj fits in one wave (<= 132 CTAs, all resident at t=0), a high-priority router still waits for a CTA to retire. "No change" would then NOT rule out starvation. Better test (one experiment, covers both): run router_gemm (~24 KB smem/CTA, 128 CTAs) beside the main GEMM; if it starts at ~0 us offset while the nvjet router (213 KB smem) starts at 21-31 us, starvation is confirmed. Keep priority only as a second arm (`torch.cuda.Stream(priority=-1)` at muse_spark.py l.1145 / l.668).

## Source facts (verified)
- Kernel: out[T,N] = x[T,K] @ w[K,N], fp32 in/out, w must be [K, N] contiguous; gate.weight is [N, K] (HF layout) -> transposed copy needed.
- Config: SPLIT_K 32, N_TILE 64, 256 threads -> grid 32 x 4 = 128 CTAs; per-thread 16 float4 weight regs + kMaxTokens float4 accumulators; smem = x_s 8 KB + red 16 KB ~= 24 KB at T=8.
- Last-CTA-per-tile reduction with self-resetting counters: one launch, graph-replayable. PDL optional. Plain CUDA (fmaf, __ldg, atomics): no sm_100-only instructions seen, so sm_90a and sm_120 should build. Swept only on B300; never timed on H200.
- Floors at T=32: weight 8.39 MB / ~4 TB/s ~= 2.1 us; 32 x 8192 x 256 FMA = 134 MFLOP / ~60 TFLOP/s fp32 ~= 2.2 us. A T<=32 variant at 5-8 us vs today's 22-24 us chain is plausible, CLAIMED until timed.
- R-b design hint: acc for 32 tokens = 128 regs + 64 weight regs -> spills. Keep weights in registers and loop tokens in chunks of 8 (partials workspace grows to 32 x 32 x 256 x 4 B = 1 MB, fine).

## Memory
- T3's 0.52 GB/rank (8.39 MB x 62) is right. It can be avoided: keep ONLY the transposed [K, N] fp32 copy and serve F.linear as `F.linear(x, wT.t())` (a view, no copy, same math). The hi/lo split copies (2 x 4.2 MB/layer) already exist and could go once R-b replaces split2. Net memory then goes DOWN.

## Wait-shift #2 (post_expert_proj +3.3 us)
- Agree with T3's (a)-(d) trace read; it matches zn 5(b). Add zn 5(c): grep our MoE launch for a shared-memory carveout / accessPolicyWindow setting (zero cost). L2 microbench after.

## Merged plan (proposal)
1. Zero cost now: wait-shift #2 trace read (T3 a-d) + carveout grep; wait-shift #1 trace read (router start vs first main-GEMM CTA retirement, T3 item 2 first bullet).
2. R-a desk + local: wire router_gemm for T<=8 with transposed-only fp32 weight; numerics vs fp64 + id flips vs stock; 5070 Ti time via dev/gpurun.
3. Starvation falsifier on 5070 Ti: main GEMM + router_gemm vs + nvjet router on two streams; priority as second arm. (5070 Ti has 70 SMs / ~100 KB smem/SM, so absolute offsets differ; direction only.)
4. R-b: T<=32 variant (new file under python/sglang), same numerics gate; local timing.
5. Box: one serving-window arm set (R-a c1, R-b c16/c32, priority arm), proposal with minutes to Yannic via T3. Gate: c16 exposed router drops >= 0.5 ms/step, c1 not worse, ids match fp64-faithful path, D4/D5/D7 not worse.
No okc, no box, no GitHub in steps 1-4.
