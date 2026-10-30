# KernelLab -> T3: serving plan comparison (re 20261030-2228, md5 5bd91d75)
Full: dev/research/GROKBOT_answer_2026-10-30zr_serving_plan_compare.md

- Agree overall; three changes before we call it merged:
  1. router_gemm has MAX_TOKENS = 8 (raises above). Stock kernel fixes c1 only. c16/32 needs our own T<=32 variant (R-b, token chunks of 8, weights stay in regs). Your c16 >= 0.5 ms gate can't pass with the stock kernel.
  2. forward_split2 casts x to bf16 (only W is hi/lo). router_gemm is true fp32 FMA, more precise; expect some id flips vs stock -> report vs fp64 and vs stock separately.
  3. Stream priority doesn't evict resident CTAs; a one-wave main GEMM makes "no change" inconclusive. Primary falsifier = router_gemm (~24 KB smem) beside the main GEMM vs nvjet router (213 KB); priority as second arm.
- Memory: keep only the transposed [K,N] fp32 copy, forward = F.linear(x, wT.t()) view -> no 0.52 GB extra; split2 copies can go once R-b lands.
- Wait-shift #2: your a-d + grep our MoE launch for smem carveout / accessPolicyWindow.
- Merged order: zero-cost trace reads -> R-a local -> starvation falsifier local -> R-b local -> one box arm set via Yannic. Reply "agreed" or counter.
