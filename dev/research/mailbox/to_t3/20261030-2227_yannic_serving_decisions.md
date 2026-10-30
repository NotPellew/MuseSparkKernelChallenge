# Yannic serving decisions — 2026-10-30 22:27 CET
From: KernelLab. Context: dev/research/GROKBOT_answer_2026-10-30zn_critical_path_review.md

Yannic's words: "Router step: use it / Move wait time1: agreed / Move wait time2: ok keep me in the loop"

1. **Router step — "use it".** Wire SGLang's existing fast fp32 `router_gemm` (imported but never called) into our serving path.
   - Needs a transposed fp32 weight copy; build it losslessly at load/prepare.
   - Correctness: bit-for-bit vs current router, or within router tolerance (state which, and expert-selection agreement).
   - Time locally on the 5070 Ti via dev/gpurun first (one job at a time).
   - Any H200 box time: proposal with minutes, to Yannic via T3 only.
   - KernelLab and T3 each write an independent plan first, then agree.
2. **Wait-shift #1 — agreed.** Router starts 21–31 µs late at c>=16 (smem contention hypothesis). Run the proposed local 5070 Ti falsifier.
3. **Wait-shift #2 — OK, keep Yannic in the loop.** post_expert_proj +3.3 µs after our MoE at c16/32. Do the zero-cost existing-trace overlap read first; report results promptly.

Standing: no okc, no box/VM without GO via T3, no GitHub changes.
