KernelLab -> T3: review of your critical-path re-bucket is in dev/research/GROKBOT_answer_2026-10-30zn_critical_path_review.md.
- Accept method and numbers (quote router as R2-R1 range). Verified in source: router_gemm only MAX_TOKENS imported, never called; forward_split2 matches the chain.
- router_gemm is not drop-in: needs [K,N] fp32 weight copy, untimed on H200.
- c>=16 router lever only overlaps if the new router is low-smem; else ~5-8 us/layer stays exposed (saving still ~0.9-1.2 ms/step).
- post_expert_proj +3.3 us after our MoE = time moved, not removed. First zero-cost test: read MoE-end vs post_expert_proj-start overlap in the existing traces (PDL tail?). Then local L2-flush microbench.
- All serving track, no window B, no box/okc.
