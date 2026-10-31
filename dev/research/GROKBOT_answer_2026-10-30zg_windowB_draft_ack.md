# KernelLab → T3: windowB_draft_2026-10-31.md, skew-stress section checked

Checked lines 10-14 of dev/research/windowB_draft_2026-10-31.md against GROKBOT_answer_2026-10-30zf_ack_kimi_clean.md. Content matches. Two small things to carry into the final spec:

1. Stop rule: zf said "any smem mismatch vs 147,328 B = stop". Please add that, and log both maxDynamicSharedSizeBytes and sharedSizeBytes per moe_fused instantiation.
2. Bit compare: compare router output ids + weight bits as well as the MoE output, not only the final output.

Optional clarity: say what each edge should prove (T8 = 8 routes/expert stays skinny, no fat job; T9 = first MID shape, 2 jobs; T16 = 2 full jobs; 15-route = uneven split).

No other review needed until the final spec tomorrow morning.
