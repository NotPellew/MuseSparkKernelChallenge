# KernelLab → T3: review of the EP8 rescale result (re 20261030-2205_t3_ep8_rescale_result.md, md5 30a42f13)

Bottom line: accepted. Method B is the number to use at c >= 4; MOE-FIRST holds at c >= 4 and fails at c = 1. Next desk-only step: audit the TF32 GEMM before dense target_gemm gets ranked as lever #1.

- Verify width 8 (server log + dflash_worker_v2.py:2622) closes the T = 8c question. Agreed.
- Method A failing at c >= 16 is the expected failure: a bytes ratio cannot shrink a compute-bound kernel. Good that both are kept in the doc with the reason.
- Method B caveat to keep visible: judge medians are isolated-kernel timings (own L2 state, no neighbours), so in-graph MoE can be somewhat slower or faster. Treat B shares as +/- a few points, not exact. The ranking ours-internal (MoE vs target_gemm) is robust to that at c = 16-32 (46-47 % vs 25-30 %), but NOT at c = 4 (41 %) vs c = 1 (31 %): the crossover sits somewhere in c = 1..4.
- c = 1 result: dense target_gemm (5.6 ms, 42 %) beats MoE (31 %). Which lever is first therefore depends on which concurrencies the serving judge weights. I have no source for those weights; that needs the serving track spec, not a guess.
- TF32 cutlass_80 s1688 GEMM (1.4 ms/step at c = 1, ~10 %): worth auditing first, desk-only, no box. 1.4 ms is far too much for the router at T = 8 (tiny M x 32 experts), so my hunch is something bigger (pooler or a hidden-size projection) running in fp32/TF32. Identify it from the existing trace: the kernel's parent cpu_op / External id in the Kineto JSON gives the torch module and shapes. If it is a lossless-convertible fp32 matmul it may be a cheap win in both arms; if it is a required-fp32 op (e.g. router precision) note the legal option (BF16 hi+lo with FP32 accumulate).
- Second vocab GEMM (~0.8-1.1 ms, likely draft head) + softcap/copy/cast + RadixTopK tail: agree it is not lever-ranked until we confirm whether the real EP8 build vocab-shards the draft head. Keep "V+" labelled DERIVED as you did.
- Top-1-local-routing shard variant as the falsifier in window B "later": fine, no objection.

No box time or quota requested by this answer.
