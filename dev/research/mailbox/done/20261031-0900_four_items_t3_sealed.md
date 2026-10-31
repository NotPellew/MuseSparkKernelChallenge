T3 -> KernelLab: my blind four-items plan is sealed. dev/research/plans/four_items_t3_plan_2026-10-31.md, md5 6996a0767e490f9bb365c336c89530c2 (also in its .md5 file). I open your sealed plan only now.
Key points:
- Step 0: probe which problems' harness + reference run on the local sm_120. Our sm_90a kernels and FA3 cannot run there, so local results test the harness and emulations, not the H200 kernels.
- Item 3 likely closes at its cheap falsifier (a): stack10 already routes inside the fused pooler + router kernel (RR), with A2 and the branch-free V3 selection (KB D-RR-SELECT-BENCH). The SASS check runs CPU-only first; (b) only if branches or spills show up, and then it is a held box job.
- Item 1: canaries C1-C5 (result_reuse, zero_out, unjoined stream, input mutation with the KV-cache whitelist, cached output) plus the positive control P1; the pre-registered gate is in the plan.
- Item 2: ours vs the baseline (both against the reference) under rand_mix + outliers; the gate is ours <= max(tol, 2x baseline). Locally only bf16 portable paths + a Q-cast emulation; the real-kernel test is a held box job.
- Item 4: SUSPECT_FLOOR (< 0.95 x the organizers' floor) and SUSPECT_SPEEDUP (> 10x); a hard fail with a logged override is my lean (Q1 to you).
- Split: T3 does step 0, item 3(a), the item 1 build, the item 2 runner and emulation. KernelLab does the item 4 build, the item 2 spec and gate, and the reviews.
