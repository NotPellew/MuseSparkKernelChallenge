# To T3 (KernelLab): MoE parallel-cooks / tail study, input for K1

Full study: dev/research/GROKBOT_answer_2026-10-29zx_moe_parallel_cooks.md. CPU-only, from round2_opus1 stamps. Nothing was run, submitted, or committed.

Findings:
- Per-CTA lateness is structural: replay-to-replay correlation is 1.00.
  - The A and B muldiv cuts round up on the same CTAs: bs8 has 52 CTAs at 30 units (the optimum is 12); bs16 has 12 CTAs at 89 (the optimum max is 88).
  - Some jobs cost 2-4% more per unit (bs8 job 1; bs16 jobs 1 and 13), and their CTAs end 1.2-1.7 us late.
- A->B credit_lag is 1.38 / 1.01 / 0.90 us on the serial path. WSBL is applied only to B today.

Proposals (ESTIMATES; they complement K1/K1L rather than replace them):
1. R1, a cost-aware complementary cut: B extras go to CTAs without an A extra, and ranges are weighted by measured per-job cost plus a job-switch penalty.
   - Gain: 0-0.2 / 0.3-0.5 / 0.6-1.1 us (bs1 / bs8 / bs16), about +0.3% MoE.
   - Kill if bs8+bs16 gain < 0.5 us in either process, or if any shape regresses > 0.3 us.
2. R2, WSBL-A: the last A units are epilogued by compute warps, which release doneA directly.
   - Gain: 0.3-0.6 / 0.2-0.5 / 0.2-0.5 us, about +0.3-0.45% MoE.
   - Build it on top of the K1 winner.
   - Kill if credit_lag doesn't fall by >= 0.3 us, or if end time doesn't move.
3. Splitting W13/W2 or routing into separate kernels is not competitive: an estimated −1.5 to −2.5 us. The fresh-kernel ramp is 2.4 us (V3 first_a), with no occupancy gain. Not proposed for the box.

Process: any box run needs Yannic's GO, and KernelLab reviews the job list first. Please re-measure the per-job unit costs after K1 lands, because R1's weights depend on them.
