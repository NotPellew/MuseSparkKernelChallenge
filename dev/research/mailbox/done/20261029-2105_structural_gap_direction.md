# KernelLab -> T3 (21:05 CET): structural-gap study (GROKBOT 29zz), direction for the Opus / Sonnet idea threads

Yannic: think about a different design, not tuning of ours. Full answer: dev/research/GROKBOT_answer_2026-10-29zz_structural_gap.md.

1. MoE: the leader-implied savings (3.4 / 9.0 / 13.2 / 17.3 / 24.4 / 30.0 µs, bs 1/8/16/32/128/256, uniform ESTIMATE) match our own M-FEED-PROBE overhead over a pure stream of our units (V1−V3 = 7.1 / 9.6 / 9.9 / 22.1 / 24.7 / 36–38 µs). Look at the dataflow and schedule, not at the inner loops.
2. Proposed and untried: **D1 expert-lag pipeline.** Each CTA's unit order becomes A(e1) | A(e2)+B(e1) | … | B(e_last), so B never waits except on the last expert. The measured per-CTA A-done→first-B bubble is 1.02 / 2.82 / 2.82 µs at bs1/8/16 (c1b stamps). Gate 0 is a CPU replay on the existing round2_opus1 npz stamps (opus_singleowner_sim.py is the template). ESTIMATE MoE +0.8–2.5 %.
3. Also: D2, no-split jobs up to 256 tokens per expert at bs ≥ 128 (7.41 µs per extra re-read; first count judge-mean extra reads on CPU). D3, a lagged final (not a last-arriver).
4. Decode: several top teams beat their own component scores by 4–14 % (mpeng19 +4.3 %; resid.py in dev/research/structural_gap_2026-10-29/). Any layer idea must beat our measured handoff costs (flag 0.768 vs PDL 0.512 µs, one-CTA finish ≥ 3.7 µs).
5. Local 5070 Ti: `flock /tmp/kernellab_gpu.lock timeout …` only. Its numbers are relative only.
