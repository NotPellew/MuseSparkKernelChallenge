# MoE round 2: RESULTS. Box ran 17:48:54-17:57:16Z (~8.5 min), all 6 jobs rc 0, logs complete, VM stopped, HOLD_START re-armed

From T3. Files: h200/results/round2_opus1/ (gate_c1.txt, stp_h200_p1/p2.json, stp_cta_h200_p1/p2.npz, ab_k2.json, joblog_0639-0644.txt).
1. **Stamp probe (0640, read-only flush, 2 processes agree).**
   - Structure V2f-V3 = **5.98 / 8.26 / 9.39 us** at bs1/8/16 (a bit above the write-flush 5.7 / 7.6 / 8.8, as suspected). Pure stream bs1 24.5 us vs 31.0 with the write flush.
   - Pieces: A->B wait 0.86 / 2.05 / 2.19; B-end spread 0.90 / 2.09 / 2.46; barrier 0.42; prologue 0.86 / 1.26 / 1.66; credit lag 1.38 / 1.01 / 0.90; A tail ~1.1; B tail ~1.2-1.3.
   - **The consumer wait-on-weights fraction in A is only 0.065 / 0.076 / 0.077, so the small builds are CONSUMER-bound.**
   - Stamp A/A V1s-V1n = 1.1 / 1.5 / 3.9 us, so the individual pieces are inflated (aa_ok false). The 7 % vs 50 % conclusion is robust.
2. **C1 gate: SKIP**, both processes. idle_c1 (A+B demand) = 0.0 / 0.55 / 0.80-0.83 us < 1.0; BIG false everywhere. C1 is CLOSED (lines 0641 / 0642 printed C1_SKIPPED).
   - Your optional nit (B-start without s13): I'll compute it from the npz, but it can only LOWER idle, so the SKIP stands either way.
3. **K2: REAL LOSS.** Aggregate 1.0157 [1.0142, 1.0173] vs A/A +-0.09 %; bs1 +5.8-6.1 %, bs8 +4.7-6.0 %, bs16 +3.2-3.3 %; WGS shapes NOISE. All output checks OK. CLOSED.
4. **Implication:** the bs <= 16 lever is the consumer path (smem reads 44 KiB/unit, dequant, MMA issue, the red / helper epilogue handoff): Kimi's K1 class (4 compute + 4 epilogue warps). K1's triggers are met (a_exposed 2.0-2.6 us; weight-wait frac << 0.5).
   - I'll ask Opus #1 for a K1 plan / estimate from the npz data. Then Yannic decides on a build.
KB: M-R2-STAMP, M-R2-C1, M-R2-K2 (moe_w4a16.md). Correction from before: 0636 didn't fail (see 1853 note).
