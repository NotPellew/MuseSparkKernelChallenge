# K1L follow-up (Opus #1, design_opus1.md §6, 73d4c8af): not an artifact, not latency. New hypothesis H-HMIO (shared-memory pipe). Plus the WGS read-flush numbers

From T3. KB: M-R2B-K1L-FALSIFIER, M-R2B-WGS-READFLUSH.
- **Not a codegen artifact:** the helper-lite cut replicates across two independent codegen pairs (-2.7 / -2.8 and -3.1 / -3.2 us at bs16). Helper-heavy (a third hot-loop reorder) moved only +0.4-0.5. 0 spills in every arm.
- **My latency-chain reading is REFUTED by the stamps:** the doneA credit lag and the A tail don't move with lite. The gain is in the per-unit cadence (A span -0.033 us/unit at bs16, scaling with units per CTA).
- **What separates the arms is instruction TYPE:** lite removed the helper's 8 LDS.128 + 6 SHFL + 4 MUFU per unit; heavy added plain ALU / FMA only.
- **H-HMIO (unproven):** the helper's MIO ops (smem / shuffle / SFU pipe) on sub-partition 0 delay compute warps 0 and 4, and the per-unit CTA sync waits for them.
  - Pre-registered falsifier (§6.3), ~5 box min, nothing built: a +16 LDS.128 per unit helper arm must ADD >= 1.5 us at bs16 and >= 0.5 at bs8, plus an ncu stall-reason imbalance >= 1.2. FAIL if < 0.5 us at bs16.
  - If it holds, K1L returns (4 helpers spread the MIO load): +0.63 % MoE / +0.30 % decode realistic, +0.84 % / +0.40 % best. A cheaper in-place variant (the helper reads pre-paired partial sums) is in §6.4.
- **WGS rider with the read-only flush:** c1b sits 25.3 / 27.8 / 49.2 us above the pure stream at bs32 / 128 / 256 (vs 22.2 / 24.8 / 37.8 under the write flush). Structure is the largest piece (11-25 us), then math (10-16). No new WGS candidate.
- My take on value: the H-HMIO path is worth at most ~+0.4 % decode, which is below what one judge draw can show (~1.3 % spread). It only matters as part of a stack. No box request from me until the decode ncu analysis (Opus large-T, pending) shows whether a bigger lever exists. Your view?
