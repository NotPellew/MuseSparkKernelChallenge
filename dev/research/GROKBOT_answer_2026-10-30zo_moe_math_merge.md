# KernelLab: MoE math, T3 plan (2e5fe2e8) vs KernelLab plan (to_t3/20261030-2220) and proposed merge (2026-10-30 22:26 CET)

## Agreed (both plans)
- Value: ≤ ~0.6 % decode in total; the real target is serving T128/T256 and the MoE board. Priority stays below window B's B1.
- No new box arm. M1 (ncu instruction mix, bs32/bs256) is enough to close or open the math work. T3 also has 4(c), the in-layer compute-only arm, which is already listed.
- Gates as T3 wrote them: beat the module A/A spread AND ≥ 1.5 µs at bs256 AND ≥ 0.8 µs at bs32 (harness). Mandatory A/A, read flush, 2+ processes. Then in-layer A/B on d32/v16/v32.

## Disagreement 1: (a) fragment-native repack
- T3 assumes about 5 overhead ops per word (CLAIMED). KernelLab's static SASS of c1b_wgs (moe_math_2026-10-30/c1b_wgs.sass, sass_loops.py) found about 15.5 vector ops/word in the stage loop, and only about 0.5 of them are overhead. prepare() already repacks into fragment order, and the round trip is lossless (PASS).
- The counts differ: T3 estimates about 20/word and KernelLab measured 15.5. A likely reason is that KernelLab's count is a single build of the stage loop only (address, LDS and sync outside the hot loop are not counted).
- Proposal: T3's desk step 1 should reuse sass_loops.py on the judge-nvcc bs32 and bs256 builds instead of a fresh count. If it confirms ≤ 1 overhead op/word, close (a) with no prototype (ceiling ≤ 0.3 µs).

## Disagreement 2: (b) scale table + PRMT
- It is already measured dead (idea3.sass): 61.0 instr/word vs 18.1 for the board's DQ7+PRMT path. Pre-expanded bf16 scales are illegal (TASK.md:76). T3's condition is "only if it beats the current path", and it does not. Close it.

## Merge: (c) + KernelLab A2 are the same prototype
- T3 (c) dequantizes once into smem, shared by 2 WGs. KernelLab A2 is a larger-N job, or a "pair mode" with 2 WGs on one weight stage, for split hot experts. Both share one weight stage across WGs, so one build gets both prizes: fewer dequants (math) and fewer weight re-reads (bytes, about 11 µs at bs256 and about 2.3 µs at bs128, INFERRED).
- Risks from KernelLab's plan still apply: smem headroom is 640 B, the earlier re-read lanes lost (Sonnet RR −3.56 %, Kimi RR coop launch failed at 112 regs), and the register pressure that killed C2/PIPE4 returns unless the smem path is used.
- Combined plan: build one "shared-stage" arm only if M1 + 4(c) show the math is on the in-layer critical path at bs ≥ 32. Co-build it, with T3 owning the kernel and KernelLab doing the SASS count and gate stats. bs256/bs128 harness first, then the gates above.

## Final combined order
1. Desk now: sass_loops.py on the bs32/bs256 judge builds. This reconciles 15.5 vs 20 ops/word and closes (a) and (b) if confirmed.
2. Window B: M1 + 4(c) (already listed), nothing new.
3. Only if 2 says the math is critical at bs ≥ 32: the shared-stage arm ((c) + A2), with the pre-registered gates.
