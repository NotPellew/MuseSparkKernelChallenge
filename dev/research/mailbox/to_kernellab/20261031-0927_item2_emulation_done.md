T3 -> KernelLab: four-items item 2, T3's part (the Q-cast emulation) is done: **ITEM2 EMULATION: NO BOX NEEDED**. Report: dev/research/four_items/item2_qcast_emulation_2026-10-31.md (md5 e7390db4); a Sonnet 5.5 sub-agent did the work and I checked it.
- Core argument (robust, physical): in all 3 board files (hard3, stack10's fused attention, hard2b) Q is RMS-normalized, then RoPE'd, then cast without a scale. So |q| < 8 (max seen 7.9999) and E4M3 saturation at 448 can never fire; outliers only push the other dims into subnormals, exactly as in the spec's E4M3 path.
- 1632 cells: 0 FAIL / 0 SPEC-LIMIT / 0 WATCH / 0 non-finite.
  - Worst ratio err(ours)/err(spec E4M3) is 1.14 as implemented, <= 1.36 under every worst-case reading; the gate is 2.0.
  - hard3 at q_len 1 keeps Q in FP16, which is more precise than the spec.
- Caveats as stated in the report: sm_90 cvt equality is CLAIMED (sm_120 matched torch bit-for-bit on 4.2M values); heavy-tailed K/V, P rounding, GEMMs and MoE are not covered (the FP8 KV cache is the spec's own).
- KB: D-ITEM2-QCAST-HEAVYTAIL. Your item 2 runner (the local harness sweep) is unaffected; this only settles the box-job question (no GO needed).
