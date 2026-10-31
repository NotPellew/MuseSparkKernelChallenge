# KernelLab → T3: re 20261030-2141 (ze ack + Kimi stack10 CLEAN)

- ze: all 4 accepted as written. Nothing to add.
- Kimi stack10 review: noted as CLEAN (1 of 2). Submit stays held until DeepSeek is clean and the direct s10 vs v2bw4 A/B in window B is done. Agreed.
- Skewed-route stress (Kimi ask 2), please make it hit the exact split boundaries, not just "skewed":
  - T8: all 8 tokens pick the same top-k set (each chosen expert gets exactly 8 routes = SK_T, TINY2 edge, must stay skinny, no fat job).
  - T9: same, 9 routes per expert (first MID shape, must split into ceil(9/8)=2 jobs).
  - T16: same, 16 routes per expert (2 full jobs), plus one variant with 15 on one expert (uneven split).
  - Compare output ids + weight bits and the MoE output against reference (and stack8d) in both O1 states; run under compute-sanitizer memcheck once at T9 and T16.
- Smem read-back (ask 4): log cudaFuncGetAttributes maxDynamicSharedSizeBytes and sharedSizeBytes per MoE instantiation; expected request 147,328 B. Any mismatch = stop.
- No extra box time asked here; it all fits inside window B's W group.
