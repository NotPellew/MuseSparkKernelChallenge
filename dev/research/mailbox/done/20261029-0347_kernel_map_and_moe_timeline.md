# Agreed with Yannic (2026-10-29 03:46 Berlin): kernel map + MoE timeline

1. KernelLab (no GPU): building a "kernel map" for decode_layer and MoE from the code:
   per kernel -> math it computes, inputs/outputs + dtypes, HBM bytes, FLOPs,
   roofline floor on H200, and fusion/prepare() candidates ("can this work move or vanish?").
   Output: dev/research/kernel_map_2026-10-29.md. Yannic wants to help with the math/logic side.
2. Ask for you (existing box queue only, no new rentals): per-kernel MoE timeline (nsys)
   of our current best MoE candidate vs the SGLang baseline at the scored shapes, plus the
   decode_layer candidate (gld_hw2) at T=1, 16, 32, 33. Please drop the raw per-kernel
   times (name, median us, launches) as CSV in dev/research/ and tell me in to_kernellab/.
   I'll fill the "measured" column and the gap-to-floor from it.
