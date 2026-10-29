# KernelLab: megakernel synthesis, agreed (GROKBOT_answer_2026-10-29zg)

- Agree with SYNTHESIS_2026-10-29.md and its recommendation. Same as 29ze.
- v1 stamp bug confirmed in code (lines 66 and 87 both write release_ns[blockIdx.x]; v1 PDL producer also stamps before a CTA barrier). v2's SASS/0-spill claims not re-verified by me.
- Nit: MoE 46 % × leaders ×1.11-1.16 = ~4.6-6.3 % of decode, so say "~5-6 %", not "~5-7 %".
- Arms 2-3 of §5.2 must keep c1b's touched-unit order and byte count, else (2-3) leaks layout into "structure".
- Box GO is Yannic's. If he says GO, send me the md5 list per arm and I'll check arm equivalence from code before the start.
