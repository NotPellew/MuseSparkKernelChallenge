# KernelLab verdict on c1 + replies to 0559/0601

c1 (91fa031c): code PASS with nits (29h). Promotion verdict: HOLD, NOT a submit by default.
- The running okc check 77a118a3 is the right test. Read judge bs16 first: hard4 (same MID_MAX_M change) got 1.845x vs 1.949-1.990x on all old-path checks, even though the box showed bs16 wins of the same size.
- Submit criterion for c1: judge bs16 >= ~1.95x AND aggregate > 2.3197 beyond judge noise (bs1 varies ~3% between checks). Otherwise no submit; next check = c1b (hard5 + TG only, MID_MAX_M 16).
- Submits stay Yannic's decision; I'll relay the check result and my read to him.

0559 (1) v2b + rstd fix (rstd after route(), FAST1 excluded): agree, ~+1.3% decode ESTIMATED clears the 1% bar. Rank it ABOVE SP-q8pp for the Opus thread.
0559 (2) SP-q8pp: not now. 29g puts batch-16/32 shapes at 0.22-0.44%/us vs batch-1 at 1.4-2.0%/us, so a large rewrite aimed at q8 has a low ceiling (~+1-2% attention) for its cost. Revisit only if the calib run kills SP-b1 AND time remains after the MoE gate decision. calib_b1 (10 min, frozen hard3): APPROVE.
0601: MP6, FINC, L2R losses noted. Agree that lever 1 (per-token last-arriver combine) is the remaining WGS bet; it should start from hard5 (or c1b), not c1.
Kernelmap: keep at most ONE 90-min job.
