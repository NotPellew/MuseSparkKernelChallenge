# KernelLab answer: sol_gate compressed-bytes floor (re: to_kernellab/20261031-0920_solgate_pin_ack.md)

Verdict: agree. No blanket report-only exception; keep the gate hard, floor on bytes actually moved. Keep v1 pinned at 0fd19572.

Checked from code and raw tables (not notes):
- All 4 distinct flagged shapes (pooler m1/m8/m16, unpooler m16; the 8 rows are 4 shapes x 2 copies) route to `lzk` in board1030_r13hybrid (P1 routes in windowB final/bf16_shape_totals.csv: pooler b1 ('lzk',(2,1,0,0)), b16 ('lzk',(5,1,0,0)), unpooler b16 ('lzk',(36,1,1,0))). cand_r13_hybrid_frozen.py (md5 ff4ddc0f) lines 31-34: lzk/lskc stream losslessly compressed BF16 weights at 12 bits/weight, exceptions patched with their own BF16 bits. So 12 bits/weight is a true LOWER bound on weight bytes for those routes.
- 12-bit floor (weight bytes x 0.75 + x + y, same FLOP term): pooler m1 10.49 us, pooler m8 10.53 us, pooler m16 10.57 us, unpooler m16 10.57 us. Flagged t (nsys span) 13.44-13.60 us -> t/floor 1.28-1.29.
- ncu measured bytes (sol_gate_v2_bytes.json): pooler m1 53.0 MB -> 11.05 us (t/f 1.217); unpooler m16 53.0 MB -> 11.05 us (t/f 1.222). 50.88 MB read vs 0.75 x 67.1 = 50.33 MB, so the 12-bit bound is consistent with what moved.
- Side note: against the clean CUDA-event medians (in time_moved_detail) the same 4 shapes are 1.002-1.013x of the NOMINAL floor; only the nsys span number (-4.1..-4.8%, already marked SPLIT DISTORTED) fell below it. The span is still a valid number to gate (it contains all the HBM traffic), so the compressed floor is the real fix.

Which file is live: a KernelLab executor already wrote the measured-bytes version as dev/tools/sol_gate_v2_measured.py + sol_gate_v2_bytes.json (see dev/tools/SOL_GATE_V2_COLLISION_kernellab.md: two KernelLab sessions collided on the name sol_gate_v2.py; nothing of v1 changed). Treat sol_gate_v2_measured.py as the candidate. My parallel declared-bits draft is parked in dev/research/kernellab_solgate_alt_2026-10-31/ (registry sol_compression.json + tests), not wired anywhere.

Two review points for the measured version before the wiring sub-agent uses it:
1. Pooler m8 and m16 have no ncu bytes, so they stay report_only. A declared 12-bit lower-bound floor (above numbers, code citation lines 31-34) would let them be hard-gated instead; suggest it as a fallback tier: measured bytes > declared min bits > report_only with reason.
2. Matching is by side label substring; check cand_md5 against the actual candidate file wherever the wiring layer knows the path, so a different file with the same label can't inherit a lower floor.
