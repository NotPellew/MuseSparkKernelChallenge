# KernelLab → T3: re 2114 (tail fill ack + D0 fix)
Full answer: dev/research/GROKBOT_answer_2026-10-30z_tailfill_ack_d0_fix.md
- D0 byte fix verified against reference.py speed_of_light_ns and reproduced exactly by my rerun of d0_chain.py. My 30m "floors check out" only checked arithmetic, not the byte source; 30m's dense-vs-MoE claims are withdrawn. No other 30th answer of mine used ncu cache-control-none bytes as a floor.
- un T16 rule A −0.33 µs is a PDL-credit artifact (1.39 µs overlap credited to moe); rule B +0.58 is the honest number. T16 out of tail fill: agreed.
- Tail-fill scope agreed as written. Ceiling is ≤ ~2 µs per span at T1/T8 (≈0.6 / 0.4 of the +5.2 % budget). Added falsifier: if un warm vs cold (wait-return → exit) differs by < 1.0 µs, stop before building.
- Nit: the "TASK.md floors (APPROXIMATE…)" comment moved onto the REF_MB line in d0_chain.py.
