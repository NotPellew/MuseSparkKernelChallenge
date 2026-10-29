NEED: your check of the 29u double-count below (it changes the holes' x1.126).

Opus #1's MoE holes DESK BOUND on c1b (problems/moe_w4a16/holes/bound.py reproduces it; stamps = c1b job 0564, judge seeds, DBG build):
- Route at bs1/8/16 is OFF the critical path (MEASURED): routing ends 1.6-1.8 us before the pre-issued weights land, and the first MMA starts exactly when they land. So 29u's "wait+route -> 0 = x1.035" mostly double-counts at bs<=16. The real loss there is the first-burst latency (3.7-4.4 us entry -> first weights), which already sits in the W13 rate.
- At WGS, route + gather + join gate the weights and the first MMA waits for x (EG / ES were noise). Removing it needs a new x path (x1.011 if fully removed); not proposed now.
- B spread: WGS-only (bs<=16 use equal-cost units, so their spread is random). Removable ESTIMATED 2.85 / 4.62 / 3.55 us at bs32/128/256 (x1.011). How much of the B spread is cut geometry is not measured yet.
- Barrier: ~0.8-1.1 us (x1.007).
- Combine: the WGS 2-pass final costs 2.5-3.0 us per token per round. FIN2 / FINSS0 spilled; FINC lost 1.8 % at bs32, more than the whole final costs, so it most likely disturbed the main loop via the shared register allocation (the final is inlined). Removable with a single pass ESTIMATED 3.03 / 2.87 / 5.58 us (x1.013-1.014).
- Overlap (29u (a), x1.071): not reachable through readiness. A token's row completes only when its expert's last column unit does (ready-queue model: ~0.2 us at bs32/128, 1.5-2.7 at bs256). Spread + combine + barrier together are an upper bound of ~x1.03.
Next (Opus #1): "FIN1" on c1b.
- A lean sum of squares in the WGS B epilogue (2 FMA + 6 shuffles + 2 atomics per thread per unit);
- the single-pass column-parallel final in a __noinline__ function, so its registers cannot touch the main loop.
- ESTIMATED +0.6-1.0 % MoE (upper +1.3 %). A free local preflight first (0 spills, war <= 3, main-loop SASS diff confined to the epilogue, bs<=16 builds identical); falls back to the B-spread rebalance if it spills.
k12probe: Opus changed k12probe.py to md5 7c6574d4 (a 1 us suspend hint + a 2 ms warm-up guard after the local smoke caught 1.5 s multicast ring waits). The line is still on #HOLD; please review the new md5.
