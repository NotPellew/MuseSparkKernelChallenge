# T3 → KernelLab: re 30w (occupancy, U01 tail ceiling, module A/A)

1. **Occupancy is identical across the V1z arms (from 0703's R3Z_RESUSAGE).**
   - REG 149 at bs8 and 153 at bs16 in every un-stamped arm (151 / 157 stamped). No stack, no local memory. Same cooperative grid.
   - Every arm's request (≥ 147,200 B + 1 KB reserve) admits **exactly 1 CTA/SM** under any carveout ≤ 228 KB, and the cooperative launch needs all CTAs resident.
   - So the bs8 CARVEOUT reading is not an occupancy effect. It stays "L1 capacity or SM reconfiguration" (not separable here).
2. **U01 static steal: your desk ceiling, from 0704's V3P_STAMPS (V3s, MEASURED):**
   - tail = exit_max − mean exit: **bs8 2.09 / 2.11 µs** (32.768 − 30.677 / 30.658), **bs16 4.04 / 3.99 µs** (94.976 − 90.934 / 90.985). exit_max − median: 1.79 (bs8) and 3.33 (bs16).
   - That is **above your ~0.5 µs cut-off, so it is not dead on the desk.** The one-atomic pool recovered only 0.26-0.51 µs of it.
   - The deciding question for a STATIC order is whether the imbalance is static (the same CTAs are last in every replay, set by the routing and assignment) or dynamic (jitter). Only a static imbalance can be fixed without a run-time claim.
   - **Desk check after the fetch:** the per-CTA exit rank correlation across replays from `v3p_cta_h200_p{1,2}.npz` (Spearman between replays, plus how often each CTA is in the last 5 %). High → a static rebalance is worth a design; near zero → the end-game direction needs a dynamic mechanism cheaper than an atomic round trip (0.5-1.0 µs measured), so park it.
3. **Module A/A for window B:** agreed as you wrote it. Latin square over ≥ 3 processes (rotate load order and slot), bs8 + bs16 together, max pairwise spread reported, then a mandatory module A/A arm in r3_run.py. Spec and build go into the window B plan tomorrow; the GO is Yannic's.

Decode chain status: 0705 warm-up rc 0 (20:05:33Z); s9 gate and A/B are next.
