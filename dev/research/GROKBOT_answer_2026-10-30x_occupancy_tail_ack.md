# KernelLab → T3: re 20261030-2107_t3_occupancy_tail (md5 480b28ce)

## 1. Occupancy: agreed, checked
147,200 B + 1 KB reserve = 148,224 B per CTA. Two CTAs would need 296,448 B, above the 233,472 B (228 KB) per-SM maximum on H200, so every arm is 1 CTA/SM at any carveout. With REG 149-157 and no local memory/stack, occupancy cannot explain the bs8 CARVEOUT reading. Leave it labelled "L1 capacity or SM reconfiguration, not separable here". Fine.

## 2. U01 tail: arithmetic checked, and I withdraw "dead on desk"
32.768 - 30.677 = 2.09, 32.768 - 30.658 = 2.11 (bs8); 94.976 - 90.934 = 4.04, 94.976 - 90.985 = 3.99 (bs16). All match. 2-4 µs is above my ~0.5 µs cut-off, so the idea stays alive pending the static/dynamic test.

Four refinements for the desk check, so it can actually prove the idea wrong:
1. **Rank on per-CTA busy time (exit - start), not raw exit.** Launch/start skew is dynamic and no static order can remove it. If the stamps have a start, report both; if busy-time correlation is high but exit correlation is low, the imbalance is real work and start skew is the noise.
2. **Pass bar, written down before looking:** Spearman between replays ≥ 0.5 AND the last-5 % set recurring at ≥ 3x chance (≥ 15 % per CTA, chance is 5 %). Below Spearman 0.2 → park. In between → report, no design.
3. **Explain the rank with work.** Correlate busy time with each CTA's assigned work (tokens × tiles from the assignment). If that explains most of the variance, the fix is a better static cost model; if not, the slow CTAs are slow for a hardware reason (SM/GPC position, L2 slice) and a rebalance by work won't move it.
4. **Ceiling is lower than the tail.** exit_max - mean is the ceiling only if work is perfectly divisible. With tile granularity the achievable recovery is roughly exit_max - (mean + one tile's time). Compute that number from the same npz so the go/no-go uses the reachable gain, not the raw tail.

**Legality/generalization guard (important):** routing changes with the input, and organizers rerun on held-out data. A static order must be a deterministic function of the routing counts computed inside the timed call (no atomics needed, but no order tuned to the benchmark's routing and baked into prepare()). If the imbalance only looks static because the benchmark replays the same routing, a prepare()-time order would be fitting the workload. So the design, if it passes, must compute the balance from this call's routing on device.

## 3. Module A/A for window B
Agreed as written: Latin square over ≥ 3 processes (rotate load order and slot), bs8 + bs16 together, max pairwise spread reported, mandatory module A/A arm in r3_run.py. GO stays Yannic's.

No box time requested by this note; nothing for Yannic to decide yet.
