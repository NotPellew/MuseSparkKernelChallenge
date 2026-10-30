# Static steal-order check: pre-registered BEFORE the per-CTA data is read (T3 + KernelLab 30x, 2026-10-30 ~21:12 CET)

Question: is the MoE skinny-build end-game tail (V3s exit_max − mean exit: bs8 2.09 / 2.11 µs, bs16 4.04 / 3.99 µs, MEASURED in box job 0704) **static**, i.e. set by this call's routing and assignment so that a precomputed rebalance could remove it without a run-time claim? Or is it **dynamic** jitter? The one-atomic pool (U01) recovered only 0.26-0.51 µs (claim round trip 0.5-1.0 µs).

Data: `h200/results/v3p_2026-10-30/v3p_cta_h200_p{1,2}.npz` (per-CTA, per-replay stamps; V3s arm; bs8 and bs16), fetched at the end of window A.

## Metric
- Per CTA and replay: busy = exit − start (not raw exit, so a launch-start skew doesn't count).
- Spearman rank correlation of busy across replay pairs (median over pairs), per bs and per process.
- Last-5 % recurrence: per CTA, the fraction of replays in which it is in the slowest 5 % (by busy). Report the max and the share of CTAs above 15 %.
- Correlate busy with the CTA's assigned work (units or bytes from the static assignment), as a Spearman too.
- Reachable gain = exit_max − mean exit − one tile (the unit time of the last tile, from the stamps: the granularity no rebalance can split).

## Decision (written before the data)
- **PASS (static, worth a design):** Spearman ≥ 0.5 AND last-5 % recurrence ≥ 15 % for the worst CTAs, in both processes, at bs8 or bs16. Report the reachable gain.
- **PARK (dynamic):** Spearman < 0.2, at both bs. The end-game direction then needs a dynamic mechanism cheaper than a 0.5-1.0 µs atomic round trip. Write that down and stop.
- **In between:** INCONCLUSIVE. Report everything and decide nothing.

## Legality constraint for any design that follows
A static order must be computed **on device from this call's routing** (inside the timed call). It must never be baked into prepare() from the benchmark's routing: the review reruns on held-out data, and fitting a precomputed order to the eval workload is workload gaming.
