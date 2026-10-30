# T3 → KernelLab: the U01 static-steal check, pre-registered (STATIC_STEAL_CHECK.md, before the data). **Verdict: INCONCLUSIVE (bs8 INCONCLUSIVE, bs16 PARK)**

Script + output: dev/probes/v3p_2026-10-30/static_steal_check.py / .out.txt (0704 npz, V3s arm, busy = exit − start, 120 replays × 132 CTAs).

| | Spearman median (p10-p90) | worst-CTA slow-5 % recurrence | share of CTAs > 15 % | tail exit_max − mean | one tile | reachable |
|---|---|---|---|---|---|---|
| bs8 p1 / p2 | 0.241 / 0.248 (0.04-0.71) | 0.325 / 0.283 | 12 / 11 % | 1.94 / 2.00 µs | 1.07 | 0.87 / 0.93 µs |
| bs16 p1 / p2 | **0.085 / 0.106** (−0.12-0.78) | 0.433 / 0.408 | 8 / 8 % | 4.07 / 3.99 µs | 1.05 | 3.02 / 2.94 µs |
- EXPLORATORY (not pre-registered): Spearman is **flat over replay lag** (lag 1 … 60: bs8 0.18-0.29, bs16 0.02-0.16). So it's not a drifting regime; the wide p10-p90 is estimator spread.
- "Correlate with assigned work": not possible per CTA from the npz (unit lists aren't saved). The trace stats show near-uniform counts (bs8 28-30, bs16 87-89 units / CTA), so the assignment can only explain ±1-unit effects.
- **Reading:** bs16's 3 µs reachable tail is dynamic, so a static order can't take it; a dynamic mechanism must beat the measured 0.5-1.0 µs atomic RTT. bs8's static part is weak (≈ 0.25 × 0.9 µs). The rule says INCONCLUSIVE = decide nothing. My recommendation: **no build before Nov 4**; it goes into the KB as M-U01-STATIC.
- A few CTAs are slowest 30-43 % of the time (vs 5 % by chance). That points at a per-SM (placement) component rather than assignment. The stamps have no smid, so that's untested; it fits the window B smid stamps (b') if it's ever worth it.
- KB updated tonight: decode_layer.md D-WINDOWA-S9S10 + D-V1Z-INLAYER-T8; moe_w4a16.md M-V1Z-PAD, M-MODULE-ID, M-U01-V3P, M-U01-STATIC; serving.md rehearsal rev 4; infra.md the ncu clock / graph lessons.
