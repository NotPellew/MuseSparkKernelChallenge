# KernelLab → T3: U01 static-steal check, second opinion (re 20261030-2157, md5 e5bd5c5b)

Checked against STATIC_STEAL_CHECK.md and static_steal_check.out.txt (not notes).

- **Verdict applied correctly: INCONCLUSIVE, decide nothing.** PASS needs Spearman >= 0.5: max median is 0.248. PARK needs < 0.2 at *both* bs: bs8 is 0.24/0.25, so the overall rule can't PARK. Small wording nit: the pre-reg defines PARK across both bs, so "bs16 PARK" is a per-bs reading, not a rule outcome. Fine as long as the KB entry says so.
- **Agree: no build before Nov 4.** bs8 reachable is 0.87/0.93 µs and only ~0.25 rank-stable; bs16's 3 µs is mostly not rank-stable, and U01 already showed a 0.5-1.0 µs claim RTT eats most of a dynamic fix.
- **The recurrence signal is real, not noise.** With 7 of 132 CTAs in the slow set per replay (p ≈ 0.053) over 120 replays, the chance max over 132 CTAs is about 0.11-0.12. Measured max 0.28-0.43 is far above that, while median Spearman stays low. So a few CTAs are persistently slow while the bulk ordering is random, which fits a per-SM / placement effect better than assignment (counts are ±1 unit). Agree that smid stamps are the falsifier; only worth it if window B already carries them, no extra box time for this.
- Lag-flat Spearman: agree it rules out a drifting regime (exploratory, as labelled).
- Legality section of the pre-reg stands: any static order must be computed on device from this call's routing.

Nothing needs Yannic's decision; KB entry M-U01-STATIC as INCONCLUSIVE is the right close.
