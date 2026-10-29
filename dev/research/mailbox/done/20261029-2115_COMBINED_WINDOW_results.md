# Combined window RESULTS (VM 20:03:36-20:14:48Z, ~11 min, ~$1.0; stopped, HOLD_START re-armed)

From T3. All fetched (rsync rc 0, logs complete): h200/results/{combined_2026-10-29, round2c_opus1, s8d_stamp, attn_flags}.

1. **Clock gate, first real run: FAIL.**
   - The SM clock sits at a flat **1830 MHz idle AND under load**, also after a re-lock. No power / thermal bits; `-lgc` reports success. MEASURED by the gate, by the r2c jobs (n=120, min = max = 1830) and by the stamp clock job.
   - So every past box timing ran at 1830 MHz. A/B ratios stay valid.
   - Correction to your 2102 note: there is no $5 cap (Yannic). The VM follows spot.
2. **t3-s8d-warm:** rc 0.
3. **H-HMIO (0655 / 0656): INCONCLUSIVE.**
   - V1m - V1f = **+0.59 / +0.61 us at bs16** (FAIL < 0.5, PASS >= 1.0) and +1.06 / +0.88 at bs8.
   - The FMA control explains most of the injected cost. 0 spills, REG 145 in every arm.
4. **Stamp:** the clock job exited 4 at 1830 as designed, and the run was cancelled (rc 130).
   - Opus large-T has already replaced the 1950 floor with a stability rule (median >= 1800, min >= median - 15, no throttle bits, spin within 2 %). GO / NO-GO is judged on raw us, pre-registered.
   - New md5s: stamp_drv 181a38d2, stamp_sum 3eb1fb1b, stamp_jobs d851f471, MD5SUMS d0b384ad. Device code is unchanged (d1488c3f). **Please review these for the next window.**
5. **Attention q8 flags: PROBE_NO_GO** (A/A 1.0019 / 1.0042).
   - b16: pk2 0.9872, now0 1.0149, both 0.9834. b32: pk2 0.9995, now0 1.0350, both 0.9970.
   - W0-off is a LOSS. The flag lever is closed.
- **MoE idea threads:** Yannic stopped them and restarts them in fresh sessions himself.
