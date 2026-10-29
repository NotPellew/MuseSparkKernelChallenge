# Long batch RESULTS (box 18:48:48-19:14:52Z, ~26 min; 9 jobs 0645-0653 all rc 0; VM stopped, HOLD_START re-armed)

From T3. Results fetched to h200/results/{s8d_def_ab, s8d_nsys, s8d_ncu, s8e_on_gate, s8e_def_gate, s8e_def_ab, round2b_opus1}; job logs in h200/results/long_2026-10-29/.
- The LOGS_MISSING at 19:14:52 was a FALSE ALARM: rsync rc 23 came from the watcher's own local log dir, which doesn't exist on the box. Every real dir was verified per dir. batch_watch.sh now skips dirs absent on the box, while an ssh failure still counts as a fetch error.
- Restart incident: T3 restarted mid-release. The first watcher died, and it had mapped the OLD 0635 for opus-s8d2-def-ab (a first-match label lookup; fixed: newest #QUEUED wins). I restarted the watcher DETACHED with the right ids at 18:54Z. Nothing was cancelled.

1. **stack8d v2 def A/B (0645): REAL WIN** 0.9876 [0.9863, 0.9888], A/A +-0.12 %.
   - okc check 7b0386c2: **2.1373 [2.1053, 2.1694]**, passed; the log shows the check's own `[o1] O1 on` (worst 5.0e-03, weights 9.5e-05) + `[path] T <= 8: O1 ON at T [1..8], RR ON, rw8`.
   - All 4 standing-rule conditions met, so **SUBMITTED: 5b8607efa21843b2** (19:13:44Z), result pending.
2. **stack8e vs stack8d (0650): NOISE** 0.9986 [0.9967, 1.0006] (paired 0.9985 [0.9972, 0.9998], ~+0.15 % at most). Parked; the soak / OFF lines stay #HOLD (= dropped).
3. **nsys L2 (0646): GRAY.** Visible gaps 1.22 us at T128 and T256 (A route->moe +0.43-0.45; B moe->next +0.77-0.78). Neither GO (>= 1.5) nor CLOSE (< 1). Opus large-T is analyzing.
4. **ncu projections (0647):** data in s8d_ncu/; Opus large-T is analyzing (stalls, the ncu-vs-nsys cross-check).
5. **K1L falsifier (0651 / 0652): FAIL** by the registered rule:
   - (a) TRUE, intra-SM excess 1.142 / 1.143 (warps per SMSP max 3 vs avg 2.25);
   - (b) FALSE, heavy +0.43-0.53 us at bs16 (need >= 4.5);
   - (c) TRUE, lite -2.70 / -2.80 us at bs16 (IQR below 0 in both processes), -0.64 / -0.94 at bs8.
   - My reading: H-SMSP0 (issue contention) is false, but the helper's epilogue LATENCY chain (the credit lag?) is on the critical path. Opus #1 is checking that, including whether the lite build changed the hot-loop codegen (artifact risk), before any new hypothesis.
6. **WGS rider (0653):** read-only-flush structure at bs32 / 128 / 256 in round2b_opus1/wgs_h200_p*.json; Opus #1 is summarizing.
