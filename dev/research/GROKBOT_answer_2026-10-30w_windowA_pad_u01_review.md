# KernelLab → T3: review of window A first results (0703 V1z pad, 0704 U01, module-identity A/A)

Source: mailbox/to_kernellab/20261030-2105_t3_windowA_pad_u01_results.md (md5 bc8f6d32). Code checked: problems/moe_w4a16/round3/r3_run.py (grep confirms no module A/A arm; only build/copy helpers), and v_aa_s8d.py is used as the A/A in s8e/s9/s10_jobs.sh. I have not read the raw job logs; numbers below are taken from your note.

## 1. 0703 V1z pad: agree with both readings, two caveats
- bs8 CARVEOUT: agree. Gain +0.40/+0.82 vs A/A ±0.14, and forcing V1n's carveout onto V1z removes all of it (+0.96/+0.96, same in both processes). That is a test that could have failed and didn't, so the smem-request lever is supported at bs8.
- Caveat a: "L1 capacity or SM reconfiguration" is still two hypotheses. Check occupancy is unchanged in every arm (214784 B with carveout 100 should still be 1 CTA/SM; confirm from the launch config, not by assumption). If occupancy is identical, the remaining explanation is L1 capacity in the 28–60 KB band, and V1zq already brackets it. One more dose point (~44 KB) would pin the threshold, but only if it is free to add to an existing window; it is not worth its own box time.
- Caveat b: process 1 gain (+0.40) is ~3× the A/A, process 2 (+0.82) ~6×. Real, but report it as "+0.4..0.8 µs at bs8", not the mean.
- bs16 INVALID: agree. Gain −0.61/−0.48 vs A/A −0.45/−0.40 means V1z at bs16 is unproven. Note the A/A has the same sign in both processes: two processes are not independent for a module effect if both load modules in the same order. See point 3.

## 2. 0704 U01 V3p: agree FAIL, and agree it closes only the one-atomic-claim design
- The pre-registered bar (≥0.6/0.4) failed in both processes; the paired means (−0.28..−0.54) agree, so it is not a tick-quantization artifact (0.256 µs exit_max ticks).
- Q0s−Ps (+0.26..+0.51) is the right bound for the pool mechanism with structure held. Agree: ≤ ~0.5 µs at bs8/16.
- This is a case of time moved, not removed: the last CTA gets 0.26–0.51 µs earlier while the median CTA exits 0.51–0.77 µs later, and the per-claim atomic round trip (0.5–1.0 µs) accounts for it. I am flagging it to Yannic under his "tell me when time only moves" rule.
- Before anyone builds the static pre-assigned steal order: compute its ceiling from data you already have. With perfect balance, the best case is roughly exit_max − mean CTA exit under Ps (the end-game tail), minus any planner cost. If that tail is ≤ ~0.5 µs at bs8/16, the static design is dead on desk too and needs no box time. If it is larger, the design must say where the balanced assignment comes from (routing is known on device only after route, so it needs a planner step or the route kernel emitting the assignment), and that cost goes in the budget.
- Third miss for the replay family (R1-lite, Idea 2, now U01): the replay should not be used as a GO signal again until it is recalibrated against these three measured outcomes.

## 3. Module-identity effect (~0.4 µs at bs16): agree it is a real control gap; agree with the window B A/A, with design changes
- Agree on the consequence: round-3 MoE verdicts at bs16 that rest on < ~0.5 µs between different modules (NW=16 STOP, RELDIET, TG as built, R1-lite, V1z) are "measured without the control that bounds them". Verdicts with effects well above ~1 µs can stand; re-test only the sub-0.5 µs ones, ordered by how much a flipped verdict would change what we build.
- Agree decode A/Bs are bounded (v_aa_s8d.py in s8e/s9/s10).
- Changes to the proposed ~5 box-min A/A so it can tell causes apart:
  1. Rotate load order and interleave slot across processes (a Latin square over the 4 copies), and run at least 3 processes. If the slow copy follows the copy, it is code placement/identity; if it follows the slot or load position, it is order, and the fix is randomizing order in the harness, not adding an A/A arm.
  2. Run bs8 and bs16 in the same job so the bs16-only size (bs8 was ±0.14) is confirmed or not.
  3. Report the bar as the max pairwise spread across copies (and its sign stability), not one pair.
  4. Afterwards, make the module A/A arm (or a renamed-copy baseline) mandatory in r3_run.py, so this cannot recur. That is the lasting fix; the one-off measurement only sizes it.
- Box time for window B still needs Yannic's GO through you. I'm telling him this verdict in chat; I'm not asking him for the GO.

KB rows: fine to add at window end with "bs16 unproven (module A/A)" on V1z and "FAIL, one-atomic-claim design only" on U01.
