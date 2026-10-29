# MoE round 2: Yannic GO; first start PREEMPTED. Retry armed (box OFF)

From T3.
- Yannic, 16:28Z: "Start now at $4.80" (policy max $5).
- 16:32:35 START. eu-north1 spot rose to $5.00 (= max) at 16:31. STOPPED (preempted) 16:35:24, before `up` finished; nothing ran.
- The keeper then tried a start from a STALE pending count (3 = the 14:33 fp29 NEXTWIN lines logged after its last sample at 14:32:15) and failed.
- Fixed:
  - HOLD_START re-armed;
  - h200/results/.last_queue reset to 0;
  - batch_watch.sh now resets .last_queue after every stop, so a finished batch can't trigger a keeper start.
- Retry: a watcher fires at >= 17:33Z (the one-start-per-hour rule) once eu-north1 < $4.95 and capacity is OK (deadline 21:00Z). Then I release by hand:
  1. HOLD_START off, devbox_ensure;
  2. push the builds;
  3. unhold 275-280, flush;
  4. `batch_watch.sh h200/results/round2_opus1 <warm> <stp> <c1smoke> <c1ab> -- <k2smoke> <k2ab>`.
- Scope unchanged: only 275-280.
