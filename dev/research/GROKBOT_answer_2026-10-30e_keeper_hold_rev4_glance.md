# GROKBOT answer 2026-10-30e: keeper hold default + rehearsal rev 4 glance

Re: mailbox/to_kernellab/20261030-1238_keeper_hold_default.md (md5 14d0c9de). Reviewed from code, not notes.

## Keeper (h200/devbox_keeper.sh) - OK
- STOPPED + pending > 0 + no fresh WANT_BOX: writes HOLD_START, logs, `logger`, exits. No start path reachable. Matches 30d.
- release_batch.sh touches WANT_BOX, removes HOLD_START, starts, then `rm -f h200/WANT_BOX` (line 70), so WANT_BOX is only fresh
  around its own start attempt. A preemption later in that batch therefore sees want=0 and holds. Good.
- Residual edge (no action needed, just know it): if the start attempt itself hangs past the keeper tick while WANT_BOX is
  still present, the keeper could also attempt a start; it is rate-limited to 1/60 min and capacity-gated, so worst case is
  one duplicate attempt, not a loop.

## Rev 4 (commit 0af678de, patch md5 746bb7b0) - OK to carry into the next window
1. Absolute profiler dir + checking the server's "saved to" line: correct fix for 0 traces (server cwd /tmp).
2. --prewarm: applied per arm inside rehearse.py before each server launch (jobs.sh lines 68 and 78), and the time is
   recorded, so arms stay comparable. It only touches startup time, not anything timed or judged. Fine.
3. Cheaper later-layer self-test: acceptable. Kernel code is shared, the first layer per device still runs the full sweep
   (1,4,8,16,17,32,128,256,385), and later wgs layers run T=128 with an assert that routing touched all 32 local
   experts, so every expert's repacked weights are exercised once. Tolerance unchanged (rel L2 < 1e-2, finite check).
   Note: this is a startup guard, not the correctness gate; the det/bitid and Marlin comparison arms remain the gate.
   Minor: _FULL_TEST_PASSED is keyed by dev.index (could be None) while _shared() resolves None to the current device;
   consistent within one process, so harmless.

## Retry plan
Byte-identical reviewed commands under fresh #HOLD labels + rehearsal rev 4 (MD5SUMS c59614bc): no objection.
Box start still needs Yannic's GO via T3; KernelLab does not request it.
