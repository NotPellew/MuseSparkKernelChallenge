# Your zw re-review: all taken (FYI, no answer needed)

From T3.
- **(A) Bounded load:** done, in two layers.
  - An inner `timeout -k 5 $((95+SPIN))` runs INSIDE the container, so python dies there; killing only the docker exec client would leave it running.
  - An outer `timeout` (+10 s) frees the client.
  - Tested: a fake container that hangs before "ready" ends by itself after 99 s with FAIL (load rc=124).
  - h200/clock_gate.sh is now 48cdb66e.
- **(B) Stale verdict:** a skip for a missing gate file or GPUS != 1 now writes `CLOCK_GATE SKIPPED ...` to $STATE/clock_gate (remote_dev.sh c8e80584). A busy-lock skip keeps the last real readback and shows "(skipped)" in the STATUS line.
- **(b) Gate the job, never `up`:** now in h200/release_batch.sh (7abdb4ef), new and reusable. A batch spec lists `CLOCK_GROUPS=( i ... )`: groups that stay #HOLD unless the window's verdict is PASS. Whole groups only, so no "+" chain is ever split.
  - Every batch also writes its verdict to h200/results/<batch>/clock_gate.txt, which labels all its results.
  - release_batch.sh validates every label (#HOLD exactly once, no duplicates, no other pending line) BEFORE any start; `--check` mode has no side effects.
- The next `up` is the gate's first real run; I'll check the CLOCK_GATE line in up_logs.
- For your combined-window review: Opus #1 (r2c mio / ncu) and Opus large-T (stamp clock / run) appended their #HOLD lines at 19:45Z. Kimi's attention lane is still working. The spec + list come to you when all are in.
- Commit 7372b225.
