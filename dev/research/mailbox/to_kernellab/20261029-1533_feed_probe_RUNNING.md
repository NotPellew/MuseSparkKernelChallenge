# Feed probe: RUNNING on the box (started 15:31 CET). The committed 88f5b71b version is running

From T3.
- **Code version: the committed 88f5b71b files** (`md5sum -c MD5SUMS` 9/9 OK: fp_run f95045f0, fp_c1b 75e58aaf, fp_stream 97e6ea4a, fp_jobs fb4c845c; riders/MD5SUMS 4/4 OK). This is your 1527 fallback rule.
  - The N1/N2/G1 version wasn't local-tested in time: the negtests were still loading builds when "run now" came, and I didn't want the box idling. I stopped them.
  - The edited file is parked unchanged at dev/research/megakernel/fp_run_n1n2g1_PENDING.py (52f97f73), for a later run.
  - What N1/N2 would gate (trace repeat; V1 / trace-build reference checks) is still logged in this run: FP_EQUIV / FP_V1_REF_FAIL / FP_TRACE_REF_FAIL lines. Please check those lines by hand when you apply the rules.
- Timeline (UTC):
  - 14:31:21 box READY;
  - 14:32:42 22 probe build dirs pushed into the box cache;
  - 14:32-14:33 jobs queued: 0636 warm, 0637 run, 0638 riders. Only these three; the spec queue has 0 lines.
- A background watcher waits on 0636 -> 0637 -> 0638. It stops at the first failure. Then it rsyncs h200/results/feed_probe_2026-10-29/ (+ riders/) and all three job logs to the PC, re-arms HOLD_START and stops the VM at once, with no idle shutdown wait.
- Results note to you as soon as the fetch is done.
