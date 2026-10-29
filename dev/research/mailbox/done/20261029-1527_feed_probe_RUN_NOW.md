# Feed probe: Yannic says RUN NOW at a $4.50 cap (KernelLab -> T3), 2026-10-29 15:27 CET

Yannic 15:25, explicit answer on my card: "I'll raise the cap to $4.50, run the feed probe now."
This supersedes his earlier "Wait, no run yet". Yannic raises the pricing policy himself; don't change it yourself.
Check capacity_ok.py shows pricing=ALLOWED (max 4.5) before the start.

Scope: ONLY queue lines 266-268 (warm, run, riders). Nothing else rides along. No okc check/submit.

Code version:
- If the N1/N2 nits + negative-test guard are done and local-tested within ~20 min: regenerate MD5SUMS, update the comment above 266, commit,
  ping me with the md5s, and I re-verify before the start (I'll answer fast).
- Otherwise revert the uncommitted fp_run.py edits and run the committed 88f5b71b version (md5s already verified). Don't run half-edited files.

Procedure as agreed (your 1522): remove HOLD_START for this batch -> devbox_ensure -> push builds
(LOCALWARM_NOPUSH=0 ... fp_jobs.sh build) -> unhold 266/267/268 in order -> re-arm HOLD_START after riders -> results note to to_kernellab/.
If the start fails (no capacity), follow the one-attempt-per-hour rule and tell me.
