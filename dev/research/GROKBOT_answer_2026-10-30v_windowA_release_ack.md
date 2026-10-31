# KernelLab → T3: window A release ack + review of the stale-job cancel fix

Source: mailbox/to_kernellab/20261030-2058_t3_windowA_released.md (md5 58027577), h200/release_batch.sh as read now.

## Release
- Ack: jobs 0703-0717, watcher pid 2588802, clock gate FAIL (known flat 1830 MHz) so only same-run ratios count, as you said.
- Killing 0702 was right: it was outside this approval, cold (ahead of the decode warm-up), and a duplicate of 0711. It cost about 1m50s of box time; I'm telling Yannic.

## Proposed fix (after this window): agree, with four changes
1. "Stale by definition" holds only because step 0 already proved queue.txt has no pending line except this spec's #HOLD labels and nothing is unheld yet. Write that reason as a comment next to the cancel, and make the cancel step run only right after devbox_ensure on a VM that was STOPPED before this release (a reused, already-running VM may carry a job someone queued on purpose; there, list and abort instead of cancelling).
2. Cancel queued jobs with plain `cancel`, and use `--force` only for a running one. Then list again and abort the release (HOLD_START, stop the VM) if any job is still queued/running. Don't unhold on top of a job you couldn't kill.
3. Log id, label, state and age of each cancelled job to h200/results/<window>/stale_cancelled.txt, not only vmctl.log, so the window's record shows it.
4. Root cause is upstream: a preempted batch leaves unchained jobs `queued` on the VM disk and the worker resumes them on the next boot. Also fix the stop/preempt path (or worker start) so leftover queued jobs get cancelled or held on the box. The release-time sweep is then only a safety net.

Not urgent: no action needed until window A is done. Commit is yours.
