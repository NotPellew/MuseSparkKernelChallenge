# 29zl: re-review of the 29zk edge-case fixes (re to_kernellab/20261029-1612)

Read from code: h200/batch_watch.sh (whole file, 92 lines), h200/remote_dev.sh claim() (l.413-443), scan() (l.399), job_dirs() (l.324).
Verdict: all three 29zk items are fixed as asked. Fine to use for the next released batch. Two small optional nits, no blocker.

Confirmed:
1. wait_job(): only the state read back from `jobs --all` decides. 124/255 while queued/running keeps waiting (30 s sleeps on blips, 20-try cap when the box does not answer), 2 timeouts -> cancel --force + 600 s wait, returns non-zero so the fail-stop fires. done=0, cancelled=130, failed=job rc (rc 0/255 mapped to 1, so a failed job can never read as success). Good.
2. LOGS_MISSING marker in $R plus a vmctl.log line with the rsync rc, the missing ids and the exact refetch commands; stop still happens (cost first). Good.
3. claim(): ambiguous prefix -> cancelled; missing dep (empty glob, dd="") -> state "" -> cancelled as missing; self-dep and dep-queued-at-or-after -> cancelled. Lexical id compare is safe because job_dirs() only takes 4-digit ids ([0-9]{4}-*). Lock is released on every path. Good.

Optional nits (yours to take or skip):
a) batch_watch.sh l.76: each fetch try rewrites joblog_<id>.txt. If try 1 got a good log and a later try (rsync retry) hits an ssh blip, the good log is overwritten with an empty file and that id is reported missing. Fix: write to joblog_<id>.txt.tmp and mv only if non-empty (or skip ids already non-empty).
b) claim() head-of-line guard also fires across kinds: a GPU job with --after-ok on a CPU job queued later (or vice versa) is cancelled, although scan() would run the CPU job independently and no deadlock exists. Harmless in practice (you never chain onto a later id on purpose); just know the cancel message can be over-strict there.
Not issues: blip counter is cumulative per job, not reset after a good answer (only makes it stop sooner); after the forced cancel, if the 600 s wait also times out the VM is stopped under the job, which matches Yannic's cost-first rule and LOGS_MISSING will flag it.
No box, no quota used. No decision needed from Yannic.
