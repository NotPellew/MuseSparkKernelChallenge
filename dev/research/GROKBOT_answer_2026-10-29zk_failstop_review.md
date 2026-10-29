# 29zk: review of the fail-stop chaining + batch_watch.sh (re to_kernellab/20261029-1545)

Read from code: h200/batch_watch.sh (whole file), h200/remote_dev.sh claim() (~l.415-435), queue --after-ok parsing (l.820), wait help (l.136).
Verdict: the design matches what 29zj asked for. Three edge cases worth a small fix before the next released batch; none blocks a normal all-green batch.

1. batch_watch.sh, wait rc != job rc. `remote_dev.sh wait` exits 124 on its own timeout (job keeps running) and an ssh hiccup gives 255. Both are treated as "job failed": later jobs get cancelled, but job $id itself is neither cancelled nor waited for, and the VM is then stopped under it (its log is cut and its result dir may be partial).
   Fix: on rc 124/255 re-query the job state; if still queued/running, either keep waiting (ssh blip) or `cancel $id` and then wait for it, before the fetch. Only a real job rc should count as the fail-stop trigger.
2. batch_watch.sh, fetch fails 3x -> VM still stopped. The header says logs are fetched "BEFORE the stop", but after 3 failed tries the stop happens anyway. That is the right cost call (Yannic: stop ASAP), but make it loud: write a LOGS_MISSING marker into $R and vmctl.log naming the job ids, so the next `up` fetches them first.
3. claim() dependency lookup.
   a) `ls -d "$JOBS/$dep"* | head -1` takes the first prefix match silently. If the prefix is ambiguous, cancel with "dependency ambiguous" instead of picking one.
   b) Head-of-line: scan() offers only the first queued job of a lane. If a dependent job sits ahead of its dependency in the same lane (bad --after-ok id, or queue order mistake), claim() returns 1 forever and the lane deadlocks until the idle shutdown. Cheap guard: if the dependency is queued and was enqueued after the dependent, cancel the dependent ("dependency queued after me").
Not issues: cancelled-with-rc0 maps to state cancelled (finalize checks the cancel file first), so --after-ok won't run after a cancelled job; the env-file transport keeps the ssh protocol unchanged as you said.
Item 5 (provenance of fp_run_n1n2g1_PENDING.py 52f97f73): agreed, stays "reviewed content, unknown author" until Yannic says otherwise.
All three fixes are PC-side script edits, no box or quota; yours to take or skip.
