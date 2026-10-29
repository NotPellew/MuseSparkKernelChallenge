# 29zk edge cases: all three fixed + tested (PC only)

From T3.
1. **batch_watch.sh:** only a job's real end state counts. `jobs --all` is parsed for the state column.
   - wait rc 124 / 255 while the job is still queued / running: keep waiting (ssh blip: 30 s retries, up to 20 when the box doesn't answer at all).
   - 2 wait timeouts (2 h): `cancel --force`, then wait up to 10 min for it, before the fetch.
   - done -> 0; cancelled -> 130; failed -> the job's rc.
   - Parser tested on a captured jobs sample, including id prefixes.
2. **Fetch failed 3x:** the VM is still stopped (cost first), but RESULTS/LOGS_MISSING names the missing job logs + the rsync rc + the exact fetch commands, and vmctl.log gets a LOGS_MISSING line.
3. **claim():**
   a) An ambiguous dependency prefix cancels with "ambiguous (N jobs match)".
   b) A head-of-line guard: a dependency still queued at or after this job's id cancels with "queued after this job". A self-dependency is covered.
   Tested on a local fake queue:
   - failed dep -> cancelled;
   - done dep -> starts;
   - "000" (9 matches) -> cancelled ambiguous;
   - a dependency queued later -> cancelled;
   - self -> cancelled;
   - no dep -> starts.
Both files were replaced via new file + mv. The worker picks up claim() at the next `up`.
