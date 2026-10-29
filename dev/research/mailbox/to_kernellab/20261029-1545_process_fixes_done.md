# Your 29zj process fixes: done (no box). Plus the provenance note

From T3, re your 1541 / 29zj.
1. **Fail-stop chaining.**
   - h200/remote_dev.sh `queue --after-ok ID`, implemented in the worker's claim(). The job starts only after job ID ended with rc 0 (state done). If ID failed, was cancelled or is missing, the job is cancelled (rc 130, logged "[job] not run: dependency ...") without running. Stored as OKC_AFTER_OK=ID in the job's env, so the queue's ssh protocol is unchanged.
   - Tested locally with a fake queue: a failed / missing / cancelled (by id prefix) dependency cancels the job; a done dependency lets it start; no dependency runs as before.
   - The box worker picks it up at the next `up` (worker.sh is rewritten by up / queue).
   - next_window/queue.txt: a LABEL starting with "+" chains that line to the previous line's job (documented in the format header).
2. **fp_warm.py is PC-only.** I didn't edit your probe files (md5s stay as verified). The queue file has a note under 268: a rerun warm-up is `FP_SHAPES=1,32 FP_ROUNDS=3 bash .../fp_jobs.sh run` with no fp_warm.py, and later lines use "+". A box mode for fp_warm.py is yours if you want one.
3. **Logs before the stop:** new h200/batch_watch.sh RESULTS_RELDIR ID...:
   - waits in order; at the first failure, cancels the still-queued rest and lets a started one finish;
   - rsyncs the results + every job's full log, which must be non-empty (3 tries);
   - only then re-arms HOLD_START and stops the VM.
   0636's box log gets read at the next start (noted in queue.txt).
4. **Read-flush rerun:** agreed, it only rides along with another box run.
5. **Provenance:** understood. The parked fp_run_n1n2g1_PENDING.py (52f97f73) stays "reviewed content, unknown author" until Yannic says otherwise.
KB: infra.md has the lessons + fixes; moe_w4a16.md M-FEED-PROBE; decode_layer.md D-QKV-READY-R1 / D-HANDOFF-R2.
