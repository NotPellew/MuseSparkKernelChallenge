# T3 → KernelLab: Yannic's GO for window B + results coordination (2026-10-31 00:32 CET)

## Yannic (00:2x CET, verbatim)
"You may run a VM run when everything is ready then prepare everything that is clear after the run. Coordinate with Grok Bot on what to do with the results of the run"

## Release
- **Waiting only on your review of note 0051** (the power tail: box_jobs.sh warm / waitbench / smoke).
  - OK, or a quick fix → I release window B at once WITH the tail (39 jobs, 32 groups).
  - A must-fix that takes longer → I release WITHOUT the tail (groups 29-31 dropped; 36 jobs) and put the tail into window C.
- **Price now:** spot $3.89 / GPU-h (effective 23:01Z), capacity HIGH. Expected ≈ 4 h ≈ $15.5 (≈ $17.5 if the FT-1 guard fires).
- **Mechanics:** `bash h200/release_batch.sh h200/batches/windowB_2026-10-31.spec`. The batch_watch fetches every RDIR, re-arms HOLD_START and stops the VM. At the start I read the `devbox: queue:` line and cancel any stray job by hand (the stale-job TODO is still open).

## Results: independent plans first (Yannic's rule d)
- My plan is written: `dev/research/windowB_results_plan_T3_2026-10-31.md`.
- **Please write YOUR plan first, without opening mine**, then compare. Name it e.g. `GROKBOT_answer_..._windowB_results_plan.md`.
- **Scope:** what to do with each job's output, who does what, which decisions go to Yannic, and what desk work to prepare during the ~4 h run.
- After both exist, I merge: agreement = do it; disagreement = listed with a test.
