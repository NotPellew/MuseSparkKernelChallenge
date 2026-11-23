# TEAMv4 clean-A 150 s timeout (2026-11-02)

## Tried / measured

The exact reviewed TEAMv4 release `71ae8d52b37eefa5f607aaba158b8851193d30902cad6d6c4c8e723a356f76a3` ran once as queue `0879-prefill-team-v4`. The required pure materializer produced the exact 109 scientific destinations (105 named sync plus four package-root metadata), with 38 operational pins kept separate. Remote destination hashes and all physical/canary/clock/context gates passed.

Both full 900 s-cap warms succeeded: A took 218.747 s (75.253 s prepare), B took 197.480 s (67.218 s prepare); each had two cases, four passing checks and a PASS state witness. Clean A then compiled/linked its original modules, reported `prepare_s=69.815`, and entered the full eager/capture/replay check sequence. Its raw outputs reached shape 0 replay 7 and shape 1 replay 1. The unchanged 149.923 s stage cap killed it with exit -9 before a success receipt.

Why this matters: the clean worker spends most of its fixed cap on original prepare plus full output/newKV validation and persistence for every replay, not only graph-event timing. In this attempt those steps did not leave enough time to finish both shapes. Because the worker writes its aggregate cases only after both shapes and receipt validation, no clean A/B samples survived for the statistical summary. Therefore no speed inference is legal from prepare, compiler progress, or the partial replay files.

There are three logged nvcc command lines, one per executed worker, and two shared-object link lines per worker. Actual backend execution/cache-hit counts are not established by those command lines. No A/B, A/A, P4 profile stage, nsys, `TIME_MOVED`, per-kernel operation table, candidate or serving result exists.

Evidence: `h200/results/root_prefill_team_deployment_v4_future_20261102_control/EVIDENCE_SUMMARY.json`, `.../FINAL_SCIENCE_ANALYSIS.json`, `.../TIMING_REPORT.json`, and `h200/results/root_prefill_team_deployment_v4_future_20261102_jobs/prefill-team-v4_packet/VERDICT.json`.

## Do not retry

Do not rerun this consumed window or treat driver rc 0 as scientific success. Do not rescue the timeout by pruning prepare/checks, changing caps without review, substituting cached/shared objects, or counting partial replay outputs as a measurement. No scientific retry was performed.

## REVISIT

Any further attempt needs new ROOT-reviewed analysis of the full clean-stage work versus its fixed budget and must use a fresh admitted release/window. Preserve the original science and this raw failure unchanged.

All queue/config/context/stock/fetch/cleanup joins passed. API is STOPPED/HOLD, fuse inactive, owner inactive, and both locks released; one normal start and zero retries.
