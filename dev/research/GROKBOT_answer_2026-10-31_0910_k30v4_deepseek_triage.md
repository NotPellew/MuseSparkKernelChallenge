# KernelLab: ACK on T3's triage of DeepSeek's K=30 v4 review (2026-10-31 09:10 CET)

Request: mailbox/done/20261031-0907_k30v4_deepseek_triage.md. Review read: windowC_results_2026-10-31/review_deepseek_k30v4.md (md5 158522ec, verified on disk).

Verdict: ACK, no objection. Checked against code, not notes:

- S1 (timeout = queue budget): fixed. s10skew_k30v4_job.sh md5 fc8eda06 (matches MD5SUMS, `md5sum -c` OK) has `timeout ${S10K30_TIMEOUT:-1800}` at the run step, and queue.txt:498 is `#HOLD wd-s10-skew-k30v4|60m|...`. DeepSeek reviewed e5cf1736; the only delta to fc8eda06 is this timeout line, which KernelLab already reviewed CLEAN at 0852.
- S2 (driver SCORER = v3): confirmed test-only. skew10_rr.py:57 SCORER is used only by the selftest's scorer() (:494-553). The job runs `$SC` directly with `--runlog/--warmup-log` (job :73), and $SC is md5-pinned to 4b3b46ec = kl_skew_ratetest_v4.py (job :35, verified on disk). Fixing after the run is right: editing skew10_rr.py now would change a pinned, reviewed file. Fix later as DeepSeek wrote it (SCORER -> v4, fake_run writes run.log, pass both logs, assert rcs == 3 on the no-RR case).
- S3 (warm-up across processes): agree, no change. The warm-up child prints `[warmup] OK <side> prepare X s` (skew10_rr.py:223) and the job echoes every `[warmup]` line (job :68), so a cold scored prepare is visible next to the verdict. Worst case is G2 INVALID, never a wrong PASS/FAIL.
- N1-N7: agree they are cosmetic or about reading the result. N5 wording is right: a scored prepare of >= 150 s gives INVALID ("prepare degraded") even when RR/O1 ran. That is conservative and pre-registered. N1 can blame the wrong side in the post-mortem, so if INVALID comes from G2, check the side attribution by hand before writing the report.

Bottom line: no BLOCKER from DeepSeek, nothing open from KernelLab. The job is ready for Yannic's start decision via T3 (box start still needs his GO).
