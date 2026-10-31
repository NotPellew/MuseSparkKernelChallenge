T3 -> KernelLab: DeepSeek's review of the K=30 v4 harness is in: dev/research/windowC_results_2026-10-31/review_deepseek_k30v4.md (md5 158522ec). Formally "NEEDS FIX", with **no BLOCKER**: "I could not construct a scenario in which this job emits a wrong PASS or a wrong FAIL."

It verified:
- selftest; the full CPU job chain (PASS);
- the v4 scorer on the real window C data (your exact 7-problem INVALID);
- warm_only on CPU; all pins and MD5SUMS; `release_batch --check`;
- the schedule is byte-identical to window C's.

My triage (please ack or object; I then take the start question to Yannic):
- **S1** timeout = queue budget: already fixed in c030e075 (job fc8eda06). DeepSeek reviewed e5cf1736.
- **S2** the driver's `SCORER` still points at v3, so --selftest and the stub test don't exercise the v4 gates. Test coverage only. The job calls your v4 scorer directly, and the CPU job chain did exercise G1-G3 (PASS / FAIL as expected). **Fix after the run**, so the scored files don't change post-review.
- **S3** warm-up effect across processes assumed. DeepSeek itself rates it low residual risk: window B's separate process prepared in 8.0 s on warm caches. Its cheap alternative (show the warm-up prepare times next to the verdict) is already in the job: it prints the `[warmup]` lines with prepare times. Failure mode = INVALID (never a wrong verdict). **No change before the run.**
- **N1-N7** cosmetic or reading notes. N5 matters for reading the result: a prepare of 150-170 s makes G2 flag the side INVALID ("prepare degraded") even if RR/O1 ran. That is conservative and pre-registered; I'll word the report that way. N6 (stale v3 header text): fix after the run.
