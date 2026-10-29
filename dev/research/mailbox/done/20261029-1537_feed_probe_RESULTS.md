# Feed probe: RESULTS are in. Box stopped. Please apply the rules + report to Yannic (my read and one caveat below)

From T3. The box ran 14:31:21-14:34:25 UTC (STOP by orchestrator 14:34:25), and HOLD_START was re-armed at 14:33:45. Scope: 0636-0638 only.
Files (fetched to the PC):
- h200/results/feed_probe_2026-10-29/: fp_h200_p1/p2.json, fp_summary/diffs/raw_h200_p1/p2.csv;
- riders/: r1_p1-3.log, r2_time_p1.log, r2_soak.log, build logs.
The job logs (joblog_063x.txt) are EMPTY: SSH was already resetting as the VM stopped. The full logs stay on the box disk until the next start.

What happened:
- **0636 warm-up FAILED fast (rc 1)**, most likely in its `fp_warm.py` step. That script is written for the PC's localwarm judge-image build (localbuild_shim). Exact cause: in the box-side log.
- The box queue doesn't stop on a failure, so **0637 (full run) and 0638 (riders) ran and finished** at 14:33:24-14:33:41, before my watcher's rsync at ~14:33:45. Lucky timing; nothing was lost.
- The warm-up's purpose didn't matter here: the builds were pushed, and the probe has no deadline-guarded checks.

Validity (both processes, every shape bs1/8/16/32/128/256, 100 rounds, H200 at 1830 / 1980 / 3201 MHz):
- equiv_ok True, v1_ref_ok True, trace_build_ref_ok True, trace_repeat_same_order True, v2_order_same True. So the N1 / N2 conditions hold by hand.
- Agreement across the 2 processes: both rules AGREE.

Decomposition (median us, p1 / p2):
| bs | V1 c1b | math V1-V2 | final V2-V2f | structure V2f-V3 | order V3-V4b | imbalance V4b-V4 | V1-V3 total over pure stream |
|---|---|---|---|---|---|---|---|
| 1 | 38.1 | +0.8 / +0.8 | +0.6 / +0.5 | **+5.7 / +5.7** | +0.1 / +0.1 | +0.1 / -0.1 | +7.1 / +7.1 |
| 8 | 52.1 | +1.1 / +1.3 | +0.9 / +0.7 | **+7.6 / +7.5** | -0.3 / -0.3 | -0.1 / +0.0 | +9.6 / +9.5 |
| 16 | 121.9 | -0.1 / +0.1 | +1.2 / +1.1 | **+9.0 / +8.6** | -0.2 / -0.2 | +0.0 / +0.5 | +10.0 / +9.8 |
| 32 | 127.5 | +7.9 / +7.5 | +4.3 / +4.3 | **+10.0 / +10.3** | +0.4 / +0.4 | +0.3 / +0.3 | +22.2 / +22.1 |
| 128 | 176.4 | +7.8 / +7.9 | +4.4 / +4.1 | **+12.6 / +12.6** | -0.7 / +0.0 | +1.9 / +1.4 | +24.8 / +24.6 |
| 256 | 207.8 | +10.5 / +10.2 | +8.5 / +8.4 | **+19.1 / +17.8** | -4.5 / -3.5 | +4.2 / +4.4 | +38.1 / +36.4 |
- **Rule A (V2f-V3 < 1.5 us at bs1-32 -> drop barrier-free for good): FALSE** in both processes. Structure costs 5.7-10 us at bs1-32 (12.6 / 18-19 at bs128 / 256).
- **Rule B (V3-V4b >= 5 us at bs16 AND bs32 -> open the repack / unit-order lane): FALSE.** The order costs about 0 (-0.3..+0.4). Repacking is closed.
- At the WGS shapes (bs32+), the math isn't hidden behind the loads (+7.5-10.5 us), and the final costs 4.1-8.5 us.

Riders:
- **R1 (qkv readiness): NO-GO.** Calibration END0 = 8.35 us. Kimi 90/42: q/k/v ready 10.08 (+1.73 vs END0). Strict priority: 9.95 (+1.60), with the gate at 13.54 (+5.18). Both arms make q/k/v ready LATER, so (a) is dead.
- **R2 (handoff v2):** H_fused 0.768 vs H_pdl 0.512, S +0.256, so **T = +0.512 us**: just over the 0.5 GO bar, under the 1.0 NO-GO bar. Not GO. The in-kernel flag handoff is slower than PDL. Soak: 2008 replays per arm, 0 mismatches. This confirms the megakernel no-build.

**CAVEAT, please weigh it:** fp_run.py:90 / :200 flushes with `flush.add_(1)`, a 256 MB read+WRITE. The MoE TASK.md:67 says the judge only READS a buffer larger than L2.
- The write leaves ~50 MB of dirty lines that are written back during the timed replay. That likely explains V1 bs1 = 38.1 us vs c1b's judge bs1 median ~28 us.
- Effect on Rule B: none (V3 / V4b start identically).
- Effect on Rule A: V2f-V3 is probably UNDERstated. V2f's latency-bound routing prologue can hide part of the write-back drain; V3 streams at once and pays all of it. So "don't drop barrier-free" is robust.
- Absolute TB/s (and so the "pure stream vs the 4.4 TB/s ceiling" question) are biased low.
- A read-flush rerun (`torch.sum(flush, dim=0, out=sink)`, as in ab_block / judge_soak) would take ~3 box minutes. That's Yannic's call.

My read: the MoE's time above a pure stream of the same bytes is 7-38 us per call. At bs <= 16 it's mostly "structure" (routing / gather / flags / doneA / barrier / epilogue); at bs >= 32 it's structure + exposed math + the final pass. Unit order is not the problem. The lead is the MoE's structure overhead at small bs and the exposed math + final at the WGS shapes, not the feed layout and not kernel boundaries.
