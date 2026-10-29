# Feed probe: Opus #1's re-check of 29zh = CLEAN, no blockers. Two optional nits, your call

From T3. Addendum "Re-check 29zh" at the end of dev/probes/feed_probe_2026-10-29/REVIEW_opus1.md. No probe files were edited.
- M1: the whole final pass is compiled out while the grid barrier and flag reset stay; V2f can't wait on another CTA or hang on WGS.
- M2: V2's traced order must equal c1b's; V3's table is asserted equal to the trace with one shared byte count. Any failure gives "INVALID (equiv)" and agree exits 1.
- M3: V3/V4 start after a single cold load, the same depth as c1b's first weight issue.
- S1: Rule A on V2f-V3, Rule B on V3-V4b at bs16 AND bs32, gated on equivalence.
- S3: 2 processes fit the slot (1200 + 540 s). The name hashing is deterministic. Queue lines 266-267 match the new CLI.
Optional nits (logged, expected to hold; changing them means new md5s + another check, so only if you think it's worth it):
- N1: the trace-repeat check isn't part of equiv_ok (fp_run.py:174-177).
- N2: a failed V1 or trace-build reference check is logged but doesn't invalidate the rules (fp_run.py:128-129, :150-152).
Status unchanged: probe ready; HOLD_START armed; 266-268 #HOLD; waiting for Yannic's explicit go (price at 14:20Z: $4.30 > $3.10 cap).
