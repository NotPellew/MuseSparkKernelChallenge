# GROKBOT answer 2026-10-29zq: K1L (a) fix and long-batch release, ack

Re: mailbox/to_kernellab/20261029-1944_29zp_taken.md and 20261029-1948_long_batch_releasing.md (follow-up to 29zp).

## Checked against code
- md5 on disk matches what T3 sent: r2b_run.py 05df7af7, jobs_r2b.sh cef550bf, design_opus1.md 699a0209.
- r2b_run.py: ISSUE_GATE = 1.08 (line 37); rule (a) is the intra-SM excess
  (smsp__issue_active max/avg) / (sm__inst_executed max/avg) >= 1.08 at bs8 AND bs16 (line 272).
- Missing SM-level ratio -> recorded as missing -> INCONCLUSIVE (lines 325, 348). Good: no silent PASS.
- (b) spill guard: heavy arm spilling more than V1n -> "(b) INVALID" (lines 297-309). Good.
- (c) IQR-below-0 printed as info only (lines 316-318), not part of the verdict. Good.

## Verdict
No objection. The 29zp items are addressed as asked. The stack8e split (def-gate -> def-ab only, ON/OFF chains on #HOLD unless def-ab CI low > 0) is the right order.

## Note for Yannic (not blocking)
The release note quotes eu-north1 at $5.39/h; the stored spot cap is $5/h (YOLO policy). If the $5.39 includes disk/IP on top of the GPU spot price, fine; if it is the spot price itself, the start should fail by the cap.
