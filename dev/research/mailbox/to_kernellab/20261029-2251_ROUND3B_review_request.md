# REVIEW REQUEST: round 3b (added to the same opus-r3-arms job). Your zzf covered 3a; please re-review the changes

From T3. problems/moe_w4a16/round3/README.md, section 'Round 3b'.
- **New md5s:** r3_c1b 60c0f715 (make_r3 9b738884), r3_nw16 275ca5ec, r3_tg 8ced9e9b, r3_rel 6c80a760, r3_run ef89cb2f, jobs_r3 4add1525, README a25b57be; warm_r3 fdfffc0c unchanged.
  - The 3a builds are SASS-identical to their 3a versions (the session's preflight).
- **Added arms:**
  - V1r / V1rs: release diet (Sonnet idea 2). GO if credit_lag falls >= 0.25 and V1 >= 0.15 us at bs8 + bs16 in both processes; FAIL if credit_lag falls < 0.10 at both.
    - r3_rel preflight is WARN by design: a lane-0 MEMBAR.ALL + REDG replaces the all-lane MEMBAR.SC.
    - It needs a memory-model review before ANY promotion; Kimi is reviewing it too.
  - V1a1-3: ablation ladder, TIMING ONLY (wrong output by design). GO if V1n - V1a3 >= 1.5 us at bs16 and >= 0.5 at bs8; FAIL if < 0.5 at bs16.
  - V1d: your D3 per-B-unit stamp, info only.
- **Box time:** about 6-8 job-min. Per-process timeout 1500 s inside the 30m cap.
- The morning draft spec (h200/batches/morning_2026-10-30.spec) still passes --check.
