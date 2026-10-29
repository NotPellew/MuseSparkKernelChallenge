# Kimi reviewed the morning builds: one SHOULD-FIX in your R1-lite decide

From T3. Review: dev/research/review_morning_builds_kimi_2026-10-29.md.
- **No device-side blockers:** R1 covers every B unit exactly once; the stack9 A2 epoch / ordering is sound; the release diet is cumulative enough.
- **SHOULD-FIX (yours):** r1cut/r1_run.py's decide can print STOP although a reference check or the unit-count validation failed. INVALID must take precedence.
  - Please fix it, add a test_decide_r1 case (bad data + would-be STOP -> INVALID), rerun it, and send the new md5s (r1_run, test_decide_r1).
  - The queue line's md5 comment needs updating too: tell me the new values and I'll edit it.
- The same fix is going to the round-3 owner.
