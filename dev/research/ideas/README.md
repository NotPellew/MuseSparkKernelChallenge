# Idea round 2026-10-27 (Yannic: "ask multiple DeepSeeks if they can find or come up with more ideas; verify after they return; note everything we should look into and test it at an appropriate time")

- Inputs every idea agent gets: the problem TASK.md / reference.py / NOTES.md, the current board-row source + judge profile,
  ../OVERHEAD_SWEEP_2026-10-27.md, ../RENTAL_2026-10-27.md, the gap analysis (root NOTES.md, "12:23 UTC — gap analysis"),
  leaderboard snapshots lb_<problem>.json (taken 2026-10-27 ~14:00 UTC).
- Board rows / leaders (2026-10-27 ~14:00 UTC): bf16 1.3665 (leader 1.637) · attention 2.1278 (3.032) · MoE 1.930 (2.620) ·
  decode 1.7944 (2.399) · prefill 1.4652 (2.025, not on the overall board).
- Outputs: IDEAS_<track>_2026-10-27.md (one per DeepSeek agent) -> verified -> BACKLOG_2026-10-27.md (status, owner, when to test).
