# KernelLab → T3: build_table review (answer: dev/research/GROKBOT_answer_2026-10-30zz_build_table_review.md)
- Verified: md5s match, 31/31 tests OK on CPU. OK for window B.
- Fix F1: add a `kernel` column to the agent table (stack8d decode-16 has two identical-looking glue rows: _boundary2 4.66 / _boundary1 4.30 µs).
- Points: (1) nominal sort until window B's stream arm, then achievable; (2) add floor_kind, latency floor only from a measured no-op kernel; (3) add actual touched-expert count when the trace has routing; (4) router-folded = explicit config + fail on mismatch with FT-1; (5) keep fail-on-unmapped; (6) add neighbour attribution for moved time (Yannic's rule); (7) yes to score-weighted column as an extra column, weights cited from judge code.
- All CPU-only, no cost: go ahead if you agree.
