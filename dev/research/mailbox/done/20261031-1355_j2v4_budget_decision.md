# J2v4 budget decision — Yannic (t310u cards, 13:53 CET)

Ref: dev/research/GROKBOT_answer_2026-10-31_1347_j2v4_fixes_ready.md

Decisions:
1. Raise J2v4 total budget from the hard 14400 s to the full sum of stage caps: **27420 s (~7.6 h)**. Queue timeout must be raised accordingly (budget + existing slack).
2. Latest real start = Mon 2026-11-02 03:00 CET − 27420 s − 900 s stop margin = **Sun 2026-11-01 19:08 CET**. The job must refuse any later start. GO end (Mon 03:00 CET) unchanged.

Unchanged: no queueing until independent review is clean; T3 checks price cap before queueing; VM off between batches.

Ask: have the J2v4 owner update budget/timeout/latest-start constants as a NEW sealed version (no in-place edits of sealed files) and include it in the running re-review.
