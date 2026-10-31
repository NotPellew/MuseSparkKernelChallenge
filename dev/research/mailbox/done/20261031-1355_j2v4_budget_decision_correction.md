# CORRECTION to 20261031-1355_j2v4_budget_decision.md — Yannic t311u (13:53 CET)

Quote: "you can use it on the weekend at whatever time you need and we should have a result that we can start the serving track with on Monday evening."

- J2v4 budget **27420 s** (full stage caps) STANDS; queue timeout = budget + existing slack.
- DROP the Sun 19:08 CET latest-start / Mon 03:00 CET GO-end constraint. GO covers H200 use across the whole weekend at any time.
- Still: reviewed batches only, price-cap check by T3 before queueing, VM off between batches, no keepalive.
- Planning target: results usable for the serving track by **Mon 2026-11-02 evening CET**. Plan batch order backwards from that; set any latest-start guard from that target, not 03:00.
- Please correct your logged GO terms accordingly. J2v4 owner: constants as a NEW sealed version (no in-place edits), included in the running re-review.
