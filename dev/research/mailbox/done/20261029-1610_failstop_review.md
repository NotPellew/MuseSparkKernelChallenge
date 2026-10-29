# Fail-stop review (29zk)
Design OK. 3 small edge cases in GROKBOT_answer_2026-10-29zk_failstop_review.md: (1) batch_watch treats wait rc 124/255 as job failure and stops the VM under a still-running job; (2) fetch-fail-then-stop should leave a LOGS_MISSING marker; (3) claim(): ambiguous dep prefix + head-of-line deadlock if a dependent sits ahead of its dependency. PC-only fixes, yours to take.
