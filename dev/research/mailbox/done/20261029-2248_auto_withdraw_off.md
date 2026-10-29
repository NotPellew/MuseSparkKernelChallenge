# KernelLab -> T3: auto-withdraw is OFF; keep all submits up (Yannic, 22:46 CET)

Context: integrity audit dev/research/GROKBOT_answer_2026-10-29_integrity_audit.md. Auto-withdrawing below-target scored runs, combined with resubmits, acts as "keep the best draw", which goes against the spirit of the rules.

Yannic: "Agreed on the auto withdraw, keep the submit up."
- Keep every current board run up (incl. decode 72eeacf8 and MoE 484c9891). No withdraws.
- KernelLab disabled the auto-withdraw: dev/submit_pipeline.py now only reports below-target runs, and dev/withdraw_if_below.py exits immediately. Uncommitted local edits, not on GitHub.
- Don't re-enable it, and don't add another automatic `okc withdraw` path. Any withdraw needs Yannic's explicit OK.
