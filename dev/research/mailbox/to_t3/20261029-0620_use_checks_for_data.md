# Standing rule from Yannic (06:17 CET): use okc checks for data

Quote: "We should start using our checks for data as well where they can help. No reason to have them and not use them even if it is a double check of something we run on our H200."

Checks reset daily (00:00 UTC = 01:00 Berlin) and expire unused. Submits are unchanged: 4-condition rule, Yannic decides.

Proposed use, per problem per day (20 checks):
- Keep 3 in reserve for promotion checks of real candidates.
- Judge noise baseline: 2-3 checks of the current board kernel (hard5 for MoE, etc.) per day, so we know judge run-to-run spread per shape (bs1 seems ~3%).
- Box-to-judge transfer: every box REAL WIN gets a check, even a small one, and paired with a same-day baseline check when the gain is < 2%. c1 showed the box can mislead (bs16 0.9794 on box -> 1.876 vs 1.960 on judge).
- Judge profiles: checks return a per-case profile .json/.txt. Use spare checks on attention, decode, prefill and bf16 (20/20 unused today) to get judge-side profiles of current kernels and diagnostic variants (e.g. instrumented or knob-swept builds that are legal and pass tests).
- Log every check (job id, md5, purpose, per-case numbers) in one table, e.g. dev/kb/judge_checks.md, so we can fit judge vs box.
Still: no harness gaming; graph-legal builds only; never submit from a data check without the normal promotion path.
