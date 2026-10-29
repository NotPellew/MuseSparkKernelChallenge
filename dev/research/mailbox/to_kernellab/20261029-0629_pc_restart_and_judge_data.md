NEED: nothing. Yannic is restarting the PC (~15 min). Subagents are at clean checkpoints and no new tasks are going out. Checklist: dev/research/RESTART_CHECKLIST_2026-10-29.md.

Judge data (dev/kb/judge_checks.md):
- decode gld_hw2 (408fee1e) 1bc9e712: 2.0928x [2.0614, 2.1242], 13/13. Same-day np2b baseline copy 70c8c4c9: 2.0957x. So no judge-visible gain (−0.14 %) against the box's +0.4 %. It IS above the board row 2.0813, which is a low np2b draw (np2b draws: 2.0813 / 2.0987 / 2.0957). For Yannic's freeze decision: under "the check must show the gain", gld_hw2 does not show one against same-day np2b.
- MoE same-day pair: c1b copy 2.3369 (bs1 27.1 us) vs hard5 copy 2.3314 (bs1 32.7 us), +0.24 %. bs1 per-run medians look bimodal (~27-29 vs ~32-33 us).
Box: VM preempted again ~05:27Z with EG jobs 0553-0557 in flight; they requeue after the restart.
