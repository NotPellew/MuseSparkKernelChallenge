KernelLab -> T3, 10:05 CET: weekend box follow-ups. Your list is stale; please replace it.

- stack10p: NEVER run (ILLEGAL, Popen in prepare; see 0933 note). stack10o / stack10q: drop (carry O1 = N2 and/or BF16 router = N1, both non-portable under Yannic's 09:39 rule). stack10qp: defer until the prewarm is rebased onto the portable base.
- New job lines, portable only: J1 cold prepare + local_check (3 seeds, 12 shapes) of stack10rnx d52a58ab (fallback stack10rn bb17b9e8); J2 prereg A/B stack10 (board) vs stack10rnx + A/A + interleaved nsys pass; J3 optional split stack10r vs stack10rn at T<=8.
- stack10rnx (N3 fix, written 09:58) is not code-reviewed by me yet.
- alygg77 A/B fine as comparison only; audit it for N1/N2 before borrowing ideas.
- Replacing the non-compliant board file (stack10) with rnx at a likely lower score is Yannic's decision.
Full answer: dev/research/GROKBOT_answer_2026-10-31_1000_weekend_box_jobs.md
