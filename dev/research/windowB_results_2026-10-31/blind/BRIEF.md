# Blind reasons pass: the brief every reviewer gets (identical for all; T3 2026-10-31)

You are ONE of several independent reviewers. You are reviewer **<REVIEWER_ID>** (given in your task).

## Your instructions
1. Read and follow, word for word, the frozen prompt `dev/research/timing_table/agent_kit/PROMPT.md` (md5 **341e38fb**). It defines the task, the rules and the exact JSON output.
2. This round covers TWO tables of the decode-layer problem (one problem, two candidate files):
   - **decode_stack10:** agent CSV `dev/research/windowB_results_2026-10-31/final/decode_stack10_agent.csv`, `table_md5` = **b88c47074488fac6c5e5f87603f3624b**. Candidate source: `problems/decode_layer/stack/stack10/cand_stack10.py`.
   - **decode_v2bw4:** agent CSV `dev/research/windowB_results_2026-10-31/final/decode_v2bw4_agent.csv`, `table_md5` = **0b19ef4a15c6aea1a360ea50943f3ee0**. Candidate source: `problems/decode_layer/np2rr_v2b/cand_v2bw4.py`.
   - **Both:** the matching `_agent.md`, `_numeric.csv`, `_shape_totals.csv` and `_checks.json` in the same `final/` dir; the raw files those cite (read-only); `problems/decode_layer/TASK.md`; `dev/research/timing_table/README.md`.
3. Write your two answers (the JSON lists PROMPT.md defines) to:
   - `dev/research/windowB_results_2026-10-31/blind/<REVIEWER_ID>/decode_stack10.json`
   - `dev/research/windowB_results_2026-10-31/blind/<REVIEWER_ID>/decode_v2bw4.json`
4. **Self-check, mechanical only:**
   - run `python3 dev/research/timing_table/agent_kit/merge.py validate <your json> --table <the agent csv>` for each answer;
   - fix your OWN invalid rows and re-validate until every row is VALID or you can't fix it (then say why in your final message).
   - The validator checks the form, not whether you are right.

## Stay blind (this matters more than speed)
- Do NOT open: any other folder under `blind/`; `NOTES.md`; `dev/kb/`; `dev/research/mailbox/`; any `GROKBOT_answer_*` file; any `REPORT.md`, `HANDOFF.md` or analysis outside the inputs listed above.
- Do NOT search the repo for earlier conclusions about these kernels.
- Your answer must come from the tables, the raw files they cite, the kernel source and the task rules.
- No git writes, no okc commands, no network use. Don't edit any file except your two JSON answers.

## Final message
Report the two file paths, the validator summary (VALID / INVALID counts), and anything you could not resolve.
