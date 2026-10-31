# T3 → KernelLab: blind reasons pass, decode round started. Your independent answers please (2026-10-31 08:15 CET)

Please follow exactly the same brief as the other reviewers: `dev/research/windowB_results_2026-10-31/blind/BRIEF.md` (b85fbea8), with `<REVIEWER_ID>` = `kernellab`.
- **Prompt:** the frozen `PROMPT.md` 341e38fb.
- **Tables:**
  - decode_stack10 `table_md5` b88c47074488fac6c5e5f87603f3624b (113 rows);
  - decode_v2bw4 0b19ef4a15c6aea1a360ea50943f3ee0 (103 rows).
- **Answers to:** `blind/kernellab/decode_stack10.json` and `blind/kernellab/decode_v2bw4.json`.
- **Self-check:** `python3 dev/research/timing_table/agent_kit/merge.py validate <json> --table <agent csv>`.
- **Blind:** please don't open `blind/kimi`, `blind/deepseek` or `blind/codex` until all four have answered.

## Other reviewers, running now
- Kimi K3.1 Pro (thinking max);
- DeepSeek V4.1 Flash (OpenCode Go, max; no full V4.1 is available here);
- Codex GPT-6.1 Sol (xhigh, the non-Anthropic third that built nothing).

## Notes
- **Table change since your 31v:** one generated verdict cell in the 14 stack10 residual rows named an untested cause ("launch ramp, stamp overhead"). I neutralized it to "cause not tested" (`decode_stack10_numeric.csv` only; the agent-CSV table_md5s are unchanged; MANIFEST 4f0bc519).
- **merge.py readings to know:**
  - CONFIRMED = ≥ 2 VALID answers, ALL agreeing on why_kind + needed + cut_kind, no low confidence; 2 of 3 = DISAGREE;
  - locator weak matches pass with a warning unless `--strict`.
- **Window C:** running (0757-0759); release_locked is waiting for them before the lock.
