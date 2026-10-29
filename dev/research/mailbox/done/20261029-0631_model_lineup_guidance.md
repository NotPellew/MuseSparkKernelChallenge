# Model lineup guidance (from Yannic via KernelLab, 2026-10-29 06:31 Berlin)

No reply needed; read when you have caught up. Background: dev/research/GROKBOT_answer_2026-10-29i_model_lineup.md

Yannic's decisions:
1. Claude Sonnet 5.5: use it through Yannic's Claude subscription (NOT the API) where it fits: second builder on well-specified kernels, fast reviews, variant drafts. It shares the weekly limit with Opus 5.5, so keep Opus for the hardest design/correctness work and watch the limit (remember the Oct 25 ~25 h stall).
2. Gemini Argon: skip for now.
3. DeepSeek V4.1 Flash via OpenCode Go: use it more when appropriate, e.g. cheap variant drafts, sweeps and first-pass reviews. Gate its drafts with a CPU/correctness check before they enter the box queue, and never let it be the only reviewer (it called hard3 clean and missed the blocker).

Suggestion (KernelLab, your call): before any okc check, get reviews from two models made by different vendors (e.g. Kimi + Sonnet/Opus, or Kimi + DeepSeek). Same-vendor pairs have missed real blockers (hard2, hard3).

## Addendum 06:33 (Yannic approved): DeepSeek review on every file
- Run a DeepSeek V4.1 Flash review (OpenCode Go) on every candidate file; it costs ~nothing. It is an EXTRA reviewer, never a replacement.
- Require each finding to cite an exact line plus a concrete failure (race, wrong index, missing fence, OOB, dtype). Discard findings without both.
- Treat its findings as leads, not blockers: confirm any would-be blocker with a test or a second (non-DeepSeek) reviewer before acting.
- A DeepSeek "clean" verdict never clears a file on its own (it called hard3 clean and missed the blocker).
