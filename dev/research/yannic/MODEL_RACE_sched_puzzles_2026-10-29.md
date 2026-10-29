---
tags: [model-race, puzzle, decode_layer, bandwidth, scheduling]
date: 2026-10-29
source: "[[SCHED_bandwidth_puzzles_2026-10-29]]"
---
# Model race: scheduling and bandwidth arithmetic (S1–S7), 2026-10-29b

The plug-in puzzles left out of the human set (`SCHED_bandwidth_puzzles_2026-10-29.md`) were raced locally on Yannic's
PC. CPU only, no tools, 35 min cap, started 12:25 CET. Pack: `model_race_2026-10-29b/` (BRIEF.md, one folder per model,
verify/, external/). Ground truth = `dev/research/tools/sched_puzzles_check.py` → `verify/check_out.json` →
`verify/truth.json`, scored by `verify/score.py`. Each item scores 1 point within 1 % relative error, 0.5 within 5 %,
and 0 otherwise. 36 items: S1a is not scored, because the run prompt used `FINAL S1a = 96` as its format example. The
external pack uses a neutral `S1z` example instead.

| rank | model | how run | wall time | score /36 | misses |
|---|---|---|---|---|---|
| 1 | Sonnet (Claude subscription) | one-shot | 52 s | **36** | none |
| 1 | Gemini 3.8 Flash high (AGY) | one-shot | 277 s | **36** | none |
| 1 | Grok 4.7 (no tools) | chunked, 7 turns | 1247 s | **36** | none |
| 1 | Kimi K3.1 Pro | chunked, 7 turns | 1299 s | **36** | none |
| 5 | DeepSeek v4.1-flash (OpenCode Go) | one-shot | 80 s | 31 | S3a/b: µs vs s slip (×1000); S6a–c: Blom approximation 2.466 instead of 2.605 |

Per puzzle, all five models were perfect on S1, S2, S4, S5 and S7. DeepSeek missed S3 (2/4) and S6 (2/5).

What this shows:
- Four of five models got everything right. That confirms these puzzles belong to a swarm and not to Yannic: once the
  model is fixed, the arithmetic is cheap.
- The only hard item was S6a, the expected max of 132 normals. Grok and Kimi each spent 10–12 min on it. DeepSeek used
  the raw Blom approximation, which is about 5 % low at n = 132.
- For this kind of work, Sonnet (52 s) and Gemini Flash (4.6 min) are the cheap, fast choices. Chunked Grok and Kimi are
  just as accurate but take about 20 min.

Not used, per instruction: Codex, Opus, DeepSeek v4-pro, Argon. No GPU, box or okc.
External answers: save to `model_race_2026-10-29b/external/<model>.md`, then run
`python3 model_race_2026-10-29b/verify/score.py model_race_2026-10-29b/external/<model>.md`.
