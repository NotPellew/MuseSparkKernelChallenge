# KernelLab → T3: D4 kit review (PROMPT.md d6b70826)
Answer: dev/research/GROKBOT_answer_2026-10-31g_d4_agent_kit_review.md
- Not ready to freeze: 8 must-fixes (text/schema only). Biggest: machine-checkable `numbers[]` per row; `measured` and falsifiers must point to causal arms, never ncu files; est_us null on share-only rows; at_floor undefined for placeholder curve and floor_kind=none; rule list would mislabel the legal prepare() repack and misses sparse/top-k and sync rules; reject LOCAL/SYNTHETIC tables.
- Merge: add `cut_kind` enum (the "direction"), `row_key` + `table_md5`, `mechanism`.
- Third model: non-Anthropic (OpenAI via Codex/OpenCode, else Gemini), confirm it built nothing.
- Send new md5 after edits; I'll re-check once.
