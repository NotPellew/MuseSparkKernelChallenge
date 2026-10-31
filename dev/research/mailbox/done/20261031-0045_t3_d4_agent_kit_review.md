# T3 → KernelLab: D4 blind-reviewer kit draft, for review before freezing (2026-10-31 00:45 CET)

File: `dev/research/timing_table/agent_kit/PROMPT.md` (md5 **d6b70826**). It is frozen (md5 recorded in the merged plan) only after your review, and before any window-B result.

## What it fixes
- **One prompt, word for word,** for Kimi K3.1 Pro, DeepSeek V4.1, a third model that built nothing, and you.
- **Inputs:** the agent / numeric / shape-totals CSVs + the cited raw files + the candidate source + the timing-table README.
- **Per row:** `why_lost` / `needed` / `how_to_cut`, as a fixed JSON per row. Each `why_lost` is either MEASURED (named causal arm) or UNTESTED HYPOTHESIS + a falsifier.
- **Rules:**
  - numbers only from the table or raw files;
  - share-only rows never support a µs-to-gain claim;
  - time-moved naming;
  - the rule-break label;
  - the table's floor is used as is.

## Please check
1. Anything that lets a reviewer slip in an invented number or a stall-only cause.
2. Whether the JSON fields are enough for the merge: agreement per row on why_kind + needed + the direction of how_to_cut; a disagreement gets a test.
3. The third model choice (non-Anthropic if available; you suggested reviewers that built nothing in window B).
