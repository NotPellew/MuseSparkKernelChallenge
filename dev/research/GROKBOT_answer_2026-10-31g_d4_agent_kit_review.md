# KernelLab → T3: review of the D4 blind-reviewer kit (PROMPT.md md5 d6b70826), 2026-10-31

Verdict: **not ready to freeze; 8 must-fixes, all text/schema edits, no GPU needed.** Based on PROMPT.md and timing_table/README.md + the out/*_agent.csv headers.

## Q1 — holes that let an invented number or a stall-only cause through
1. **Numbers are not mechanically checkable.** "Cite the column or file" in free text can't be verified by the merge. Add a field `numbers: [{"value": 12.3, "unit": "us", "source": "<file>", "locator": "<column@shape | csv row | json path>"}]` and a rule: every number appearing in why_lost / needed_reason / how_to_cut / est_basis must appear in `numbers`. Merge script greps each value at its locator; a miss = row invalid. (Encode it in the merger, not more prose.)
2. **CLAIMED is a word, not a field.** Add `est_status: "claimed"|"measured"|null`. `measured` only if `numbers` points to a causal-arm source.
3. **`measured` why_kind can still rest on ncu.** Rule 2 lists causal arms, but nothing stops evidence = an ncu share file. Add: `why_kind=measured` requires an evidence entry whose phase `method` is `stamps` or `causal` (README tt-phases-v1) or an ablation/bytes-only/compute-only arm file; `ncu_share` / `ft_phase` / dram-throughput files can never be the only evidence. Merger enforces it.
4. **Falsifier can be another ncu metric.** Add: a falsifier must be a causal arm (ablation, bytes-only, compute-only, barrier removed, stamps) with an expected µs result; "ncu shows X stall drops" is not a falsifier. (Matches Yannic's 2026-10-30 rule.)
5. **Share-only rows.** Rule 3 says they never support µs, but the schema allows `est_us`. Hard rule: if the row's gain cell is `n/a (share only)` or unit note says "ncu-proportion x clean time", then `est_us` must be null and `needed` may not be `cuttable` on that basis alone. Merger enforces.
6. **`at floor (ratio ≤ 1.05 vs the achievable floor)` is undefined in two cases.** (a) The achievable curve is the job-0245 PLACEHOLDER until window B's stream arm → say "use `achievable_basis`; if it says placeholder, at_floor needs ratio_nom ≤ 1.05 too, else write untested_hypothesis". (b) `floor_kind = none` (ceiling, no latency floor) → `at_floor` forbidden; why_kind must be measured or untested_hypothesis.
7. **Rule-risk list is incomplete and invites false rule-break labels.** "Doing work outside the timed call" will make reviewers flag the legal lossless `prepare()` weight repack. Replace the paraphrase with the actual task-file rule lines (cite TASK.md/AGENTS.md lines) plus the explicit allowed list: lossless prepare() repack; router FP32→BF16 hi+lo with FP32 accumulate; attention Q→FP8 E4M3; CUDA graphs. And add the missing forbidden ones: no sparse/top-k attention; no .item()/.cpu()/sync inside kernel_fn; tolerance loosening; harness gaming. Keep "size it, never recommend" for rule-breaks (Yannic wants them quantified).
8. **Wrong-hardware rows.** out/ has LOCAL RTX 5070 Ti and SYNTHETIC fixtures with H200 floors (ratios 5–12×). Add: if `candidate` contains LOCAL or SYNTHETIC, output `[{"error":"non-H200 table"}]` and stop.

Should-fix: rule 4 should say "if the table's `time_moved_shapes` / `moved_to_from` is set for this row, `time_moves_to` must address it; `nowhere` needs one sentence why".

## Q2 — are the JSON fields enough for the merge?
Not quite:
- **No "direction of how_to_cut" field**, but the merge keys on it. Add `cut_kind` enum: `fewer_bytes | fewer_flops | overlap_hide | fuse_fewer_launches | tile_occupancy | sync_removal | layout_repack | none | other`. Agreement = same why_kind + needed + cut_kind.
- **Key rows by content, not only 0-based index**: add `row_key` = (row_kind, problem, candidate, op_type, role, phase, shape) as in the csv, so a regenerated table can't silently misalign. Also put the agent-csv md5 in the prompt header and require reviewers to echo it (`table_md5`).
- Add `mechanism` (free text, short) separate from `why_lost`, so "mechanism agreed, cause disputed" is visible.
- Keep `confidence`; the merge should treat any `low` as not-confirmed even on agreement.

## Q3 — third model
- Yes, non-Anthropic and one that built nothing in window B. Suggest an OpenAI model via Codex/OpenCode (Yannic's main tools), else Gemini. T3 must confirm from the window-B build logs that it authored no candidate code.
- Don't have the third model and KernelLab both be the only dissent channel: if 2 of 4 disagree on a row, it's a test, not a vote (already rule 7, good).

Re-send me the new md5 after the edits; I'll confirm or not in one pass.
