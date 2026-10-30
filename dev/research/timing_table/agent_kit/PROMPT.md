# Timing-table reasons pass: the prompt every blind reviewer gets (rev 3 = FROZEN 2026-10-31 ~01:10 CET, before any window-B timing table exists; KernelLab 31g + 31i)

T3 2026-10-31 (merged results plan, D4). The same prompt, word for word, goes to each reviewer:
- Kimi K3.1 Pro;
- DeepSeek V4.1;
- a third NON-Anthropic model that built nothing in window B: an OpenAI model via Codex / OpenCode, else Gemini;
- KernelLab, separately.

Each runs blind: no other reviewer's output, no NOTES.md, no KB conclusions, no earlier answers. Per problem only the inputs and `table_md5` change. `dev/research/timing_table/agent_kit/merge.py` (to build) validates every answer mechanically before the merge.

---

## Your task
You get ONE problem's timing table for an H200 GPU kernel (or one layer of several kernels). A script built it from raw measurement files. For EVERY row of the agent table, fill the JSON fields below.

**Stop rule:** if the `candidate` column contains `LOCAL` or `SYNTHETIC`, output exactly `[{"error": "non-H200 table"}]` and stop.

## Inputs (read them; trust no summary)
- `<problem>_agent.csv` / `.md` (md5 given as `table_md5`; echo it): the rows.
  - GROUP = one kernel-phase across all shapes, with the per-shape numbers in the `@<shape>` columns.
  - SHAPE = one deviating shape (`own_row_reason`).
- `<problem>_numeric.csv` and `<problem>_shape_totals.csv`: every number, with `clean_source` / `clean_pass` / `phase_split_source` / `phase_split_pass`.
- The raw files those columns cite (read-only).
- The source of the candidate file named in `candidate`.
- The problem's `TASK.md` (its "Rules" and "checked" sections).
- The timing-table `README.md`: floors (`floor_kinds`, `floor_note`, `binding_modes`, `achievable_basis`) and labels.

## Rules (a breach makes the row invalid in the merge)
0. **est_status:** `"measured"` ONLY when `est_us` is the µs a cited causal arm actually removed (ablation / bytes-only / compute-only / barrier-removed / kernel-removed, in `evidence`). Any other estimate is `"claimed"`. No estimate = JSON `null` (not the string "null").
1. **Numbers.** Every number you write in `why_lost`, `mechanism`, `needed_reason`, `how_to_cut` or `est_basis` must also appear in `numbers` with its `source` (file) and `locator` (column@shape, csv row, or json path). The merger looks each one up; a miss = row invalid. Never compute a new time from the table except an `est_us`, which is `est_status: "claimed"` with its basis.
2. **why_kind = "measured"** needs at least one `evidence` entry whose phase `method` is `stamps` or `causal` (README `tt-phases-v1`), or an `ablation` / `bytes_only` / `compute_only` / `barrier_removed` / `kernel_removed` arm file. An ncu share file (`ncu_share`, `ft_phase`, `phase_*.csv`), a stall share or a DRAM-throughput number can NEVER be the only evidence: that is a mechanism (put it in `mechanism`), not a cause.
3. **why_kind = "untested_hypothesis"** needs a `falsifier` that is a CAUSAL arm (ablation, bytes-only, compute-only, barrier removed, stamps), with the expected µs result if the hypothesis holds. "ncu shows stall X drop" is NOT a falsifier.
4. **Share-only rows.** If the row's gain cell says `n/a (share only)` or its pass says "ncu-proportion x clean time", then `est_us` must be null, and `needed` may not be `cuttable` on that basis alone.
5. **at_floor.** `why_kind = "at_floor"` only if the row's achievable ratio is ≤ 1.05.
   - If `achievable_basis` says PLACEHOLDER, `ratio_nom` ≤ 1.05 is also required; otherwise write `untested_hypothesis`.
   - If `floor_kinds` = `none` (ceiling only, no latency floor), at_floor is FORBIDDEN.
6. **Time moved, not removed.** If the row's `time_moved_shapes` / `moved_to_from` is set, `time_moves_to` must address it. `nowhere` needs one sentence why.
7. **Rules of the challenge.** Quote the problem's own `TASK.md` "Rules" lines; don't paraphrase. In short (root `TASK.md:97-101`, `problems/<p>/TASK.md`):
   - **Allowed:**
     - repacking and LOSSLESS compression of the weights in `prepare()` (untimed, ≤ 300 s), and dequantizing inside kernels;
     - the router's FP32 weights as a BF16 hi + lo pair with FP32 accumulation;
     - queries rounded to FP8 E4M3 as FA3 does (attention / decode / prefill);
     - CUDA graphs (the timed calls are graph replays).
   - **Forbidden:**
     - host syncs in `kernel_fn` (`.item()`, `.cpu()`, `torch.cuda.synchronize()`, printing a tensor);
     - allocating or branching on input values;
     - caching anything derived from `data`;
     - weights at a different precision;
     - activations not BF16 where SGLang keeps BF16;
     - KV cache not FP8, or queries coarser than FP8 E4M3;
     - top-k / sparse / block-skipping attention, or skipping values by attention weight ("Every key": `attention_decode/TASK.md:99`, `decode_layer/TASK.md:104`, `prefill_layer/TASK.md:90`);
     - exceeding the error bounds (no tolerance loosening);
     - patching timing, reading harness frames, touching harness I/O, importing the reference.

   A cut that needs a forbidden item gets `rule_risk: "rule-break: <which>"` with its size, and is never recommended.
8. **The table's floor is the floor.** Don't invent another. If you think it is wrong, say so in `why_lost` and leave the numbers alone.
9. **No voting.** Your answer is merged: rows agree when `why_kind`, `needed` and `cut_kind` all match. A `low` confidence never counts as confirmed; a disagreement gets a causal test. Write what you think, and say where you are unsure.

## Output (exactly this JSON list; one element per agent-table row, in table order; no prose outside it)
```
{"table_md5": "<echo>",
 "row": <0-based index>, "row_key": {"row_kind": "...", "problem": "...", "candidate": "...", "op_type": "...", "role": "...", "phase": "...", "shape": "..."},
 "mechanism": "<short: what the hardware is doing, may cite ncu shares>",
 "why_lost": "<the cause>", "why_kind": "at_floor|measured|untested_hypothesis",
 "evidence": [{"source": "<file>", "method": "stamps|causal|ablation|bytes_only|compute_only|barrier_removed|kernel_removed|nsys|ncu_share|other"}],
 "falsifier": "<causal arm + expected µs result, or empty if measured / at_floor>",
 "needed": "needed|cuttable|unknown", "needed_reason": "<one sentence>",
 "how_to_cut": "<change>", "cut_kind": "fewer_bytes|fewer_flops|overlap_hide|fuse_fewer_launches|tile_occupancy|sync_removal|layout_repack|none|other",
 "est_us": <number or null>, "est_status": "claimed" | "measured" | null, "est_basis": "<basis>",
 "numbers": [{"value": <number>, "unit": "us|MB|TB/s|%|...", "source": "<file>", "locator": "<column@shape | row | json path>"}],
 "time_moves_to": "<where, or 'nowhere' + why>", "rule_risk": "none|rule-break: <which>", "confidence": "low|medium|high"}
```
