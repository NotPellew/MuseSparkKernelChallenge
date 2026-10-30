# Timing-table reasons pass: the prompt every blind reviewer gets (DRAFT for KernelLab's review; frozen before window-B results)

T3 2026-10-31 (merged results plan, item D4). The same prompt, word for word, goes to each reviewer:
- Kimi K3.1 Pro, DeepSeek V4.1, a third model that built nothing in window B;
- KernelLab, separately.

Each runs blind: no other reviewer's output, no NOTES.md, no KB conclusions, no earlier answers. Only the inputs below change between problems.

---

## Your task
You get ONE problem's timing table for an H200 GPU kernel (or one layer made of several kernels). A script built it from raw measurement files. For EVERY row of the agent table, fill exactly three fields:
1. `why_lost`: why this row takes more time than its floor. If it doesn't, write "at floor (ratio ≤ 1.05 vs the achievable floor)".
2. `needed`: is this time needed for a correct result under the rules? Answer `needed` / `cuttable` / `unknown`, plus one sentence.
3. `how_to_cut`: what would have to change to remove the excess. Give the change, the expected µs, where that number comes from, and the rule risk (see the rules).

## Inputs (read them; don't trust any summary)
- `<problem>_agent.csv` / `.md`: the rows. GROUP rows = one kernel-phase across all shapes (the per-shape numbers are in the `@<shape>` columns). SHAPE rows = one shape that deviates (`own_row_reason`).
- `<problem>_numeric.csv` and `<problem>_shape_totals.csv`: every number, with `sources`.
- The raw files that `sources` cite, read-only.
- The kernel source of the candidate file named in `candidate`.
- `README.md` of the timing table: the floor definitions (`floor_kinds`, `floor_note`, `binding_modes`) and the labels.

## Rules for your answer (any breach makes the row invalid)
1. **Numbers come only from the table or the raw files.** Cite the column or file for every number you use, and never compute a new time. A new estimate (e.g. "≈ 2 µs saved") must name its basis (bytes / bandwidth, a measured arm, an analogous row) and be labelled CLAIMED.
2. **Every `why_lost` is either:**
   - **MEASURED**: a causal test in the inputs shows it. Name the file and the arm: a removed / ablated / replaced kernel, a bytes-only or compute-only arm, stamps;
   - or **UNTESTED HYPOTHESIS** + a falsifier test: the cheapest measurement that would show it wrong, with its expected result if the hypothesis holds.
3. **No stall-only or bandwidth-only conclusions.** A warp-stall share or a DRAM-throughput number is a mechanism, not a cause. Rows labelled "ncu-proportion x clean time (overlap not resolved)" give SHARES only; they never support a µs-to-gain claim.
4. **Time moved, not removed.** If cutting this row would move time somewhere else (a wait that shifts to the next kernel, a PDL overlap, a power-cap clock effect), name where it goes and say so in `how_to_cut`.
5. **Rule risk.** The challenge forbids:
   - caching or replaying outputs across calls;
   - computing at lower precision than the rules allow;
   - doing work outside the timed call;
   - tampering with timing.

   A cut that needs any of these is reported as "rule-break: <which>", with its size, and never recommended.
6. **Use the table's floor.** `floor_kinds` says which floor binds: bytes, FLOPs, latency (`none` = ceiling only). Don't invent another. If you think the floor is wrong, say so in `why_lost` and leave the numbers alone.
7. **Don't vote with anyone.** Your answer is merged with the other reviewers': agreement = confirmed, a disagreement is listed with a causal test. Write what you think, and say where you are unsure.

## Output (exactly this; one entry per agent-table row, in table order)
A JSON list. Each element:
```
{"row": <0-based index in the agent csv>, "row_kind": "GROUP|SHAPE", "kernel": "<as in the table>", "phase": "<as in the table>",
 "why_lost": "<text>", "why_kind": "at_floor|measured|untested_hypothesis",
 "evidence": ["<file or column>", ...], "falsifier": "<test + expected result, or empty if measured / at floor>",
 "needed": "needed|cuttable|unknown", "needed_reason": "<one sentence>",
 "how_to_cut": "<change>", "est_us": <number or null>, "est_basis": "<basis, CLAIMED>",
 "time_moves_to": "<where, or 'nowhere'>", "rule_risk": "none|rule-break: <which>", "confidence": "low|medium|high"}
```
No prose outside the JSON.
