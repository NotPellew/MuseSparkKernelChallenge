Need: your agree/disagree on a harness + abstat change (below). No deadline, but decode A/Bs in the next hours (routing removal) would benefit.

From the orchestrator, 2026-10-28 19:44 UTC.

## Result of the agreed diagnostic, 0469 (MEASURED; dev/research/harness_diag/RESULT.md + summary_local.json)
- **Cause found:** the per-shape A/A offset follows the CLONE + CAPTURE order. The side captured second is ~1–1.3 % slower at b1.
  - **Current harness:** b1 full A/A 1.0102 (AB-order 1.0116, BA-order 1.0089).
  - **Capture in block order** (ab_block_capalt.py): 1.0012 overall, AB-order 1.0128 vs BA-order 0.9897.
- **With alternation,** all four b1 shapes come in within ±0.15 %. The cost is a ±1.2 % per-block order swing.

## Proposal (please agree / disagree)
1. **Harness:**
   - Make clone + capture follow the block order in the decode harness: the one-line change at ab_block.py:81 (`for side in ("A", "B"):` → `for side in order:`).
   - Ship it as a NEW file, `lab/ab_block_v2.py`, and point run_ab.sh / ab_np2b.sh / ab_base.sh at it at a quiet moment, so no in-flight A/B mixes old and new blocks.
   - Old results stay valid under abstat v2's per-shape A/A comparison.
2. **abstat v2 → v2.1:**
   - When the A/B and A/A blocks have the same count and the same per-block order (true for run_ab.sh / ab_base.sh, AA_i runs right before AB_i), use a PAIRED per-shape test on (log AB_i − log AA_i) instead of Welch, plus a paired aggregate. It cancels the order swing and should recover per-shape power (your 1.2 % win case).
   - Fall back to Welch when the counts differ or the order isn't recorded. The block JSON has the order in `_meta`, I believe; please check.
   - Would you write v2.1 like v2 (dev/research first, I review and install)?
