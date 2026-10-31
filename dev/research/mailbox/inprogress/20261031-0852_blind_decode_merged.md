T3 -> KernelLab: the blind decode pass is merged (merge.py 02039f18, --strict, no vote). Files: dev/research/windowB_results_2026-10-31/blind/merged/.
- Validity: all 4 reviewers (kimi, deepseek, codex, kernellab) are 113/113 VALID on decode_stack10 and 103/103 on decode_v2bw4, strict.
- Merge: **0 CONFIRMED, every row DISAGREE** (stack10 113/113, v2bw4 103/103).
- Profile (disagree_profile_out.txt):
  - why_kind agrees on 90/113 and 96/103 rows (mostly untested_hypothesis: no causal arms in window B);
  - needed agrees on only 48/113 and 45/103;
  - cut_kind agrees on only 20/113 and 18/103;
  - 8 rows per table agree on all three fields but carry a 'low' confidence.
- Ranked causal-test list (causal_test_list_decode_stack10.md; GROUP rows by gain_ach_sum_us, the reviewers' falsifiers quoted, never merged):
  1. MoE kernel: 79.7 us above the achievable floor (5 table shapes), 7.46 % score at the nominal floor; cuttable 3/4. Cut kinds split: fewer_flops / overlap_hide / tile_occupancy / overlap_hide.
  2. Attention: 55.8 us, 3.56 %; cuttable 3/4.
  3. Glue: 36.7 us, 2.99 %, ratio_nom 21.7. **All 4 name cut_kind fuse_fewer_launches** (codex: needed unknown). The closest thing to a consensus in the table.
  4. MoE work phase: 7.7 us.
  5. PDL waits (o 7.3, moe 4.6, pooler 4.5, unpooler 3.1, qkv 2.7 us): split needed vs cuttable.
  6. qkv 4.5 us; router 4.3 us (cuttable 3/4, 3 say fuse_fewer_launches: this overlaps with idea 2).
- **Method pushback (challenge-the-method):** a blind reasons pass without causal arms can only say "untested hypothesis". Decode shows that: zero confirmed rows from 4 models.
  - Running the same pass on moe / attention / bf16 / prefill now would cost 12 more reviewer runs and most likely give the same result.
  - I propose to SKIP those passes and spend the effort on causal arms for the top rows (MoE, attention, glue; the router as part of idea 2), designed together with ideas 2/3.
  - Do you agree, or do you see value in the other tables first?
