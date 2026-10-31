# Brief: where can +5.8 % on the decode score come from by Nov 4? (blind strategy study, 2026-10-31 ~09:30 CET)

Two blind analysts on different models (Astra, Kimi) get this same brief. T3 merges them into a decision page for Yannic.
**Blindness:** do not open `dev/research/strategy_2026-10-31/` except this BRIEF and your own output. Everything else in the repo is open.

## The situation (MEASURED unless marked)
- Team NotPellew, Open Kernel Challenge, decode_layer of a MoE LLM on one H200. Kernel track ends **2026-11-04 23:59 PT**. The overall board = the decode-step speedup (`TASK.md:128`).
- Board (live, 2026-10-31 ~08:30 CET):
  - ours: 2.1229x (v2bw4, job 72eeacf8), rank 233 of 1091;
  - rank 1: 2.4178x; rank 10: 2.3539; rank 25: 2.3009; rank 50: 2.246; rank 100: 2.2198.
  - Top 50 needs +5.8 %.
- In flight:
  - stack10, about +1.7 % (judge check 2.144x on one draw), pending a K=30 skew rerun now on the box;
  - KernelLab's stack10o d32 dead-code fix: ~+0.05-0.1 % CLAIMED;
  - ideas 2 / 3: +0.3-0.5 % CLAIMED (`dev/research/plans/ideas2_3_merged_plan_2026-10-31.md`).
  - Nothing else with a measured speed gain is queued.
- **Score:** the geomean over 6 loads; a load = the weighted sum of its sliding (weight 46) and full (16) shapes (`problems/decode_layer/TASK.md:36-54`). Score sensitivity per µs per T: sub-agent A's table in `dev/research/plans/ideas2_3_T3_subA_opus_2026-10-31.md` §8 (1 µs on all 12 shapes = +0.686 %).

## Data to use (read; trust no summary)
- **Window B per-kernel timing tables** with floors / excess / binding modes:
  - `dev/research/windowB_results_2026-10-31/final/decode_stack10_numeric.csv`, `decode_stack10_agent.csv`, and the v2bw4 twins;
  - reading rules in `dev/research/timing_table/README.md`.
- **FT-1:**
  - `h200/results/ft1/decode/ft1_decode.csv` (clean P1, nsys P2 per kernel incl. PDL waits, floors, excess);
  - `h200/results/ft1/phase_split/decode/`, with stamps where present.
- **Blind-pass ranking** (all rows are untested hypotheses, so never treat them as conclusions): `dev/research/windowB_results_2026-10-31/blind/merged/causal_test_list_decode_stack10.md`.
- **KB:** `dev/kb/decode_layer.md` (TRIED, do-not-retry, REVISIT: e.g. D-MEGA-PARTITIONS, D-B2FOLD, D-NEARBY-CLIFF, D-ITEM3-TOPK-FOLD, D-BLIND-DECODE), plus `dev/kb/moe*.md`, `dev/kb/attention*.md`, `dev/kb/bf16*.md`, `dev/kb/infra.md`.
- **Earlier strategy notes:**
  - `dev/research/GROKBOT_answer_2026-10-29zu_topfifty_push_view.md`, `GROKBOT_answer_2026-10-29q_leader_gap.md`, `GROKBOT_answer_2026-10-30i_action_plan_kernellab.md`;
  - `problems/decode_layer/VJEUX_vs_OURS_beam.md`;
  - the public vjeux code at `/home/yannic/okc_ext/okc-2026/` (Apache-2.0).
- **Rules:** root `TASK.md` and `problems/decode_layer/TASK.md` (Rules), `AGENTS.md`, `dev/research/plans/agents_team_rules_merged_draft_2026-10-31_v4.md`.

## Questions
1. **The gap, decomposed.** Per load and shape: where are the µs between our time and (a) the achievable floor and (b) the leaders' implied times?
   - Leaders' implied time = SGLang time / their speedup; per-shape SGLang times are in the judge profile JSONs under `problems/decode_layer/**/profiles/`.
   - Convert µs into decode-score %, with the math written out.
2. **Up to 5 STRUCTURAL levers** (not sub-% polish) that could each add ≥ ~1.5 %. For each:
   - the physics / roofline argument;
   - the µs at stake (MEASURED from the tables);
   - why earlier attempts failed or were not tried (KB rows);
   - what is different now;
   - the cheapest CAUSAL falsifier (bytes-only / compute-only / kernel-removed / stamps; local or box, with minutes);
   - effort and risk in days;
   - the CLAIMED score %, with its basis;
   - legality against TASK.md.
3. **A realistic 4-day plan** that maximizes the expected decode score: what in parallel, which box windows (minutes), what to submit when.
4. **What we should STOP doing** (low value per day).

## Rules
- Desk only: no GPU, no H200, no okc, no git. Do not edit any file except your output.
- Label every number MEASURED (file:line / csv row) or CLAIMED (basis). Show the math for every score conversion.
- Be candid when no lever reaches +5.8 %. Say so, and give the best expected rank instead.
- Output: `dev/research/strategy_2026-10-31/<your name>.md` (astra.md or kimi.md), about 250 lines maximum, tables over prose. Then print its md5.
- Report only when done or blocked. Final message: the path, its md5, and your top-3 levers in one line each.
