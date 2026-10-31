# windowB_ft1_attention_hard3__final: agent table (13 rows from 36 numeric rows)

**LABELS (windowB final tables, post-processed by tools/finalize.py)**

- `p4_status` (CSV column before the free-text columns; md: look up the source path in the list below): P4 clock-validity status of the pass behind each number; `VALID` / `INVALID` come from the frozen tools/p4_validity.py on the pass's own nvidia-smi log; `P4 not evaluable` = no log, or a format the frozen tool cannot read. Never read `P4 not evaluable` as VALID.
- Pass status behind this table:
  - VALID (h200/results/ft1/attn/p2/clk_nsys_board.csv: 12 busy samples; SM 1830 MHz constant, mem 3201 MHz constant, no slowdown bits)
  - VALID (h200/results/ft1/attn/p3/clk_ncu_node.csv: 143 busy samples; SM 1830 MHz constant, mem 3201 MHz constant, no slowdown bits); ncu pass: its clock log never gates (ncu numbers are not time)

FINAL FLOOR SET (one set; KernelLab 31r ruling 2). (1) `tt_stream` = the job-0245 curve (dev/research/timing_table/measured_floors_earlier/tt_stream.json): MEASURED bw_probe read curve, cold L2, CUDA-graph replay net of the empty-graph replay; window B's own bw pass (h200/results/floors_b/bw_probe.json) is not used: P4 INSUFFICIENT in its step-stamp window (0 busy samples of the 10 required). (2) `tt_noop` = h200/results/floors_b/tt_noop.json = 0.476 us: window B's graphfloor pass (micro_graph_floor.py, smallest over modes 0/1/2), P4 VALID per pass (window = the step-log stamps of h200/results/windowB_2026-10-31/joblog_0735-nw-t3-floors-b.txt; 17 busy samples, SM 1830 MHz constant, mem 3201 MHz constant, 0 slowdown-bit samples). (3) window B's gemm pass (h200/results/floors_b/gemm_rate.json): P4 INSUFFICIENT (8 < 10 busy samples, frozen tool); the samples present are clock-perturbed (SM 1440-1830 MHz, SW power cap in 3/8 busy samples), so it could not count even with more samples; unused: NOT used by any table. Inputs: windowB_ft1/attention.json

**Column notes (window B final tables)**:
- `floor_achievable_us`: bytes at the `tt_stream` curve named in the header (job-0245 curve), the FLOP side at the nominal 989 TFLOP/s; `achievable_basis` and `_meta.json` name the curve.
- `floor_kind` / `gain_note`: `latency` = the measured no-op launch floor of the header (`tt_noop`, 0.476 us) exceeds the row's bytes/FLOP floor; `none` = the floor is < 10 % of the row's time and no latency floor applies (the gain is a ceiling).
- `moe_floor_basis`, `touched_experts_*`: the MoE byte floor uses the ACTUAL touched experts when the table's header says ACTUAL routing; the IMPLIED count stays in its column.
- `score_*`, `gain_*_score_pct`: score-weighted extra columns (weights and times from the configured judge profile, formula of the task files; tt/score.py).
- `clean_us` and `clean_pass`: the source pass of every number; `p4_status` (last column before the free-text columns) = the P4 clock-validity status of the pass behind the row (VALID / INVALID / P4 not evaluable), see the P4 block of this header.
- phase rows: ncu PC-sampling SHARES are descriptive only (`n/a (share only)`); only stamp rows carry a gain (FT-1 rule 8), a stamp row whose A/A is above 1 % reads `not counted`.
- role table, the router-GEMM-folded-into-the-pooler assumption and the touched-expert counts are marked per row (`role_source`, `floor_note`, shape-total detail).
- `why_lost`, `needed`, `how_to_cut`: empty by design (agents fill them).

Sorted by time to gain vs the ACHIEVABLE floor (MEASURED stream arm dev/research/timing_table/measured_floors_earlier/tt_stream.json, measured), biggest first. Phase rows are sub-rows of their kernel row (not additive). Free-text columns (why_lost / needed / how_to_cut) are empty by design: agents fill them. All other numbers are copied or computed by build_table.py from the cited files; `*_achievable` floors use the streaming curve (the job-0245 PLACEHOLDER unless `achievable_basis` says MEASURED).

| kind | role | kernel | phase | shape | why own row | µs decode 32 full | µs decode 16 full | µs verify 16 sliding | µs decode 1 full | gain decode 32 full | gain decode 16 full | gain verify 16 sliding | gain decode 1 full | Σ gain nom | Σ gain ach | Σ gain nom score % | ratio med | bind | moved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GROUP | attn | attn_kernel<1, 1, 0> / attn_kernel<8, 0, 3> / attn_kernel<1… |  | (all shapes) |  | 167.10 | 85.31 | 11.04 | 11.01 | 40.75 | 22.13 | 9.18 | 6.74 | 78.80 | 59.04 | 14.40 | 1.96 | bytes |  |
| SHAPE | attn | attn_kernel<1, 1, 0> |  | batch=32 ctx=80000 layer=full load=decode 32 spread=agentic | top-10 by µs to gain | 167.10 |  |  |  | 40.75 |  |  |  | 40.75 | 29.83 | 3.44 | 1.96 | bytes |  |
| SHAPE | attn | attn_kernel<1, 1, 0> |  | batch=16 ctx=80000 layer=full load=decode 16 spread=agentic | top-10 by µs to gain |  | 85.31 |  |  |  | 22.13 |  |  | 22.13 | 15.71 | 3.29 | 1.96 | bytes |  |
| SHAPE | attn | attn_kernel<8, 0, 3> |  | batch=16 ctx=80000 layer=sliding load=verify 16 q_len=8 spr… | excess ratio 5.93 > 2x group median 1.96; top-10 by µs to gain |  |  | 11.04 |  |  |  | 9.18 |  | 9.18 | 8.15 | 3.31 | 1.96 | bytes |  |
| SHAPE | attn | attn_kernel<1, 0, 11> |  | batch=1 ctx=80000 layer=full load=decode 1 | top-10 by µs to gain |  |  |  | 11.01 |  |  |  | 6.74 | 6.74 | 5.35 | 4.37 | 1.96 | bytes |  |
| GROUP | attn | attn_kernel<1, 0, 11> / attn_kernel<1, 1, 0> / attn_kernel<… | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 11> / attn_kernel<1, 1, 0> / attn_kernel<… | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 11> / attn_kernel<1, 1, 0> / attn_kernel<… | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 11> / attn_kernel<1, 1, 0> / attn_kernel<… | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 11> / attn_kernel<1, 1, 0> / attn_kernel<… | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 11> / attn_kernel<1, 1, 0> / attn_kernel<… | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 11> / attn_kernel<1, 1, 0> / attn_kernel<… | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 11> / attn_kernel<1, 1, 0> / attn_kernel<… | atomics_merge | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
