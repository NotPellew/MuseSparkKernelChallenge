# windowB_ft1_decode_v2bw4__final: agent table (103 rows from 332 numeric rows)

**LABELS (windowB final tables, post-processed by tools/finalize.py)**

- Routing: the floor columns use the ACTUAL routing of ONE input (the judge case seed); the IMPLIED routing is the SOL check. Gate 1 (floor sum vs the reference bound, 1 %) is evaluated on the IMPLIED basis (5/5 PASS); on the ACTUAL basis gate 1 reads `n/a by construction (actual != SOL basis)`. `_shape_totals.csv` has actual and implied floor sums and actual - implied per shape.
- `p4_status` (CSV column before the free-text columns; md: look up the source path in the list below): P4 clock-validity status of the pass behind each number; `VALID` / `INVALID` come from the frozen tools/p4_validity.py on the pass's own nvidia-smi log; `P4 not evaluable` = no log, or a format the frozen tool cannot read. Never read `P4 not evaluable` as VALID.
- Pass status behind this table:
  - VALID (h200/results/ft1/decode/p2/clk_nsys_board.csv: 28 busy samples; SM 1830 MHz constant, mem 3201 MHz constant, no slowdown bits)
  - VALID (h200/results/ft1/decode/p3/clk_ncu_node.csv: 1616 busy samples; SM 1830 MHz constant, mem 3201 MHz constant, no slowdown bits); ncu pass: its clock log never gates (ncu numbers are not time)

FINAL FLOOR SET (one set; KernelLab 31r ruling 2). (1) `tt_stream` = the job-0245 curve (dev/research/timing_table/measured_floors_earlier/tt_stream.json): MEASURED bw_probe read curve, cold L2, CUDA-graph replay net of the empty-graph replay; window B's own bw pass (h200/results/floors_b/bw_probe.json) is not used: P4 INSUFFICIENT in its step-stamp window (0 busy samples of the 10 required). (2) `tt_noop` = h200/results/floors_b/tt_noop.json = 0.476 us: window B's graphfloor pass (micro_graph_floor.py, smallest over modes 0/1/2), P4 VALID per pass (window = the step-log stamps of h200/results/windowB_2026-10-31/joblog_0735-nw-t3-floors-b.txt; 17 busy samples, SM 1830 MHz constant, mem 3201 MHz constant, 0 slowdown-bit samples). (3) window B's gemm pass (h200/results/floors_b/gemm_rate.json): P4 INSUFFICIENT (8 < 10 busy samples, frozen tool); the samples present are clock-perturbed (SM 1440-1830 MHz, SW power cap in 3/8 busy samples), so it could not count even with more samples; unused: NOT used by any table. ROUTING BASIS (KernelLab 31r ruling 1): the byte floors of the MoE kernels in this table use the ACTUAL routing of ONE input (the judge case seed; FT-1 P1 `routing`); the IMPLIED routing (touched-expert count inverted from the judge's speed_of_light_ns) is the SOL check. Gate 1 (floor sum = reference bound within 1 %) is evaluated on the IMPLIED basis; on the ACTUAL basis gate 1 is 'n/a by construction (actual != SOL basis)'. `_shape_totals.csv` carries both floor sums and actual - implied per shape. Inputs: windowB_ft1/decode_board.json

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

| kind | role | kernel | phase | shape | why own row | µs decode 32 full | µs decode 32 sliding | µs decode 16 sliding | µs verify 1 sliding | µs decode 1 sliding | gain decode 32 full | gain decode 32 sliding | gain decode 16 sliding | gain verify 1 sliding | gain decode 1 sliding | Σ gain nom | Σ gain ach | Σ gain nom score % | ratio med | bind | moved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GROUP | moe | okc::moe_fused<0> |  | (all shapes) |  | 88.21 | 90.34 | 78.06 | 56.18 | 22.56 | 29.23 | 31.35 | 19.08 | 14.89 | 10.76 | 105.31 | 79.82 | 7.51 | 1.50 | bytes |  |
| SHAPE | moe | okc::moe_fused<0> |  | batch=32 ctx=80000 layer=sliding load=decode 32 spread=agen… | top-10 by µs to gain |  | 90.34 |  |  |  |  | 31.35 |  |  |  | 31.35 | 25.19 | 1.96 | 1.50 | bytes |  |
| SHAPE | moe | okc::moe_fused<0> |  | batch=32 ctx=80000 layer=full load=decode 32 spread=agentic | top-10 by µs to gain | 88.21 |  |  |  |  | 29.23 |  |  |  |  | 29.23 | 23.06 | 0.64 | 1.50 | bytes |  |
| SHAPE | moe | okc::moe_fused<0> |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | top-10 by µs to gain |  |  | 78.06 |  |  |  |  | 19.08 |  |  | 19.08 | 12.92 | 1.51 | 1.50 | bytes |  |
| SHAPE | moe | okc::moe_fused<0> |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | top-10 by µs to gain |  |  |  | 56.18 |  |  |  |  | 14.89 |  | 14.89 | 10.01 | 1.63 | 1.50 | bytes |  |
| SHAPE | moe | okc::moe_fused<0> |  | batch=1 ctx=80000 layer=sliding load=decode 1 | top-10 by µs to gain |  |  |  |  | 22.56 |  |  |  |  | 10.76 | 10.76 | 8.63 | 1.77 | 1.50 | bytes |  |
| GROUP | attn | attn_kernel<1, 1, 0> / attn_kernel<8, 0, 15> / attn_kernel<… |  | (all shapes) |  | 170.42 | 10.05 | 8.05 | 8.21 | 5.09 | 44.12 | 6.81 | 6.43 | 8.10 | 4.98 | 70.45 | 56.23 | 3.60 | 4.98 | bytes | verify 1 sliding,decode 32 sliding,decode 16 sliding,decode 1 sliding |
| SHAPE | attn | attn_kernel<1, 1, 0> |  | batch=32 ctx=80000 layer=full load=decode 32 spread=agentic | top-10 by µs to gain | 170.42 |  |  |  |  | 44.12 |  |  |  |  | 44.12 | 33.21 | 0.96 | 4.98 | bytes |  |
| SHAPE | attn | attn_kernel<8, 0, 15> |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | excess ratio 75.15 > 2x group median 4.98; time-moved flag (rule A 8.21 / rule B 5.02 us (-39%)); top-10 by µs to gain |  |  |  | 8.21 |  |  |  |  | 8.10 |  | 8.10 | 7.54 | 0.89 | 4.98 | bytes | verify 1 sliding |
| SHAPE | attn | attn_kernel<1, 0, 1> |  | batch=32 ctx=80000 layer=sliding load=decode 32 spread=agen… | time-moved flag (rule A 10.05 / rule B 8.64 us (-14%)); top-10 by µs to gain |  | 10.05 |  |  |  |  | 6.81 |  |  |  | 6.81 | 5.59 | 0.43 | 4.98 | bytes | decode 32 sliding |
| SHAPE | attn | attn_kernel<1, 0, 1> |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | time-moved flag (rule A 8.05 / rule B 6.18 us (-23%)); top-10 by µs to gain |  |  | 8.05 |  |  |  |  | 6.43 |  |  | 6.43 | 5.46 | 0.51 | 4.98 | bytes | decode 16 sliding |
| SHAPE | attn | attn_kernel<1, 0, 13> |  | batch=1 ctx=80000 layer=sliding load=decode 1 | excess ratio 46.58 > 2x group median 4.98; time-moved flag (rule A 5.09 / rule B 3.14 us (-38%)); top-10 by µs to gain |  |  |  |  | 5.09 |  |  |  |  | 4.98 | 4.98 | 4.42 | 0.82 | 4.98 | bytes | decode 1 sliding |
| GROUP | glue | _boundary1 / _boundary2 / _route_split |  | (all shapes) |  | 13.31 | 13.34 | 8.91 | 9.65 | 8.66 | 12.66 | 12.69 | 8.58 | 9.48 | 8.64 | 52.05 | 45.12 | 4.21 | 24.35 | bytes,latency | verify 1 sliding,decode 32 sliding,decode 32 full,decode 1 sliding,decode 16 sliding |
| SHAPE | glue | _boundary1 |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | excess ratio 59.57 > 2x group median 24.35; time-moved flag (rule A 4.88 / rule B 2.91 us (-40%)) |  |  |  | 4.88 |  |  |  |  | 4.80 |  | 4.80 | 4.36 | 0.53 | 24.35 | bytes | verify 1 sliding |
| SHAPE | glue | _boundary2 |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | excess ratio 58.20 > 2x group median 24.35 |  |  |  | 4.77 |  |  |  |  | 4.69 |  | 4.69 | 4.25 | 0.51 | 24.35 | bytes |  |
| SHAPE | glue | _boundary1 |  | batch=32 ctx=80000 layer=sliding load=decode 32 spread=agen… | time-moved flag (rule A 4.82 / rule B 2.85 us (-41%)) |  | 4.82 |  |  |  |  | 4.60 |  |  |  | 4.60 | 3.95 | 0.29 | 24.35 | bytes | decode 32 sliding |
| SHAPE | glue | _boundary1 |  | batch=32 ctx=80000 layer=full load=decode 32 spread=agentic | time-moved flag (rule A 4.80 / rule B 2.90 us (-40%)) | 4.80 |  |  |  |  | 4.58 |  |  |  |  | 4.58 | 3.93 | 0.10 | 24.35 | bytes | decode 32 full |
| SHAPE | glue | _boundary1 |  | batch=1 ctx=80000 layer=sliding load=decode 1 | excess ratio 423.44 > 2x group median 24.35; time-moved flag (rule A 4.34 / rule B 2.56 us (-41%)) |  |  |  |  | 4.34 |  |  |  |  | 4.33 | 4.33 | 3.86 | 0.71 | 24.35 | latency | decode 1 sliding |
| SHAPE | glue | _boundary2 |  | batch=1 ctx=80000 layer=sliding load=decode 1 | excess ratio 421.88 > 2x group median 24.35; time-moved flag (rule A 4.32 / rule B 5.06 us (+17%)) |  |  |  |  | 4.32 |  |  |  |  | 4.31 | 4.31 | 3.84 | 0.71 | 24.35 | latency | decode 1 sliding |
| SHAPE | glue | _boundary2 |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | time-moved flag (rule A 4.54 / rule B 5.12 us (+13%)) |  |  | 4.54 |  |  |  |  | 4.38 |  |  | 4.38 | 3.77 | 0.35 | 24.35 | bytes | decode 16 sliding |
| SHAPE | glue | _boundary2 |  | batch=32 ctx=80000 layer=full load=decode 32 spread=agentic | time-moved flag (rule A 4.61 / rule B 5.14 us (+11%)) | 4.61 |  |  |  |  | 4.39 |  |  |  |  | 4.39 | 3.74 | 0.10 | 24.35 | bytes | decode 32 full |
| SHAPE | glue | _boundary1 |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | time-moved flag (rule A 4.37 / rule B 2.56 us (-41%)) |  |  | 4.37 |  |  |  |  | 4.20 |  |  | 4.20 | 3.60 | 0.33 | 24.35 | bytes | decode 16 sliding |
| GROUP | router | sk2<2,32,1,1,8,1,4> |  | (all shapes) |  | 5.09 | 5.14 |  |  |  | 3.34 | 3.39 |  |  |  | 6.73 | 4.72 | 0.29 | 2.93 | bytes |  |
| GROUP | qkv | sk2<2,32,3,1,4,2,4> / sk2<1,16,3,1,4,2,5> / sk2<1,8,3,1,4,2… |  | (all shapes) |  | 11.23 | 11.49 | 10.05 | 9.92 | 9.70 | 3.37 | 3.62 | 2.18 | 2.06 | 1.83 | 13.06 | 4.15 | 1.00 | 1.28 | bytes |  |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<2,32,4,2,2,2,3> / sk2<1,16,4,1,4,1… |  | (all shapes) |  | 13.46 | 13.49 | 13.26 | 3.86 | 3.41 | 0.00 | 0.00 | 0.00 | 2.11 | 1.66 | 3.77 | 1.76 | 0.50 | 0.96 | bytes | verify 1 sliding,decode 1 sliding,decode 32 sliding,decode 32 full |
| SHAPE | unpooler | sk2<1,8,1,1,8,2,4> |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | excess ratio 2.21 > 2x group median 0.96; time-moved flag (rule A 3.86 / rule B 4.32 us (+12%)) |  |  |  | 3.86 |  |  |  |  | 2.11 |  | 2.11 | 1.10 | 0.23 | 0.96 | bytes | verify 1 sliding |
| SHAPE | unpooler | sk2<1,8,1,1,8,2,4> |  | batch=1 ctx=80000 layer=sliding load=decode 1 | excess ratio 1.95 > 2x group median 0.96; time-moved flag (rule A 3.41 / rule B 3.87 us (+14%)) |  |  |  |  | 3.41 |  |  |  |  | 1.66 | 1.66 | 0.66 | 0.27 | 0.96 | bytes | decode 1 sliding |
| SHAPE | unpooler | sk2<2,32,4,2,2,2,3> |  | batch=32 ctx=80000 layer=sliding load=decode 32 spread=agen… | time-moved flag (rule A 13.49 / rule B 18.08 us (+34%)) |  | 13.49 |  |  |  |  | 0.00 |  |  |  | 0.00 | 0.00 | 0.00 | 0.96 | bytes | decode 32 sliding |
| SHAPE | unpooler | sk2<2,32,4,2,2,2,3> |  | batch=32 ctx=80000 layer=full load=decode 32 spread=agentic | time-moved flag (rule A 13.46 / rule B 17.89 us (+33%)) | 13.46 |  |  |  |  | 0.00 |  |  |  |  | 0.00 | 0.00 | 0.00 | 0.96 | bytes | decode 32 full |
| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2… |  | (all shapes) |  | 14.08 | 14.16 | 18.69 | 17.70 | 18.85 | 0.10 | 0.18 | 2.96 | 1.97 | 3.12 | 8.33 | 1.15 | 0.98 | 1.13 | bytes | decode 16 sliding,decode 32 sliding,decode 32 full |
| SHAPE | pooler | sk2<1,16,4,1,8,1,5> |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | time-moved flag (rule A 18.69 / rule B 20.98 us (+12%)) |  |  | 18.69 |  |  |  |  | 2.96 |  |  | 2.96 | 0.50 | 0.23 | 1.13 | bytes | decode 16 sliding |
| SHAPE | pooler | sk2<2,32,2,2,2,2,5> |  | batch=32 ctx=80000 layer=sliding load=decode 32 spread=agen… | time-moved flag (rule A 14.16 / rule B 15.86 us (+12%)) |  | 14.16 |  |  |  |  | 0.18 |  |  |  | 0.18 | 0.00 | 0.01 | 1.13 | bytes | decode 32 sliding |
| SHAPE | pooler | sk2<2,32,2,2,2,2,5> |  | batch=32 ctx=80000 layer=full load=decode 32 spread=agentic | time-moved flag (rule A 14.08 / rule B 15.73 us (+12%)) | 14.08 |  |  |  |  | 0.10 |  |  |  |  | 0.10 | 0.00 | 0.00 | 1.13 | bytes | decode 32 full |
| GROUP | o | sk2<2,32,2,2,2,2,3> / sk2<1,16,4,1,4,1,4> / sk2<1,8,4,1,4,1… |  | (all shapes) |  | 4.03 | 4.54 | 3.94 | 3.87 | 3.92 | 0.54 | 1.05 | 0.44 | 0.38 | 0.42 | 2.83 | 0.00 | 0.22 | 1.13 | bytes | decode 32 sliding,decode 32 full,decode 16 sliding,decode 1 sliding,verify 1 sliding |
| SHAPE | o | sk2<2,32,2,2,2,2,3> |  | batch=32 ctx=80000 layer=sliding load=decode 32 spread=agen… | time-moved flag (rule A 4.54 / rule B 6.21 us (+37%)) |  | 4.54 |  |  |  |  | 1.05 |  |  |  | 1.05 | 0.00 | 0.07 | 1.13 | bytes | decode 32 sliding |
| SHAPE | o | sk2<2,32,2,2,2,2,3> |  | batch=32 ctx=80000 layer=full load=decode 32 spread=agentic | time-moved flag (rule A 4.03 / rule B 6.27 us (+56%)) | 4.03 |  |  |  |  | 0.54 |  |  |  |  | 0.54 | 0.00 | 0.01 | 1.13 | bytes | decode 32 full |
| SHAPE | o | sk2<1,16,4,1,4,1,4> |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | time-moved flag (rule A 3.94 / rule B 5.82 us (+48%)) |  |  | 3.94 |  |  |  |  | 0.44 |  |  | 0.44 | 0.00 | 0.03 | 1.13 | bytes | decode 16 sliding |
| SHAPE | o | sk2<1,8,4,1,4,1,4> |  | batch=1 ctx=80000 layer=sliding load=decode 1 | time-moved flag (rule A 3.92 / rule B 5.81 us (+48%)) |  |  |  |  | 3.92 |  |  |  |  | 0.42 | 0.42 | 0.00 | 0.07 | 1.13 | bytes | decode 1 sliding |
| SHAPE | o | sk2<1,8,4,1,4,1,4> |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | time-moved flag (rule A 3.87 / rule B 7.22 us (+86%)) |  |  |  | 3.87 |  |  |  |  | 0.38 |  | 0.38 | 0.00 | 0.04 | 1.13 | bytes | verify 1 sliding |
| GROUP | qkv | sk2<1,8,3,1,4,2,6> / sk2<1,16,3,1,4,2,5> / sk2<2,32,3,1,4,2… | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 13> / attn_kernel<1, 0, 1> / attn_kernel<… | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<1,16,4,1,4,1,4> / sk2<2,32,2,2,2,2… | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | glue | _boundary1 / _boundary2 / _route_split | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2… | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2… | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | qkv | sk2<1,8,3,1,4,2,6> / sk2<1,16,3,1,4,2,5> / sk2<2,32,3,1,4,2… | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 13> / attn_kernel<1, 0, 1> / attn_kernel<… | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<1,16,4,1,4,1,4> / sk2<2,32,2,2,2,2… | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | glue | _boundary1 / _boundary2 / _route_split | compute_alu | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2… | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2… | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | qkv | sk2<1,8,3,1,4,2,6> / sk2<1,16,3,1,4,2,5> / sk2<2,32,3,1,4,2… | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 13> / attn_kernel<1, 0, 1> / attn_kernel<… | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<1,16,4,1,4,1,4> / sk2<2,32,2,2,2,2… | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2… | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2… | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | qkv | sk2<1,8,3,1,4,2,6> / sk2<1,16,3,1,4,2,5> / sk2<2,32,3,1,4,2… | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 13> / attn_kernel<1, 0, 1> / attn_kernel<… | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<1,16,4,1,4,1,4> / sk2<2,32,2,2,2,2… | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2… | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2… | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | qkv | sk2<1,8,3,1,4,2,6> / sk2<1,16,3,1,4,2,5> / sk2<2,32,3,1,4,2… | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 13> / attn_kernel<1, 0, 1> / attn_kernel<… | atomics_merge | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<1,16,4,1,4,1,4> / sk2<2,32,2,2,2,2… | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2… | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2… | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | qkv | sk2<1,8,3,1,4,2,6> / sk2<1,16,3,1,4,2,5> / sk2<2,32,3,1,4,2… | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<1,16,4,1,4,1,4> / sk2<2,32,2,2,2,2… | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2… | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | pdl_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2… | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<2,32,2,2,2,2,3> | pdl_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2… | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,8,4,1,8,1,6> | atomics_merge | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2… | pdl_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | atomics_merge | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 1> / attn_kernel<1, 1, 0> | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | glue | _boundary1 / _boundary2 / _route_split | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 1> / attn_kernel<1, 1, 0> / attn_kernel<8… | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | glue | _boundary1 / _boundary2 / _route_split | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 1> / attn_kernel<1, 1, 0> / attn_kernel<8… | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | glue | _boundary1 | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | glue | _boundary2 / _boundary1 / _route_split | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | qkv | sk2<1,16,3,1,4,2,5> / sk2<2,32,3,1,4,2,4> | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2,3> | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | qkv | sk2<1,16,3,1,4,2,5> / sk2<2,32,3,1,4,2,4> / sk2<1,8,3,1,4,2… | pdl_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | router | sk2<2,32,1,1,8,1,4> | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | router | sk2<2,32,1,1,8,1,4> | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | router | sk2<2,32,1,1,8,1,4> | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | router | sk2<2,32,1,1,8,1,4> | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | router | sk2<2,32,1,1,8,1,4> | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | router | sk2<2,32,1,1,8,1,4> | pdl_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | router | sk2<2,32,1,1,8,1,4> | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<2,32,4,2,2,2,3> | pdl_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | glue | _boundary1 | pdl_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<2,32,2,2,2,2,3> | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
