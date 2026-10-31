# windowB_ft1_decode_stack10__final: agent table (113 rows from 360 numeric rows)

**LABELS (windowB final tables, post-processed by tools/finalize.py)**

- Routing: the floor columns use the ACTUAL routing of ONE input (the judge case seed); the IMPLIED routing is the SOL check. Gate 1 (floor sum vs the reference bound, 1 %) is evaluated on the IMPLIED basis (5/5 PASS); on the ACTUAL basis gate 1 reads `n/a by construction (actual != SOL basis)`. `_shape_totals.csv` has actual and implied floor sums and actual - implied per shape.
- Stamp residual rows (`op_type` residual, 14): `kernel_clean_us` of the stamp entries = the **P2 nsys node** duration of the cand side (unstamped arm; FT-1 P1 has whole-graph times only, no per-kernel time; the FT-1 GATE_NSYS agreement (24/24 within 3 %) holds at whole-graph level, not per kernel). The residual = P2 nsys node - (PDL wait + work) of the stamped window compares two passes: descriptive, cross-pass (includes stamp overhead and A/A noise up to 1.7 %). It is not an unexplained or reclaimable time.
- `p4_status` (CSV column before the free-text columns; md: look up the source path in the list below): P4 clock-validity status of the pass behind each number; `VALID` / `INVALID` come from the frozen tools/p4_validity.py on the pass's own nvidia-smi log; `P4 not evaluable` = no log, or a format the frozen tool cannot read. Never read `P4 not evaluable` as VALID.
- Pass status behind this table:
  - VALID (h200/results/ft1/decode/p1/clk_stamps_s10.csv: 90 busy samples; SM 1830 MHz constant, mem 3201 MHz constant, no slowdown bits)
  - VALID (h200/results/ft1/decode/p2/clk_nsys_cand.csv: 27 busy samples; SM 1830 MHz constant, mem 3201 MHz constant, no slowdown bits)
  - VALID (h200/results/ft1/decode/p3/clk_ncu_node.csv: 1616 busy samples; SM 1830 MHz constant, mem 3201 MHz constant, no slowdown bits); ncu pass: its clock log never gates (ncu numbers are not time)

FINAL FLOOR SET (one set; KernelLab 31r ruling 2). (1) `tt_stream` = the job-0245 curve (dev/research/timing_table/measured_floors_earlier/tt_stream.json): MEASURED bw_probe read curve, cold L2, CUDA-graph replay net of the empty-graph replay; window B's own bw pass (h200/results/floors_b/bw_probe.json) is not used: P4 INSUFFICIENT in its step-stamp window (0 busy samples of the 10 required). (2) `tt_noop` = h200/results/floors_b/tt_noop.json = 0.476 us: window B's graphfloor pass (micro_graph_floor.py, smallest over modes 0/1/2), P4 VALID per pass (window = the step-log stamps of h200/results/windowB_2026-10-31/joblog_0735-nw-t3-floors-b.txt; 17 busy samples, SM 1830 MHz constant, mem 3201 MHz constant, 0 slowdown-bit samples). (3) window B's gemm pass (h200/results/floors_b/gemm_rate.json): P4 INSUFFICIENT (8 < 10 busy samples, frozen tool); the samples present are clock-perturbed (SM 1440-1830 MHz, SW power cap in 3/8 busy samples), so it could not count even with more samples; unused: NOT used by any table. ROUTING BASIS (KernelLab 31r ruling 1): the byte floors of the MoE kernels in this table use the ACTUAL routing of ONE input (the judge case seed; FT-1 P1 `routing`); the IMPLIED routing (touched-expert count inverted from the judge's speed_of_light_ns) is the SOL check. Gate 1 (floor sum = reference bound within 1 %) is evaluated on the IMPLIED basis; on the ACTUAL basis gate 1 is 'n/a by construction (actual != SOL basis)'. `_shape_totals.csv` carries both floor sums and actual - implied per shape. Inputs: windowB_ft1/decode_stack10.json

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
| GROUP | moe | okc::moe_fused<0> |  | (all shapes) |  | 88.13 | 90.66 | 78.26 | 56.02 | 22.13 | 29.15 | 31.67 | 19.27 | 14.73 | 10.33 | 105.15 | 79.66 | 7.46 | 1.49 | bytes |  |
| SHAPE | moe | okc::moe_fused<0> |  | batch=32 ctx=80000 layer=sliding load=decode 32 spread=agen… | top-10 by µs to gain |  | 90.66 |  |  |  |  | 31.67 |  |  |  | 31.67 | 25.51 | 1.98 | 1.49 | bytes |  |
| SHAPE | moe | okc::moe_fused<0> |  | batch=32 ctx=80000 layer=full load=decode 32 spread=agentic | top-10 by µs to gain | 88.13 |  |  |  |  | 29.15 |  |  |  |  | 29.15 | 22.98 | 0.64 | 1.49 | bytes |  |
| SHAPE | moe | okc::moe_fused<0> |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | top-10 by µs to gain |  |  | 78.26 |  |  |  |  | 19.27 |  |  | 19.27 | 13.11 | 1.53 | 1.49 | bytes |  |
| SHAPE | moe | okc::moe_fused<0> |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | top-10 by µs to gain |  |  |  | 56.02 |  |  |  |  | 14.73 |  | 14.73 | 9.85 | 1.61 | 1.49 | bytes |  |
| SHAPE | moe | okc::moe_fused<0> |  | batch=1 ctx=80000 layer=sliding load=decode 1 | top-10 by µs to gain |  |  |  |  | 22.13 |  |  |  |  | 10.33 | 10.33 | 8.20 | 1.70 | 1.49 | bytes |  |
| GROUP | attn | attn_kernel<1, 1, 0> / attn_kernel<8, 0, 15> / attn_kernel<… |  | (all shapes) |  | 170.32 | 10.13 | 7.84 | 8.06 | 4.99 | 44.03 | 6.89 | 6.22 | 7.95 | 4.88 | 69.98 | 55.76 | 3.56 | 4.85 | bytes | verify 1 sliding,decode 32 sliding,decode 16 sliding,decode 1 sliding |
| SHAPE | attn | attn_kernel<1, 1, 0> |  | batch=32 ctx=80000 layer=full load=decode 32 spread=agentic | top-10 by µs to gain | 170.32 |  |  |  |  | 44.03 |  |  |  |  | 44.03 | 33.12 | 0.96 | 4.85 | bytes |  |
| SHAPE | attn | attn_kernel<8, 0, 15> |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | excess ratio 73.83 > 2x group median 4.85; time-moved flag (rule A 8.06 / rule B 5.38 us (-33%)); top-10 by µs to gain |  |  |  | 8.06 |  |  |  |  | 7.95 |  | 7.95 | 7.40 | 0.87 | 4.85 | bytes | verify 1 sliding |
| SHAPE | attn | attn_kernel<1, 0, 1> |  | batch=32 ctx=80000 layer=sliding load=decode 32 spread=agen… | time-moved flag (rule A 10.13 / rule B 8.34 us (-18%)); top-10 by µs to gain |  | 10.13 |  |  |  |  | 6.89 |  |  |  | 6.89 | 5.67 | 0.43 | 4.85 | bytes | decode 32 sliding |
| SHAPE | attn | attn_kernel<1, 0, 1> |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | time-moved flag (rule A 7.84 / rule B 6.14 us (-22%)); top-10 by µs to gain |  |  | 7.84 |  |  |  |  | 6.22 |  |  | 6.22 | 5.25 | 0.49 | 4.85 | bytes | decode 16 sliding |
| SHAPE | attn | attn_kernel<1, 0, 13> |  | batch=1 ctx=80000 layer=sliding load=decode 1 | excess ratio 45.70 > 2x group median 4.85; time-moved flag (rule A 4.99 / rule B 3.14 us (-37%)) |  |  |  |  | 4.99 |  |  |  |  | 4.88 | 4.88 | 4.33 | 0.80 | 4.85 | bytes | decode 1 sliding |
| GROUP | glue | _boundary2 / _boundary1 / _route_split |  | (all shapes) |  | 13.25 | 13.10 | 8.98 | 4.96 | 4.40 | 12.59 | 12.45 | 8.65 | 4.80 | 4.38 | 42.87 | 36.67 | 2.99 | 21.68 | bytes,latency | decode 1 sliding,decode 32 sliding,decode 32 full,decode 16 sliding |
| SHAPE | glue | _boundary2 |  | batch=1 ctx=80000 layer=sliding load=decode 1 | excess ratio 214.84 > 2x group median 21.68; time-moved flag (rule A 4.40 / rule B 5.15 us (+17%)) |  |  |  |  | 4.40 |  |  |  |  | 4.38 | 4.38 | 3.92 | 0.72 | 21.68 | latency | decode 1 sliding |
| SHAPE | glue | _boundary1 |  | batch=32 ctx=80000 layer=sliding load=decode 32 spread=agen… | time-moved flag (rule A 4.74 / rule B 2.82 us (-41%)) |  | 4.74 |  |  |  |  | 4.52 |  |  |  | 4.52 | 3.87 | 0.28 | 21.68 | bytes | decode 32 sliding |
| SHAPE | glue | _boundary1 |  | batch=32 ctx=80000 layer=full load=decode 32 spread=agentic | time-moved flag (rule A 4.74 / rule B 2.91 us (-39%)) | 4.74 |  |  |  |  | 4.52 |  |  |  |  | 4.52 | 3.87 | 0.10 | 21.68 | bytes | decode 32 full |
| SHAPE | glue | _boundary2 |  | batch=32 ctx=80000 layer=full load=decode 32 spread=agentic | time-moved flag (rule A 4.56 / rule B 5.10 us (+12%)) | 4.56 |  |  |  |  | 4.34 |  |  |  |  | 4.34 | 3.69 | 0.09 | 21.68 | bytes | decode 32 full |
| SHAPE | glue | _boundary2 |  | batch=32 ctx=80000 layer=sliding load=decode 32 spread=agen… | time-moved flag (rule A 4.51 / rule B 5.09 us (+13%)) |  | 4.51 |  |  |  |  | 4.29 |  |  |  | 4.29 | 3.64 | 0.27 | 21.68 | bytes | decode 32 sliding |
| SHAPE | glue | _boundary1 |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | time-moved flag (rule A 4.40 / rule B 2.50 us (-43%)) |  |  | 4.40 |  |  |  |  | 4.24 |  |  | 4.24 | 3.63 | 0.34 | 21.68 | bytes | decode 16 sliding |
| GROUP | moe | okc::moe_fused<0> | work (median wait return -> last CTA end) | (all shapes) |  |  |  |  | 46.85 | 20.99 |  |  |  | 5.56 | 9.20 | 14.76 | 7.75 | 2.12 | 1.46 | bytes |  |
| SHAPE | moe | okc::moe_fused<0> | work (median wait return -> last CTA end) | batch=1 ctx=80000 layer=sliding load=decode 1 | top-10 by µs to gain |  |  |  |  | 20.99 |  |  |  |  | 9.20 | 9.20 | 7.06 | 1.51 | 1.46 | bytes |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<1,16,4,1,4,1,4> | PDL wait (median CTA: entry -> griddepcontrol.wait returned) | (all shapes) |  |  |  | 2.14 | 3.10 | 2.10 |  |  | 2.14 | 3.10 | 2.10 | 7.34 | 7.34 | 0.85 |  | none (ceiling) |  |
| GROUP | moe | okc::moe_fused<0> | PDL wait (median CTA: entry -> griddepcontrol.wait returned) | (all shapes) |  |  |  |  | 2.37 | 2.27 |  |  |  | 2.37 | 2.27 | 4.64 | 4.64 | 0.63 |  | none (ceiling) |  |
| GROUP | pooler | sk2<1,16,4,1,8,1,5> | PDL wait (median CTA: entry -> griddepcontrol.wait returned) | (all shapes) |  |  |  | 2.03 | 1.25 | 1.22 |  |  | 2.03 | 1.25 | 1.22 | 4.50 | 4.50 | 0.50 |  | none (ceiling) |  |
| GROUP | qkv | sk2<2,32,3,1,4,2,4> / sk2<1,16,3,1,4,2,5> / sk2<1,8,3,1,4,2… |  | (all shapes) |  | 11.36 | 11.31 | 10.26 | 9.94 | 9.82 | 3.50 | 3.45 | 2.39 | 2.07 | 1.96 | 13.37 | 4.46 | 1.03 | 1.30 | bytes |  |
| GROUP | router | sk2<2,32,1,1,8,1,4> |  | (all shapes) |  | 4.91 | 4.90 |  |  |  | 3.16 | 3.15 |  |  |  | 6.31 | 4.31 | 0.27 | 2.81 | bytes |  |
| GROUP | unpooler | sk2<1,16,4,1,4,1,5> / sk2<1,8,1,1,8,2,4> | PDL wait (median CTA: entry -> griddepcontrol.wait returned) | (all shapes) |  |  |  | 1.14 | 0.96 | 0.96 |  |  | 1.14 | 0.96 | 0.96 | 3.06 | 3.06 | 0.35 |  | none (ceiling) |  |
| GROUP | qkv | sk2<1,8,3,1,4,2,6> / sk2<1,16,3,1,4,2,5> | PDL wait (median CTA: entry -> griddepcontrol.wait returned) | (all shapes) |  |  |  | 0.90 | 0.90 | 0.90 |  |  | 0.90 | 0.90 | 0.90 | 2.69 | 2.69 | 0.32 |  | none (ceiling) |  |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<2,32,4,2,2,2,3> / sk2<1,16,4,1,4,1… |  | (all shapes) |  | 13.62 | 13.68 | 13.57 | 3.58 | 3.92 | 0.00 | 0.00 | 0.00 | 1.84 | 2.17 | 4.01 | 2.00 | 0.56 | 0.98 | bytes | verify 1 sliding,decode 32 sliding,decode 32 full |
| SHAPE | unpooler | sk2<1,8,1,1,8,2,4> |  | batch=1 ctx=80000 layer=sliding load=decode 1 | excess ratio 2.24 > 2x group median 0.98 |  |  |  |  | 3.92 |  |  |  |  | 2.17 | 2.17 | 1.17 | 0.36 | 0.98 | bytes |  |
| SHAPE | unpooler | sk2<1,8,1,1,8,2,4> |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | excess ratio 2.05 > 2x group median 0.98; time-moved flag (rule A 3.58 / rule B 4.40 us (+23%)) |  |  |  | 3.58 |  |  |  |  | 1.84 |  | 1.84 | 0.83 | 0.20 | 0.98 | bytes | verify 1 sliding |
| SHAPE | unpooler | sk2<2,32,4,2,2,2,3> |  | batch=32 ctx=80000 layer=sliding load=decode 32 spread=agen… | time-moved flag (rule A 13.68 / rule B 17.84 us (+30%)) |  | 13.68 |  |  |  |  | 0.00 |  |  |  | 0.00 | 0.00 | 0.00 | 0.98 | bytes | decode 32 sliding |
| SHAPE | unpooler | sk2<2,32,4,2,2,2,3> |  | batch=32 ctx=80000 layer=full load=decode 32 spread=agentic | time-moved flag (rule A 13.62 / rule B 17.73 us (+30%)) | 13.62 |  |  |  |  | 0.00 |  |  |  |  | 0.00 | 0.00 | 0.00 | 0.98 | bytes | decode 32 full |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<2,32,2,2,2,2,3> / sk2<1,16,4,1,4,1… |  | (all shapes) |  | 4.19 | 4.74 | 4.03 | 5.28 | 5.23 | 0.70 | 1.24 | 0.54 | 1.78 | 1.74 | 6.00 | 0.98 | 0.62 | 1.35 | bytes | verify 1 sliding,decode 1 sliding,decode 32 sliding,decode 32 full,decode 16 sliding |
| SHAPE | o | sk2<1,8,4,1,4,1,4> |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | time-moved flag (rule A 5.28 / rule B 6.90 us (+31%)) |  |  |  | 5.28 |  |  |  |  | 1.78 |  | 1.78 | 0.51 | 0.20 | 1.35 | bytes | verify 1 sliding |
| SHAPE | o | sk2<1,8,4,1,4,1,4> |  | batch=1 ctx=80000 layer=sliding load=decode 1 | time-moved flag (rule A 5.23 / rule B 6.29 us (+20%)) |  |  |  |  | 5.23 |  |  |  |  | 1.74 | 1.74 | 0.47 | 0.29 | 1.35 | bytes | decode 1 sliding |
| SHAPE | o | sk2<2,32,2,2,2,2,3> |  | batch=32 ctx=80000 layer=sliding load=decode 32 spread=agen… | time-moved flag (rule A 4.74 / rule B 6.46 us (+36%)) |  | 4.74 |  |  |  |  | 1.24 |  |  |  | 1.24 | 0.00 | 0.08 | 1.35 | bytes | decode 32 sliding |
| SHAPE | o | sk2<2,32,2,2,2,2,3> |  | batch=32 ctx=80000 layer=full load=decode 32 spread=agentic | time-moved flag (rule A 4.19 / rule B 6.50 us (+55%)) | 4.19 |  |  |  |  | 0.70 |  |  |  |  | 0.70 | 0.00 | 0.02 | 1.35 | bytes | decode 32 full |
| SHAPE | o | sk2<1,16,4,1,4,1,4> |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | time-moved flag (rule A 4.03 / rule B 5.95 us (+48%)) |  |  | 4.03 |  |  |  |  | 0.54 |  |  | 0.54 | 0.00 | 0.04 | 1.35 | bytes | decode 16 sliding |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> | work (median wait return -> last CTA end) | (all shapes) |  |  |  | 12.54 | 2.82 | 2.56 |  |  | 0.00 | 1.07 | 0.81 | 1.88 | 0.06 | 0.25 | 1.46 | bytes |  |
| GROUP | pooler | sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2,5> |  | (all shapes) |  | 14.43 | 14.42 | 18.13 | 17.34 | 17.01 | 0.45 | 0.43 | 2.40 | 1.62 | 1.28 | 6.18 | 0.00 | 0.61 | 1.08 | bytes | decode 16 sliding |
| GROUP | pooler | sk2<1,16,4,1,8,1,5> | work (median wait return -> last CTA end) | (all shapes) |  |  |  | 17.66 | 16.38 | 16.38 |  |  | 1.94 | 0.66 | 0.66 | 3.25 | 0.00 | 0.33 | 1.04 | bytes |  |
| GROUP | qkv | sk2<1,16,3,1,4,2,5> / sk2<1,8,3,1,4,2,6> | work (median wait return -> last CTA end) | (all shapes) |  |  |  | 8.45 | 8.19 | 8.19 |  |  | 0.58 | 0.33 | 0.33 | 1.24 | 0.00 | 0.14 | 1.04 | bytes |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<1,16,4,1,4,1,4> | work (median wait return -> last CTA end) | (all shapes) |  |  |  | 3.07 | 4.61 | 4.61 |  |  | 0.00 | 1.11 | 1.11 | 2.23 | 0.00 | 0.30 | 1.32 | bytes |  |
| SHAPE | pooler | sk2<1,16,4,1,8,1,5> |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | time-moved flag (rule A 18.13 / rule B 20.53 us (+13%)) |  |  | 18.13 |  |  |  |  | 2.40 |  |  | 2.40 | 0.00 | 0.19 | 1.08 | bytes | decode 16 sliding |
| GROUP | moe |  | residual | (all shapes) |  |  |  |  | 7.14 | -1.04 |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o |  | residual | (all shapes) |  |  |  | 1.50 | 0.54 | 1.17 |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler |  | residual | (all shapes) |  |  |  | 1.23 | 0.90 | 1.25 |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler |  | residual | (all shapes) |  |  |  | 1.06 | 1.09 | 0.94 |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | qkv |  | residual | (all shapes) |  |  |  | 0.91 | 0.85 | 0.74 |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | qkv | sk2<1,8,3,1,4,2,6> / sk2<1,16,3,1,4,2,5> / sk2<2,32,3,1,4,2… | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 13> / attn_kernel<1, 0, 1> / attn_kernel<… | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<1,16,4,1,4,1,4> / sk2<2,32,2,2,2,2… | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2,5> | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2… | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | glue | _boundary2 / _boundary1 / _route_split | compute_alu | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | qkv | sk2<1,8,3,1,4,2,6> / sk2<1,16,3,1,4,2,5> / sk2<2,32,3,1,4,2… | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 13> / attn_kernel<1, 0, 1> / attn_kernel<… | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<1,16,4,1,4,1,4> / sk2<2,32,2,2,2,2… | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2,5> | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2… | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | glue | _boundary2 / _boundary1 / _route_split | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | qkv | sk2<1,8,3,1,4,2,6> / sk2<1,16,3,1,4,2,5> / sk2<2,32,3,1,4,2… | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 13> / attn_kernel<1, 0, 1> / attn_kernel<… | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<1,16,4,1,4,1,4> / sk2<2,32,2,2,2,2… | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2,5> | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2… | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | qkv | sk2<1,8,3,1,4,2,6> / sk2<1,16,3,1,4,2,5> / sk2<2,32,3,1,4,2… | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 13> / attn_kernel<1, 0, 1> / attn_kernel<… | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<1,16,4,1,4,1,4> / sk2<2,32,2,2,2,2… | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2,5> | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2… | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | qkv | sk2<1,8,3,1,4,2,6> / sk2<1,16,3,1,4,2,5> / sk2<2,32,3,1,4,2… | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 13> / attn_kernel<1, 0, 1> / attn_kernel<… | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<1,16,4,1,4,1,4> / sk2<2,32,2,2,2,2… | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2,5> | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2… | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | qkv | sk2<1,8,3,1,4,2,6> / sk2<1,16,3,1,4,2,5> / sk2<2,32,3,1,4,2… | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 13> / attn_kernel<1, 0, 1> | atomics_merge | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<1,16,4,1,4,1,4> / sk2<2,32,2,2,2,2… | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2,5> | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2… | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,16,4,1,8,1,5> | atomics_merge | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> | pdl_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<2,32,2,2,2,2,3> | pdl_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,16,4,1,8,1,5> | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,16,4,1,8,1,5> / sk2<2,32,2,2,2,2,5> | pdl_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 1> / attn_kernel<1, 1, 0> | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | glue | _boundary1 / _boundary2 / _route_split | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | glue | _boundary1 / _route_split / _boundary2 | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | glue | _boundary2 / _boundary1 / _route_split | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | glue | _boundary2 / _route_split | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | qkv | sk2<1,16,3,1,4,2,5> / sk2<2,32,3,1,4,2,4> | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 1> / attn_kernel<1, 1, 0> / attn_kernel<8… | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<1,16,4,1,4,1,5> / sk2<2,32,4,2,2,2,3> | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | atomics_merge | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | pdl_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | router | sk2<2,32,1,1,8,1,4> | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | router | sk2<2,32,1,1,8,1,4> | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | router | sk2<2,32,1,1,8,1,4> | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | router | sk2<2,32,1,1,8,1,4> | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | router | sk2<2,32,1,1,8,1,4> | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | router | sk2<2,32,1,1,8,1,4> | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | router | sk2<2,32,1,1,8,1,4> | pdl_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | qkv | sk2<2,32,3,1,4,2,4> | pdl_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
