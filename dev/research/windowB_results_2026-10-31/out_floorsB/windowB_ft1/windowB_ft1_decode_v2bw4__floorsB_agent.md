# windowB_ft1_decode_v2bw4__floorsB: agent table (103 rows from 332 numeric rows)

WINDOW B, floors set floorsB = h200/results/floors_b (never mixed with the other set). floors_b: the job's smi log is INVALID as a whole under the P4 rule; only the graphfloor pass was VALID (17 busy samples, 1830, no cap). Inputs: windowB_ft1/decode_board.json

**Which columns are placeholders until window B data exists** (see README "Status of the sample inputs"):
- `floor_achievable_us`: the size-dependent streaming curve of job 0245 (dev/kb/decode_layer.md D-RF-ROOF), NOT the window-B SOL stream arm (the `achievable_basis` column and `_meta.json` say which curve a run used; the sort follows it); its FLOP side equals the nominal one (no measured tensor-rate curve).
- `floor_kind` / `gain_note`: a latency floor exists only from a measured no-op launch file (`latency_floor` in the config); until then rows whose binding floor is < 10 % of their time have kind `none` and their gain is a ceiling ("ceiling, no latency floor").
- `moe_floor_basis`, `touched_experts_*`: the MoE byte floor uses the ACTUAL touched experts when a routing file is configured, else the IMPLIED (SOL-inverted) count; the other one stays in its column.
- `score_*`, `gain_*_score_pct`: score-weighted extra columns (weights and times from the configured judge profile, formula of the task files; tt/score.py).
- `clean_us` where `clean_pass` says nsys: the clean node-trace split of existing window-A/earlier runs; the P1 CUDA-graph event time exists only for stack8d T1 (c7, 69.92 us). Judge-profile samples are NOT clean at all.
- phase rows: MoE c1b phases come from the existing round3z stamps (stamped arm V1s, +2.0/+3.2 us vs the clean arm); sk2 phases are ncu PC-sampling SHARES from the existing s8d_ncu SourceCounters (T1/T8/T16, descriptive only, `n/a (share only)`); attn / moe_fused / boundary / cuBLAS phases and decode stamps do not exist yet (ft_phase, stack9 stamp build).
- role table, the router-GEMM-folded-into-the-pooler assumption and the implied touched-expert counts are marked per row (`role_source`, `floor_note`, shape-total detail).
- `why_lost`, `needed`, `how_to_cut`: empty by design (agents fill them).

Sorted by time to gain vs the ACHIEVABLE floor (MEASURED stream arm h200/results/floors_b/tt_stream.json, measured), biggest first. Phase rows are sub-rows of their kernel row (not additive). Free-text columns (why_lost / needed / how_to_cut) are empty by design: agents fill them. All other numbers are copied or computed by build_table.py from the cited files; `*_achievable` floors use the streaming curve (the job-0245 PLACEHOLDER unless `achievable_basis` says MEASURED).

| kind | role | kernel | phase | shape | why own row | µs decode 32 full | µs decode 32 sliding | µs decode 16 sliding | µs verify 1 sliding | µs decode 1 sliding | gain decode 32 full | gain decode 32 sliding | gain decode 16 sliding | gain verify 1 sliding | gain decode 1 sliding | Σ gain nom | Σ gain ach | Σ gain nom score % | ratio med | bind | moved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GROUP | moe | okc::moe_fused<0> |  | (all shapes) |  | 88.21 | 90.34 | 78.06 | 56.18 | 22.56 | 29.23 | 31.35 | 19.08 | 14.89 | 10.76 | 105.31 | 80.49 | 7.51 | 1.50 | bytes |  |
| SHAPE | moe | okc::moe_fused<0> |  | batch=32 ctx=80000 layer=sliding load=decode 32 spread=agen… | top-10 by µs to gain |  | 90.34 |  |  |  |  | 31.35 |  |  |  | 31.35 | 25.18 | 1.96 | 1.50 | bytes |  |
| SHAPE | moe | okc::moe_fused<0> |  | batch=32 ctx=80000 layer=full load=decode 32 spread=agentic | top-10 by µs to gain | 88.21 |  |  |  |  | 29.23 |  |  |  |  | 29.23 | 23.05 | 0.64 | 1.50 | bytes |  |
| SHAPE | moe | okc::moe_fused<0> |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | top-10 by µs to gain |  |  | 78.06 |  |  |  |  | 19.08 |  |  | 19.08 | 12.90 | 1.51 | 1.50 | bytes |  |
| SHAPE | moe | okc::moe_fused<0> |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | top-10 by µs to gain |  |  |  | 56.18 |  |  |  |  | 14.89 |  | 14.89 | 10.67 | 1.63 | 1.50 | bytes |  |
| SHAPE | moe | okc::moe_fused<0> |  | batch=1 ctx=80000 layer=sliding load=decode 1 | top-10 by µs to gain |  |  |  |  | 22.56 |  |  |  |  | 10.76 | 10.76 | 8.70 | 1.77 | 1.50 | bytes |  |
| GROUP | attn | attn_kernel<1, 1, 0> / attn_kernel<8, 0, 15> / attn_kernel<… |  | (all shapes) |  | 170.42 | 10.05 | 8.05 | 8.21 | 5.09 | 44.12 | 6.81 | 6.43 | 8.10 | 4.98 | 70.45 | 56.49 | 3.60 | 4.98 | bytes | verify 1 sliding,decode 32 sliding,decode 16 sliding,decode 1 sliding |
| SHAPE | attn | attn_kernel<1, 1, 0> |  | batch=32 ctx=80000 layer=full load=decode 32 spread=agentic | top-10 by µs to gain | 170.42 |  |  |  |  | 44.12 |  |  |  |  | 44.12 | 33.08 | 0.96 | 4.98 | bytes |  |
| SHAPE | attn | attn_kernel<8, 0, 15> |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | excess ratio 75.15 > 2x group median 4.98; time-moved flag (rule A 8.21 / rule B 5.02 us (-39%)); top-10 by µs to gain |  |  |  | 8.21 |  |  |  |  | 8.10 |  | 8.10 | 7.66 | 0.89 | 4.98 | bytes | verify 1 sliding |
| SHAPE | attn | attn_kernel<1, 0, 1> |  | batch=32 ctx=80000 layer=sliding load=decode 32 spread=agen… | time-moved flag (rule A 10.05 / rule B 8.64 us (-14%)); top-10 by µs to gain |  | 10.05 |  |  |  |  | 6.81 |  |  |  | 6.81 | 5.66 | 0.43 | 4.98 | bytes | decode 32 sliding |
| SHAPE | attn | attn_kernel<1, 0, 1> |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | time-moved flag (rule A 8.05 / rule B 6.18 us (-23%)); top-10 by µs to gain |  |  | 8.05 |  |  |  |  | 6.43 |  |  | 6.43 | 5.55 | 0.51 | 4.98 | bytes | decode 16 sliding |
| SHAPE | attn | attn_kernel<1, 0, 13> |  | batch=1 ctx=80000 layer=sliding load=decode 1 | excess ratio 46.58 > 2x group median 4.98; time-moved flag (rule A 5.09 / rule B 3.14 us (-38%)); top-10 by µs to gain |  |  |  |  | 5.09 |  |  |  |  | 4.98 | 4.98 | 4.54 | 0.82 | 4.98 | bytes | decode 1 sliding |
| GROUP | glue | _boundary1 / _boundary2 / _route_split |  | (all shapes) |  | 13.31 | 13.34 | 8.91 | 9.65 | 8.66 | 12.66 | 12.69 | 8.58 | 9.48 | 8.64 | 52.05 | 46.44 | 4.21 | 24.35 | bytes,latency | verify 1 sliding,decode 32 sliding,decode 32 full,decode 16 sliding,decode 1 sliding |
| SHAPE | glue | _boundary1 |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | excess ratio 59.57 > 2x group median 24.35; time-moved flag (rule A 4.88 / rule B 2.91 us (-40%)) |  |  |  | 4.88 |  |  |  |  | 4.80 |  | 4.80 | 4.40 | 0.53 | 24.35 | latency | verify 1 sliding |
| SHAPE | glue | _boundary2 |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | excess ratio 58.20 > 2x group median 24.35 |  |  |  | 4.77 |  |  |  |  | 4.69 |  | 4.69 | 4.29 | 0.51 | 24.35 | latency |  |
| SHAPE | glue | _boundary1 |  | batch=32 ctx=80000 layer=sliding load=decode 32 spread=agen… | time-moved flag (rule A 4.82 / rule B 2.85 us (-41%)) |  | 4.82 |  |  |  |  | 4.60 |  |  |  | 4.60 | 4.11 | 0.29 | 24.35 | bytes | decode 32 sliding |
| SHAPE | glue | _boundary1 |  | batch=32 ctx=80000 layer=full load=decode 32 spread=agentic | time-moved flag (rule A 4.80 / rule B 2.90 us (-40%)) | 4.80 |  |  |  |  | 4.58 |  |  |  |  | 4.58 | 4.09 | 0.10 | 24.35 | bytes | decode 32 full |
| SHAPE | glue | _boundary2 |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | time-moved flag (rule A 4.54 / rule B 5.12 us (+13%)) |  |  | 4.54 |  |  |  |  | 4.38 |  |  | 4.38 | 3.91 | 0.35 | 24.35 | bytes | decode 16 sliding |
| SHAPE | glue | _boundary2 |  | batch=32 ctx=80000 layer=full load=decode 32 spread=agentic | time-moved flag (rule A 4.61 / rule B 5.14 us (+11%)) | 4.61 |  |  |  |  | 4.39 |  |  |  |  | 4.39 | 3.90 | 0.10 | 24.35 | bytes | decode 32 full |
| SHAPE | glue | _boundary1 |  | batch=1 ctx=80000 layer=sliding load=decode 1 | excess ratio 423.44 > 2x group median 24.35; time-moved flag (rule A 4.34 / rule B 2.56 us (-41%)) |  |  |  |  | 4.34 |  |  |  |  | 4.33 | 4.33 | 3.86 | 0.71 | 24.35 | latency | decode 1 sliding |
| SHAPE | glue | _boundary2 |  | batch=1 ctx=80000 layer=sliding load=decode 1 | excess ratio 421.88 > 2x group median 24.35; time-moved flag (rule A 4.32 / rule B 5.06 us (+17%)) |  |  |  |  | 4.32 |  |  |  |  | 4.31 | 4.31 | 3.84 | 0.71 | 24.35 | latency | decode 1 sliding |
| SHAPE | glue | _boundary1 |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | time-moved flag (rule A 4.37 / rule B 2.56 us (-41%)) |  |  | 4.37 |  |  |  |  | 4.20 |  |  | 4.20 | 3.74 | 0.33 | 24.35 | bytes | decode 16 sliding |
| GROUP | router | sk2<2,32,1,1,8,1,4> |  | (all shapes) |  | 5.09 | 5.14 |  |  |  | 3.34 | 3.39 |  |  |  | 6.73 | 4.91 | 0.29 | 2.93 | bytes |  |
| GROUP | qkv | sk2<2,32,3,1,4,2,4> / sk2<1,16,3,1,4,2,5> / sk2<1,8,3,1,4,2… |  | (all shapes) |  | 11.23 | 11.49 | 10.05 | 9.92 | 9.70 | 3.37 | 3.62 | 2.18 | 2.06 | 1.83 | 13.06 | 4.53 | 1.00 | 1.28 | bytes |  |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<2,32,2,2,2,2,5> / sk2<1,16,4,1,4,1… |  | (all shapes) |  | 14.08 | 14.16 | 13.26 | 3.86 | 3.41 | 0.10 | 0.18 | 0.00 | 2.11 | 1.66 | 4.05 | 1.95 | 0.52 | 1.01 | bytes | verify 1 sliding,decode 1 sliding,decode 32 sliding,decode 32 full |
| SHAPE | unpooler | sk2<1,8,1,1,8,2,4> |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | excess ratio 2.21 > 2x group median 1.01; time-moved flag (rule A 3.86 / rule B 4.32 us (+12%)) |  |  |  | 3.86 |  |  |  |  | 2.11 |  | 2.11 | 1.20 | 0.23 | 1.01 | bytes | verify 1 sliding |
| SHAPE | unpooler | sk2<1,8,1,1,8,2,4> |  | batch=1 ctx=80000 layer=sliding load=decode 1 | time-moved flag (rule A 3.41 / rule B 3.87 us (+14%)) |  |  |  |  | 3.41 |  |  |  |  | 1.66 | 1.66 | 0.75 | 0.27 | 1.01 | bytes | decode 1 sliding |
| SHAPE | unpooler | sk2<2,32,2,2,2,2,5> |  | batch=32 ctx=80000 layer=sliding load=decode 32 spread=agen… | time-moved flag (rule A 14.16 / rule B 15.86 us (+12%)) |  | 14.16 |  |  |  |  | 0.18 |  |  |  | 0.18 | 0.00 | 0.01 | 1.01 | bytes | decode 32 sliding |
| SHAPE | unpooler | sk2<2,32,2,2,2,2,5> |  | batch=32 ctx=80000 layer=full load=decode 32 spread=agentic | time-moved flag (rule A 14.08 / rule B 15.73 us (+12%)) | 14.08 |  |  |  |  | 0.10 |  |  |  |  | 0.10 | 0.00 | 0.00 | 1.01 | bytes | decode 32 full |
| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,4,2,2,2… |  | (all shapes) |  | 13.46 | 13.49 | 18.69 | 17.70 | 18.85 | 0.00 | 0.00 | 2.96 | 1.97 | 3.12 | 8.05 | 1.33 | 0.96 | 1.13 | bytes | decode 16 sliding,decode 32 sliding,decode 32 full |
| SHAPE | pooler | sk2<1,16,4,1,8,1,5> |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | time-moved flag (rule A 18.69 / rule B 20.98 us (+12%)) |  |  | 18.69 |  |  |  |  | 2.96 |  |  | 2.96 | 0.58 | 0.23 | 1.13 | bytes | decode 16 sliding |
| SHAPE | pooler | sk2<2,32,4,2,2,2,3> |  | batch=32 ctx=80000 layer=sliding load=decode 32 spread=agen… | time-moved flag (rule A 13.49 / rule B 18.08 us (+34%)) |  | 13.49 |  |  |  |  | 0.00 |  |  |  | 0.00 | 0.00 | 0.00 | 1.13 | bytes | decode 32 sliding |
| SHAPE | pooler | sk2<2,32,4,2,2,2,3> |  | batch=32 ctx=80000 layer=full load=decode 32 spread=agentic | time-moved flag (rule A 13.46 / rule B 17.89 us (+33%)) | 13.46 |  |  |  |  | 0.00 |  |  |  |  | 0.00 | 0.00 | 0.00 | 1.13 | bytes | decode 32 full |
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
| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,4,2,2,2… | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,2,2,2,2… | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | qkv | sk2<1,8,3,1,4,2,6> / sk2<1,16,3,1,4,2,5> / sk2<2,32,3,1,4,2… | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 13> / attn_kernel<1, 0, 1> / attn_kernel<… | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<1,16,4,1,4,1,4> / sk2<2,32,2,2,2,2… | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | glue | _boundary1 / _boundary2 / _route_split | compute_alu | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,4,2,2,2… | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,2,2,2,2… | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | qkv | sk2<1,8,3,1,4,2,6> / sk2<1,16,3,1,4,2,5> / sk2<2,32,3,1,4,2… | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 13> / attn_kernel<1, 0, 1> / attn_kernel<… | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<1,16,4,1,4,1,4> / sk2<2,32,2,2,2,2… | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,4,2,2,2… | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,2,2,2,2… | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | qkv | sk2<1,8,3,1,4,2,6> / sk2<1,16,3,1,4,2,5> / sk2<2,32,3,1,4,2… | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 13> / attn_kernel<1, 0, 1> / attn_kernel<… | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<1,16,4,1,4,1,4> / sk2<2,32,2,2,2,2… | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,4,2,2,2… | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,2,2,2,2… | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | qkv | sk2<1,8,3,1,4,2,6> / sk2<1,16,3,1,4,2,5> / sk2<2,32,3,1,4,2… | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 13> / attn_kernel<1, 0, 1> / attn_kernel<… | atomics_merge | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<1,16,4,1,4,1,4> / sk2<2,32,2,2,2,2… | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,4,2,2,2… | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,2,2,2,2… | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | qkv | sk2<1,8,3,1,4,2,6> / sk2<1,16,3,1,4,2,5> / sk2<2,32,3,1,4,2… | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<1,16,4,1,4,1,4> / sk2<2,32,2,2,2,2… | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,4,2,2,2… | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | pdl_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> / sk2<2,32,2,2,2,2… | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<2,32,2,2,2,2,3> | pdl_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,4,2,2,2… | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,8,4,1,8,1,6> | atomics_merge | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,8,4,1,8,1,6> / sk2<1,16,4,1,8,1,5> / sk2<2,32,4,2,2,2… | pdl_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | atomics_merge | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 1> / attn_kernel<1, 1, 0> | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | glue | _boundary1 / _boundary2 / _route_split | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 1> / attn_kernel<1, 1, 0> / attn_kernel<8… | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | glue | _boundary1 / _boundary2 / _route_split | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 1> / attn_kernel<1, 1, 0> / attn_kernel<8… | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | glue | _boundary1 | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | glue | _boundary2 / _boundary1 / _route_split | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | qkv | sk2<1,16,3,1,4,2,5> / sk2<2,32,3,1,4,2,4> | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<1,16,4,1,4,1,5> / sk2<2,32,2,2,2,2,5> | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | qkv | sk2<1,16,3,1,4,2,5> / sk2<2,32,3,1,4,2,4> / sk2<1,8,3,1,4,2… | pdl_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | router | sk2<2,32,1,1,8,1,4> | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | router | sk2<2,32,1,1,8,1,4> | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | router | sk2<2,32,1,1,8,1,4> | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | router | sk2<2,32,1,1,8,1,4> | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | router | sk2<2,32,1,1,8,1,4> | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | router | sk2<2,32,1,1,8,1,4> | pdl_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | router | sk2<2,32,1,1,8,1,4> | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<2,32,2,2,2,2,5> | pdl_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | glue | _boundary1 | pdl_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<2,32,2,2,2,2,3> | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
