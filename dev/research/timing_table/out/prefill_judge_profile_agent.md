# prefill_judge_profile: agent table (29 rows from 107 numeric rows)

SAMPLE (reader/floor test only): prefill judge profile; cuBLAS GEMM kernels get group rows (one floor for the group). Kernel roles are PLACEHOLDERS until FT-2.

**Which columns are placeholders until window B data exists** (see README "Status of the sample inputs"):
- `floor_achievable_us`: the size-dependent streaming curve of job 0245 (dev/kb/decode_layer.md D-RF-ROOF), NOT the window-B SOL stream arm; its FLOP side equals the nominal one (no measured tensor-rate curve).
- `clean_us` where `clean_pass` says nsys: the clean node-trace split of existing window-A/earlier runs; the P1 CUDA-graph event time exists only for stack8d T1 (c7, 69.92 us). Judge-profile samples are NOT clean at all.
- phase rows: MoE c1b phases come from the existing round3z stamps (stamped arm V1s, +2.0/+3.2 us vs the clean arm); sk2 phases are ncu PC-sampling SHARES from the existing s8d_ncu SourceCounters (T1/T8/T16, descriptive only, `n/a (share only)`); attn / moe_fused / boundary / cuBLAS phases and decode stamps do not exist yet (ft_phase, stack9 stamp build).
- role table, the router-GEMM-folded-into-the-pooler assumption and the implied touched-expert counts are marked per row (`role_source`, `floor_note`, shape-total detail).
- `why_lost`, `needed`, `how_to_cut`: empty by design (agents fill them).

Sorted by time to gain vs the NOMINAL floor (4.8 TB/s, 989 TFLOP/s), biggest first. Phase rows are sub-rows of their kernel row (not additive). Free-text columns (why_lost / needed / how_to_cut) are empty by design: agents fill them. All other numbers are copied or computed by build_table.py from the cited files; `*_achievable` floors use the measured streaming curve (PLACEHOLDER until window B's SOL stream arm).

| kind | role | phase | shape | why own row | µs first turn full | µs first turn sliding | µs turn 4 full | µs turn 1 full | µs turn 4 sliding | µs turn 1 sliding | gain first turn full | gain first turn sliding | gain turn 4 full | gain turn 1 full | gain turn 4 sliding | gain turn 1 sliding | Σ gain nom | ratio med | bind | moved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GROUP | moe |  | (all shapes) |  | 4466.10 | 3970.50 | 887.50 | 339.70 | 852.30 | 333.50 | 2175.83 | 1642.37 | 480.62 | 239.39 | 429.16 | 229.83 | 8816.97 | 1.98 | flops |  |
| SHAPE | moe |  | batch=1 ctx=32768 layer=full load=first turn q_len=16384 | top-10 by µs to gain | 4466.10 |  |  |  |  |  | 2175.83 |  |  |  |  |  | 2175.83 | 1.98 | flops |  |
| SHAPE | moe |  | batch=1 ctx=0 layer=full load=first turn q_len=16384 | top-10 by µs to gain | 4243.40 |  |  |  |  |  | 1921.22 |  |  |  |  |  | 1921.22 | 1.98 | flops |  |
| SHAPE | moe |  | batch=1 ctx=65536 layer=full load=first turn q_len=16384 | top-10 by µs to gain | 3903.00 |  |  |  |  |  | 1698.53 |  |  |  |  |  | 1698.53 | 1.98 | flops |  |
| SHAPE | moe |  | batch=1 ctx=32768 layer=sliding load=first turn q_len=16384 | top-10 by µs to gain |  | 3970.50 |  |  |  |  |  | 1642.37 |  |  |  |  | 1642.37 | 1.98 | flops |  |
| GROUP | attn |  | (all shapes) |  | 6716.60 | 296.80 | 1366.90 | 348.40 | 62.70 | 20.70 | 2269.64 | 157.83 |  |  | 37.15 |  | 4911.44 | 1.93 | flops |  |
| SHAPE | attn |  | batch=1 ctx=65536 layer=full load=first turn q_len=16384 | top-10 by µs to gain | 6716.60 |  |  |  |  |  | 2269.64 |  |  |  |  |  | 2269.64 | 1.93 | flops |  |
| SHAPE | attn |  | batch=1 ctx=32768 layer=full load=first turn q_len=16384 | top-10 by µs to gain | 3844.80 |  |  |  |  |  | 1621.32 |  |  |  |  |  | 1621.32 | 1.93 | flops |  |
| SHAPE | attn |  | batch=1 ctx=0 layer=full load=first turn q_len=16384 | top-10 by µs to gain | 825.50 |  |  |  |  |  | 825.50 |  |  |  |  |  | 825.50 | 1.93 | none |  |
| GROUP | dense_group |  | (all shapes) |  | 4026.60 | 4006.40 | 799.40 | 268.10 | 762.60 | 206.20 | 830.35 | 810.15 | 211.81 | 121.20 | 175.01 | 59.30 | 3849.90 | 1.28 | flops |  |
| SHAPE | dense_group |  | batch=1 ctx=65536 layer=full load=first turn q_len=16384 | top-10 by µs to gain | 4026.60 |  |  |  |  |  | 830.35 |  |  |  |  |  | 830.35 | 1.28 | flops |  |
| SHAPE | dense_group |  | batch=1 ctx=32768 layer=full load=first turn q_len=16384 | top-10 by µs to gain | 4024.90 |  |  |  |  |  | 828.65 |  |  |  |  |  | 828.65 | 1.28 | flops |  |
| SHAPE | dense_group |  | batch=1 ctx=0 layer=full load=first turn q_len=16384 | top-10 by µs to gain | 4009.70 |  |  |  |  |  | 813.45 |  |  |  |  |  | 813.45 | 1.28 | flops |  |
| GROUP | glue |  | (all shapes) |  | 461.70 | 460.00 | 76.60 | 20.60 | 76.60 | 20.60 | 405.78 | 404.08 | 64.26 | 17.52 | 66.32 | 17.52 | 3608.01 | 2.53 | bytes |  |
| SHAPE | glue |  | batch=1 ctx=0 layer=full load=first turn q_len=16384 | excess ratio 8.26 > 2x group median 2.53 | 461.70 |  |  |  |  |  | 405.78 |  |  |  |  |  | 405.78 | 2.53 | bytes |  |
| SHAPE | glue |  | batch=1 ctx=32768 layer=full load=first turn q_len=16384 | excess ratio 8.25 > 2x group median 2.53 | 461.60 |  |  |  |  |  | 405.68 |  |  |  |  |  | 405.68 | 2.53 | bytes |  |
| SHAPE | glue |  | batch=1 ctx=32768 layer=sliding load=first turn q_len=16384 | excess ratio 8.23 > 2x group median 2.53 |  | 460.00 |  |  |  |  |  | 404.08 |  |  |  |  | 404.08 | 2.53 | bytes |  |
| SHAPE | glue |  | batch=1 ctx=65536 layer=full load=first turn q_len=16384 | excess ratio 8.21 > 2x group median 2.53 | 459.20 |  |  |  |  |  | 403.28 |  |  |  |  |  | 403.28 | 2.53 | bytes |  |
| SHAPE | glue |  | batch=4 ctx=80000 layer=sliding load=turn 4 q_len=753 | excess ratio 7.45 > 2x group median 2.53 |  |  |  |  | 76.60 |  |  |  |  |  | 66.32 |  | 66.32 | 2.53 | bytes |  |
| SHAPE | glue |  | batch=4 ctx=80000 layer=sliding load=turn 4 q_len=753 | excess ratio 7.41 > 2x group median 2.53 |  |  |  |  | 76.20 |  |  |  |  |  | 65.92 |  | 65.92 | 2.53 | bytes |  |
| SHAPE | glue |  | batch=4 ctx=80000 layer=full load=turn 4 q_len=753 | excess ratio 6.21 > 2x group median 2.53 |  |  | 76.60 |  |  |  |  |  | 64.26 |  |  |  | 64.26 | 2.53 | bytes |  |
| SHAPE | glue |  | batch=4 ctx=80000 layer=full load=turn 4 q_len=753 | excess ratio 6.13 > 2x group median 2.53 |  |  | 75.60 |  |  |  |  |  | 63.26 |  |  |  | 63.26 | 2.53 | bytes |  |
| SHAPE | glue |  | batch=1 ctx=80000 layer=sliding load=turn 1 q_len=753 | excess ratio 6.68 > 2x group median 2.53 |  |  |  |  |  | 20.60 |  |  |  |  |  | 17.52 | 17.52 | 2.53 | bytes |  |
| SHAPE | glue |  | batch=1 ctx=80000 layer=full load=turn 1 q_len=753 | excess ratio 6.68 > 2x group median 2.53 |  |  |  | 20.60 |  |  |  |  |  | 17.52 |  |  | 17.52 | 2.53 | bytes |  |
| SHAPE | glue |  | batch=1 ctx=80000 layer=full load=turn 1 q_len=753 | excess ratio 6.10 > 2x group median 2.53 |  |  |  | 18.80 |  |  |  |  |  | 15.72 |  |  | 15.72 | 2.53 | bytes |  |
| SHAPE | glue |  | batch=1 ctx=80000 layer=sliding load=turn 1 q_len=753 | excess ratio 5.90 > 2x group median 2.53 |  |  |  |  |  | 18.20 |  |  |  |  |  | 15.12 | 15.12 | 2.53 | bytes |  |
| GROUP | attn |  | (all shapes) |  |  |  | 1411.90 | 707.10 |  | 38.00 |  |  | 413.95 | 457.61 |  | 31.61 | 903.18 | 2.83 | flops |  |
| SHAPE | attn |  | batch=1 ctx=80000 layer=sliding load=turn 1 q_len=753 | excess ratio 5.95 > 2x group median 2.83 |  |  |  |  |  | 38.00 |  |  |  |  |  | 31.61 | 31.61 | 2.83 | flops |  |
| GROUP | dense_group |  | (all shapes) |  | 1655.10 | 1650.40 | 321.20 | 152.00 | 321.50 | 151.80 |  |  |  |  |  |  |  |  |  |  |
