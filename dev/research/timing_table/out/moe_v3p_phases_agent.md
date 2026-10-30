# moe_v3p_phases: agent table (17 rows from 14 numeric rows)

SAMPLE of the second stamp reader (v3p, window A): the fp_stream design, coarser stamps (medians of first_a / last_a / last_b / exit / exit_max). NOT the c1b candidate: it exercises the reader only.

**Which columns are placeholders until window B data exists** (see README "Status of the sample inputs"):
- `floor_achievable_us`: the size-dependent streaming curve of job 0245 (dev/kb/decode_layer.md D-RF-ROOF), NOT the window-B SOL stream arm (the `achievable_basis` column and `_meta.json` say which curve a run used; the sort follows it); its FLOP side equals the nominal one (no measured tensor-rate curve).
- `floor_kind` / `gain_note`: a latency floor exists only from a measured no-op launch file (`latency_floor` in the config); until then rows whose binding floor is < 10 % of their time have kind `none` and their gain is a ceiling ("ceiling, no latency floor").
- `moe_floor_basis`, `touched_experts_*`: the MoE byte floor uses the ACTUAL touched experts when a routing file is configured, else the IMPLIED (SOL-inverted) count; the other one stays in its column.
- `score_*`, `gain_*_score_pct`: score-weighted extra columns (weights and times from the configured judge profile, formula of the task files; tt/score.py).
- `clean_us` where `clean_pass` says nsys: the clean node-trace split of existing window-A/earlier runs; the P1 CUDA-graph event time exists only for stack8d T1 (c7, 69.92 us). Judge-profile samples are NOT clean at all.
- phase rows: MoE c1b phases come from the existing round3z stamps (stamped arm V1s, +2.0/+3.2 us vs the clean arm); sk2 phases are ncu PC-sampling SHARES from the existing s8d_ncu SourceCounters (T1/T8/T16, descriptive only, `n/a (share only)`); attn / moe_fused / boundary / cuBLAS phases and decode stamps do not exist yet (ft_phase, stack9 stamp build).
- role table, the router-GEMM-folded-into-the-pooler assumption and the implied touched-expert counts are marked per row (`role_source`, `floor_note`, shape-total detail).
- `why_lost`, `needed`, `how_to_cut`: empty by design (agents fill them).

Sorted by time to gain vs the NOMINAL floor (4.8 TB/s, 989 TFLOP/s): the achievable floor is still the job-0245 PLACEHOLDER curve, so it is not the sort key, biggest first. Phase rows are sub-rows of their kernel row (not additive). Free-text columns (why_lost / needed / how_to_cut) are empty by design: agents fill them. All other numbers are copied or computed by build_table.py from the cited files; `*_achievable` floors use the streaming curve (the job-0245 PLACEHOLDER unless `achievable_basis` says MEASURED).

| kind | role | kernel | phase | shape | why own row | µs bs=16 ep8 | µs bs=8 ep8 | gain bs=16 ep8 | gain bs=8 ep8 | Σ gain nom | Σ gain ach | Σ gain nom score % | ratio med | bind | moved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GROUP | moe | okc::moe_fused [V3 clean arm] |  | (all shapes) |  | 98.59 | 36.30 | 46.07 | 0.00 | 46.07 | 40.60 | 7.98 | 1.43 | bytes |  |
| SHAPE | moe | okc::moe_fused [V3 clean arm] |  | bs=16 ep8 | top-10 by µs to gain | 98.59 |  | 46.07 |  | 46.07 | 40.60 | 7.98 | 1.43 | bytes |  |
| SHAPE | moe | okc::moe_fused [V3 clean arm] |  | bs=8 ep8 | top-10 by µs to gain |  | 36.30 |  | 0.00 | 0.00 | 0.00 | 0.00 | 1.43 | bytes |  |
| GROUP | moe | okc::moe_fused [V3 clean arm] | A stream (first_a -> last A unit, median CTA) | (all shapes) |  | 60.42 | 19.20 | 25.40 | 0.00 | 25.40 | 21.34 | 4.40 | 1.25 | bytes |  |
| SHAPE | moe | okc::moe_fused [V3 clean arm] | A stream (first_a -> last A unit, median CTA) | bs=16 ep8 | top-10 by µs to gain | 60.42 |  | 25.40 |  | 25.40 | 21.34 | 4.40 | 1.25 | bytes |  |
| GROUP | moe | okc::moe_fused [V3 clean arm] | B stream (last A -> last B unit, median CTA) | (all shapes) |  | 28.61 | 9.22 | 11.10 | 0.00 | 11.10 | 8.47 | 1.92 | 1.19 | bytes |  |
| SHAPE | moe | okc::moe_fused [V3 clean arm] | B stream (last A -> last B unit, median CTA) | bs=16 ep8 | top-10 by µs to gain | 28.61 |  | 11.10 |  | 11.10 | 8.47 | 1.92 | 1.19 | bytes |  |
| GROUP | moe | okc::moe_fused [V3 clean arm] | exit skew to the last CTA (exit -> exit_max) | (all shapes) |  | 3.33 | 1.79 | 3.33 | 1.79 | 5.12 | 5.12 | 1.01 |  | none (ceiling) |  |
| SHAPE | moe | okc::moe_fused [V3 clean arm] | exit skew to the last CTA (exit -> exit_max) | bs=16 ep8 | top-10 by µs to gain | 3.33 |  | 3.33 |  | 3.33 | 3.33 | 0.58 |  | none (ceiling) |  |
| SHAPE | moe | okc::moe_fused [V3 clean arm] | exit skew to the last CTA (exit -> exit_max) | bs=8 ep8 | top-10 by µs to gain |  | 1.79 |  | 1.79 | 1.79 | 1.79 | 0.43 |  | none (ceiling) |  |
| GROUP | moe | okc::moe_fused [V3 clean arm] | prologue to first A unit (median CTA) | (all shapes) |  | 2.30 | 2.30 | 2.30 | 2.30 | 4.61 | 4.61 | 0.95 |  | none (ceiling) |  |
| SHAPE | moe | okc::moe_fused [V3 clean arm] | prologue to first A unit (median CTA) | bs=8 ep8 | top-10 by µs to gain |  | 2.30 |  | 2.30 | 2.30 | 2.30 | 0.55 |  | none (ceiling) |  |
| SHAPE | moe | okc::moe_fused [V3 clean arm] | prologue to first A unit (median CTA) | bs=16 ep8 | top-10 by µs to gain | 2.30 |  | 2.30 |  | 2.30 | 2.30 | 0.40 |  | none (ceiling) |  |
| GROUP | moe | okc::moe_fused [V3 clean arm] | epilogue (last B -> exit, median CTA) | (all shapes) |  | 0.32 | 0.26 | 0.32 | 0.26 | 0.58 | 0.58 | 0.12 |  | none (ceiling) |  |
| SHAPE | moe | okc::moe_fused [V3 clean arm] | epilogue (last B -> exit, median CTA) | bs=16 ep8 | top-10 by µs to gain | 0.32 |  | 0.32 |  | 0.32 | 0.32 | 0.06 |  | none (ceiling) |  |
| SHAPE | moe | okc::moe_fused [V3 clean arm] | epilogue (last B -> exit, median CTA) | bs=8 ep8 | top-10 by µs to gain |  | 0.26 |  | 0.26 | 0.26 | 0.26 | 0.06 |  | none (ceiling) |  |
| GROUP | moe |  | residual | (all shapes) |  | 3.62 | 3.54 |  |  |  |  |  |  |  |  |
