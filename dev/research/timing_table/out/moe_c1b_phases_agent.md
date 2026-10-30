# moe_c1b_phases: agent table (20 rows from 20 numeric rows)

SAMPLE MoE phase table: c1b stamps (round3z, bs 8 and 16, 2 processes). The kernel row is the clean CUDA-graph EVENT time of the unstamped arm V1n (it includes the launch ramp); phase rows are differences of in-graph %globaltimer stamp medians of the stamped arm V1s (+2.0 / +3.2 us slower than V1n).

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
| GROUP | moe | okc::moe_fused [V1n clean arm] |  | (all shapes) |  | 115.78 | 46.39 | 63.26 | 9.07 | 72.33 | 62.60 | 13.14 | 1.72 | bytes |  |
| SHAPE | moe | okc::moe_fused [V1n clean arm] |  | bs=16 ep8 | top-10 by µs to gain | 115.78 |  | 63.26 |  | 63.26 | 57.79 | 10.96 | 1.72 | bytes |  |
| SHAPE | moe | okc::moe_fused [V1n clean arm] |  | bs=8 ep8 | top-10 by µs to gain |  | 46.39 |  | 9.07 | 9.07 | 4.81 | 2.18 | 1.72 | bytes |  |
| GROUP | moe | okc::moe_fused [V1n clean arm] | A: gate/up weight stream + MMA (first_a -> a_done) | (all shapes) |  | 68.39 | 23.12 | 33.38 | 0.00 | 33.38 | 29.31 | 5.78 | 1.44 | bytes |  |
| SHAPE | moe | okc::moe_fused [V1n clean arm] | A: gate/up weight stream + MMA (first_a -> a_done) | bs=16 ep8 | top-10 by µs to gain | 68.39 |  | 33.38 |  | 33.38 | 29.31 | 5.78 | 1.44 | bytes |  |
| GROUP | moe | okc::moe_fused [V1n clean arm] | B: down weight stream + MMA (first_b -> b_done) | (all shapes) |  | 35.72 | 11.77 | 18.22 | 0.00 | 18.22 | 15.58 | 3.16 | 1.49 | bytes |  |
| SHAPE | moe | okc::moe_fused [V1n clean arm] | B: down weight stream + MMA (first_b -> b_done) | bs=16 ep8 | top-10 by µs to gain | 35.72 |  | 18.22 |  | 18.22 | 15.58 | 3.16 | 1.49 | bytes |  |
| GROUP | moe | okc::moe_fused [V1n clean arm] | grid barrier wait (b_done -> pass) | (all shapes) |  | 3.42 | 3.15 | 3.42 | 3.15 | 6.57 | 6.57 | 1.35 |  | none (ceiling) |  |
| SHAPE | moe | okc::moe_fused [V1n clean arm] | grid barrier wait (b_done -> pass) | bs=16 ep8 | top-10 by µs to gain | 3.42 |  | 3.42 |  | 3.42 | 3.42 | 0.59 |  | none (ceiling) |  |
| SHAPE | moe | okc::moe_fused [V1n clean arm] | grid barrier wait (b_done -> pass) | bs=8 ep8 | top-10 by µs to gain |  | 3.15 |  | 3.15 | 3.15 | 3.15 | 0.76 |  | none (ceiling) |  |
| GROUP | moe | okc::moe_fused [V1n clean arm] | routing prologue (to median CTA 'routed') | (all shapes) |  | 2.94 | 2.50 | 2.94 | 2.50 | 5.43 | 5.43 | 1.11 |  | none (ceiling) |  |
| SHAPE | moe | okc::moe_fused [V1n clean arm] | routing prologue (to median CTA 'routed') | bs=16 ep8 | top-10 by µs to gain | 2.94 |  | 2.94 |  | 2.94 | 2.94 | 0.51 |  | none (ceiling) |  |
| SHAPE | moe | okc::moe_fused [V1n clean arm] | routing prologue (to median CTA 'routed') | bs=8 ep8 | top-10 by µs to gain |  | 2.50 |  | 2.50 | 2.50 | 2.50 | 0.60 |  | none (ceiling) |  |
| GROUP | moe | okc::moe_fused [V1n clean arm] | A->B handoff / credit spin (a_done -> first_b) | (all shapes) |  | 2.72 | 2.18 | 2.72 | 2.18 | 4.90 | 4.90 | 0.99 |  | none (ceiling) |  |
| SHAPE | moe | okc::moe_fused [V1n clean arm] | A->B handoff / credit spin (a_done -> first_b) | bs=16 ep8 | top-10 by µs to gain | 2.72 |  | 2.72 |  | 2.72 | 2.72 | 0.47 |  | none (ceiling) |  |
| SHAPE | moe | okc::moe_fused [V1n clean arm] | A->B handoff / credit spin (a_done -> first_b) | bs=8 ep8 | top-10 by µs to gain |  | 2.18 |  | 2.18 | 2.18 | 2.18 | 0.52 |  | none (ceiling) |  |
| GROUP | moe | okc::moe_fused [V1n clean arm] | A first-load ramp (routed -> first A unit) | (all shapes) |  | 0.97 | 0.96 | 0.97 | 0.96 | 1.93 | 1.93 | 0.40 |  | none (ceiling) |  |
| GROUP | moe | okc::moe_fused [V1n clean arm] | exit skew to the last CTA (exit -> exit_max) | (all shapes) |  | 0.62 | 0.63 | 0.62 | 0.63 | 1.26 | 1.26 | 0.26 |  | none (ceiling) |  |
| GROUP | moe | okc::moe_fused [V1n clean arm] | final combine / epilogue (pass -> exit, median CTA) | (all shapes) |  | 0.33 | 0.25 | 0.33 | 0.25 | 0.58 | 0.58 | 0.12 |  | none (ceiling) |  |
| GROUP | moe |  | residual | (all shapes) |  | 0.67 | 1.83 |  |  |  |  |  |  |  |  |
