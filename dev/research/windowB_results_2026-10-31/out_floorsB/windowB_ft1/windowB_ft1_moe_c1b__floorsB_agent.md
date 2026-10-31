# windowB_ft1_moe_c1b__floorsB: agent table (22 rows from 59 numeric rows)

WINDOW B, floors set floorsB = h200/results/floors_b (never mixed with the other set). floors_b: the job's smi log is INVALID as a whole under the P4 rule; only the graphfloor pass was VALID (17 busy samples, 1830, no cap). Inputs: windowB_ft1/moe.json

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

| kind | role | kernel | phase | shape | why own row | µs decode 32 | µs decode 16 | µs verify 1 | µs decode 1 | gain decode 32 | gain decode 16 | gain verify 1 | gain decode 1 | Σ gain nom | Σ gain ach | Σ gain nom score % | ratio med | bind | moved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GROUP | moe | okc::moe_fused<0> |  | (all shapes) |  | 134.40 | 90.22 | 82.21 | 28.34 | 28.12 | 25.29 | 17.30 | 10.64 | 81.35 | 56.66 | 19.48 | 1.33 | bytes |  |
| SHAPE | moe | okc::moe_fused<0> |  | bs=32 ep8 load=decode 32 | top-10 by µs to gain | 134.40 |  |  |  | 28.12 |  |  |  | 28.12 | 18.97 | 3.69 | 1.33 | bytes |  |
| SHAPE | moe | okc::moe_fused<0> |  | bs=16 ep8 load=decode 16 | top-10 by µs to gain |  | 90.22 |  |  |  | 25.29 |  |  | 25.29 | 18.79 | 4.36 | 1.33 | bytes |  |
| SHAPE | moe | okc::moe_fused<0> |  | bs=8 ep8 load=verify 1 | top-10 by µs to gain |  |  | 82.21 |  |  |  | 17.30 |  | 17.30 | 10.80 | 4.35 | 1.33 | bytes |  |
| SHAPE | moe | okc::moe_fused<0> |  | bs=1 ep8 load=decode 1 | top-10 by µs to gain |  |  |  | 28.34 |  |  |  | 10.64 | 10.64 | 8.09 | 7.07 | 1.33 | bytes |  |
| GROUP | moe | okc::moe_fused<0> | phase A (first A landed -> A done, median CTA) | (all shapes) |  |  | 69.05 | 22.86 | 14.39 |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | phase B (first B landed -> B done, median CTA) | (all shapes) |  |  | 35.39 | 11.78 | 7.39 |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | prologue (start -> first A unit landed) | (all shapes) |  |  | 3.90 | 3.40 | 3.24 |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | A->B transition (A done -> first B landed, incl. readiness spin) | (all shapes) |  |  | 2.81 | 2.27 | 0.85 |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | B tail (median -> latest B done) | (all shapes) |  |  | 2.46 | 2.29 | 0.86 |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | final pass (barrier passed -> last CTA exit) | (all shapes) |  |  | 0.92 | 0.86 | 0.72 |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | B done -> latest barrier arrive | (all shapes) |  |  | 0.60 | 0.58 | 0.58 |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | grid barrier (latest arrive -> passed) | (all shapes) |  |  | 0.41 | 0.41 | 0.40 |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | pdl_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | moe | okc::moe_fused<0> | atomics_merge | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
