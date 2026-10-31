# windowB_ft1_attention_hard3__floorsB: agent table (13 rows from 36 numeric rows)

WINDOW B, floors set floorsB = h200/results/floors_b (never mixed with the other set). floors_b: the job's smi log is INVALID as a whole under the P4 rule; only the graphfloor pass was VALID (17 busy samples, 1830, no cap). Inputs: windowB_ft1/attention.json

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

| kind | role | kernel | phase | shape | why own row | µs decode 32 full | µs decode 16 full | µs verify 16 sliding | µs decode 1 full | gain decode 32 full | gain decode 16 full | gain verify 16 sliding | gain decode 1 full | Σ gain nom | Σ gain ach | Σ gain nom score % | ratio med | bind | moved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GROUP | attn | attn_kernel<1, 1, 0> / attn_kernel<8, 0, 3> / attn_kernel<1… |  | (all shapes) |  | 167.10 | 85.31 | 11.04 | 11.01 | 40.75 | 22.13 | 9.18 | 6.74 | 78.80 | 59.14 | 14.40 | 1.96 | bytes |  |
| SHAPE | attn | attn_kernel<1, 1, 0> |  | batch=32 ctx=80000 layer=full load=decode 32 spread=agentic | top-10 by µs to gain | 167.10 |  |  |  | 40.75 |  |  |  | 40.75 | 29.70 | 3.44 | 1.96 | bytes |  |
| SHAPE | attn | attn_kernel<1, 1, 0> |  | batch=16 ctx=80000 layer=full load=decode 16 spread=agentic | top-10 by µs to gain |  | 85.31 |  |  |  | 22.13 |  |  | 22.13 | 15.73 | 3.29 | 1.96 | bytes |  |
| SHAPE | attn | attn_kernel<8, 0, 3> |  | batch=16 ctx=80000 layer=sliding load=verify 16 q_len=8 spr… | excess ratio 5.93 > 2x group median 1.96; top-10 by µs to gain |  |  | 11.04 |  |  |  | 9.18 |  | 9.18 | 8.25 | 3.31 | 1.96 | bytes |  |
| SHAPE | attn | attn_kernel<1, 0, 11> |  | batch=1 ctx=80000 layer=full load=decode 1 | top-10 by µs to gain |  |  |  | 11.01 |  |  |  | 6.74 | 6.74 | 5.46 | 4.37 | 1.96 | bytes |  |
| GROUP | attn | attn_kernel<1, 0, 11> / attn_kernel<1, 1, 0> / attn_kernel<… | other | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 11> / attn_kernel<1, 1, 0> / attn_kernel<… | dequant | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 11> / attn_kernel<1, 1, 0> / attn_kernel<… | barrier_wait | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 11> / attn_kernel<1, 1, 0> / attn_kernel<… | mma | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 11> / attn_kernel<1, 1, 0> / attn_kernel<… | smem_load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 11> / attn_kernel<1, 1, 0> / attn_kernel<… | epilogue_store | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 11> / attn_kernel<1, 1, 0> / attn_kernel<… | load | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | attn | attn_kernel<1, 0, 11> / attn_kernel<1, 1, 0> / attn_kernel<… | atomics_merge | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
