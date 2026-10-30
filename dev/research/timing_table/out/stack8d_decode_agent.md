# stack8d_decode: agent table (60 rows from 121 numeric rows)

SAMPLE from existing raw files (window A and earlier).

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

| kind | role | kernel | phase | shape | why own row | µs verify 32 sliding | µs verify 16 sliding | µs decode 16 sliding | µs verify 1 sliding | µs decode 1 sliding | gain verify 32 sliding | gain verify 16 sliding | gain decode 16 sliding | gain verify 1 sliding | gain decode 1 sliding | Σ gain nom | Σ gain ach | Σ gain nom score % | ratio med | bind | moved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GROUP | moe | okc::moe_fused<1> / okc::moe_fused<0> |  | (all shapes) |  | 203.76 | 141.79 | 65.63 | 49.90 | 22.11 | 109.49 | 60.48 | 31.92 | 16.73 | 11.05 | 229.68 | 204.07 | 12.57 | 1.95 | bytes |  |
| SHAPE | moe | okc::moe_fused<1> |  | batch=32 ctx=80000 layer=sliding load=verify 32 q_len=8 spr… | top-10 by µs to gain | 203.76 |  |  |  |  | 109.49 |  |  |  |  | 109.49 | 101.25 | 3.64 | 1.95 | bytes |  |
| SHAPE | moe | okc::moe_fused<1> |  | batch=16 ctx=80000 layer=sliding load=verify 16 q_len=8 spr… | top-10 by µs to gain |  | 141.79 |  |  |  |  | 60.48 |  |  |  | 60.48 | 53.04 | 2.74 | 1.95 | bytes |  |
| SHAPE | moe | okc::moe_fused<0> |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | top-10 by µs to gain |  |  | 65.63 |  |  |  |  | 31.92 |  |  | 31.92 | 27.98 | 2.53 | 1.95 | bytes |  |
| SHAPE | moe | okc::moe_fused<0> |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | top-10 by µs to gain |  |  |  | 49.90 |  |  |  |  | 16.73 |  | 16.73 | 12.82 | 1.83 | 1.95 | bytes |  |
| SHAPE | moe | okc::moe_fused<0> |  | batch=1 ctx=80000 layer=sliding load=decode 1 | top-10 by µs to gain |  |  |  |  | 22.11 |  |  |  |  | 11.05 | 11.05 | 8.98 | 1.82 | 1.95 | bytes |  |
| GROUP | glue | _boundary1 / _boundary2 / _route |  | (all shapes) |  | 24.51 | 16.43 | 8.96 | 4.56 | 4.35 | 19.27 | 13.81 | 8.63 | 4.40 | 4.33 | 50.44 | 44.49 | 3.15 | 6.45 | bytes,none (ceiling) | decode 16 sliding,verify 1 sliding,decode 1 sliding |
| SHAPE | glue | _boundary2 |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | excess ratio 28.42 > 2x group median 6.45; time-moved flag (rule A 4.66 / rule B 5.20 us (+12%)) |  |  | 4.66 |  |  |  |  | 4.49 |  |  | 4.49 | 4.34 | 0.36 | 6.45 | none (ceiling) | decode 16 sliding |
| SHAPE | glue | _boundary2 |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | excess ratio 27.83 > 2x group median 6.45; time-moved flag (rule A 4.56 / rule B 5.22 us (+14%)) |  |  |  | 4.56 |  |  |  |  | 4.40 |  | 4.40 | 4.24 | 0.48 | 6.45 | none (ceiling) | verify 1 sliding |
| SHAPE | glue | _boundary2 |  | batch=1 ctx=80000 layer=sliding load=decode 1 | excess ratio 212.50 > 2x group median 6.45; time-moved flag (rule A 4.35 / rule B 5.07 us (+17%)) |  |  |  |  | 4.35 |  |  |  |  | 4.33 | 4.33 | 4.31 | 0.71 | 6.45 | none (ceiling) | decode 1 sliding |
| SHAPE | glue | _boundary1 |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | excess ratio 26.27 > 2x group median 6.45; time-moved flag (rule A 4.30 / rule B 2.45 us (-43%)) |  |  | 4.30 |  |  |  |  | 4.14 |  |  | 4.14 | 3.98 | 0.33 | 6.45 | none (ceiling) | decode 16 sliding |
| GROUP | attn | attn_kernel<8, 0, 3> / attn_kernel<8, 0, 15> / attn_kernel<… |  | (all shapes) |  | 14.90 | 11.92 | 7.98 | 8.08 | 5.15 | 11.66 | 10.30 | 6.37 | 7.97 | 5.04 | 41.35 | 37.94 | 3.06 | 7.37 | bytes,none (ceiling) | verify 1 sliding,decode 16 sliding,decode 1 sliding |
| SHAPE | attn | attn_kernel<8, 0, 3> |  | batch=32 ctx=80000 layer=sliding load=verify 32 q_len=8 spr… | top-10 by µs to gain | 14.90 |  |  |  |  | 11.66 |  |  |  |  | 11.66 | 10.43 | 0.39 | 7.37 | bytes |  |
| SHAPE | attn | attn_kernel<8, 0, 3> |  | batch=16 ctx=80000 layer=sliding load=verify 16 q_len=8 spr… | top-10 by µs to gain |  | 11.92 |  |  |  |  | 10.30 |  |  |  | 10.30 | 9.32 | 0.47 | 7.37 | bytes |  |
| SHAPE | attn | attn_kernel<8, 0, 15> |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | excess ratio 73.97 > 2x group median 7.37; time-moved flag (rule A 8.08 / rule B 5.26 us (-35%)) |  |  |  | 8.08 |  |  |  |  | 7.97 |  | 7.97 | 7.87 | 0.87 | 7.37 | none (ceiling) | verify 1 sliding |
| SHAPE | attn | attn_kernel<1, 0, 1> |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | time-moved flag (rule A 7.98 / rule B 6.29 us (-21%)) |  |  | 7.98 |  |  |  |  | 6.37 |  |  | 6.37 | 5.38 | 0.51 | 7.37 | bytes | decode 16 sliding |
| SHAPE | attn | attn_kernel<1, 0, 13> |  | batch=1 ctx=80000 layer=sliding load=decode 1 | excess ratio 47.17 > 2x group median 7.37; time-moved flag (rule A 5.15 / rule B 3.22 us (-38%)) |  |  |  |  | 5.15 |  |  |  |  | 5.04 | 5.04 | 4.94 | 0.83 | 7.37 | none (ceiling) | decode 1 sliding |
| GROUP | pooler | nvjet_sm90_tss_144x64_64x8_1x1_v_bz_TNN / nvjet_sm90_tss_80… |  | (all shapes) |  | 31.23 | 24.45 | 19.01 | 19.33 | 17.30 | 12.78 | 8.72 | 3.28 | 3.60 | 1.57 | 29.94 | 20.96 | 1.73 | 1.23 | bytes,flops | decode 16 sliding |
| SHAPE | pooler | nvjet_sm90_tss_144x64_64x8_1x1_v_bz_TNN |  | batch=32 ctx=80000 layer=sliding load=verify 32 q_len=8 spr… | binding floor changes (bytes->flops); top-10 by µs to gain | 31.23 |  |  |  |  | 12.78 |  |  |  |  | 12.78 | 12.78 | 0.43 | 1.23 | flops |  |
| SHAPE | pooler | nvjet_sm90_tss_80x64_64x11_1x2_h_bz_TNN |  | batch=16 ctx=80000 layer=sliding load=verify 16 q_len=8 spr… | top-10 by µs to gain |  | 24.45 |  |  |  |  | 8.72 |  |  |  | 8.72 | 6.25 | 0.40 | 1.23 | bytes |  |
| SHAPE | pooler | sk2<1,16,4,1,8,1,5> |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | time-moved flag (rule A 19.01 / rule B 21.23 us (+12%)) |  |  | 19.01 |  |  |  |  | 3.28 |  |  | 3.28 | 0.81 | 0.26 | 1.23 | bytes | decode 16 sliding |
| GROUP | qkv | nvjet_sm90_tst_72x64_64x12_1x1_v_bz_TNN / qb_4d509bcf5bddaa… |  | (all shapes) |  | 18.93 | 14.02 | 10.24 | 9.92 | 9.76 | 9.16 | 6.15 | 2.38 | 2.06 | 1.90 | 21.64 | 14.42 | 1.31 | 1.30 | bytes,flops |  |
| SHAPE | qkv | nvjet_sm90_tst_72x64_64x12_1x1_v_bz_TNN |  | batch=32 ctx=80000 layer=sliding load=verify 32 q_len=8 spr… | binding floor changes (bytes->flops); top-10 by µs to gain | 18.93 |  |  |  |  | 9.16 |  |  |  |  | 9.16 | 9.16 | 0.30 | 1.30 | flops |  |
| GROUP | unpooler | nvjet_sm90_tst_128x128_64x6_1x1_v_bz_coopA_NNN / nvjet_sm90… |  | (all shapes) |  | 24.78 | 21.09 | 13.65 | 3.74 | 3.78 | 7.41 | 7.11 | 0.00 | 2.00 | 2.03 | 18.54 | 14.23 | 1.12 | 1.51 | bytes,flops | verify 1 sliding |
| SHAPE | unpooler | nvjet_sm90_tst_128x128_64x6_1x1_v_bz_coopA_NNN |  | batch=32 ctx=80000 layer=sliding load=verify 32 q_len=8 spr… | binding floor changes (bytes->flops) | 24.78 |  |  |  |  | 7.41 |  |  |  |  | 7.41 | 7.41 | 0.25 | 1.51 | flops |  |
| SHAPE | unpooler | sk2<1,8,1,1,8,2,4> |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | time-moved flag (rule A 3.74 / rule B 4.18 us (+12%)) |  |  |  | 3.74 |  |  |  |  | 2.00 |  | 2.00 | 0.99 | 0.22 | 1.51 | bytes | verify 1 sliding |
| GROUP | o | rl_early_projection<256, 64, 5, 7, 1, 1, 1> / ol_projection… |  | (all shapes) |  | 8.98 | 6.62 | 4.03 | 5.34 | 5.22 | 4.63 | 3.13 | 0.54 | 1.85 | 1.72 | 11.87 | 7.08 | 0.82 | 1.53 | bytes,flops | verify 1 sliding,decode 1 sliding,decode 16 sliding |
| SHAPE | o | rl_early_projection<256, 64, 5, 7, 1, 1, 1> |  | batch=32 ctx=80000 layer=sliding load=verify 32 q_len=8 spr… | binding floor changes (bytes->flops) | 8.98 |  |  |  |  | 4.63 |  |  |  |  | 4.63 | 4.21 | 0.15 | 1.53 | flops |  |
| SHAPE | o | sk2<1,8,4,1,4,1,4> |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | time-moved flag (rule A 5.34 / rule B 7.58 us (+42%)) |  |  |  | 5.34 |  |  |  |  | 1.85 |  | 1.85 | 0.57 | 0.20 | 1.53 | bytes | verify 1 sliding |
| SHAPE | o | sk2<1,8,4,1,4,1,4> |  | batch=1 ctx=80000 layer=sliding load=decode 1 | time-moved flag (rule A 5.22 / rule B 6.30 us (+21%)) |  |  |  |  | 5.22 |  |  |  |  | 1.72 | 1.72 | 0.45 | 0.28 | 1.53 | bytes | decode 1 sliding |
| SHAPE | o | sk2<1,16,4,1,4,1,4> |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | time-moved flag (rule A 4.03 / rule B 5.84 us (+45%)) |  |  | 4.03 |  |  |  |  | 0.54 |  |  | 0.54 | 0.00 | 0.04 | 1.53 | bytes | decode 16 sliding |
| GROUP | gap | _boundary1 / _route / _boundary2 | before glue | (all shapes) |  | 0.99 | 1.09 |  |  |  | 0.99 | 1.09 |  |  |  | 2.08 | 2.08 | 0.08 |  | none (ceiling) |  |
| GROUP | gap | nvjet_sm90_tst_128x64_64x8_1x2_h_bz_NNT / nvjet_sm90_tst_12… | before unpooler | (all shapes) |  | 0.77 | 0.78 |  |  |  | 0.77 | 0.78 |  |  |  | 1.55 | 1.55 | 0.06 |  | none (ceiling) |  |
| GROUP | gap | rl_early_projection<256, 64, 5, 7, 1, 1, 1> / ol_projection… | before o | (all shapes) |  | 0.78 | 0.48 |  |  |  | 0.78 | 0.48 |  |  |  | 1.26 | 1.26 | 0.05 |  | none (ceiling) |  |
| GROUP | gap | nvjet_sm90_tss_80x64_64x11_1x2_h_bz_TNN / nvjet_sm90_tss_14… | before pooler | (all shapes) |  | 0.45 | 0.45 |  |  |  | 0.45 | 0.45 |  |  |  | 0.90 | 0.90 | 0.04 |  | none (ceiling) |  |
| GROUP | gap | okc::moe_fused<1> | before moe | (all shapes) |  | 0.45 | 0.43 |  |  |  | 0.45 | 0.43 |  |  |  | 0.88 | 0.88 | 0.03 |  | none (ceiling) |  |
| GROUP | gap | attn_kernel<8, 0, 3> | before attn | (all shapes) |  | 0.34 | 0.48 |  |  |  | 0.34 | 0.48 |  |  |  | 0.82 | 0.82 | 0.03 |  | none (ceiling) |  |
| GROUP | qkv | sk2<1,8,3,1,4,2,6> / sk2<1,16,3,1,4,2,5> | dequant / ALU / address math | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<1,16,4,1,4,1,4> | dequant / ALU / address math | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,16,4,1,8,1,5> | dequant / ALU / address math | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> | dequant / ALU / address math | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | qkv | sk2<1,8,3,1,4,2,6> / sk2<1,16,3,1,4,2,5> | global load / TMA issue (LDG, UTMALDG, UBLKCP, cp.async) | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<1,16,4,1,4,1,4> | global load / TMA issue (LDG, UTMALDG, UBLKCP, cp.async) | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,16,4,1,8,1,5> | mma (HGMMA/HMMA/IMMA) | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> | global load / TMA issue (LDG, UTMALDG, UBLKCP, cp.async) | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | qkv | sk2<1,8,3,1,4,2,6> / sk2<1,16,3,1,4,2,5> | shared-memory operand traffic (LDS, LDSM, STS) | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<1,16,4,1,4,1,4> | shared-memory operand traffic (LDS, LDSM, STS) | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,16,4,1,8,1,5> | barrier / wait (BAR, mbarrier SYNCS, DEPBAR, fences) | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> | mma (HGMMA/HMMA/IMMA) | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | qkv | sk2<1,8,3,1,4,2,6> / sk2<1,16,3,1,4,2,5> | mma (HGMMA/HMMA/IMMA) | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<1,16,4,1,4,1,4> | barrier / wait (BAR, mbarrier SYNCS, DEPBAR, fences) | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,16,4,1,8,1,5> | shared-memory operand traffic (LDS, LDSM, STS) | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> | shared-memory operand traffic (LDS, LDSM, STS) | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | qkv | sk2<1,8,3,1,4,2,6> / sk2<1,16,3,1,4,2,5> | barrier / wait (BAR, mbarrier SYNCS, DEPBAR, fences) | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> / sk2<1,16,4,1,4,1,4> | mma (HGMMA/HMMA/IMMA) | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,16,4,1,8,1,5> | global load / TMA issue (LDG, UTMALDG, UBLKCP, cp.async) | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | unpooler | sk2<1,8,1,1,8,2,4> / sk2<1,16,4,1,4,1,5> | barrier / wait (BAR, mbarrier SYNCS, DEPBAR, fences) | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | o | sk2<1,8,4,1,4,1,4> | store / epilogue (STG, UTMASTG) | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,16,4,1,8,1,5> | atomics / reductions (ATOM, RED) | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GROUP | pooler | sk2<1,16,4,1,8,1,5> | store / epilogue (STG, UTMASTG) | (all shapes) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
