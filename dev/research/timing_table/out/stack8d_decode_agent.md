# stack8d_decode: agent table (60 rows from 121 numeric rows)

SAMPLE from existing raw files (window A and earlier).

**Which columns are placeholders until window B data exists** (see README "Status of the sample inputs"):
- `floor_achievable_us`: the size-dependent streaming curve of job 0245 (dev/kb/decode_layer.md D-RF-ROOF), NOT the window-B SOL stream arm; its FLOP side equals the nominal one (no measured tensor-rate curve).
- `clean_us` where `clean_pass` says nsys: the clean node-trace split of existing window-A/earlier runs; the P1 CUDA-graph event time exists only for stack8d T1 (c7, 69.92 us). Judge-profile samples are NOT clean at all.
- phase rows: MoE c1b phases come from the existing round3z stamps (stamped arm V1s, +2.0/+3.2 us vs the clean arm); sk2 phases are ncu PC-sampling SHARES from the existing s8d_ncu SourceCounters (T1/T8/T16, descriptive only, `n/a (share only)`); attn / moe_fused / boundary / cuBLAS phases and decode stamps do not exist yet (ft_phase, stack9 stamp build).
- role table, the router-GEMM-folded-into-the-pooler assumption and the implied touched-expert counts are marked per row (`role_source`, `floor_note`, shape-total detail).
- `why_lost`, `needed`, `how_to_cut`: empty by design (agents fill them).

Sorted by time to gain vs the NOMINAL floor (4.8 TB/s, 989 TFLOP/s), biggest first. Phase rows are sub-rows of their kernel row (not additive). Free-text columns (why_lost / needed / how_to_cut) are empty by design: agents fill them. All other numbers are copied or computed by build_table.py from the cited files; `*_achievable` floors use the measured streaming curve (PLACEHOLDER until window B's SOL stream arm).

| kind | role | phase | shape | why own row | µs verify 32 sliding | µs verify 16 sliding | µs decode 16 sliding | µs verify 1 sliding | µs decode 1 sliding | gain verify 32 sliding | gain verify 16 sliding | gain decode 16 sliding | gain verify 1 sliding | gain decode 1 sliding | Σ gain nom | ratio med | bind | moved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GROUP | moe |  | (all shapes) |  | 203.76 | 141.79 | 65.63 | 49.90 | 22.11 | 109.49 | 60.48 | 31.92 | 16.73 | 11.05 | 229.68 | 1.95 | bytes |  |
| SHAPE | moe |  | batch=32 ctx=80000 layer=sliding load=verify 32 q_len=8 spr… | top-10 by µs to gain | 203.76 |  |  |  |  | 109.49 |  |  |  |  | 109.49 | 1.95 | bytes |  |
| SHAPE | moe |  | batch=16 ctx=80000 layer=sliding load=verify 16 q_len=8 spr… | top-10 by µs to gain |  | 141.79 |  |  |  |  | 60.48 |  |  |  | 60.48 | 1.95 | bytes |  |
| SHAPE | moe |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | top-10 by µs to gain |  |  | 65.63 |  |  |  |  | 31.92 |  |  | 31.92 | 1.95 | bytes |  |
| SHAPE | moe |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | top-10 by µs to gain |  |  |  | 49.90 |  |  |  |  | 16.73 |  | 16.73 | 1.95 | bytes |  |
| SHAPE | moe |  | batch=1 ctx=80000 layer=sliding load=decode 1 | top-10 by µs to gain |  |  |  |  | 22.11 |  |  |  |  | 11.05 | 11.05 | 1.95 | bytes |  |
| GROUP | glue |  | (all shapes) |  | 9.57 | 5.84 | 4.66 | 4.56 | 4.35 | 7.82 | 4.97 | 4.49 | 4.40 | 4.33 | 50.44 | 6.45 | bytes | decode 16 sliding,verify 1 sliding,decode 1 sliding,decode 16 sliding |
| SHAPE | glue |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | excess ratio 28.42 > 2x group median 6.45; time-moved flag (rule A 4.66 / rule B 5.20 us (+12%)) |  |  | 4.66 |  |  |  |  | 4.49 |  |  | 4.49 | 6.45 | bytes | decode 16 sliding |
| SHAPE | glue |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | excess ratio 27.83 > 2x group median 6.45; time-moved flag (rule A 4.56 / rule B 5.22 us (+14%)) |  |  |  | 4.56 |  |  |  |  | 4.40 |  | 4.40 | 6.45 | bytes | verify 1 sliding |
| SHAPE | glue |  | batch=1 ctx=80000 layer=sliding load=decode 1 | excess ratio 212.50 > 2x group median 6.45; time-moved flag (rule A 4.35 / rule B 5.07 us (+17%)) |  |  |  |  | 4.35 |  |  |  |  | 4.33 | 4.33 | 6.45 | bytes | decode 1 sliding |
| SHAPE | glue |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | excess ratio 26.27 > 2x group median 6.45; time-moved flag (rule A 4.30 / rule B 2.45 us (-43%)) |  |  | 4.30 |  |  |  |  | 4.14 |  |  | 4.14 | 6.45 | bytes | decode 16 sliding |
| GROUP | attn |  | (all shapes) |  | 14.90 | 11.92 | 7.98 | 8.08 | 5.15 | 11.66 | 10.30 | 6.37 | 7.97 | 5.04 | 41.35 | 7.37 | bytes | verify 1 sliding,decode 16 sliding,decode 1 sliding |
| SHAPE | attn |  | batch=32 ctx=80000 layer=sliding load=verify 32 q_len=8 spr… | top-10 by µs to gain | 14.90 |  |  |  |  | 11.66 |  |  |  |  | 11.66 | 7.37 | bytes |  |
| SHAPE | attn |  | batch=16 ctx=80000 layer=sliding load=verify 16 q_len=8 spr… | top-10 by µs to gain |  | 11.92 |  |  |  |  | 10.30 |  |  |  | 10.30 | 7.37 | bytes |  |
| SHAPE | attn |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | excess ratio 73.97 > 2x group median 7.37; time-moved flag (rule A 8.08 / rule B 5.26 us (-35%)) |  |  |  | 8.08 |  |  |  |  | 7.97 |  | 7.97 | 7.37 | bytes | verify 1 sliding |
| SHAPE | attn |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | time-moved flag (rule A 7.98 / rule B 6.29 us (-21%)) |  |  | 7.98 |  |  |  |  | 6.37 |  |  | 6.37 | 7.37 | bytes | decode 16 sliding |
| SHAPE | attn |  | batch=1 ctx=80000 layer=sliding load=decode 1 | excess ratio 47.17 > 2x group median 7.37; time-moved flag (rule A 5.15 / rule B 3.22 us (-38%)) |  |  |  |  | 5.15 |  |  |  |  | 5.04 | 5.04 | 7.37 | bytes | decode 1 sliding |
| GROUP | pooler |  | (all shapes) |  | 31.23 | 24.45 | 19.01 | 19.33 | 17.30 | 12.78 | 8.72 | 3.28 | 3.60 | 1.57 | 29.94 | 1.23 | bytes,flops | decode 16 sliding |
| SHAPE | pooler |  | batch=32 ctx=80000 layer=sliding load=verify 32 q_len=8 spr… | binding floor changes (bytes->flops); top-10 by µs to gain | 31.23 |  |  |  |  | 12.78 |  |  |  |  | 12.78 | 1.23 | flops |  |
| SHAPE | pooler |  | batch=16 ctx=80000 layer=sliding load=verify 16 q_len=8 spr… | top-10 by µs to gain |  | 24.45 |  |  |  |  | 8.72 |  |  |  | 8.72 | 1.23 | bytes |  |
| SHAPE | pooler |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | time-moved flag (rule A 19.01 / rule B 21.23 us (+12%)) |  |  | 19.01 |  |  |  |  | 3.28 |  |  | 3.28 | 1.23 | bytes | decode 16 sliding |
| GROUP | qkv |  | (all shapes) |  | 18.93 | 14.02 | 10.24 | 9.92 | 9.76 | 9.16 | 6.15 | 2.38 | 2.06 | 1.90 | 21.64 | 1.30 | bytes,flops |  |
| SHAPE | qkv |  | batch=32 ctx=80000 layer=sliding load=verify 32 q_len=8 spr… | binding floor changes (bytes->flops); top-10 by µs to gain | 18.93 |  |  |  |  | 9.16 |  |  |  |  | 9.16 | 1.30 | flops |  |
| GROUP | unpooler |  | (all shapes) |  | 24.78 | 21.09 | 13.65 | 3.74 | 3.78 | 7.41 | 7.11 | 0.00 | 2.00 | 2.03 | 18.54 | 1.51 | bytes,flops | verify 1 sliding |
| SHAPE | unpooler |  | batch=32 ctx=80000 layer=sliding load=verify 32 q_len=8 spr… | binding floor changes (bytes->flops) | 24.78 |  |  |  |  | 7.41 |  |  |  |  | 7.41 | 1.51 | flops |  |
| SHAPE | unpooler |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | time-moved flag (rule A 3.74 / rule B 4.18 us (+12%)) |  |  |  | 3.74 |  |  |  |  | 2.00 |  | 2.00 | 1.51 | bytes | verify 1 sliding |
| GROUP | o |  | (all shapes) |  | 8.98 | 6.62 | 4.03 | 5.34 | 5.22 | 4.63 | 3.13 | 0.54 | 1.85 | 1.72 | 11.87 | 1.53 | bytes,flops | verify 1 sliding,decode 1 sliding,decode 16 sliding |
| SHAPE | o |  | batch=32 ctx=80000 layer=sliding load=verify 32 q_len=8 spr… | binding floor changes (bytes->flops) | 8.98 |  |  |  |  | 4.63 |  |  |  |  | 4.63 | 1.53 | flops |  |
| SHAPE | o |  | batch=1 ctx=80000 layer=sliding load=verify 1 q_len=8 | time-moved flag (rule A 5.34 / rule B 7.58 us (+42%)) |  |  |  | 5.34 |  |  |  |  | 1.85 |  | 1.85 | 1.53 | bytes | verify 1 sliding |
| SHAPE | o |  | batch=1 ctx=80000 layer=sliding load=decode 1 | time-moved flag (rule A 5.22 / rule B 6.30 us (+21%)) |  |  |  |  | 5.22 |  |  |  |  | 1.72 | 1.72 | 1.53 | bytes | decode 1 sliding |
| SHAPE | o |  | batch=16 ctx=80000 layer=sliding load=decode 16 spread=agen… | time-moved flag (rule A 4.03 / rule B 5.84 us (+45%)) |  |  | 4.03 |  |  |  |  | 0.54 |  |  | 0.54 | 1.53 | bytes | decode 16 sliding |
| GROUP | gap | before glue | (all shapes) |  | 0.42 | 0.45 |  |  |  | 0.42 | 0.45 |  |  |  | 2.08 |  |  |  |
| GROUP | gap | before unpooler | (all shapes) |  | 0.77 | 0.78 |  |  |  | 0.77 | 0.78 |  |  |  | 1.55 |  |  |  |
| GROUP | gap | before o | (all shapes) |  | 0.78 | 0.48 |  |  |  | 0.78 | 0.48 |  |  |  | 1.26 |  |  |  |
| GROUP | gap | before pooler | (all shapes) |  | 0.45 | 0.45 |  |  |  | 0.45 | 0.45 |  |  |  | 0.90 |  |  |  |
| GROUP | gap | before moe | (all shapes) |  | 0.45 | 0.43 |  |  |  | 0.45 | 0.43 |  |  |  | 0.88 |  |  |  |
| GROUP | gap | before attn | (all shapes) |  | 0.34 | 0.48 |  |  |  | 0.34 | 0.48 |  |  |  | 0.82 |  |  |  |
| GROUP | qkv | dequant / ALU / address math | (all shapes) |  |  |  |  |  |  |  |  | n/a (share only) | n/a (share only) | n/a (share only) |  |  |  |  |
| GROUP | o | dequant / ALU / address math | (all shapes) |  |  |  |  |  |  |  |  | n/a (share only) | n/a (share only) | n/a (share only) |  |  |  |  |
| GROUP | pooler | dequant / ALU / address math | (all shapes) |  |  |  |  |  |  |  |  | n/a (share only) | n/a (share only) | n/a (share only) |  |  |  |  |
| GROUP | unpooler | dequant / ALU / address math | (all shapes) |  |  |  |  |  |  |  |  | n/a (share only) | n/a (share only) | n/a (share only) |  |  |  |  |
| GROUP | qkv | global load / TMA issue (LDG, UTMALDG, UBLKCP, cp.async) | (all shapes) |  |  |  |  |  |  |  |  | n/a (share only) | n/a (share only) | n/a (share only) |  |  |  |  |
| GROUP | o | global load / TMA issue (LDG, UTMALDG, UBLKCP, cp.async) | (all shapes) |  |  |  |  |  |  |  |  | n/a (share only) | n/a (share only) | n/a (share only) |  |  |  |  |
| GROUP | pooler | mma (HGMMA/HMMA/IMMA) | (all shapes) |  |  |  |  |  |  |  |  | n/a (share only) | n/a (share only) | n/a (share only) |  |  |  |  |
| GROUP | unpooler | global load / TMA issue (LDG, UTMALDG, UBLKCP, cp.async) | (all shapes) |  |  |  |  |  |  |  |  | n/a (share only) | n/a (share only) | n/a (share only) |  |  |  |  |
| GROUP | qkv | shared-memory operand traffic (LDS, LDSM, STS) | (all shapes) |  |  |  |  |  |  |  |  | n/a (share only) | n/a (share only) | n/a (share only) |  |  |  |  |
| GROUP | o | shared-memory operand traffic (LDS, LDSM, STS) | (all shapes) |  |  |  |  |  |  |  |  | n/a (share only) | n/a (share only) | n/a (share only) |  |  |  |  |
| GROUP | pooler | barrier / wait (BAR, mbarrier SYNCS, DEPBAR, fences) | (all shapes) |  |  |  |  |  |  |  |  | n/a (share only) | n/a (share only) | n/a (share only) |  |  |  |  |
| GROUP | unpooler | mma (HGMMA/HMMA/IMMA) | (all shapes) |  |  |  |  |  |  |  |  | n/a (share only) | n/a (share only) | n/a (share only) |  |  |  |  |
| GROUP | qkv | mma (HGMMA/HMMA/IMMA) | (all shapes) |  |  |  |  |  |  |  |  | n/a (share only) | n/a (share only) | n/a (share only) |  |  |  |  |
| GROUP | o | barrier / wait (BAR, mbarrier SYNCS, DEPBAR, fences) | (all shapes) |  |  |  |  |  |  |  |  | n/a (share only) | n/a (share only) | n/a (share only) |  |  |  |  |
| GROUP | pooler | shared-memory operand traffic (LDS, LDSM, STS) | (all shapes) |  |  |  |  |  |  |  |  | n/a (share only) | n/a (share only) | n/a (share only) |  |  |  |  |
| GROUP | unpooler | shared-memory operand traffic (LDS, LDSM, STS) | (all shapes) |  |  |  |  |  |  |  |  | n/a (share only) | n/a (share only) | n/a (share only) |  |  |  |  |
| GROUP | qkv | barrier / wait (BAR, mbarrier SYNCS, DEPBAR, fences) | (all shapes) |  |  |  |  |  |  |  |  | n/a (share only) | n/a (share only) | n/a (share only) |  |  |  |  |
| GROUP | o | mma (HGMMA/HMMA/IMMA) | (all shapes) |  |  |  |  |  |  |  |  | n/a (share only) | n/a (share only) | n/a (share only) |  |  |  |  |
| GROUP | pooler | global load / TMA issue (LDG, UTMALDG, UBLKCP, cp.async) | (all shapes) |  |  |  |  |  |  |  |  | n/a (share only) | n/a (share only) | n/a (share only) |  |  |  |  |
| GROUP | unpooler | barrier / wait (BAR, mbarrier SYNCS, DEPBAR, fences) | (all shapes) |  |  |  |  |  |  |  |  | n/a (share only) | n/a (share only) | n/a (share only) |  |  |  |  |
| GROUP | o | store / epilogue (STG, UTMASTG) | (all shapes) |  |  |  |  |  |  |  |  |  | n/a (share only) | n/a (share only) |  |  |  |  |
| GROUP | pooler | atomics / reductions (ATOM, RED) | (all shapes) |  |  |  |  |  |  |  |  |  | n/a (share only) | n/a (share only) |  |  |  |  |
| GROUP | pooler | store / epilogue (STG, UTMASTG) | (all shapes) |  |  |  |  |  |  |  |  |  |  | n/a (share only) |  |  |  |  |
