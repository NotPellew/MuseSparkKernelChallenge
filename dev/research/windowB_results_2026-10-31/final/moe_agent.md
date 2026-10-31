# windowB_ft1_moe_c1b__final: agent table (22 rows from 59 numeric rows)

**LABELS (windowB final tables, post-processed by tools/finalize.py)**

- Routing: the floor columns use the ACTUAL routing of ONE input (the judge case seed); the IMPLIED routing is the SOL check. Gate 1 (floor sum vs the reference bound, 1 %) is evaluated on the IMPLIED basis (4/4 PASS); on the ACTUAL basis gate 1 reads `n/a by construction (actual != SOL basis)`. `_shape_totals.csv` has actual and implied floor sums and actual - implied per shape.
- `p4_status` (CSV column before the free-text columns; md: look up the source path in the list below): P4 clock-validity status of the pass behind each number; `VALID` / `INVALID` come from the frozen tools/p4_validity.py on the pass's own nvidia-smi log; `P4 not evaluable` = no log, or a format the frozen tool cannot read. Never read `P4 not evaluable` as VALID.
- Pass status behind this table:
  - VALID (h200/results/ft1/moe/p1/clk_stp_ft1a.csv: 16 busy samples; SM 1830 MHz constant, mem 3201 MHz constant, no slowdown bits) ; VALID (h200/results/ft1/moe/p1/clk_stp_ft1b.csv: 16 busy samples; SM 1830 MHz constant, mem 3201 MHz constant, no slowdown bits)
  - VALID (h200/results/ft1/moe/p2/clk_nsys_board.csv: 12 busy samples; SM 1830 MHz constant, mem 3201 MHz constant, no slowdown bits)
  - VALID (h200/results/ft1/moe/p3/clk_ncu_node.csv: 177 busy samples; SM 1830 MHz constant, mem 3201 MHz constant, no slowdown bits); ncu pass: its clock log never gates (ncu numbers are not time)

FINAL FLOOR SET (one set; KernelLab 31r ruling 2). (1) `tt_stream` = the job-0245 curve (dev/research/timing_table/measured_floors_earlier/tt_stream.json): MEASURED bw_probe read curve, cold L2, CUDA-graph replay net of the empty-graph replay; window B's own bw pass (h200/results/floors_b/bw_probe.json) is not used: P4 INSUFFICIENT in its step-stamp window (0 busy samples of the 10 required). (2) `tt_noop` = h200/results/floors_b/tt_noop.json = 0.476 us: window B's graphfloor pass (micro_graph_floor.py, smallest over modes 0/1/2), P4 VALID per pass (window = the step-log stamps of h200/results/windowB_2026-10-31/joblog_0735-nw-t3-floors-b.txt; 17 busy samples, SM 1830 MHz constant, mem 3201 MHz constant, 0 slowdown-bit samples). (3) window B's gemm pass (h200/results/floors_b/gemm_rate.json): P4 INSUFFICIENT (8 < 10 busy samples, frozen tool); the samples present are clock-perturbed (SM 1440-1830 MHz, SW power cap in 3/8 busy samples), so it could not count even with more samples; unused: NOT used by any table. ROUTING BASIS (KernelLab 31r ruling 1): the byte floors of the MoE kernels in this table use the ACTUAL routing of ONE input (the judge case seed; FT-1 P1 `routing`); the IMPLIED routing (touched-expert count inverted from the judge's speed_of_light_ns) is the SOL check. Gate 1 (floor sum = reference bound within 1 %) is evaluated on the IMPLIED basis; on the ACTUAL basis gate 1 is 'n/a by construction (actual != SOL basis)'. `_shape_totals.csv` carries both floor sums and actual - implied per shape. Inputs: windowB_ft1/moe.json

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

| kind | role | kernel | phase | shape | why own row | µs decode 32 | µs decode 16 | µs verify 1 | µs decode 1 | gain decode 32 | gain decode 16 | gain verify 1 | gain decode 1 | Σ gain nom | Σ gain ach | Σ gain nom score % | ratio med | bind | moved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GROUP | moe | okc::moe_fused<0> |  | (all shapes) |  | 134.40 | 90.22 | 82.21 | 28.34 | 28.12 | 25.29 | 17.30 | 10.64 | 81.35 | 56.56 | 19.48 | 1.33 | bytes |  |
| SHAPE | moe | okc::moe_fused<0> |  | bs=32 ep8 load=decode 32 | top-10 by µs to gain | 134.40 |  |  |  | 28.12 |  |  |  | 28.12 | 19.05 | 3.69 | 1.33 | bytes |  |
| SHAPE | moe | okc::moe_fused<0> |  | bs=16 ep8 load=decode 16 | top-10 by µs to gain |  | 90.22 |  |  |  | 25.29 |  |  | 25.29 | 18.75 | 4.36 | 1.33 | bytes |  |
| SHAPE | moe | okc::moe_fused<0> |  | bs=8 ep8 load=verify 1 | top-10 by µs to gain |  |  | 82.21 |  |  |  | 17.30 |  | 17.30 | 10.77 | 4.35 | 1.33 | bytes |  |
| SHAPE | moe | okc::moe_fused<0> |  | bs=1 ep8 load=decode 1 | top-10 by µs to gain |  |  |  | 28.34 |  |  |  | 10.64 | 10.64 | 7.99 | 7.07 | 1.33 | bytes |  |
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
