# Window B results (desk): per job, pre-registered reading -> MEASURED result

Written 2026-10-31 by the Sonnet 5.5 sub-agent (desk only: no VM, no okc, git read-only). First pass, then the FINAL pass with KernelLab's 31r rulings 1-6 applied (`date -u` 01:1x), then the 31v label pass (three label fixes, 2026-10-31 ~07:xx UTC; no number, rule or other label changed). Plan: `dev/research/windowB_results_plan_merged_2026-10-31.md`.
Labels: **MEASURED** = read from a fetched raw file by a script in `tools/` (file named); **CLAIMED** = not measured. **No "why lost" / recommendation text is in this directory**
(frozen blind-reviewer pass later, `dev/research/timing_table/agent_kit/PROMPT.md`). Every number below is copied by a script; `tools/run_pipeline.sh` rebuilds all of it from the fetched `h200/results/`.

## 0. What exists here
| path | content |
|---|---|
| **`final/`** | THE final tables the blind reviewers get: per table `<t>_agent.csv/.md`, `<t>_numeric.csv/.md`, `<t>_shape_totals.csv`, `<t>_checks.json`; `t` = `bf16`, `prefill`, `attention`, `decode_v2bw4` (board), `decode_stack10` (cand), `moe`. Plus `prefill_dropped_share_rows.csv` (DESCRIPTIVE, outside the agent CSV: see section 3), `gates.json`, `p4_status.json`, `bf16_offset_regression.json`, `floors_curves.md`, `floors_pass_p4.md`, **`MANIFEST.md` (md5 of every file; the agent-csv md5 = the reviewers' `table_md5`)** |
| `out_final/{windowB,windowB_ft1}/` | raw build_table output with the ONE final floor set (input of `final/`; `final/` = this + the post-processing of `tools/finalize.py`) |
| `configs/final/...` | the configs used = the repo templates + `achievable_source` + `latency_floor` + the preface (floor provenance, routing basis) + table name suffix `__final` (`tools/make_configs.py`, wiring only) |
| `build_summary.json` | per config: OK / FAILED, rows, shapes, `unmapped_kernels` |
| `gates.json`, `gates_implied_basis.json` | per-shape gate readings (gate 1 on the actual basis is `n/a by construction`; implied basis in the second file; gate 2 + `offset_us`) |
| `floors_compare.md`, `floors_pass_split.txt/.json` | the two stream curves side by side; per-pass P4 of `floors_b/smi.csv` (step-stamp windows) |
| `f1_per_kernel.md/.json`, `f1_boundary_sums.md`, `m1_readout.md`, `a1_readout.md` | measurement-only jobs F1 / M1 / A1 |
| `p4_validity_supplement.json` | P4 tool run on a1 / m1 / f1 / ft_phase / s10v dirs: **no parseable log** (empty), see section 5 |
| `logs/`, `HANDOFF.md` | FT-1 phase-split + stamps + floors_to_tt + run_all + gate logs; state for the next agent |

## 1. FT-1 desk phase split + stamps (MEASURED, `logs/ft1_phase_split.log`, `logs/ft1_stamp_phases.log`)
`ft1_phase_split.py --problems decode,moe,attn` (module md5 phase_attr 64a41e86, ft1_trace 7ae9f301, ft1_ncu 6bdef612), outputs in `h200/results/ft1/phase_split/`.
| problem | ncu results = SASS blocks | (side, shape) segments | kernels w/o phase data | Warnings |
|---|---|---|---|---|
| decode | 106 = 106 | 10 (board 5 + cand 5; d1s v1s d16s d32s d32f) | **none** | **none** |
| moe | 12 = 12 | 4 (bs1 bs8 bs16 bs32, board only) | **none** | **none** |
| attn | 12 = 12 | 4 (d1f d16f d32f v16s, board only) | **none** | **none** |
All P2 replays used (24 / 0 dropped). FT-1 covers 5 of 12 decode shapes, 4 attention shapes, 4 MoE shapes; the FT-1 tables have exactly these shapes.
Stamps (rule 8, |stamp A/A| <= 1 % of the unstamped total; `h200/results/ft1/phase_split/stamp_phases.md`):
| problem | shape | source | A/A % | counts |
|---|---|---|---|---|
| decode | T1 / T8 / T16 | stamps_s10 (stack10 cand) | +0.54 / -0.31 / +0.32 | yes / yes / yes |
| moe | bs1 / bs8 / bs16 | stp_*.json (V1s vs V1n) | +3.82 / +3.18 / +3.24 | **NO / NO / NO** (rows shown, "not counted", no gain) |
attn has no stamp build (none expected). Warnings of the stamp tool: none.

**Residual rows (KernelLab 31r ruling 6, CHANGED).** `ft1_stamp_phases.py` wrote `kernel_clean_us = null` for 14 of 14 decode entries, so the table emitted 0 residual rows (the writer is table.py:399-400: a residual only when the stamped kernel has a clean time). Now filled: 14 of 14 non-null, plus `kernel_pos`. **Source deviation from the ruling's text (MEASURED):** FT-1 P1 `time_main.json` holds only whole-graph event times (keys `runs_us`, `median_us`, `median_minus_ov_us` per side and shape), no per-kernel time, so a per-kernel value cannot come from it. The value is the P2 node duration (`dur_us`, the same value the ncu-share rows use as `kernel_clean_us`) of the ONE kernel of that role in that shape in the cand side's P2 split (`h200/results/ft1/phase_split/decode/cand/kernels_n.csv`, unstamped clean arm); the entry's source string names both files. Result: `final/decode_stack10_numeric.csv` has **14 residual rows** (residual = P2 nsys node duration - (PDL wait + work) of the stamped window): +7.14 (verify-1 MoE) ... -1.04 us (decode-1 MoE), 13 of 14 positive. `decode_v2bw4` has no stamps (0 residual rows by construction). MoE stays at **0 residual rows by design** (rule 8 fails at bs1 / bs8 / bs16; asserted by `test_moe_through_the_table_rule_8_and_residual`). The count is "one residual per stamped kernel when rule 8 passes and a clean time exists".

**31v label fix (KernelLab 31v ruling 1; labels only, `finalize.py` RELABEL).** In the final CSV / md the `kernel_clean_us` source string now reads "P2 nsys node" (it is the P2 nsys node duration of the cand side, not a P1 clean time; FT-1 GATE_NSYS 24/24 within 3 % holds for the whole graph only, not per kernel). The 14 residual rows are labelled **"descriptive, cross-pass (includes stamp overhead and A/A noise up to 1.7 %)"** (the residual compares stamped P1s with the unstamped P2; MEASURED: the largest FT-1 decode P1 main-vs-A/A difference over the 24 shape-sides is 1.73 %, `h200/results/ft1/decode/p1/time_main.json` vs `time_aa.json`). None of them is an unexplained or reclaimable time (e.g. the +7.14 us one) until a same-pass test backs it up. The raw `h200/results/ft1/phase_split/decode/phases_stamps.json` keeps the tool's original source string; the relabel is applied by `finalize.py` to the final cells (changed cells: decode_stack10 agent CSV `sources` 16, `unit_source_note` 5; numeric CSV `clean_source` 42, `phase_split_source` 28, `operation` 14, `clean_pass` 14; no number).

## 2. Floors: ONE final set (KernelLab 31r ruling 2; MEASURED files named)
| floor | file | provenance | P4 |
|---|---|---|---|
| `tt_stream` (bytes at the achievable curve) | `dev/research/timing_table/measured_floors_earlier/tt_stream.json` = the **job-0245 curve** | MEASURED bw_probe read curve, cold L2, CUDA-graph replay net of the empty-graph replay | not evaluated here (earlier job; its smi log is not part of this window's passes) |
| `tt_noop` (latency floor) | `h200/results/floors_b/tt_noop.json` = **0.476 us** (modes: 0 plain 0.631, 1 PDL 0.484, 2 0.476; smallest) | MEASURED, window B graphfloor pass | **VALID per pass**: 17 busy samples, SM 1830 MHz constant, mem 3201 MHz constant, 0 slowdown-bit samples; window source = the step-log stamps of `h200/results/windowB_2026-10-31/joblog_0735-nw-t3-floors-b.txt` |
| window B bw pass (`floors_b/bw_probe.json`) | NOT used | | **INSUFFICIENT**: 0 busy samples in its step-stamp window [00:09:53, 00:09:55) |
| window B gemm pass (`floors_b/gemm_rate.json`) | NOT used (unused) | | **INSUFFICIENT (8 < 10 busy samples, frozen tool)** (31v wording; was "INVALID (ruling)"): window [00:09:59, end of log) holds 8 busy samples; the samples present are clock-perturbed (SM 1440-1830 MHz, SW power cap in 3/8), so it could not count even with more samples |
Per-pass reading: `tools/floors_pass_split.py` slices `floors_b/smi.csv` by the step stamps (second resolution, printed at step start; the last pass runs to the end of the log) and calls the FROZEN `p4_validity.verdict()` on each slice (`floors_pass_split.txt/.json`). Descriptive sensitivity (stamps moved by +0.99 s): bw 6 busy INSUFFICIENT, graphfloor 15 busy VALID, gemm 4 busy INSUFFICIENT. The earlier mtime-based reading (6 / 11 / 8 busy) and the A / B table sets of the first pass are superseded: A/B trees are no longer built. Both stream curves side by side: `final/floors_curves.md` (window B bw pass is 0.999-1.227 x the job-0245 curve, > 1.05 only at <= 2 MB; not used).
Each final table carries the provenance of both floors in its md header. Stream-curve-dependent result (MEASURED): `floor_kind` counts of kernel + group rows: bf16 30 bytes; prefill flops 23 / bytes 48 / none 7 (82 group members "n/a (in group row)"); attention 4 bytes; decode v2bw4 42 bytes + 2 latency; decode stack10 41 bytes + 1 latency; MoE 4 bytes.

## 3. Tables (build_table, MEASURED; `build_summary.json`)
| table (`final/<t>_*`) | build config | numeric rows | agent rows | shapes | unmapped kernels |
|---|---|---|---|---|---|
| bf16 | windowB/bf16 | 192 | 19 | 30 | none |
| prefill | windowB/prefill | 289 | 96 | 8 | **none** (ruling 4: `attn_prep_kernel<2>` mapped, see below) |
| attention | windowB_ft1/attention | 36 | 13 | 4 | none |
| decode_v2bw4 | windowB_ft1/decode_board | 332 | 103 | 5 | none |
| decode_stack10 | windowB_ft1/decode_stack10 | 360 (14 residual) | 113 | 5 | none |
| moe | windowB_ft1/moe | 59 | 22 | 4 | none |
`windowB/{attention,decode,moe,stack10}` FAIL BY DESIGN (`FileNotFoundError ft_phase/<p>/shapes_n.csv`: the 4 `ft_phase` jobs 0741-0744 were SKIPPED by the Option-2 FT-1 guard); their content is the FT-1 tables.

**Ruling 4: `okc_attn::attn_prep_kernel<2>` -> role `attn`** (regex `attn_prep_kernel<` added to `NAME_ROLE`, `tt/roles.py`; test `test_prep_kernel_template_maps_to_the_role_of_prep2` + a real-name test on `h200/results/ft2/prefill/kernels_n.csv`). Identity check (MEASURED from `h200/candidates/prefill_layer/board1030_hard2b/cand_vj_hard2b.py`, lines 846-860, 3744, 3845): `attn_prep2_kernel` and `attn_prep_kernel<HALVES>` are TWO separate `__global__` functions (the first a plain kernel, the second a template; `<2>` = HALVES 2), NOT the same symbol, and `prep2` is not the `<2>` instantiation. They are the same family: the same call site `k_attn_prep`, the same arguments (K/V cache, page table, seq_lens, output tiles `kt` / `vt`), the same output layout, selected per shape by the grid size (`ntk*B >= 264` -> prep2; `2*ntk*B >= 640` -> `<1>`; else `<2>`). The mapping rests on that family equality, not on symbol identity. **The regex `attn_prep_kernel<` also covers `<1>`** (31v ruling 2: correct, same family; in the window-B prefill trace only `<2>` and `attn_prep2_kernel` ran, so no `<1>` row exists). Effect (MEASURED, prefill numeric rows 467 -> 289): the role `attn` now has two kernels in the 4 shapes where `<2>` ran, so (table rule) they form one group row, and the ncu-share phase rows that attached to the former `unmapped` kernel (174 rows) and to the one `attn` kernel (7 rows) in 2 shapes are no longer emitted (phase rows attach to non-group kernels only; the same rule already applies to the shapes where `attn_prep2_kernel` ran).

**Dropped ncu-share rows (31v ruling 2; MEASURED, `tools/prefill_dropped_share.py` -> `final/prefill_dropped_share_rows.csv`, 482 rows, DESCRIPTIVE, outside every agent CSV, not part of `table_md5`).** The prefill inputs deliver 535 ncu-share phase observations; the table emits 53. The other 482 are listed with kernel, role, group row, phase, share, `share x clean time` (a share is not a time; no gain): 62 `in_group_kernel` rows (members of a group row: cuBLAS `dense_group`, `attn`) and 420 `unmatched_ncu_block` rows (the ncu block was not found in `kernels_n.csv`: "attached to no kernel row"; 174 of them in the 2 shapes with `attn_prep_kernel<2>` (batch=1 ctx=80000 sliding turn 1; batch=1 ctx=32768 sliding first turn) are the 174 rows of the ruling-4 effect above; they were never rows of the prep kernel itself, the old table pinned them on the then-unmapped kernel). Column `affected_by_ruling4`: 7 in-group rows (the `attn` fwd kernel of the ctx=32768 shape, a group only since `<2>` maps to `attn`) + those 174 = the 181 rows of the ruling-4 effect. The identity check `kept 53 + file 482 = 535` is asserted by the tool.

Prefill INVALID marking: the FT-2 prefill P1 numbers (clean event, A/A, nsys-vs-P1 verdict) are withheld in `prefill_shape_totals.csv` and replaced by **"INVALID (P4: power-capped, SM 1275-1830)"** (scripted, `tools/mark_p4.py`, after `gates.py`); a banner sits in the prefill `.md` files. The prefill kernel/gap rows come from ft2 P2 nsys / P3 ncu, which have **no nvidia-smi log**: `p4_status` = "P4 not evaluable". bf16 P1 is VALID (`smi_p1A/B.csv`), the bf16 kernel rows (ft2 P2 nsys, ft_phase) are "P4 not evaluable".
Phase rows: all `ncu_share` rows carry "ncu-proportion x clean time (overlap not resolved)" and no gain; only stamp rows carry a gain (decode stack10: 28 stamp rows T1/T8/T16 counted; MoE: 24 stamp rows `stamps_aa_fail` = shown, "not counted").

### Routing basis (ruling 1; MEASURED, `final/{moe,decode_v2bw4,decode_stack10}_shape_totals.csv`, `final/*_checks.json`)
FT-1 decode / MoE: the floor columns use the ACTUAL routing of ONE input (the judge case seed); the IMPLIED routing (SOL-inverted touched experts) is the SOL check. Both are labelled in the md header and in the columns `floor_basis_routing` / `sol_check_basis`. `actual_minus_implied_{nominal,achievable}_us` per shape (floor sum, us):
| table | shape | actual - implied nominal | actual - implied achievable |
|---|---|---|---|
| moe | bs1 / bs8 / bs16 / bs32 | +6.28 / +27.59 / +12.42 / +35.52 | +6.82 / +29.58 / +13.22 / +37.71 |
| decode (v2bw4 = stack10) | d1s / v1s / d16s / d32s / d32f | +0.74 / +8.11 / +25.27 / +19.43 / +18.90 | +0.80 / +8.60 / +26.83 / +20.60 / +20.28 |
Gate 1 is evaluated on the IMPLIED basis (below); on the ACTUAL basis the column `gate1_actual_basis` reads "n/a by construction (actual != SOL basis)" and the word FAIL is not written for it.

### Gates (MEASURED, `final/gates.json`; `gates.json`, `gates_implied_basis.json`)
Gate 1 = max(sum bytes/4.8 TB/s, sum FLOP/989 TFLOP/s) equals the shape's `speed_of_light_ns` within 1 %. Gate 2 = nsys span vs P1 clean (event time minus replay overhead) within 3 %, else "SPLIT DISTORTED".
| table | gate 1 | gate 2: OK / SPLIT DISTORTED |
|---|---|---|
| bf16 (30) | PASS 30/30 | 0 / **30** (nsys span 3.1-14.5 % BELOW P1; `offset_us` 0.41-0.99 us, mean 0.66) |
| prefill (8) | PASS 8/8 | **computed against an INVALID P1: not usable** |
| attention (4) | PASS 4/4 | 2 / **2** (d1f -5.6 %, v16s -8.0 %) |
| decode v2bw4 (5) | implied basis PASS 5/5 (0.0 %); actual basis n/a by construction | 5 / 0 |
| decode stack10 (5) | implied basis PASS 5/5; actual basis n/a by construction | 5 / 0 |
| moe (4) | implied basis PASS 4/4; actual basis n/a by construction | 3 / **1** (bs32 -3.0 %) |
The implied-basis PASS checks the byte / FLOP component split, not the routing (the sum equals the bound by construction). `coverage_missing` is empty in every shape of every table.

### bf16 gate 2: offset column and the free regression (ruling 3; MEASURED, `final/bf16_offset_regression.json`)
The frozen gate and the "SPLIT DISTORTED" label are unchanged; no timing is changed. New column `offset_us` = P1 clean event - nsys span per shape (`bf16_shape_totals.csv`, `bf16_checks.json`). Over the 30 shapes: offset mean 0.659 us, sd 0.127, min 0.414, max 0.994 (3.2-16.8 % of P1, mean 8.1 %).
| regression (OLS, n = 30) | slope | intercept | R^2 | slope s.e. |
|---|---|---|---|---|
| offset_us ~ nsys span (kernel time, us; span 3.84-23.52 us) | **+0.01243 us per us** | **+0.5273 us** | **0.339** | 0.00328 |
| offset_us ~ node count | not defined: every one of the 30 shapes has exactly 1 graph node (kernel row), zero variance | | | |
| (same data) P1 clean ~ nsys span | 1.0124 | 0.5273 | 0.9997 | 0.00328 |

## 4. Measurement-only jobs
### F1 (Q6 boundary fold; `h200/results/f1_spans/compare.txt`, `f1_per_kernel.md`, `f1_boundary_sums.md`)
Pre-registered reading: none numeric exists for F1 (the arm is "rerun the np2d spans with np2f + np2cb as the noise reference", KernelLab 30zi section 6; "if the fused kernel is about GEMM + boundary chain the why is confirmed" has no threshold) -> NOT EVALUATED as a pass/fail; the numbers:
- job 0729 rc 0, `F1 SPANS DONE fail=0`, all four variants `ok=True` at all 12 shapes; 20 replays, first 2 dropped.
- Noise (np2cb vs np2c span): +0.0 ... +0.5 us in 9 of 12 shapes, extremes +1.6 us (verify 16 sliding) and -1.1 us (verify 16 full); max |0.6 %|.
- np2d vs np2c span (us, %): decode 1 sliding +0.3 / full +0.5 (inside noise); decode 16 -7.1 (-5.1 %) / -6.9 (-3.0 %); decode 32 -15.2 (-8.6 %) / -15.7 (-4.9 %); verify 1 -1.4 / -2.5; verify >= 16 inside noise (<= 0.9). Score-weighted -2.17 %.
- np2f vs np2c span: decode 1 -1.4 (-1.7 %) / -2.4 (-2.7 %); decode 16 -13.5 (-9.8 %) / -12.6 (-5.5 %); decode 32 -26.6 (-15.1 %) / -25.5 (-8.0 %); verify 1 -4.4 / -6.1; verify >= 16 inside noise. Score-weighted -4.48 %. (np2cb: +0.23 %.)
- Per-kernel node durations (plain medians, PDL overlap unresolved; sliding decode, T = 1 / 16):

  | variant | o + boundary1 | pooler | MoE | post-MoE (unpooler [+ boundary2]) | extra node |
  |---|---|---|---|---|---|
  | np2c T1 | 11.60 | 18.45 | 30.90 | 10.62 (5.50 + 5.12) | - |
  | np2d T1 | 11.55 | 18.43 | 30.91 | 9.92 (folded) | - |
  | np2f T1 | 10.18 (folded) | 17.86 | 30.83 | 9.66 (folded) | fill 0.70 |
  | np2cb T1 | 11.55 | 18.59 | 30.77 | 10.35 | - |
  | np2c T16 | 11.58 | 18.45 | 71.66 | 19.98 (14.83 + 5.15) | - |
  | np2d T16 | 11.79 | 18.46 | 71.71 | 25.89 (folded) | - |
  | np2f T16 | 14.53 (folded) | 22.10 | 71.60 | 25.90 (folded) | fill 0.83 |
  | np2cb T16 | 11.54 | 18.51 | 71.50 | 19.97 | - |
  T = 32 and verify >= 16 roll-ups are not valid (role positions ambiguous): see `f1_per_kernel.md` for every kernel. The folded kernel's sk2 key differs from np2c, so the table role is "unmapped" there (positional identification = CLAIMED).
- Fetch-overlap: none (job ended 23:56:37Z, fetch 23:57:40Z). P4: no clock log exists for this job (not evaluable).

### M1 (Q2 MoE math; `h200/results/m1_moe_ncu/summary.txt`, `m1_readout.md`)
- Tensor-core loop: **FOUND** (18 stage loops per launch, sizes {323 x7, 326 x8, 329, 2388, 2389}; largest 323 instr with 16 HGMMA per iteration; identical in all 6 launches). It did NOT print "NO tensor-core loop found", so the `--replay-mode application` line is not triggered by that condition.
- Pooled loops L hold 77.2-77.8 % (bs32) / 81.6 % (bs256) of the kernel's stall samples; 84.9 / 85.8 % of its executed warp-instr.
- Rule 1 (15.4 vector ops/word): 15.38 at both bs: PASS (loop is 323 instr, the README says 324).
- Rule 2 (bs256 ALU share >= 50 % and L >= 50 %): ALU_ISSUE 63.0 / 63.6 / 63.3 %, L 81.6 %: **condition MET**. Pre-registered ceiling formula evaluated as written (a formula readout, CLAIMED-type, not a measured saving): non-core share 13.1 % (LEA+uniform+branch+other) -> 13.8 us; 19.1 % (+ WARPGROUP + SYNCS) -> 20.1 us, with ALU 0.633, L 0.816, M1_TIME bs256 204.13 us.
- Rule 3 (bs256 WEIGHT_WAIT + TENSOR >= 50 %): 15.9 + 19.2 = 35.1 %: **not met**. Rule 4 (bs32 WEIGHT_WAIT >= 40 %): 19.0 %: **not met**.
- Rule 5: bs32 vs bs256 class differences 3.1 / 1.4 / 0.1 / 1.5 points (< 5): not findings; launches agree within 0.7 points.
- Rule 6: **cannot be evaluated as written**: `sm__cycles_elapsed.avg.per_second` was not exported (`bs*.raw.txt` has gpu__time_duration, grid, regs, smem, sm__cycles_active.avg). Indirect lower bound sm__cycles_active/duration = 1.61-1.68 GHz; nvidia-smi 1830 MHz constant, no slowdown bit during the ncu passes (`clk_bs*.csv`, format without util/mem columns -> P4 tool cannot read it; ncu logs never gate). M1_TIME (graph timing): bs32 118.05 us, bs256 204.13 us; both `M1_REF ok=True`.
- Fetch-overlap: none (last ncu clock sample 23:57:39.9Z, fetch start 23:57:40Z; `summary.txt` written 23:57:57Z = CPU parsing only).

### A1 (Q1 attention phases; `h200/results/a1_attn_stamps/table.txt`, `a1_readout.md`) - an ordering / phase map of a STAMPED build, NOT additive us
- Rule 1 (process 1 vs 2 within 0.05 us or 15 % for steps >= 0.1 us): sd1 16 of 17 steps agree, **`page_wait_barrier` fails** (0.284 vs 0.204 us); sv1 13 of 13 agree.
- Rule 2 (A1_IDENT): ref ok for hard3 and stamped, both shapes, both processes; max|hard3 - stamped| <= 2 x max|hard3 - hard3| (0 vs 0; sv1 p2 7.63e-6 vs 7.63e-6): PASS.
- Instrumentation effect (stamped net - hard3 net): sd1 +0.816 / +0.464 us, sv1 +0.832 / +0.880 us: all > 0.3 us -> the in-tile shares are PERTURBED.
- Rule 3 lane (a): sd1 T3+T4+T5 = 0.520 us (>= 0.4: lane not closed by the rule), tile 12->13 = 0.699 / 0.708 us, largest step T5 P.V 0.211 us = 30 % of the tile (no step >= 50 %). sv1 T4..T8 = 0.704 / 0.707 us, tile 1.031 us, largest T7 0.233 us = 23 % (no step >= 50 %).
- Rule 4 lane (b): post-atomic finalize steps (4->5): sd1 0.734 us (loads 0.396, math 0.180), sv1 0.908 us (loads 0.547, math 0.200); math >= 0.15 us in both. Request wait: sd1 0.918, sv1 1.675 us (wait + finalize 1.652 / 2.583 us; the "~1.3 us" claim is not directly comparable).
- Rule 5 chain (process 1): critical-CTA chain sum sd1 4.608 us vs hard3 net 5.344 us; sv1 6.720 vs 7.264 us. Waits (page wait + first-KV residual + request wait) 1.333 us = 29 % (sd1), 1.814 us = 27 % (sv1) of the chain; request wait alone 20 % / 25 %; tile 12->13 15 % / 15 %; finalize steps 16 % / 14 %.
- **Fetch-overlap:** A1 started 23:58:04Z, fetch ran 23:57:40-23:58:12Z. Process 1 (smi log 23:58:05.0-23:59:00.6Z) overlaps the fetch in its first ~7 s: **all process-1 rows are flagged fetch-overlap** (the timed-replay start inside the process is not logged). Process 2 (23:59:00.9-23:59:04.2Z): no overlap. The failing rule-1 step `page_wait_barrier` is a process-1 vs 2 difference; whether it is connected to the overlap is untested.
- P4: `clk_p1/p2.csv` have no mem-clock / util columns -> the P4 tool cannot read them (descriptive only, not a P4 verdict: all 556 + 33 samples SM 1830 MHz, reasons 0x0 / 0x1 only, no slowdown bit).

### FT-2 gates G1-G5 (`h200/results/ft2/{bf16,prefill}/checks.txt`)
| gate | bf16 | prefill |
|---|---|---|
| G1 TASK floor vs reference formula within 1 % (+0.06 us) | PASS (no FAIL line) | **FAIL 8/8** (5.0-13.5 %): FT-2's reference formula runs with the router terms at their lower bounds (WINDOWB_GAPS B1); the tables use the judge `speed_of_light_ns` instead (gate 1 of section 3 PASSES) |
| G2 nsys span vs P1 within 3 % | **FAIL 30/30** (3.1-14.5 %, nsys below P1 by 0.41-0.99 us) | FAIL 1/8 (shape 5, 6.9 %); against an INVALID P1 |
| G3 A/A per shape (reported) | median 1.01 %, max 2.20 %, 15 of 30 shapes > 1 % (the bf16 judge band is 1 %) | median 0.44 %, max 1.41 %, 1 shape > 1 % (shape 5); INVALID P1 |
| G4 <= 10 % replays with another kernel list | PASS (no FAIL line) | PASS |
| G5 bf16 route table A vs B | identical | n/a |
| P4 (own smi logs) | VALID both (1830 constant, 69 / 60 busy samples) | **INVALID both** (sw_power_cap 26/43 and 27/40 busy samples; SM 1290-1830 / 1275-1830) |


## 5. INVALID / rerun-in-C list; P4 status labels (ruling 5)
1. **ft2 prefill P1 (all numbers from it)**: power-capped (INVALID, `p4_validity.json` logs[3], [4]: sw_power_cap 26/43 and 27/40 busy samples, SM 1290-1830 / 1275-1830). Rerun the prefill P1 (`ft2.sh prefill` P1 pass) in C under a flat clock/power condition.
2. **floors_b**: gemm pass INSUFFICIENT (8 < 10 busy samples, frozen tool; clock-perturbed 1440-1830 MHz, cap 3/8; unused), bw pass INSUFFICIENT (0 busy samples in its step-stamp window); neither is used. graphfloor VALID (used). Rerun-in-C candidate: floors job (bw + gemm) with a longer busy window and one smi log per pass (ruling 2).
3. **FT-1 `clk_ncu_base` x3 (decode, moe, attn)**: INVALID by design (base-clock subset); ncu numbers are never time.
4. **ft_phase attention / moe / decode / stack10 (0741-0744)**: not run (FT-1 guard). Not a failure; their `windowB/*.json` tables cannot be built.
5. **MoE stamps rule 8**: FT-1 MoE stamps fail A/A (+3.2 to +3.8 %) at bs1 / bs8 / bs16: those rows are shown, "not counted"; 0 residual rows.
6. **"P4 not evaluable" (never VALID; computed by `finalize.py` with the frozen tool, `final/p4_status.json`)**: A1 `clk_p1/p2.csv` and M1 `clk_bs32/bs256/time_bs256.csv` (logs exist, no util / mem-clock columns: the frozen tool parses 0 rows); F1 (no clock log exists); FT-2 bf16 / prefill P2 nsys and P3 ncu passes (no smi log); ft_phase bf16 / prefill nsys / ncu passes (no smi log). The final numeric and agent CSVs carry a `p4_status` column (before the free-text columns), the shape totals and checks a `p4_status` per shape, the md files a header block. `tools/p4_validity.py` is unchanged (frozen d6ec8217).
7. Not rerun-in-C but kernel-level data gaps: M1 rule 6 (`sm__cycles_elapsed.avg.per_second` not exported); A1 rule-1 failure `page_wait_barrier` at sd1.

## 6. Open items after the 31r rulings
- O1 (prep<2> role): applied (section 3); the identity check shows a different symbol of the same family. The folded unpooler of np2d/np2f is still "unmapped" in F1 (not a table build).
- O2 (routing basis): applied (section 3).
- O3 (floors_b per-pass): applied (section 2). The 11-vs-17 busy-sample count of the first pass is explained by the window source: mtime boundaries gave 11, step stamps give 17 (MEASURED); the stamps have second resolution.
- O4 (clock logs the frozen tool cannot read): labelled "P4 not evaluable" (section 5 item 6).
- O5 (residual rows): decode fixed (section 1); MoE 0 by design.
- O6 (bf16 offset): column + regression (section 3).
- O7: FT-1 attn P1 has 4 shapes, so the attention table does not cover the sliding d1/v1 shapes that A1 stamps (A1 = standalone).
- Window-C candidates already in the plan (not queued here): M1 `--replay-mode application` is NOT triggered (loop found); every item of section 5.
