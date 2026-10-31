# Window B results (desk): per job, pre-registered reading -> MEASURED result

Written 2026-10-31 ~01:3x UTC by the Sonnet 5.5 sub-agent (desk only: no VM, no okc, git read-only). Plan: `dev/research/windowB_results_plan_merged_2026-10-31.md`.
Labels: **MEASURED** = read from a fetched raw file by a script in `tools/` (file named); **CLAIMED** = not measured. **No "why lost" / recommendation text is in this directory**
(frozen blind-reviewer pass later, `dev/research/timing_table/agent_kit/PROMPT.md`). Every number below is copied by a script; `tools/run_pipeline.sh` rebuilds all of it
(re-run MEASURED identical: md5 of the FT-1 numeric CSVs + prefill shape totals unchanged).

## 0. What exists here
| path | content |
|---|---|
| `out_floorsA/{windowB,windowB_ft1}/` | all tables built with the EARLIER measured floors (`dev/research/timing_table/measured_floors_earlier/`: job-0245 curve, no-op 0.55 us cited) |
| `out_floorsB/{windowB,windowB_ft1}/` | the same tables with THIS window's floors (`h200/results/floors_b/tt_stream.json`, `tt_noop.json`). Never mixed with A |
| `configs/floorsA|floorsB/...` | the configs used = the repo templates + `achievable_source` + `latency_floor` + the table name suffix `__floorsA/B` (wiring only; `tools/make_configs.py`). No build_table code was changed |
| `build_summary.json` | per config: OK / FAILED, rows, shapes, `unmapped_kernels` |
| `gates.json`, `gates_implied_basis.json` | floor-sum and nsys-vs-P1 gate per shape (see section 3) |
| `floors_compare.md`, `floors_pass_split.txt` | floors A vs B side by side; per-pass reading of `floors_b/smi.csv` |
| `f1_per_kernel.md/.json`, `f1_boundary_sums.md` | F1 per-kernel split from the nsys traces |
| `m1_readout.md`, `a1_readout.md` | M1 / A1 rules 1-6 / 1-5 evaluated |
| `p4_validity_supplement.json` | P4 tool run on a1 / m1 / f1 / ft_phase / s10v dirs: **no parseable log** (empty), see section 6 |
| `logs/` | FT-1 phase-split + stamps + floors_to_tt + run_all + gate logs |
| `HANDOFF.md` | state for the next agent |
Tables per config: `<table>_numeric.csv/.md` (complete), `_agent.csv/.md`, `_shape_totals.csv`, `_checks.json`, `_meta.json`.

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

## 2. Floors (MEASURED, `floors_compare.md`)
`floors_to_tt.py --dir h200/results/floors_b` wrote `tt_stream.json` (20 points, 0.5-1024 MB) and `tt_noop.json` (0.476 us = smallest of modes 0 plain 0.631 / 1 PDL 0.484 / 2 0.476).
- Stream B vs A (TB/s): 0.5 MB 0.919 vs 0.762; 4 MB 2.841 vs 2.717; 28.5 MB 3.889 vs 3.790; 128 MB 4.299 vs 4.267; 1024 MB 4.460 vs 4.451 (B/A within 0.999-1.227; > 1.05 only at <= 2 MB).
- Effect on the built tables (rows whose `floor_achievable_us` differs > 1 % between A and B): bf16 14 of 192 (max 3.5 %); prefill 17 of 467 (13.5 %); FT-1 attention 2 of 36 (3.3 %); FT-1 decode board 26 of 332 / stack10 30 of 346 (18.4 %); FT-1 MoE 0 of 59 (0.5 %). `floor_kind` identical in A and B for every row; top-10 order by `gain_achievable_us` identical in all six tables.
- **P4 status:** `floors_b/smi.csv` is INVALID as a whole (SM 1440-1830, sw_power_cap in 3 of 25 busy samples; `p4_validity.json` logs[0]). Per-pass reading (NOT pre-registered; KernelLab has not ruled whether it is allowed), pass boundaries from the output files' mtimes, `floors_pass_split.txt`:
  | pass | busy samples | SM MHz | slowdown-bit samples | per-pass verdict if the rule were applied per pass |
  |---|---|---|---|---|
  | bw (-> `tt_stream` B) | 6 | 1830 | 0 | **INSUFFICIENT** (< 10 busy) |
  | graphfloor (-> `tt_noop` B) | 11 | 1830 | 0 | VALID |
  | gemm (`gemm_rate.json`, not wired) | 8 | 1440-1830 | 3 | INVALID |
  The brief says the graphfloor pass had 17 busy samples; with mtime boundaries I get 11 (the 25 busy samples split 6 / 11 / 8). I could not reproduce 17: boundary question for KernelLab (open item O3).
- Both sets are always labelled; the floors-B tables carry the preface "floors_b smi log INVALID as a whole".

## 3. Tables (build_table, MEASURED; `build_summary.json`)
| config | A | B | numeric rows | agent rows | shapes | unmapped kernels |
|---|---|---|---|---|---|---|
| windowB/bf16 | OK | OK | 192 | 19 | 30 | none |
| windowB/prefill | OK | OK | 467 | 114 | 8 | **`okc_attn::attn_prep_kernel<2>`** (4 shapes: 2.62 / 3.39 / 4.29 / 4.45 us = 0.05-0.52 % of shape; floor 0, so it counts as ceiling; the NAME_ROLE regex has `prep2` only. Role-table rule NOT changed) |
| windowB/attention, decode, moe, stack10 | **FAILED** (both) | | | | | `FileNotFoundError ft_phase/<p>/shapes_n.csv`: the 4 `ft_phase` jobs 0741-0744 were SKIPPED BY DESIGN by the Option-2 FT-1 guard (`h200/results/ft_phase/{attention,decode,moe,stack10}/guard.txt`, rc 0). Not wiring-fixable: their content is the `windowB_ft1` tables |
| windowB_ft1/attention | OK | OK | 36 | 13 | 4 | none |
| windowB_ft1/decode_board (v2bw4) | OK | OK | 332 | 103 | 5 | none |
| windowB_ft1/decode_stack10 | OK | OK | 346 | 108 | 5 | none |
| windowB_ft1/moe | OK | OK | 59 | 22 | 4 | none |
Prefill INVALID marking: the FT-2 prefill P1 numbers (clean event, A/A, nsys-vs-P1 verdict) are withheld in `*_shape_totals.csv` and replaced by **"INVALID (P4: power-capped, SM 1275-1830)"** (scripted, `tools/mark_p4.py`, after `gates.py`); a banner sits in the prefill `.md` files. The prefill kernel/gap rows come from ft2 P2 nsys / P3 ncu, which have **no nvidia-smi log** (P4 not evaluable): they are not re-labelled, the banner says UNVERIFIED for clock state. bf16 P1 is VALID (`p4_validity.json` logs[1,2]).
Phase rows: all `ncu_share` rows carry "ncu-proportion x clean time (overlap not resolved)" and no gain; only stamp rows carry a gain (decode stack10: 28 stamp rows T1/T8/T16 counted; MoE: 24 stamp rows `stamps_aa_fail` = shown, "not counted"). `floor_kind` counts (B tables, kernel+group rows): bf16 30 bytes; prefill flops 23 / bytes 48 / latency 5 / none 6; attention 4 bytes; decode board 40 bytes + 4 latency; stack10 41 bytes + 1 latency; MoE 4 bytes.

### Gates (MEASURED, `gates.json`, `gates_implied_basis.json`; identical for floors A and B)
Gate 1 = max(sum bytes/4.8 TB/s, sum FLOP/989 TFLOP/s) equals the shape's `speed_of_light_ns` within 1 %.
Gate 2 = nsys span vs P1 clean (event time minus replay overhead) within 3 %, else "split distorted".
| table | gate 1 (as built) | gate 1 on the IMPLIED basis | gate 2: OK / SPLIT DISTORTED |
|---|---|---|---|
| bf16 (30) | PASS 30/30 | = | 0 / **30** (nsys span is 3.1-14.5 % BELOW P1 in every shape; absolute gap 0.41-0.99 us, median 0.64) |
| prefill (8) | PASS 8/8 | = | 7 / 1 - **computed against an INVALID P1: not usable** (values: -6.9 to +1.5 %) |
| FT-1 attention (4) | PASS 4/4 | = | 2 / **2** (d1f -5.6 %, v16s -8.0 %) |
| FT-1 decode v2bw4 (5) | **FAIL 5/5** (ACTUAL routing: +1.8 / +32.9 / +23.0 / +9.1 / +13.0 %) | PASS 5/5 (0.0 %) | 5 / 0 (-1.1 to +0.7 %) |
| FT-1 decode stack10 (5) | **FAIL 5/5** (same numbers) | PASS 5/5 | 5 / 0 (-0.3 to +0.3 %) |
| FT-1 MoE (4) | **FAIL 4/4** (ACTUAL: +55.0 / +23.6 / +50.2 / +73.9 %) | PASS 4/4 | 3 / **1** (bs32 -3.0 %) |
The FT-1 gate-1 failures are the ACTUAL-routing floor (ONE input: the judge case seed, from FT-1 P1 `routing`) against the judge bound, which uses the hidden mean-based router terms; with the IMPLIED (SOL-inverted) basis the sum equals the bound by construction (0.0 %), so that PASS checks the byte/FLOP component split, not the routing. `coverage_missing` empty in every shape of every table.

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

## 5. INVALID / rerun-in-C list
1. **ft2 prefill P1 (A and B)**: power-capped. All prefill clean-event, A/A and nsys-vs-P1 numbers. Rerun the prefill P1 (`ft2.sh prefill` P1 pass) in C under a clock/power condition that stays flat.
2. **floors_b as a whole** (`smi.csv`): the gemm pass (`gemm_rate.json`) carries the cap; the bw pass (-> `tt_stream` B) has only 6 busy samples (INSUFFICIENT if judged per pass); graphfloor (-> `tt_noop` B) 11 VALID. Pending KernelLab's ruling; tables are built with both sets. Rerun-in-C candidate: floors job (bw + gemm) with a longer busy window.
3. **FT-1 `clk_ncu_base` x3 (decode, moe, attn)**: INVALID by design (base-clock subset); ncu numbers are never time.
4. **ft_phase attention / moe / decode / stack10 (0741-0744)**: not run (FT-1 guard). Not a failure; their `windowB/*.json` tables cannot be built.
5. **MoE stamps rule 8**: FT-1 MoE stamps fail A/A (+3.2 to +3.8 %) at bs1 / bs8 / bs16: those rows are shown, "not counted".
6. **P4 NOT EVALUABLE (no log, or format the pre-registered tool cannot read)**: F1 (no clock log), A1 `clk_p1/p2.csv`, M1 `clk_*.csv`, ft_phase bf16/prefill nsys/ncu passes, ft2 P2/P3. Not marked INVALID; listed so nobody reads them as VALID.
7. Not rerun-in-C but kernel-level data gaps: M1 rule 6 (`sm__cycles_elapsed.avg.per_second` not exported); A1 rule-1 failure `page_wait_barrier` at sd1.

## 6. Open items (for T3 / KernelLab; none decided here)
- O1: role table has no rule for `okc_attn::attn_prep_kernel<2>` (prefill); floor 0 until KernelLab approves a role. Also the folded unpooler of np2d/np2f is "unmapped" in F1 (not a table build).
- O2: FT-1 decode / MoE gate-1 depends on routing basis (ACTUAL: 1 input vs the judge's mean-based bound). Which basis the final tables use is a KernelLab decision; both are in the outputs (`gates.json` vs `gates_implied_basis.json`).
- O3: floors_b per-pass reading: allowed or not; and the 17-vs-11 busy-sample count of the graphfloor pass.
- O4: P4 tool + log formats: A1 / M1 / F1 clock logs are unreadable by `p4_validity.py` (no util, no mem clock). Either extend the tool (frozen: d6ec8217) or decide that they are "not evaluable".
- O5: `windowB_ft1` tables emit 0 `residual` rows for stamped kernels although the build_table HANDOFF says one per stamped kernel; not investigated (no code changes allowed).
- O6: bf16 G2 fails in all 30 shapes with a nearly constant 0.4-1.0 us offset (nsys below P1): the bf16 tables use the nsys kernel times and say "SPLIT DISTORTED"; no interpretation here.
- O7: FT-1 attn P1 has 4 shapes, so the attention table does not cover the sliding d1/v1 shapes that A1 stamps (A1 = standalone).
- Window-C candidates already in the plan (not queued here): M1 `--replay-mode application` is NOT triggered (loop found); every item of section 5.
