# FT-1: the full timing run (window B, item 3). Where the time goes, per kernel, and why (hypotheses + falsifiers)

Status: BUILT 2026-10-30 (T3 builder). Queue lines are `#HOLD` at the end of `h200/next_window/queue.txt`. Nothing runs before KernelLab's review and Yannic's GO with the price.
Design: `dev/research/windowB_draft_2026-10-31.md` item 3, and `dev/research/mailbox/done/20261030-2140_t3_ft_combined_all_tools.md` (the P1-P4 table).

## Files under test (pins checked by every driver process)
| problem | file | md5 | role |
|---|---|---|---|
| decode | `h200/candidates/decode_layer/board1029_v2bw4/cand_v2bw4.py` | 7e60888d | board (BOARD.json, sha256 checked) |
| decode | `problems/decode_layer/stack/stack10/cand_stack10.py` | 1c7a451e | cand (the submit hold) |
| moe | `h200/candidates/moe_w4a16/board1030_c1b/cand_push_c1b.py` | 832a2eae | board |
| attention | `h200/candidates/attention_decode/board1030_hard3/cand_vj_hard3.py` | 8c222e43 | board |

Inputs: every scored shape of each TASK.md, the judge's own case seed of the board run (from the okc profile JSON in BOARD.json); weights as every harness makes them (`replica_core.Problem.make_weights`; the judge's hidden router seed is not reproducible: floor_actual shows the routing that actually ran).

## Passes (separate processes: profilers perturb timing)
| pass | group(s) | what | the numbers it gives |
|---|---|---|---|
| P0 | `p0` | capability probe on MoE c1b bs1: nsys `--gpu-metrics-devices=0 --gpu-metrics-frequency=100000`; ncu `--set full --import-source yes --clock-control none --cache-control all` in node AND graph mode on one kernel; SASS source page export; `nvidia-smi -q -d PERFORMANCE,CLOCK,POWER`. `ft1_cap.py` writes `p0/capability.json` | later passes adapt: no gpu-metrics -> P2b skipped; `--set full` blocked -> the C7 metric list; counters blocked -> ncu skipped (all recorded) |
| P1 | `<p>-p1` | **the only numbers that count as time.** CUDA-graph replays as the judge captures them, judge-like 300 us gate, READ-ONLY 512 MB flush (replica_core triton read kernel; never `x.add_` / `fill_`), event timing, 100 rounds per shape and side, sides interleaved with the order rotating. Three processes: `main` (files + SGLang + one reference check per shape and side), `aa` (A/A: the same files again in a second process), `nopoll` (A/A with the nvidia-smi poller OFF) | per shape: clean us (median minus the measured replay overhead, judge convention), SGLang us, stack10 - v2bw4 paired median, routing actually run |
| P1s | `dec-p1s`, `moe-p1s` | in-graph `%globaltimer` stamps where builds exist. decode: `cand_s10_stamp.py` (NEW: `make_s10_stamp.py` = stack10 + the reviewed make_stamp patches in their s9 form; preflight WARN = the same 2 qkv occupancy flags as the s9 stamp copy) via the unchanged `stamp_drv.py` at T1 / T8 / T16 sliding (= d1s, v1s, d16s), 30 rounds; falls back to the s9 stamp copy if the s10 run fails. MoE: `round2/stp_run.py` (V1s stamps, V3 pure stream), 2 processes x 60 rounds, bs 1 / 8 / 16. Attention: no stamp build (totals only) | per kernel PDL-wait / work / tail (decode, stack10 rows); MoE phase chain (bs <= 16) |
| P2 | `<p>-p2` | nsys `--cuda-graph-trace=node`, whole process (`--sample=none --cpuctxsw=none`), 24 replays per shape, one process per side (board, decode cand, SGLang for decode + MoE), sqlite export; P2b: a separate gpu-metrics run (100 kHz) | per kernel: duration, exclusive time under rule A AND rule B, gaps, overlap; in-context DRAM / SM-active samples per kernel |
| P3 | `<p>-p3` | ncu node mode `--set full --import-source yes --cache-control all --clock-control none` on the top-N kernels (N = 8 per shape and file, by excess from P2, `ft1_pick.py`; fallback: every kernel family) at 4 shapes; ONE `--graph-profiling graph` run per problem (4 shapes, whole-layer in-context counters); a base-clock subset LAST (`--clock-control base`, C7 metrics, first P3 shape) | mechanism lines (DRAM TB/s, SM / memory throughput, occupancy, issue, tensor, stall top-3); base / none factor per kernel. Labelled "standalone (node replay)"; durations are NOT timing |
| P4 | every step | nvidia-smi `-lms 100`: clocks, reasons bitmask, util, power, temperature -> `clk_<step>.csv` | busy-only (util >= 50 %) SM clock median / min, SwPowerCap fraction, CLOCK-PERTURBED flag |
| report | `report` (cpu) | `ft1_report.py` per problem | `h200/results/ft1/<p>/ft1_<p>.csv`, `report.md`, `summary.json` |

P3 shapes (fixed before data, `ft1_common.NCU_SHAPES`): decode d1s / v1s / d16s / d32s (T1 / T8 / T16 / T32) + d32f (T3 landing change, below), MoE bs 1 / 8 / 16 / 32 (TINY / TINY2 / MID / first WGS), attention d1f / d16f / d32f / v16s.

## CSV (one per problem)
`problem, file, shape, idx, item, role, kind, clean_us, nsys_us, nsys_ruleB_us, floor_sol_us, floor_actual_us, excess_us, excess_basis, sglang_us, score_pct_per_us, pct_if_removed, time_shift_us, why_hypothesis, falsifier_test, mechanism, evidence`
- kind: `total` (per shape and file), `busy` / `PDL-wait` / `gap` (per kernel), `role` (per role, carries the floors), `phase` (MoE stamps), `unassigned` (a floor term with no kernel). Where there are no stamps, clean_us says `not measured`, never 0.
- floors (`ft1_floors.py`): the terms of each problem's own `reference.speed_of_light_ns` (byte terms and FLOP terms, constants read from the module). The routing unknowns (task.yml `router_load` / `router_distinct`) are back-solved from the judge's own `speed_of_light_ns` of the board run. Per role in the shape's binding regime, so the role floors sum to the SOL. NOT ncu DRAM bytes (they undercount L2-resident weights: D0 correction). `floor_actual`: the same terms with THIS input's counted local routes / distinct experts (share 1.0).
- score: `score_pct_per_us = 100 x weight / (6 x L_load)`, `L_load` = sum of weight x clean time over the load's shapes, from P1 of the same file (TASK.md:52). `pct_if_removed = excess x score_pct_per_us`.
- time_shift_us (decode stack10 rows): stack10 - v2bw4 at the same shape and item (P1 paired median for totals, nsys rule A otherwise).
- why_hypothesis / falsifier_test: `ft1_why.py`, a hypothesis per role with its evidence id plus the cheap arm that would falsify it (windowB B2 items, Q-arms). The `mechanism` column (ncu / gpu-metrics) is labelled "mechanism, not cause".

## Pre-registered reading and gates (fixed 2026-10-30, before any data)
1. **Time = P1 only.** nsys, ncu and stamps split it; nothing they report is a time on its own. A per-kernel claim needs the nsys split (both rules shown) and, where present, the stamp numbers.
2. **GATE_FLOOR** (unit test + every report): for every shape and file, |sum of role floors - judge SOL| / SOL <= 1 %. PC: max deviation 2.7e-14 % on all 30 board shapes, and the components reproduce `reference.speed_of_light_ns` exactly on a routing grid.
3. **GATE_NSYS:** |nsys replay span - clean| / clean <= 3 % per shape and file, where clean = P1 median minus the replay overhead. Outside it, the shape's split is flagged `split distorted` and its per-kernel rows are not used for a decision.
4. **A/A:** `aa` vs `main` per shape. Above the judge noise band (decode 1 %, MoE 2 %, attention 2 %), that shape's absolute numbers are flagged. **Poller:** `nopoll` vs `main` the same way. A poller effect above the band means every P4-logged pass carries it: report it, then use `nopoll` as the reference.
5. **Clocks:** a pass with SwPowerCap in > 10 % of its busy samples, or a busy SM clock median < 1800 MHz, is CLOCK-PERTURBED. Its absolute us carry the clock; within-process ratios stay valid.
6. **Excess ranking** (report.md "Biggest losses"): role rows by `pct_if_removed` (nsys rule A). A role's rank counts only if rule B gives the same sign, and the shape passes GATE_NSYS.
7. **Why lines** stay hypotheses: they name the falsifier arm and the run promotes nothing. ncu node rows are "standalone (node replay)", +19 % over a clean replay in C7. Graph-mode durations are not timing (C7: 218-450 vs 69.9 us).
8. **Stamps** are lab builds. Each stamp number is shown with its stamp A/A (stamped vs unstamped graph, same process). A per-kernel stamp row counts only if |A/A| <= 1 % of the shape's total.
9. stack10 vs v2bw4 time-shift rows are descriptive. The submit decision stays with item 1's direct A/B (abstat), not FT-1.

## Box minutes (ESTIMATES; anchors MEASURED on the box: C7 0717 = 7 decode processes incl. 4 ncu + nsys in 2.3 min; s10 A/B 0710 = 7.2 min; STP 0640 = 2 processes in 17 s; s9 gate 0706 = 1.5 min; warm caches)
| group | est. min | line timeout |
|---|---|---|
| p0 | 2-3 | 15m |
| dec-p1 (3 processes; main with 3 sides + 36 checks) | 8-11 | 40m |
| dec-p1s (s10 stamp; TINY2 debug build staged locally, else a 2-4 min box compile) | 2-5 | 25m |
| dec-p2 (board, stack10, SGLang + gpu-metrics) | 9-12 | 45m |
| dec-p3 (node full ~88 results incl. d32f, graph 10, base subset) | 9-12 | 45m |
| moe-p1 / moe-p1s / moe-p2 / moe-p3 | 1.5 / 1 / 3 / 4 | 20m / 15m / 25m / 30m |
| att-p1 / att-p2 / att-p3 | 3 / 3 / 3 | 20m / 25m / 30m |
| report (cpu) | 1 | 10m |
| **total** | **~50-64 (decode ~29-40, MoE ~10, attention ~9, p0 + report ~4)** | |
The draft's ~65 holds as an upper estimate. Decode carries the risk: the SGLang decode baseline's prepare time on the box was never measured in a 3-side process.

## Run
Queue order: p0 first, then every P1 / P1s / P2 group, then the three P3 groups, then report (T3 2026-10-31, KernelLab zw must-fix 4: a base-clock ncu run must never precede clean timing; window B also puts the 4 guarded phase jobs right after p0). `ft1.sh` re-applies the box's standard clock lock (`-lgc 1980,1980` / `-lmc 3201,3201`, as `remote_dev.sh up`) after every base subset and on any TERM / INT / EXIT while it runs (`BASECLK`), and logs the clocks after it. Groups are independent: no `+` chains, a failed group leaves the others valid. Re-running a group skips its finished steps (`.done_<step>`); `FT1_FORCE=1` reruns them. Results: `h200/results/ft1/<p>/{p1,p2,p3}/`, `h200/results/ft1/p0/`. After the window: mirror `h200/results/ft1/`, then `python3 h200/spec/ft1/ft1_report.py <p>` (PC or box).
Local (PC) test hooks, never set by the queue lines: `FT1_SUBST=board=problems/<p>/submission.py` (swap a side's file; pins skipped) and `FT1_SHAPES=0,1`.

## Files
`ft1.sh` (job groups, P4 logger, process-group-safe steps), `ft1_drv.py` (GPU driver: time / prof), `ft1_common.py`, `ft1_floors.py`, `ft1_trace.py` (nsys), `ft1_stamps.py`, `ft1_ncu.py`, `ft1_gpumetrics.py`, `ft1_smi.py`, `ft1_why.py`, `ft1_pick.py`, `ft1_cap.py`, `ft1_report.py`, `make_s10_stamp.py` -> `cand_s10_stamp.py` (+ `.preflight.json`), `test_ft1.py`, `MD5SUMS`, `HANDOFF.md`.

## T3 landing changes (2026-10-31, after the builder; KernelLab zw / zzc, Yannic t265u Option 2)
- `ft1_common.NCU_SHAPES['decode']` += 5 (d32 FULL): window B Option 2 takes decode's phase split from these P3 reports at the desk, and the
  other four P3 shapes are all sliding.
- `ft1_pick.py`: `pick.json` gains `outside_top_n` (every kernel outside the top-N per side and shape, with `stem_profiled`: true when its stem is
  profiled anyway through the stem regex), and stderr names the kernel rows with NO phase data. Test `t_pick_outside`.
- `ft1.sh`: `BASECLK` + `restore_clocks` (must-fix 4); the queue order above; the `report` group prints `PHASE DATA MISSING: <key>` (and exits 1)
  for every window-B phase job the Option 2 guard SKIPPED (`h200/results/ft_phase/<key>/guard.txt`) whose FT-1 P3 has no finished `ncu_node`
  report (KernelLab zze R1).
- Reading rule (KernelLab 31a nits): the `clocks after restore` line is an IDLE read, not a lock readback. The window's clock gate is read once,
  at the VM start. So the moe / att P3 ncu passes (run after dec-p3's base subset) count as absolute only if dec-p3's restore logged OK AND
  the P4 100 ms log of the next group shows the usual clock under load. A SIGKILLed base run (timeout -k) runs no trap; only P4 shows it.
