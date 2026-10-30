# HANDOFF: FT-2 (`h200/spec/ft2/`) + all-kernel phase pass (`h200/spec/ft_phase/`)   (T3 builder, Sonnet high, 2026-10-30 ~23:30 CET)

Nothing here has run on the H200. No VM/box start, no okc, no git commit by this builder. `h200/spec/ft1/` was only READ (its column set, rule A/B, marker idea).
Status of each piece is in `README.md` (ft2 / ft_phase). Files + md5: `MD5SUMS` (this dir) and `../ft2/MD5SUMS`.

## What is where
- `ftdrv.py` one process per (problem, candidate): `list | warm | time | nsys | ncu`; judge-like loop with a READ-ONLY `torch.sum` flush (512 MB); marker kernels (`torch.cuda._sleep` -> `spin_kernel`): 3 per iteration (gate, start, end) + 6 back-to-back between shapes.
- `ftlib.py` CSV schema (= FT-1's COLS), floors (+ prefill component split), trace cutting, exclusive time rule A + B, gaps, nvidia-smi busy-only summary. `nsys_report.py` trace -> kernels / gaps / shapes tables.
- `phase_attr.py` SASS -> phases (+ stall-reason rows); `phase_report.py` schedule + sass export + clean times -> `phase_<key>_c<N>.csv/.md`, `phase_agg`, `kernel_stats`; `pick_top.py`; `gm_summary.py`; `ftsh.sh` (step runner with the TERM trap, tool discovery, candidate sha256 check, ncu exports).
- `phase.sh <key> [passes]` (6 keys + `stamp`), `../ft2/ft2.sh <bf16|prefill> [passes]`, `../ft2/ft2_report.py`.
- Tests: `test_ftlib.py` (runs `test_phase_attr.py` too). CPU only.

## Decisions you may want to overrule
1. CSV columns follow FT-1's `COLS` exactly so the tables concatenate; FT-2 writes `not measured` for SGLang / why / falsifier / mechanism.
2. `clean_us` of a total = P1 p50 minus the replay overhead (FT-1's convention); the G2 gate compares the nsys span with it (not span + overhead).
3. bf16 per-kernel floor sits only on the main (largest) node; prefill uses 4 component groups by kernel-name heuristic (`ftlib.prefill_group`).
4. Phase shares are warp-weighted PC-sampling shares, `dequant` = ALU opcodes inside an MMA loop (upper bound), phase us = share x nsys clean kernel time; label "ncu-proportion x clean time" on every row.
5. The nsys replay cut uses spin-kernel markers (not FT-1's `_replica_flush` / `_ft1_marker`), so `kernels_n.csv` is from this code path, not shared with FT-1.
6. FT-2 / phase jobs are > 20 min lines (35 / 45 / 30 m); the queue header says <= 20 min per job. Reason: one job per problem as asked, resumable (`.done_*` markers, `--resume`).

## What ran locally (RTX 5070 Ti sm_120, `dev/gpurun`, 2026-10-30 ~23:40 CET)
`ft2.sh bf16 all` with OUT=/tmp/ftp/ft2loc REPS=8: P0 (ncu counters detected BLOCKED, gpu-metrics detected unsupported: both skipped with a message), P1 A+B (30 shapes, route tables identical), P2 nsys node trace with separators (30 shapes x 25 replays cut correctly, 0 odd replays), report (70 rows, FT-1 columns). G2 flagged 7 shapes locally (nsys span 3-18 % above P1 clean on a 5070 Ti at 8 reps: tiny kernels, expected; the gate labels, it does not edit). `test_ftlib.py` passes (CPU). The ncu pass and phase_report on a REAL multi-shape ncu report never ran (counters blocked).

## NOT built / NOT tested (be honest about these)
- Everything GPU-side on Hopper: the local box is sm_120 (RTX 5070 Ti): no wgmma, `RmProfilingAdminOnly=1` (ncu counters AND nsys gpu-metrics blocked: ERR_NVGPUCTRPERM), so the ncu step (sections, `--kernel-name regex:`, `--graph-profiling node` with the spin markers, the source-page export of a multi-result report, the raw page columns `launch__*`) was never executed here. The SASS reader and phase classifier ARE tested on real exports from the box (`h200/results/s8d_ncu/sec.sass.csv`, attention `fullq8/results/ncu_base_s0.sass.csv`).
- The ncu result list <-> shape cut relies on ncu profiling the `spin_kernel` (regex `spin_kernel` is how `ncu_proj/run_ncu.sh` already selected it on the box) and on the node results being in launch order; if ncu orders parallel branches differently the ordinal -> nsys-kernel alignment falls back to name matching (`align_times`, flagged `how`).
- No script compares the stamp phases with the ncu-proportion phases (the 15-point agreement test in the README); the stamp steps only run the existing decode (`stamp_drv.py` + `stamp_sum.py`) and MoE (`stp_run.py`) probes and keep their outputs. Source-line (CUDA) attribution is not built: the attribution is SASS-only (`--import-source yes` keeps the source in the report for a human).
- The in-prepare lab of the bf16 hybrid may choose different routes per process (prepare takes 85-260 s); the job records each process's route table (`meta_time_*.json`, check G5) but cannot pin it.
- gpu-metrics sqlite schema (`gm_summary.py`) is written from the nsys docs, not tested on a real file.
- ncu `--set full` on prefill kernels with GB-sized KV caches: save/restore time per pass unknown (CLAIMED fine; the P3 timeout is 25 min, per-step, and partial results are kept).

## Resume / rerun
Same command again (markers skip finished passes; `FORCE=1` reruns). A kill leaves clocks untouched (`--clock-control none` only).
Box-minute estimates and the proposed cap are in the final report to the orchestrator and in the READMEs (CLAIMED, from prepare times in the okc logs).
