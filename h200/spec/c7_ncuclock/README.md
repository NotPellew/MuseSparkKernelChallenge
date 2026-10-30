# C7: ncu clock check + in-context graph-profiling test (K6, KernelLab 30i / combined plan 30k)

One exclusive box job, ~6-10 min: `bash h200/spec/c7_ncuclock/c7.sh` (defaults: cand_stack8d.py, T1 sliding
`batch 1, ctx 80000, layer sliding, page 1, dist soft`). Outputs `h200/results/c7_ncu_clock/` (`summary.txt` = the table).
Driver `c7_drv.py` builds the candidate and captures the CUDA graph as the judge does (replica_core), then optionally event-times
cold-L2 replays and/or opens K profiler ranges (flush, replay, sync). Steps: (1) event timing 200 replays, no profiler;
(2) nsys.sh graph replays; (3) ncu `--graph-profiling node`, `--clock-control base` vs `none`; (4) ncu `--graph-profiling graph`,
`none` and `base`; (5) graph mode via `--nvtx-include c7_replay_0/` (fallback only). Each step has an nvidia-smi `-lms 100`
log (`clk_<step>.csv`). Metrics: gpu__time_duration.sum, sm__cycles_elapsed.avg.per_second, sm__cycles_elapsed.avg,
sm__cycles_active.avg, gpc__cycles_elapsed.max, dram__bytes_read/write.sum. `--cache-control all` in all ncu runs.
A failing ncu step does not stop the job: the failure IS the result (LaunchFailed on decode graph-node is known, WORK_DISTRIBUTION_2026-10-28).

## Pre-registered reading (fixed before the run)
Let F_smi = nvidia-smi SM clock (busy samples), F_none/F_base = `sm__cycles_elapsed.avg.per_second` of the same kernels.
1. F_smi ~ 1830 (flat) and F_none ~ 1750-1830: ncu `none` reads the real clock; the 1.75-1.80 GHz seen earlier is a cycles/duration
   artefact of the ~2 us fixed overhead, not a real downclock.
2. F_base clearly below F_none (base clock locked by ncu, typically ~1.1-1.6 GHz): every earlier `--clock-control base` duration/ratio
   carries factor F_none/F_base on the SM-bound part (memory-bound kernels scale less). The node base/none table gives the per-kernel
   factor; Sigma-node ratio is the summary. If base ~ none, no correction needed.
3. Sum of node durations (none) vs event-timed graph and vs nsys: the gap = PDL overlap + launch gaps + ncu fixed ~2 us per kernel
   (D-NCU-PROJ). Node-mode DRAM MB vs graph-mode DRAM MB = cold-L2 pessimism of node mode.
4. Graph mode: if `graph_*` returns a result, note what it reports (one workload row? duration vs event time? DRAM bytes) and whether
   its duration is closer to the event-timed replay than the node sum. If graph mode fails, say which error (LaunchFailed /
   unsupported with PDL / needs NVTX) and whether the nvtx variant saves it. If it works only via nvtx, use that going forward.
5. If node mode itself LaunchFails on stack8d, the clock comparison (a) falls back to nothing here: report it and rerun (a) on
   `--mode eager` (profile_one.py) as follow-up; do not infer from the graph run.
Differences below judge noise (1% decode) are not findings.
