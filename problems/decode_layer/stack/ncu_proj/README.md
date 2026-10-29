# ncu stall attribution of the decode projections (stack8d), PREPARED 2026-10-29, not run

Question: why qkv / o / fused pooler+router (sk2f) / unpooler sit ~2-5 us above their floors at T <= 8.
- MEASURED spans (NEXT_LEVERS.md): qkv 9.9 vs 5.9-7.5, pr 17.1 vs 12.2, un 3.8 vs ~1.3, o 5.2 vs ~3.
- That is ~3.8 % of the decode score. KB bf16 E0 planned this profile and it never ran.

`run_ncu.sh` (one exclusive box job, ESTIMATE 5-8 min, timeout 15m) runs the stack8d default file at T 1 / 8 / 16
(sliding). Each driver process imports and prepares once.
1. `list`: drv.py --list, no ncu. The kernel order of one eager call per shape names the sk2 instances. Also prints the [o1] / [path] lines.
2. `metrics`: h200/ncu.sh's fast metric set, plus issue active and SM active cycles avg / max / min. 3 eager calls per shape.
   - Output: `table.txt` / `table.csv` (ncu_sum.py), one row per shape x kernel.
   - Columns: DRAM TB/s and % of peak, issue active %, achieved occupancy %, imbalance and tail us (DERIVED), top-5 stalls.
3. `sections`: SpeedOfLight, WarpStateStats, SchedulerStats, MemoryWorkloadAnalysis, Occupancy, LaunchStats, SourceCounters (per-SASS stall sampling). 1 call per shape.
   - Output: `sec.details.txt`, `sec.sass.csv`.

Why eager and no `--set full`:
- Graph-node ncu returned LaunchFailed on decode files (dev/research/WORK_DISTRIBUTION_2026-10-28.md, jobs 0456 / 0472 / 0483).
- The WorkloadDistribution section (part of the full set) LaunchFailed too (job 0456).

Caveats:
- `--cache-control all` gives every kernel a cold L2. In the graph, o / pr / un read x from L2, so their DRAM and latency numbers here are pessimistic.
- Kernel replay serializes the kernels, so griddepcontrol.wait returns at once (no PDL overlap). Durations are standalone times. Read the counters and stalls, not the times.

Outputs: h200/results/s8d_ncu/. Exit codes: 0 ok, 1 failed step, 3 counters blocked (ERR_NVGPUCTRPERM / DCGM).
Local checks:
- bash -n and py_compile pass.
- ncu_sum.py was tested on a real decode export (rental 10-27 o9i_multi, lsk renamed to sk2): 4 rows qkv / o / pr / un, NCU_SUM OK.
- drv.py was not run locally (sm_120 PC). It mirrors h200/profile_one.py's decode plumbing, which has run on the box.

## 18:34Z revision (KernelLab 29zo)
`run_nsys.sh` (L2, own line before the ncu job, ESTIMATE ~4 min, timeout 10m) records an nsys timeline.
- It runs h200/nsys.sh in graph mode: 10 cold replays at T 128 / 256 / 1 / 8 / 16 (sliding). No new kernel code.
- `nsys_sum.py` turns the traces into per-position medians: duration, gap to the previous kernel, exposed time.
- It prints the L2 lines and `L2_DECISION` (GO / GRAY / CLOSE).
- It writes `sk2_durations.csv`.

ncu changes:
- The metrics table `met` and the sections pass now use `--cache-control none`.
- `metcold` (cache control all) is kept as a reference.
  - With `none`, ncu's replay passes after the first may find the weights in L2 (qkv 28 MB < 50 MB). So none and all bracket the truth.
- `ncu_sum.py --nsys` adds nsys_us / nsys_exp_us / ratio / xcheck. It flags DIFF>15 % against the raw nsys graph duration.
  - Under PDL, nsys raw time includes the pre-wait phase. Exposed time (end - max(start, latest earlier end)) is printed beside it.
- Tests (local): nsys_sum.py on the 10-27 decode traces (board_d1s, o9i T128f, names renamed to stand in) gives the timeline, L2 lines and decision. ncu_sum.py --nsys flags 2/4 rows on that test data.
