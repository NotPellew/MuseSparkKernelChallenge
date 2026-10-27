# r21 (fsk) H200 requests — Opus MoE small-batch agent, 2026-10-27 evening. Optional; queue only if time allows.

Sync first: `bash h200/remote_dev.sh sync okc-h200 problems/moe_w4a16`. From the repo root, `R=problems/moe_w4a16/r21`.

## Q1 (10 min): r21b lab on real sm_90 (the same file as the judge check)
`bash h200/remote_dev.sh run okc-h200 --timeout 12m -- python3 problems/moe_w4a16/r20/run_lab.py $R/cand_r21b_lab.py 2>&1 | tee $R/logs/h200_r21b.log`
- Prints:
  - `[smb]` stream probes over the touched experts' bytes, TMA vs LDG, contiguous vs interleaved, 36 vs 64 KB ops, plus a
    512 MB calibration;
  - `FULL` (B = r19 board vs fsk) and `MAIN` (fsk main alone, loads-only probe) rows per size.
- Only needed if the judge check of the same file has not answered H1-H5 (NOTES r21 section), or for a second node
  sample of H1.

## Q2 (8 min): ncu of fsk main + the board's K1 / K2 at bs1 / 8 (eager driver, one process)
Lock clocks first (`nvidia-smi -lgc 1980,1980`, as h200/ncu.sh assumes), then:
`bash h200/remote_dev.sh run okc-h200 --timeout 10m -- ncu --clock-control none --cache-control all -k regex:"fsk_main|moe_gemm" -c 8 --metrics lts__t_sector_hit_rate.pct,lts__t_sector_op_read_hit_rate.pct,dram__bytes_read.sum,gpu__time_duration.sum,smsp__issue_active.avg.pct_of_peak_sustained_active,smsp__average_warp_latency_issue_stalled_barrier,smsp__average_warp_latency_issue_stalled_long_scoreboard --csv python3 problems/moe_w4a16/r21/prof_fsk.py problems/moe_w4a16/r21/cand_r21_dev.py 1 8 2>&1 | tee problems/moe_w4a16/r21/logs/h200_ncu_fsk.log`
- Answers:
  - (a) fsk main's issue utilisation and barrier / long-scoreboard stalls at bs1 / 8;
  - (b) the board K2 (`moe_gemm<..., false, ...>`) L2 read hit rate, i.e. whether K1's inter stays in L2. The cache
    is flushed before every profiled kernel, so the inter part is pessimistic. Read the K2 L2 hit rate together with
    the K1 / K2 dram bytes (inter = bs x 8 x 8 KB).
