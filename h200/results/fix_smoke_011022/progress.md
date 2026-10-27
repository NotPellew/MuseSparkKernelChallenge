| exp | phase | status | wall s | metrics |
|---|---|---|---|---|
| env.selftest_stats | P0 | ok | 2.0 |  |
| env.probe_gpu | P0 | ok | 6.0 | one_us_gate=4.096 two_us_gate=4.096 overhead_us_gate=4.096 one_us_nogate=4.096 |
| env.triton_smoke | P0 | ok | 1.5 | triton_ok=1 |
| moe.lab.sat_imports | P0 | skipped | 0.0 |  |
| bf16.sat.calib.submission | P1 | ok | 16.5 | speedup=0.264 ci_raw_lo=0.2634 judge_speedup=1.192 ours_time_median_dpct=336.8 ours_time_mean_abs_dpct=325 |
| moe.calib.sat_bf16nw | P1 | ok | 5.5 | speedup=0.5003 ci_raw_lo=0.4813 judge_speedup=1.578 ours_time_median_dpct=216.3 ours_time_mean_abs_dpct=217 |
| moe.tournament_sat_hyb/cand_tune3_frozen_bf16nw.296cb762 | P2 | ok | 0.0 | speedup=0.5003 ci_raw_lo=0.4813 judge_speedup=1.578 ours_time_median_dpct=216.3 ours_time_mean_abs_dpct=217 |
| moe.tournament_sat_hyb/10_hyb_r6_c6big | P2 | ok | 6.0 | speedup=0.4963 ci_raw_lo=0.4773 judge_speedup=1.578 ours_time_median_dpct=223 tests_passed=5 ours_time_mean_abs_dpct=219.8 fused=fused path ok |
| moe.tournament_sat_hyb | P2 | ok | 6.0 | best=10_hyb_r6_c6big best_vs_incumbent=0.992 n=2 incumbent=cand_tune3_frozen_bf16nw.296cb best_speedup=0.4963 incumbent_speedup=0.5003 |
| bf16.sat.tournament/submission.4b1fbcd4 | P2 | ok | 0.0 | speedup=0.264 ci_raw_lo=0.2634 judge_speedup=1.192 ours_time_median_dpct=336.8 ours_time_mean_abs_dpct=325 |
| bf16.sat.tournament/10_r2g | P2 | ok | 17.5 | speedup=0.2613 ci_raw_lo=0.2609 judge_speedup=1.279 ours_time_median_dpct=371.7 tests_passed=9 ours_time_mean_abs_dpct=355.1 |
| bf16.sat.tournament | P2 | ok | 17.5 | best=10_r2g best_vs_incumbent=0.9947 n=2 incumbent=submission.4b1fbcd4 best_speedup=0.2613 incumbent_speedup=0.264 |
| env.ncu_smoke | P3 | skipped | 2.0 | ncu_status=blocked |
| bf16.sat.ncu.r2g_multi | P3 | skipped | 0.0 |  |
| moe.lab.sat_bulkring | P2 | skipped | 0.0 |  |
| moe.ncu.sat_inc_bs32 | P3 | skipped | 0.0 |  |
| env.nsys_smoke | P3 | ok | 3.5 | nsys_status=ok |
| bf16.sat.battery_topo | P3 | skipped | 0.0 |  |
| bf16.sat.nearby.r2g | P2 | skipped | 0.0 |  |
| moe.sat_xd_r7_vs_r6 | P2 | ok | 27.5 | speedup=1.002 ci_raw_lo=1 tests_passed=5 |
