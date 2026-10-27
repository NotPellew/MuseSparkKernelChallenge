| exp | phase | status | wall s | metrics |
|---|---|---|---|---|
| env.selftest_stats | P0 | ok | 2.0 |  |
| env.triton_smoke | P0 | ok | 1.5 | triton_ok=1 |
| moe.lab.sat_imports | P0 | skipped | 0.0 |  |
| bf16.sat.calib.submission | P1 | ok | 16.5 | speedup=0.2641 ci_raw_lo=0.264 judge_speedup=1.192 ours_time_median_dpct=330.1 ours_time_mean_abs_dpct=324.4 |
| moe.calib.sat_bf16nw | P1 | ok | 5.5 | speedup=0.4984 ci_raw_lo=0.4805 judge_speedup=1.578 ours_time_median_dpct=215.8 ours_time_mean_abs_dpct=218.2 |
| moe.tournament_sat_hyb/cand_tune3_frozen_bf16nw.296cb762 | P2 | ok | 0.0 | speedup=0.4984 ci_raw_lo=0.4805 judge_speedup=1.578 ours_time_median_dpct=215.8 ours_time_mean_abs_dpct=218.2 |
| moe.tournament_sat_hyb/10_hyb_r6_c6big | P2 | ok | 6.0 | speedup=0.497 ci_raw_lo=0.4774 judge_speedup=1.578 ours_time_median_dpct=222.6 tests_passed=5 ours_time_mean_abs_dpct=219.3 fused=fused path ok |
| moe.tournament_sat_hyb | P2 | ok | 6.0 | best=10_hyb_r6_c6big best_vs_incumbent=0.9973 n=2 incumbent=cand_tune3_frozen_bf16nw.296cb best_speedup=0.497 incumbent_speedup=0.4984 |
| bf16.sat.tournament/submission.4b1fbcd4 | P2 | ok | 0.0 | speedup=0.2641 ci_raw_lo=0.264 judge_speedup=1.192 ours_time_median_dpct=330.1 ours_time_mean_abs_dpct=324.4 |
| bf16.sat.tournament/10_r2g | P2 | ok | 17.0 | speedup=0.2621 ci_raw_lo=0.2618 judge_speedup=1.279 ours_time_median_dpct=366 tests_passed=9 ours_time_mean_abs_dpct=354.4 |
| bf16.sat.tournament | P2 | ok | 17.0 | best=10_r2g best_vs_incumbent=0.9972 n=2 incumbent=submission.4b1fbcd4 best_speedup=0.2621 incumbent_speedup=0.2641 |
| bf16.sat.ncu.r2g_multi | P3 | skipped | 0.0 |  |
| moe.lab.sat_bulkring | P2 | skipped | 0.0 |  |
| moe.ncu.sat_inc_bs32 | P3 | skipped | 0.0 |  |
| env.nsys_smoke | P3 | ok | 3.5 | nsys_status=ok |
| bf16.sat.battery_topo | P3 | skipped | 0.0 |  |
| bf16.sat.nearby.r2g | P2 | skipped | 0.0 |  |
| moe.sat_xd_r7_vs_r6 | P2 | ok | 27.5 | speedup=1.002 ci_raw_lo=1.001 tests_passed=5 |
