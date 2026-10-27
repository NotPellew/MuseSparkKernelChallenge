| exp | phase | status | wall s | metrics |
|---|---|---|---|---|
| moe.lab.sat_imports | P0 | skipped | 0.0 |  |
| moe.calib.sat_bf16nw | P1 | ok | 5.5 | speedup=0.4996 judge_speedup=1.578 ours_time_median_dpct=215.7 ours_time_mean_abs_dpct=217.4 |
| moe.tournament_sat_hyb/cand_tune3_frozen_bf16nw | P2 | ok | 0.0 | speedup=0.4996 judge_speedup=1.578 ours_time_median_dpct=215.7 ours_time_mean_abs_dpct=217.4 |
| moe.tournament_sat_hyb/10_hyb_r6_c6big | P2 | ok | 6.0 | speedup=0.4954 judge_speedup=1.578 ours_time_median_dpct=222.1 tests_passed=5 ours_time_mean_abs_dpct=220.3 |
| moe.tournament_sat_hyb | P2 | ok | 6.0 | best=10_hyb_r6_c6big best_vs_incumbent=0.9915 n=2 incumbent=cand_tune3_frozen_bf16nw best_speedup=0.4954 incumbent_speedup=0.4996 |
| moe.lab.sat_bulkring | P2 | skipped | 0.0 |  |
| moe.ncu.sat_inc_bs32 | P3 | skipped | 0.0 |  |
| moe.sat_xd_r7_vs_r6 | P2 | ok | 27.5 | speedup=1.003 tests_passed=5 |
