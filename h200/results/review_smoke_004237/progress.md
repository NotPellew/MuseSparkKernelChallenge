| exp | phase | status | wall s | metrics |
|---|---|---|---|---|
| env.selftest_stats | P0 | ok | 2.0 |  |
| env.triton_smoke | P0 | ok | 1.5 | triton_ok=1 |
| moe.lab.sat_imports | P0 | skipped | 0.0 |  |
| bf16.sat.calib.submission | P1 | ok | 16.5 | speedup=0.265 judge_speedup=1.192 ours_time_median_dpct=323.7 ours_time_mean_abs_dpct=323.1 |
| moe.calib.sat_bf16nw | P1 | ok | 5.5 | speedup=0.4997 judge_speedup=1.578 ours_time_median_dpct=216.3 ours_time_mean_abs_dpct=217.4 |
| moe.tournament_sat_hyb/cand_tune3_frozen_bf16nw.296cb762 | P2 | ok | 0.0 | speedup=0.4997 judge_speedup=1.578 ours_time_median_dpct=216.3 ours_time_mean_abs_dpct=217.4 |
| moe.tournament_sat_hyb/10_hyb_r6_c6big | P2 | ok | 6.0 | speedup=0.4978 judge_speedup=1.578 ours_time_median_dpct=222.1 tests_passed=5 ours_time_mean_abs_dpct=218.8 fused=fused path ok |
| moe.tournament_sat_hyb | P2 | ok | 6.0 | best=10_hyb_r6_c6big best_vs_incumbent=0.9961 n=2 incumbent=cand_tune3_frozen_bf16nw.296cb best_speedup=0.4978 incumbent_speedup=0.4997 |
| bf16.sat.tournament/submission.4b1fbcd4 | P2 | ok | 0.0 | speedup=0.265 judge_speedup=1.192 ours_time_median_dpct=323.7 ours_time_mean_abs_dpct=323.1 |
| bf16.sat.tournament/10_r2g | P2 | ok | 17.0 | speedup=0.2621 judge_speedup=1.279 ours_time_median_dpct=366 tests_passed=9 ours_time_mean_abs_dpct=354.3 |
| bf16.sat.tournament | P2 | ok | 17.0 | best=10_r2g best_vs_incumbent=0.994 n=2 incumbent=submission.4b1fbcd4 best_speedup=0.2621 incumbent_speedup=0.265 |
