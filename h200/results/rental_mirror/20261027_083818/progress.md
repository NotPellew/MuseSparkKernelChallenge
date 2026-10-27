| exp | phase | status | wall s | metrics |
|---|---|---|---|---|
| env.selftest_stats | P0 | ok | 11.0 |  |
| env.probe_gpu | P0 | ok | 7.5 | one_us_gate=3.232 two_us_gate=4.48 overhead_us_gate=1.984 one_us_nogate=3.232 |
| env.triton_smoke | P0 | ok | 2.5 | triton_ok=1 |
| attention.nx.r9.nearby.r10e | P2 | ok | 398.7 | speedup=2.284 ci_raw_lo=2.244 judge_speedup=2.049 ours_time_median_dpct=-0.32 sglang_time_median_dpct=4.83 nearby_geomean=2.174 ours_time_mean_abs_dpct=1.79 nearby_min=1.671 |
| attention.nx.r9.san.wv9 | P2 | ok | 270.6 | san_fB16_memcheck=0 san_fB16_synccheck=0 san_fB16_verdict=CLEAN san_fB1_memcheck=0 |
| attention.nx.r9.wide_vs_r10e | P2 | ok | 219.6 | speedup=0.9584 ci_raw_lo=0.9552 |
| env.ncu_smoke | P3 | ok | 0.5 | ncu_status=ok |
| moe.nx.ncu.board_multi | P3 | ok | 71.5 | ncu_multi_shapes=4 ncu_multi_kernels=12 ncu_bs_1_load_decode_1_shard_us=37.15 ncu_bs_1_load_decode_1_shard_tbps=2.05 |
| moe.nx.r9.ncu_full_bs256 | P3 | ok | 18.0 |  |
| bf16.nx.r9.ncu_m128 | P3 | ok | 119.1 | ncu_multi_shapes=8 ncu_multi_kernels=10 ncu_qkv128_us=19.3 ncu_qkv128_tbps=2.74 |
| attention.nx.r9.ncu_full_wv9_fB16 | P3 | ok | 21.0 | ncu_kernels=1 ncu_total_us=114.1 |
| decode.nx.r9.nearby.o9i | P2 | ok | 486.2 | speedup=1.562 ci_raw_lo=1.548 judge_speedup=1.734 ours_time_median_dpct=9.99 sglang_time_median_dpct=5.3 nearby_geomean=1.787 ours_time_mean_abs_dpct=9.99 nearby_min=1.428 csl2=C1 + SL2 built as one module i swv=SL + WV8 + WV9 + merge_t built |
| attention.nx.r9.ncu_multi_verify | P3 | ok | 13.5 | ncu_multi_shapes=4 ncu_multi_kernels=11 ncu_batch_1_ctx_80000_dist_c_us=23.04 ncu_batch_1_ctx_80000_dist_c_tbps=1.45 |
| prefill.nx.r9.ncu_ck | P3 | ok | 161.1 | ncu_multi_shapes=2 ncu_multi_kernels=52 ncu_batch_4_ctx_80000_dist_s_us=2048 ncu_batch_4_ctx_80000_dist_s_tbps=1.33 |
| moe.nx.r9.nearby.r17fe | P2 | ok | 23.5 | speedup=1.466 ci_raw_lo=1.457 judge_speedup=1.912 ours_time_median_dpct=-1.93 sglang_time_median_dpct=0.43 ours_time_mean_abs_dpct=1.93 fused=fused path ok |
| moe.nx.r9.san.r17fe | P2 | ok | 913.9 | san_bs16_racecheck=0 san_bs16_racecheck_other=0 san_bs16_synccheck=0 san_bs16_verdict=CLEAN |
| prefill.nx.r9.san.r10f4 | P2 | ok | 102.5 | san_t753_racecheck=nan san_t753_memcheck=33 san_t753_verdict=ERRORS san_t3012_racecheck=nan |
| prefill.nx.r9.lab4 | P2 | ok | 78.0 | speedup=1.7 ci_raw_lo=1.607 judge_speedup=1.465 ours_time_median_dpct=-9.65 ours_time_mean_abs_dpct=9.65 lab_start=LAB start: prepare elapsed 59. lab_ck_753=LAB ck T=753#0 cold [127, 40,  |
| moe.nx.r9.lab.r16c_dfz | P2 | ok | 82.5 | speedup=1.972 ci_raw_lo=1.85 judge_speedup=1.912 ours_time_median_dpct=2.67 ours_time_mean_abs_dpct=6.66 fused=fused path ok lab_bs256=bs256 experts=[27, 23, 26] FUL lab_bs1=bs1 experts=[3, 2, 2] FULL R1= |
| decode.nx.r9.ncu_multi | P3 | ok | 72.0 | ncu_multi_shapes=3 ncu_multi_kernels=49 ncu_batch_16_ctx_80000_dist__us=435.8 ncu_batch_16_ctx_80000_dist__tbps=2.27 |
| env.nsys_smoke | P3 | ok | 0.5 | nsys_status=ok |
| decode.nx.r9.nsys_T128f | P3 | ok | 23.0 | nsys_span_us=384.4 |
| prefill.nx.r9.nearby.r10f4 | P2 | ok | 31.5 | speedup=1.446 ci_raw_lo=1.439 judge_speedup=1.465 ours_time_median_dpct=-12.09 sglang_time_median_dpct=-15.49 nearby_geomean=1.367 ours_time_mean_abs_dpct=12.09 nearby_min=1.218 val_moe16k=ok val_moe3012=ok |
| bf16.nx.calib.board | P1 | ok | 23.5 | speedup=1.377 ci_raw_lo=1.374 judge_speedup=1.351 ours_time_median_dpct=2.74 sglang_time_median_dpct=5.22 ours_time_mean_abs_dpct=4.46 |
| bf16.nx.r9.sweep_s1 | P2 | ok | 97.0 | speedup=1.37 ci_raw_lo=1.366 judge_speedup=1.351 ours_time_median_dpct=4.89 ours_time_mean_abs_dpct=4.98 r9_table={('pooler', 1): ('lzk', (2, 1, |
| moe.nx.r9.ncu_dfz_k1 | P3 | ok | 37.0 | ncu_multi_shapes=2 ncu_multi_kernels=6 ncu_bs_256_load_verify_32_sh_us=362.1 ncu_bs_256_load_verify_32_sh_tbps=1.93 |
| decode.nx.r9.nsys_T8f | P3 | ok | 22.5 | nsys_span_us=157 |
| attention.nx.duel_r4a_vs_board_d1 | P2 | ok | 83.5 | speedup=1.049 ci_raw_lo=1.044 |
| moe.nx.nearby.board | P2 | ok | 35.5 | speedup=1.532 ci_raw_lo=1.514 judge_speedup=1.912 ours_time_median_dpct=-1.26 sglang_time_median_dpct=1.03 nearby_geomean=1.905 ours_time_mean_abs_dpct=1.26 nearby_min=1.019 fused=fused path ok |
| moe.nx.stress.board_512 | P2 | ok | 20.0 | stress=ALL OK |
| bf16.nx.nearby.board | P2 | ok | 24.0 | nearby_geomean=1.362 nearby_min=0.9322 |
| attention.nx.r9.nsys_sv1 | P3 | ok | 12.5 | nsys_span_us=9.66 |
| decode.nx.lab.chain_tax | P2 | ok | 39.5 | ct_plain=94.45 ct_pdl=92.91 ct_sum_iso=86.9 ct_ideal=43.53 |
| prefill.nx.ncu.board_fa3_s7 | P3 | ok | 27.0 |  |
| decode.nx.nearby.board | P2 | ok | 27.5 | speedup=1.656 ci_raw_lo=1.644 judge_speedup=1.734 ours_time_median_dpct=-3.28 sglang_time_median_dpct=7.21 nearby_geomean=1.804 ours_time_mean_abs_dpct=3.28 nearby_min=1.445 |
| prefill.nx.nearby.board | P2 | ok | 24.0 | speedup=1.446 ci_raw_lo=1.438 judge_speedup=1.465 ours_time_median_dpct=-11.73 sglang_time_median_dpct=-15.11 nearby_geomean=1.367 ours_time_mean_abs_dpct=11.73 nearby_min=1.221 val_moe16k=ok val_moe3012=ok |
| attention.nx.nearby.board | P2 | ok | 62.5 | speedup=1.995 ci_raw_lo=1.985 judge_speedup=2.049 ours_time_median_dpct=-0.2 sglang_time_median_dpct=8.43 nearby_geomean=2.169 ours_time_mean_abs_dpct=3.15 nearby_min=1.648 |
| decode.nx.nsys.board_d1s | P3 | ok | 22.5 | nsys_span_us=81.28 |
| prefill.nx.ncu.board_multi | P3 | ok | 60.0 | ncu_multi_shapes=3 ncu_multi_kernels=80 ncu_batch_1_ctx_80000_dist_s_us=743.9 ncu_batch_1_ctx_80000_dist_s_tbps=1 |
| bf16.nx.nearby.board_edges | P2 | ok | 18.5 | speedup=1.089 ci_raw_lo=1.084 |
| moe.nx.calib.board | P1 | ok | 28.0 | speedup=2.001 ci_raw_lo=1.99 judge_speedup=1.912 ours_time_median_dpct=-4.58 sglang_time_median_dpct=0.48 ours_time_mean_abs_dpct=6.25 fused=fused path ok |
| attention.nx.calib.board | P1 | ok | 248.1 | speedup=2.154 ci_raw_lo=2.149 judge_speedup=2.049 ours_time_median_dpct=1.53 sglang_time_median_dpct=9 ours_time_mean_abs_dpct=3.6 |
| decode.nx.calib.board | P1 | ok | 30.0 | speedup=1.852 ci_raw_lo=1.842 judge_speedup=1.734 ours_time_median_dpct=-3.16 sglang_time_median_dpct=3.19 ours_time_mean_abs_dpct=2.9 |
| prefill.nx.calib.board | P1 | ok | 18.5 | speedup=1.484 ci_raw_lo=1.474 judge_speedup=1.465 ours_time_median_dpct=-9.22 sglang_time_median_dpct=-12.77 ours_time_mean_abs_dpct=9.47 val_moe16k=ok val_moe3012=ok |
| bf16.nx.ncu.sglang_poo256 | P3 | ok | 15.5 | ncu_kernels=1 ncu_total_us=32.03 |
| lab.icache_cluster_dram_cuda | P4 | ok | 116.6 |  |
| lab.cupti_counters | P4 | ok | 19.0 |  |
| lab.dram_launch_recheck | P4 | ok | 10.5 |  |
