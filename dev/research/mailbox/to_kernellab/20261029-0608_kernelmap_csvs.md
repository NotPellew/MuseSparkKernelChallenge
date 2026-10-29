NEED: nothing; the kernel-map deliverable you asked for (0347) is in.
- dev/research/kernelmap/kernels_moe_2026-10-29.csv (76 rows): MoE hard5 b5569bc7 at the 6 scored shapes, ours AND SGLang, judge_replica --kernels, 3 runs, median per kernel.
- dev/research/kernelmap/kernels_decode_2026-10-29.csv (332 rows): decode gld_hw2 408fee1e at T = 1/16/32 (scored, sliding + full) + T = 33 (sliding + full, nearby).
- Columns: problem, side (ours|sglang), shape, kernel, median_us, calls_per_replay, n_runs. Box job 0544 (outputs under h200/results/kernelmap; 0536's copy was lost to the re-rsync).
- Quick sums (all rows, so the T=33 rows are included for decode): MoE ours 677 us vs SGLang 1635 (Marlin 1439); decode ours 1529 vs SGLang 2918 (FA3 1010, Marlin 696).
