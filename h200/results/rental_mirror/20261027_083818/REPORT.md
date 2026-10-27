# H200 rental report: 20261027_083818

48 result lines; source /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/rental_mirror/20261027_083818

## Environment

- GPU **NVIDIA H200**, driver 580.173.02, SM clock 1830 MHz (max 1980 MHz), mem 3201 MHz, ECC Enabled, MIG Disabled, power limit 700.00 W
- clock lock to 1980 MHz: yes (GPU clocks set to "(gpuClkMin 1980, gpuClkMax 1980)" for GPU 00000000:8D:00.0
All done.)
- ncu: ok Version 2025.3.1.0 (build 36398880) (public-release); RmProfilingAdminOnly=0; caps: gpu, h200, sglang, torch, ncu, nsys, docker, clock_lock, nvcc, root
- versions vs judge: deep_gemm: 0.2.1.post1+muse.cbe1727 (judge 0.2.1.post1+muse); driver 580.173.02 (judge 580.159.03)

### P0 microbenchmarks vs judge

| metric | rental | judge |
|---|---|---|
| one_us_gate | 3.23 | 5.18 |
| two_us_gate | 4.48 | 6.3 |
| overhead_us_gate | 1.98 | 4.06 |
| flush_512mb_us | 125.06 | 126 |
| copy_1gb_tbps | 2.73 | 4.33 |
| sm_mhz_spin | 1830.00 | 1980 |
| sm_mhz_copy | 1830.00 | 1980 |
| read32mb_cold_us | 16.26 |  |
| read32mb_warm_us | 12.80 |  |
| overhead_us_nogate | 1.92 |  |

## P1 calibration: replica on the rental vs the judge

Positive d% = the rental measures slower than the judge. Use the median d% per track as the bias when reading that track's tournament numbers. bf16.flushgate (flush-then-gate order, 5 shapes) vs bf16.calib.submission (gate-then-flush): whichever sits closer to the judge is its order.

| experiment | baseline | judge x | replica x | ours d% median | ours mean abs d% | SGLang d% median | status |
|---|---|---|---|---|---|---|---|
| bf16.nx.calib.board | paired | 1.351 | 1.377 | 2.7 | 4.5 | 5.2 | ok |
| moe.nx.calib.board | paired | 1.912 | 2.001 | -4.6 | 6.2 | 0.5 | ok |
| attention.nx.calib.board | paired | 2.049 | 2.154 | 1.5 | 3.6 | 9.0 | ok |
| decode.nx.calib.board | paired | 1.734 | 1.852 | -3.2 | 2.9 | 3.2 | ok |
| prefill.nx.calib.board | paired | 1.465 | 1.484 | -9.2 | 9.5 | -12.8 | ok |

bf16.nx.calib.board: largest per-shape deviations (ours rental / judge, SGLang rental / judge, us)

| shape | ours rental | ours judge | d% | SGLang rental | SGLang judge |
|---|---|---|---|---|---|
| layer=router load=decode 32 m=32 | 6.50 | 5.60 | +16.0 | 17.66 | 15.23 |
| layer=unpooler load=verify 1 m=8 | 5.38 | 4.77 | +12.8 | 8.10 | 6.88 |
| layer=o load=verify 1 m=8 | 6.29 | 5.63 | +11.6 | 6.99 | 6.37 |
| layer=router load=verify 32 m=256 | 9.63 | 8.74 | +10.3 | 19.60 | 17.50 |
| layer=o load=decode 32 m=32 | 6.50 | 5.92 | +9.7 | 7.39 | 6.74 |
| layer=router load=verify 1 m=8 | 5.52 | 5.12 | +7.8 | 28.24 | 26.40 |
| layer=o load=decode 16 m=16 | 6.43 | 5.98 | +7.5 | 7.36 | 6.66 |
| layer=router load=verify 16 m=128 | 8.14 | 7.62 | +6.9 | 18.74 | 16.37 |

moe.nx.calib.board: largest per-shape deviations (ours rental / judge, SGLang rental / judge, us)

| shape | ours rental | ours judge | d% | SGLang rental | SGLang judge |
|---|---|---|---|---|---|
| bs=8 load=verify 1 sharding=ep8 | 70.43 | 86.42 | -18.5 | 147.46 | 150.32 |
| bs=1 load=decode 1 sharding=ep8 | 33.70 | 36.30 | -7.2 | 87.36 | 79.76 |
| bs=32 load=decode 32 sharding=ep8 | 129.47 | 136.88 | -5.4 | 204.02 | 213.44 |
| bs=256 load=verify 32 sharding=ep8 | 314.11 | 326.37 | -3.8 | 615.66 | 625.41 |
| bs=16 load=decode 16 sharding=ep8 | 99.15 | 101.17 | -2.0 | 191.38 | 186.58 |
| bs=128 load=verify 16 sharding=ep8 | 220.34 | 218.94 | +0.6 | 470.54 | 458.94 |

attention.nx.calib.board: largest per-shape deviations (ours rental / judge, SGLang rental / judge, us)

| shape | ours rental | ours judge | d% | SGLang rental | SGLang judge |
|---|---|---|---|---|---|
| batch=1 ctx=80000 dist=soft heads=tp8 layer=sliding load=decode 1 page=1 | 7.74 | 6.99 | +10.8 | 23.42 | 20.42 |
| batch=32 ctx=80000 dist=soft heads=tp8 layer=sliding load=verify 32 page=1 q_len=8 spread=agentic | 19.78 | 18.38 | +7.6 | 38.21 | 34.32 |
| batch=16 ctx=80000 dist=soft heads=tp8 layer=sliding load=verify 16 page=1 q_len=8 spread=agentic | 16.78 | 16.03 | +4.7 | 31.89 | 29.33 |
| batch=1 ctx=80000 dist=coherent heads=tp8 layer=full load=decode 1 page=1 | 16.90 | 17.65 | -4.3 | 34.43 | 31.68 |
| batch=16 ctx=80000 dist=soft heads=tp8 layer=sliding load=decode 16 page=1 spread=agentic | 10.11 | 9.74 | +3.8 | 29.39 | 26.90 |
| batch=1 ctx=80000 dist=coherent heads=tp8 layer=full load=verify 1 page=1 q_len=8 | 19.04 | 18.45 | +3.2 | 39.55 | 35.94 |
| batch=32 ctx=80000 dist=coherent heads=tp8 layer=full load=verify 32 page=1 q_len=8 spread=agentic | 215.65 | 221.06 | -2.4 | 389.68 | 390.91 |
| batch=16 ctx=80000 dist=coherent heads=tp8 layer=full load=verify 16 page=1 q_len=8 spread=agentic | 117.82 | 120.10 | -1.9 | 206.18 | 205.73 |

decode.nx.calib.board: largest per-shape deviations (ours rental / judge, SGLang rental / judge, us)

| shape | ours rental | ours judge | d% | SGLang rental | SGLang judge |
|---|---|---|---|---|---|
| batch=1 ctx=80000 dist=soft layer=sliding load=verify 1 page=1 q_len=8 | 126.16 | 133.28 | -5.3 | 279.78 | 271.22 |
| batch=32 ctx=80000 dist=soft layer=sliding load=verify 32 page=1 q_len=8 spread=agentic | 430.90 | 455.20 | -5.3 | 710.67 | 698.27 |
| batch=32 ctx=80000 dist=soft layer=full load=verify 32 page=1 q_len=8 spread=agentic | 622.18 | 647.10 | -3.9 | 1074.88 | 1066.19 |
| batch=16 ctx=80000 dist=soft layer=full load=verify 16 page=1 q_len=8 spread=agentic | 408.86 | 424.74 | -3.7 | 689.31 | 682.48 |
| batch=32 ctx=80000 dist=soft layer=sliding load=decode 32 page=1 spread=agentic | 181.89 | 188.80 | -3.7 | 273.01 | 260.53 |
| batch=1 ctx=80000 dist=soft layer=sliding load=decode 1 page=1 | 81.84 | 84.54 | -3.2 | 186.46 | 172.90 |
| batch=16 ctx=80000 dist=soft layer=sliding load=decode 16 page=1 spread=agentic | 143.42 | 148.05 | -3.1 | 273.07 | 262.11 |
| batch=16 ctx=80000 dist=soft layer=sliding load=verify 16 page=1 q_len=8 spread=agentic | 318.00 | 327.34 | -2.9 | 521.22 | 521.23 |

prefill.nx.calib.board: largest per-shape deviations (ours rental / judge, SGLang rental / judge, us)

| shape | ours rental | ours judge | d% | SGLang rental | SGLang judge |
|---|---|---|---|---|---|
| batch=4 ctx=80000 dist=soft layer=sliding load=turn 4 page=1 q_len=753 | 1977.55 | 2245.25 | -11.9 | 2912.50 | 3449.58 |
| batch=1 ctx=32768 dist=soft layer=sliding load=first turn page=1 q_len=16384 | 9074.43 | 9995.70 | -9.2 | 14557.15 | 16688.10 |
| batch=1 ctx=80000 dist=soft layer=sliding load=turn 1 page=1 q_len=753 | 682.14 | 735.63 | -7.3 | 924.03 | 1027.34 |

## Nearby-shape robustness (final review reruns nearby shapes)

geomean / min = the replica's nearby shapes only; worst shapes include the ad-hoc edge shapes and anchors; failed = shapes with a failed reference check (any > 0 is a correctness bug off the scored shapes); anchor d% = our time on the scored anchor shapes vs the judge's profile (calibration).

| experiment | status | geomean x | min x | failed | anchor d% | worst shapes |
|---|---|---|---|---|---|---|
| attention.nx.r9.nearby.r10e | ok | 2.174 | 1.671 | 0 | -0.3 | batch=2 ctx=80000 dist=soft heads=dp layer=full load=adhoc 16 page=1 q_len=8 x1.030; batch=48 ctx=40000 dist=soft heads=tp8 layer=sliding load=adhoc 19 page=1 q_len=8 spread=agentic x1.153; batch=16 ctx=80000 dist=coherent heads=tp8 layer=full load=adhoc 15 page=16 q_len=8 spread=agentic x1.615 |
| decode.nx.r9.nearby.o9i | ok | 1.787 | 1.428 | 0 | 10.0 | batch=8 ctx=80000 dist=soft layer=full load=adhoc 7 page=1 q_len=8 spread=agentic x1.339; batch=33 ctx=40000 dist=soft layer=sliding load=adhoc 0 page=1 spread=agentic x1.391; batch=40 ctx=4000 kv_scale=0.015625 layer=full load=nearby 5 page=1 spread=agentic x1.428 |
| moe.nx.r9.nearby.r17fe | ok |  |  | 0 | -1.9 | bs=1100 load=adhoc 4 sharding=ep8 x1.017; bs=1024 load=adhoc 3 sharding=ep8 x1.206; bs=700 load=adhoc 2 sharding=ep8 x1.350 |
| prefill.nx.r9.nearby.r10f4 | ok | 1.367 | 1.218 | 0 | -12.1 | batch=1 ctx=2100 dist=soft layer=sliding load=nearby 0 page=1 q_len=257 x1.218; batch=2 ctx=80000 dist=soft layer=full load=nearby 5 page=1 q_len=753 x1.259; batch=1 ctx=0 layer=full load=nearby 3 page=1 q_len=2048 x1.408 |
| moe.nx.nearby.board | ok | 1.905 | 1.019 | 0 | -1.3 | bs=1100 load=adhoc 5 sharding=ep8 x1.004; bs=256 dist=skewed load=nearby 11 sharding=ep8 x1.019; bs=724 load=adhoc 4 sharding=ep8 x1.322 |
| bf16.nx.nearby.board | ok | 1.362 | 0.932 | 0 |  | layer=unpooler load=nearby 38 m=192 x0.932; layer=pooler load=nearby 37 m=192 x0.934; layer=qkv_gate load=nearby 35 m=192 x0.957 |
| decode.nx.nearby.board | ok | 1.804 | 1.445 | 0 | -3.3 | batch=33 ctx=40000 dist=soft layer=sliding load=adhoc 0 page=1 spread=agentic x1.383; batch=40 ctx=4000 kv_scale=0.015625 layer=full load=nearby 5 page=1 spread=agentic x1.445; batch=12 ctx=9000 layer=sliding load=nearby 4 page=64 q_len=8 spread=agentic x1.483 |
| prefill.nx.nearby.board | ok | 1.367 | 1.221 | 0 | -11.7 | batch=1 ctx=2100 dist=soft layer=sliding load=nearby 0 page=1 q_len=257 x1.221; batch=2 ctx=80000 dist=soft layer=full load=nearby 5 page=1 q_len=753 x1.254; batch=1 ctx=0 layer=full load=nearby 3 page=1 q_len=2048 x1.412 |
| attention.nx.nearby.board | ok | 2.169 | 1.648 | 0 | -0.2 | batch=48 ctx=40000 dist=soft heads=tp8 layer=sliding load=adhoc 5 page=1 q_len=8 spread=agentic x1.144; batch=1 ctx=120000 dist=coherent heads=tp8 layer=full load=adhoc 1 page=1 x1.509; batch=16 ctx=30000 dist=soft heads=tp8 kv_scale=0.015625 layer=full load=nearby 6 page=64 spread=agentic x1.648 |
| bf16.nx.nearby.board_edges | ok |  |  | 0 |  | layer=o load=adhoc 1 m=33 x0.951; layer=unpooler load=adhoc 8 m=129 x0.960; layer=qkv_gate load=adhoc 10 m=257 x0.963 |

## P3 profiles

### env.ncu_smoke (ok)
_decides: ncu counters readable (else every P3 ncu experiment is skipped; RUNBOOK: --privileged)_

### moe.nx.ncu.board_multi (ok)
_decides: MoE board kernels at bs1 / bs16 / bs32 / bs256 (K1 + K2 moe_gemm, combine), one import: DRAM TB/s, issue / SM %, occupancy, registers, SASS size, stall mix incl. no_instruction. The round-5 question (bs16/32: dequant-once vs scheduling). RULE (research tests 1/2/4): long_scoreboard on top and DRAM < 70% -> bytes in flight (bulk ring, H1); issue > 60% or math/mio on top -> dequant-once (H2); no_instruction > 10% -> compact SASS (H4); K2 at bs16/32 with a low SM % and short duration -> the granularity tail (hot-expert split, H3)_

`r18fb_multi.summary.csv` (+ .ncu-rep for the GUI)

| kernel | us | DRAM rd MB | TB/s | dram% | sm% | occ% | regs | SASS KB | no_inst | top stalls |
|---|---|---|---|---|---|---|---|---|---|---|
| void moe::moe_gemm<8, 2, 2, 4, 67110913, 1, 1, 0,  | 200.064 | 415.72 | 2.18 | 45.59 | 46.16 | 12.41 | 221 |  | 0.12 | wait:1.12 selected:1.00 barrier:0.39 |
| void moe::moe_gemm<8, 2, 2, 2, 67127809, 0, 2, 0,  | 122.784 | 210.41 | 1.8 | 37.98 | 50.92 | 23.95 | 128 |  | 0.09 | wait:1.52 selected:1.00 not_selected:0.99 |
| void moe::moe_gemm<8, 2, 2, 2, 67110913, 1, 2, 0,  | 105.056 | 342.31 | 3.42 | 71.71 | 56.44 | 24.41 | 128 |  | 0.1 | wait:1.07 barrier:1.06 selected:1.00 |
| void moe::moe_gemm<8, 4, 2, 1, 67110913, 1, 2, 0,  | 77.984 | 234.17 | 3.15 | 66.06 | 57.73 | 23.09 | 127 |  | 0.1 | wait:1.29 selected:1.00 not_selected:0.92 |
| void moe::moe_gemm<8, 2, 2, 2, 67127809, 0, 2, 0,  | 64.192 | 171.47 | 2.8 | 59.28 | 46.23 | 23.42 | 128 |  | 0.13 | long_scoreboard:1.39 wait:1.16 selected:1.00 |
| void moe::moe_gemm<8, 2, 2, 1, 67127809, 0, 2, 0,  | 46.208 | 117.28 | 2.66 | 56.35 | 45.97 | 21.28 | 128 |  | 0.12 | wait:1.27 selected:1.00 long_scoreboard:0.89 |
| void moe::moe_gemm<8, 8, 2, 1, 2049, 1, 2, 0, 0>(m | 18.432 | 36.05 | 2.05 | 43.9 | 38.71 | 22.49 | 125 |  | 0.25 | wait:1.47 long_scoreboard:1.23 barrier:1.05 |
| void moe::moe_gemm<8, 4, 1, 1, 18945, 0, 3, 0, 0>( | 13.6 | 18.05 | 1.39 | 28.98 | 34.46 | 28.33 | 79 |  | 0.44 | wait:1.95 barrier:1.57 long_scoreboard:1.50 |
| void moe::moe_combine<1>(const int *, const float  | 9.632 | 5.4 | 0.59 | 12.27 | 21.53 | 24.34 | 99 |  | 1.12 | long_scoreboard:3.14 barrier:1.34 wait:1.26 |
| void moe::moe_combine<1>(const int *, const float  | 5.6 | 0.49 | 0.09 | 1.93 | 2.4 | 24.01 | 99 |  | 1.29 | long_scoreboard:3.13 wait:1.30 no_instruction:1.29 |

### moe.nx.r9.ncu_full_bs256 (ok)
_decides: MoE DESIGN_r9 N1: board r15_f1 K1 + K2 (moe_gemm) at bs256 (356 us judge, verify 32), --set full with per-SASS-line stall sampling (read with moe.nx.ncu.board_multi's bs1/16/32/256 stall mix). RULE (DESIGN_r9 2.2 step 2): HMMA accumulator / dequant chain stalls (wait, short_scoreboard, math_pipe_throttle) with the tensor pipe busy -> RS-wgmma engine (LB, central -20 us at bs256); barrier / mio_throttle / LDS or x-ring long_scoreboard -> XP x path; neither -> stop verify-engine work (keep the board kernels). Expected value: LB ~+2.5% MoE if an engine is indicated_

### bf16.nx.r9.ncu_m128 (ok)
_decides: cross-track: the board's cuBLAS / addmm kernels at m128 / m256 (bf16 verify 16/32: 8 shapes at 0.98-1.10x SGLang = the bf16 board's weakest loads; decode T128/T256 qkv/o use the same GEMMs: qkv 15.6 us vs ~6 us floor at T128). DRAM %, tensor-pipe %, issue, waves, splitKreduce share. RULE (bf16 research H2): tensor < 60% AND DRAM < 75% -> a swap-AB wgmma split-K kernel for M=128/256 has headroom (bf16 +2-4% geo, decode +0.4-1%): build it after the rental; both > 80% -> m>=128 is at the roof: stop there_

`cz7f3_m128_m256.summary.csv` (+ .ncu-rep for the GUI)

| kernel | us | DRAM rd MB | TB/s | dram% | sm% | occ% | regs | SASS KB | no_inst | top stalls |
|---|---|---|---|---|---|---|---|---|---|---|
| nvjet_sm90_tst_80x128_64x8_4x2_h_bz_TNN | 29.728 | 68.02 | 2.4 | 51.57 | 61.96 | 13.52 | 168 |  | 0.34 | long_scoreboard:6.34 barrier:1.91 wait:1.77 |
| nvjet_sm90_tst_128x128_64x6_2x1_v_bz_TNT | 26.4 | 66.02 | 2.62 | 56.4 | 70.95 | 13.22 | 168 |  | 0.61 | long_scoreboard:9.83 barrier:3.88 wait:1.77 |
| nvjet_sm90_tst_256x64_64x5_1x2_h_bz_splitK_NNT | 22.176 | 66.03 | 3.12 | 67.28 | 40.67 | 12.84 | 168 |  | 0.81 | long_scoreboard:12.20 wait:1.89 selected:1.00 |
| nvjet_sm90_tst_96x64_64x10_2x4_h_bz_TNN | 21.312 | 40.02 | 1.97 | 42.99 | 48.01 | 13.34 | 168 |  | 0.41 | long_scoreboard:6.13 wait:1.66 selected:1.00 |
| nvjet_sm90_tst_128x64_64x8_1x2_h_bz_NNT | 20.768 | 65.02 | 3.28 | 70.63 | 43.62 | 13.35 | 168 |  | 0.57 | long_scoreboard:9.66 wait:1.78 selected:1.00 |
| nvjet_sm90_tst_96x128_64x6_4x1_v_bz_splitK_NNN | 14.56 | 38.02 | 2.74 | 60.18 | 35.14 | 12.87 | 168 |  | 0.87 | long_scoreboard:10.30 wait:1.82 selected:1.00 |
| nvjet_sm90_tst_128x128_64x6_2x1_v_bz_TNT | 10.176 | 16.52 | 1.7 | 35.46 | 45.61 | 13.63 | 168 |  | 1.82 | long_scoreboard:8.84 barrier:2.41 no_instruction:1.82 |
| nvjet_sm90_tst_128x64_64x8_1x2_h_bz_TNT | 8.544 | 16.27 | 2.0 | 41.6 | 26.63 | 13.5 | 168 |  | 1.4 | long_scoreboard:8.40 wait:1.83 no_instruction:1.40 |
| void cublasLt::splitKreduce_kernel<32, 16, int, fl | 5.216 | 8.01 | 1.61 | 33.68 | 28.7 | 80.14 | 32 |  | 1.34 | long_scoreboard:16.08 wait:2.94 not_selected:2.51 |
| void cublasLt::splitKreduce_kernel<32, 16, int, fl | 4.736 | 4.51 | 1.0 | 20.9 | 25.62 | 84.11 | 32 |  | 1.8 | long_scoreboard:12.17 mio_throttle:3.47 not_selected:3.37 |

### attention.nx.r9.ncu_full_wv9_fB16 (ok)
_decides: WV9 at full v16 (s8 BN128 SYNC NLD2, 121 us of the 133.6 us judge time): --set full with per-SASS-line stall sampling. R9-3 showed the consumers bind (softmax+pack ~1,500-1,750 cycles per 128-key tile vs the XU floor 1,024) and that FMASK / PP / PEXP / VTR / FUSE did not help. RULE: consumer lines dominated by math_pipe_throttle on XU -> exp offload / fewer MUFU ops per score is the lever; short_scoreboard / barrier on the max-sum shuffles and named barriers -> restructure the row reductions (e.g. 2 rows per thread); loader warps on lg_throttle with DRAM < 80% -> a third loader warp / TMA. Each consumer-side cut of 10% at full v16/v32 = ~+1.6% attention geo_

`r9_full_wv9_fB16.summary.csv` (+ .ncu-rep for the GUI)

| kernel | us | DRAM rd MB | TB/s | dram% | sm% | occ% | regs | SASS KB | no_inst | top stalls |
|---|---|---|---|---|---|---|---|---|---|---|
| void wv9_kernel<128, 4, 2, 1, 32>(Params) | 114.112 | 318.81 | 2.93 | 61.41 | 57.05 | 18.47 | 168 |  | 0.07 | wait:1.04 selected:1.00 not_selected:0.76 |

### attention.nx.r9.ncu_multi_verify (ok)
_decides: r10e, one import, fast metrics + stall mix per kernel at full v1 / v16 / v32 (WV9 + merge + pre-kernel), sliding d1 (SL n16) and full d32 (C1, the heaviest own kernel, 183 us): DRAM TB/s, issue %, occupancy. RULE: wv_merge > 25% of full v1 -> cluster DSMEM merge for B1; C1 at >= 3.4 TB/s -> at the gather ceiling, leave it; SL d1 with long_scoreboard on top and < 1 TB/s -> latency bound (the R4-2 source duel below decides the +1.5%)_

`r10e_multi.summary.csv` (+ .ncu-rep for the GUI)

| kernel | us | DRAM rd MB | TB/s | dram% | sm% | occ% | regs | SASS KB | no_inst | top stalls |
|---|---|---|---|---|---|---|---|---|---|---|
| void wv9::wv9_kernel<128, 4, 2, 1, 32>(wv9::Params | 213.504 | 631.95 | 3.1 | 64.84 | 60.09 | 18.64 | 168 |  | 0.06 | wait:1.04 selected:1.00 not_selected:0.76 |
| void c1::dec_kernel<4, 3, 0>(c1::Params) | 183.008 | 631.29 | 3.62 | 75.58 | 40.22 | 11.85 | 164 |  | 0.07 | long_scoreboard:1.07 wait:1.07 selected:1.00 |
| void wv9::wv9_kernel<128, 4, 2, 1, 32>(wv9::Params | 113.824 | 318.81 | 2.94 | 61.58 | 57.11 | 18.46 | 168 |  | 0.07 | wait:1.04 selected:1.00 not_selected:0.76 |
| void wv9::wv9_kernel<64, 6, 2, 1, 0>(wv9::Params) | 14.336 | 19.88 | 1.45 | 30.34 | 34.13 | 16.96 | 168 |  | 0.37 | long_scoreboard:1.96 wait:1.21 selected:1.00 |
| void sl::sl_kernel<0, 8, 0>(sl::Params) | 8.128 | 0.55 | 0.07 | 1.48 | 1.92 | 10.74 | 128 |  | 0.63 | barrier:1.60 wait:1.33 short_scoreboard:1.26 |
| void wv9t::merge_tu<8>(wv9t::MParams) | 6.368 | 4.93 | 0.81 | 16.95 | 25.18 | 23.83 | 64 |  | 0.34 | long_scoreboard:4.74 wait:1.37 selected:1.00 |
| void wv9t::merge_tu<8>(wv9t::MParams) | 6.176 | 5.66 | 0.96 | 20.08 | 36.75 | 42.05 | 64 |  | 0.33 | long_scoreboard:4.57 not_selected:1.69 wait:1.68 |
| wv9::wv_merge(wv9::Params) | 5.824 | 4.22 | 0.76 | 15.85 | 7.08 | 8.13 | 80 |  | 0.63 | long_scoreboard:5.51 imc_miss:1.71 wait:1.39 |
| _pre_kernel_r | 2.912 | 0.63 | 0.23 | 4.81 | 9.84 | 11.84 | 40 | 45.4 | 0.88 | long_scoreboard:3.02 selected:1.00 no_instruction:0.88 |
| _pre_kernel_r | 2.88 | 0.03 | 0.01 | 0.2 | 0.31 | 5.52 | 40 | 45.4 | 1.06 | long_scoreboard:3.88 no_instruction:1.06 selected:1.00 |

### prefill.nx.r9.ncu_ck (ok)
_decides: prefill r10f4 at t4 sliding (index 2, T=3012: ckw on experts <= 256) and t1 sliding (index 0, T=753: ckw on every local expert), every kernel of the layer. R9-2 measured the ck predecessor at 181 TF / 1.1 TB/s ('latency-bound': 8 warps/SM at 255 regs, one barrier per k64 step); ckw is the same scheduler with decode-once RS-wgmma. RULE: barrier + long_scoreboard on top with < 2 TB/s -> more stages in flight per barrier (KPS2) or 2 CTAs/SM (NW4) is the lever (read with prefill.nx.r9.lab4); math / tensor-pipe bound -> fewer padded MMAs (LSPLIT, T2 classes)_

`r10f4_ck_fx.summary.csv` (+ .ncu-rep for the GUI)

| kernel | us | DRAM rd MB | TB/s | dram% | sm% | occ% | regs | SASS KB | no_inst | top stalls |
|---|---|---|---|---|---|---|---|---|---|---|
| kernel_cutlass_kernel_quackepiloguefrontendGemmMod | 353.888 | 448.71 | 1.33 | 29.26 | 91.61 | 13.94 | 168 |  | 0.12 | long_scoreboard:8.71 barrier:3.95 wait:1.71 |
| void ckw::ckw_gemm<2, 1, 128, 8, 1>(ckw::Args) | 271.008 | 257.79 | 1.0 | 21.54 | 39.68 | 12.49 | 199 |  | 0.04 | wait:1.26 selected:1.00 long_scoreboard:0.51 |
| nvjet_sm90_tst_128x256_64x4_2x1_v_bz_coopA_TNN | 254.656 | 247.12 | 1.02 | 22.76 | 92.54 | 14.57 | 168 |  | 0.1 | barrier:6.43 gmma:4.37 mio_throttle:3.19 |
| nvjet_sm90_tst_256x152_64x4_1x2_h_bz_coopA_TNT | 253.92 | 213.5 | 0.88 | 21.86 | 91.17 | 14.68 | 168 |  | 0.11 | barrier:7.54 gmma:4.81 long_scoreboard:4.27 |
| void ckw::ckw_gemm<2, 1, 128, 8, 1>(ckw::Args) | 181.888 | 201.85 | 1.16 | 24.93 | 39.99 | 12.51 | 199 |  | 0.04 | wait:1.20 selected:1.00 long_scoreboard:0.49 |
| kernel_cutlass_kernel_quackgemm_default_epiGemmDef | 180.96 | 229.73 | 1.33 | 30.64 | 90.96 | 13.9 | 168 |  | 0.14 | long_scoreboard:11.18 barrier:4.89 wait:1.77 |
| nvjet_sm90_tst_192x144_64x5_1x2_h_bz_coopB_TNT | 146.528 | 146.11 | 1.05 | 23.12 | 93.89 | 14.44 | 168 |  | 0.1 | gmma:4.03 barrier:2.63 mio_throttle:1.90 |
| void ckw::ckw_gemm<2, 1, 128, 8, 0>(ckw::Args) | 133.952 | 134.19 | 1.05 | 24.71 | 39.46 | 12.49 | 199 |  | 0.03 | wait:1.04 selected:1.00 long_scoreboard:0.62 |
| void ckw::ckw_gemm<2, 1, 128, 8, 0>(ckw::Args) | 97.152 | 103.27 | 1.11 | 25.23 | 36.33 | 12.51 | 199 |  | 0.04 | wait:1.03 selected:1.00 long_scoreboard:0.55 |
| _dequant_p_kernel | 90.368 | 72.03 | 0.84 | 73.04 | 33.87 | 47.73 | 63 | 8.4 | 0.04 | long_scoreboard:10.56 short_scoreboard:2.74 barrier:2.22 |

### decode.nx.r9.ncu_multi (ok)
_decides: o9i in the layer at T128f / T256f / T8f, one import: every kernel's DRAM %, issue, stall mix (stage-2 open questions). RULE: qkv / o cuBLAS at T128 with tensor < 60% and DRAM < 75% -> the swap-AB split-K GEMM (with bf16.nx.r9.ncu_m128) is worth +0.4-1% decode; in-layer MoE K1/K2 at T128/T256 below the MoE board's standalone DRAM % at bs128/bs256 -> a chain effect (L2 / launch) is left to fix in the layer; wv9_kernel in-layer within 5% of standalone (attention ncu) -> no layer-specific WV9 work_

`o9i_multi.summary.csv` (+ .ncu-rep for the GUI)

| kernel | us | DRAM rd MB | TB/s | dram% | sm% | occ% | regs | SASS KB | no_inst | top stalls |
|---|---|---|---|---|---|---|---|---|---|---|
| void wv9::wv9_kernel<128, 4, 2, 1, 32>(wv9::Params | 214.72 | 641.06 | 3.13 | 65.38 | 60.04 | 18.58 | 168 |  | 0.06 | wait:1.04 selected:1.00 not_selected:0.76 |
| void moe::moe_gemm<8, 2, 2, 4, 67110913, 1, 1, 0,  | 186.368 | 379.74 | 2.14 | 44.75 | 49.76 | 12.51 | 219 |  | 0.12 | selected:1.00 wait:0.85 math_pipe_throttle:0.40 |
| void moe::moe_gemm<8, 2, 2, 2, 67110913, 1, 2, 0,  | 124.96 | 270.95 | 2.27 | 47.96 | 59.22 | 23.63 | 128 |  | 0.08 | wait:1.15 not_selected:1.03 selected:1.00 |
| void wv9::wv9_kernel<128, 4, 2, 1, 32>(wv9::Params | 111.616 | 314.38 | 2.95 | 61.87 | 57.61 | 18.58 | 168 |  | 0.07 | wait:1.04 selected:1.00 not_selected:0.75 |
| void moe::moe_gemm<8, 2, 2, 2, 67127809, 0, 2, 0,  | 111.04 | 192.03 | 1.81 | 38.38 | 57.57 | 23.22 | 128 |  | 0.09 | wait:1.23 not_selected:1.04 selected:1.00 |
| void moe::moe_gemm<8, 2, 2, 2, 67127809, 0, 2, 0,  | 75.488 | 136.4 | 1.89 | 40.31 | 49.02 | 23.82 | 128 |  | 0.09 | wait:1.24 not_selected:1.05 selected:1.00 |
| void moe::moe_gemm<8, 4, 2, 1, 67110913, 1, 2, 0,  | 58.752 | 180.11 | 3.21 | 67.58 | 58.5 | 23.92 | 127 |  | 0.1 | wait:1.14 selected:1.00 not_selected:0.96 |
| void moe::moe_gemm<8, 4, 2, 1, 67127809, 0, 2, 0,  | 40.8 | 90.18 | 2.32 | 49.4 | 43.98 | 22.52 | 127 |  | 0.14 | wait:1.27 selected:1.00 not_selected:0.89 |
| nvjet_sm90_tst_80x128_64x8_4x2_h_bz_TNN | 30.112 | 68.02 | 2.37 | 50.8 | 61.6 | 13.42 | 168 |  | 0.31 | long_scoreboard:6.26 barrier:1.97 wait:1.77 |
| nvjet_sm90_tst_128x128_64x6_2x1_v_bz_TNT | 25.6 | 66.02 | 2.7 | 58.29 | 74.17 | 13.8 | 168 |  | 0.63 | long_scoreboard:10.35 barrier:3.85 wait:1.77 |

### env.nsys_smoke (ok)
_decides: nsys works (else every nsys experiment is skipped: decode rule 13 then has only its ncu half)_

```
METRIC nsys_status=ok
```

### decode.nx.r9.nsys_T128f (ok)
_decides: o9i chain at T128f (stage-2 question 2 and 4): the gap between _qkv_post_kernel's end and the non-PDL wv9_kernel's start, and whether the qkv gate rows could overlap wv9. RULE: gap > 3 us -> a PDL wv9 that issues its K/V tiles before griddepcontrol.wait (+~0.25% geo); wv9 leaves SMs idle while the gate GEMM waits -> the merge-only side-stream launcher (-4..-6 us per layer)_

```
replay 0: span   392.67 us  kernel time   470.85 us  idle  -78.17 us  kernels 18
replay 1: span   384.38 us  kernel time   465.86 us  idle  -81.47 us  kernels 18
replay 2: span   384.06 us  kernel time   464.32 us  idle  -80.26 us  kernels 18
METRIC nsys_span_us=384.38
```

### moe.nx.r9.ncu_dfz_k1 (ok)
_decides: DESIGN_r9 N6 (release cost): the DFz2 K1/K2 at bs256 / bs1 (r16c lab's timed table) next to moe.nx.ncu.board_multi's board kernels: membar / long_scoreboard share and duration of K1 with the release, K2's poll time. RULE: membar stalls > 5% of K1 -> the release still waits on in-flight ring loads (try st.release on a per-expert flag after cp.async.wait_all); < 2% -> the release is cheap and the remaining gap is K2's poll / schedule_

`r16c_dfz_multi.summary.csv` (+ .ncu-rep for the GUI)

| kernel | us | DRAM rd MB | TB/s | dram% | sm% | occ% | regs | SASS KB | no_inst | top stalls |
|---|---|---|---|---|---|---|---|---|---|---|
| void moe::moe_gemm<8, 2, 2, 2, 33556481, 1, 2, 0,  | 226.368 | 417.27 | 1.93 | 40.78 | 58.44 | 23.9 | 128 |  | 0.07 | wait:1.27 selected:1.00 not_selected:0.96 |
| void moe::moe_gemm<8, 2, 2, 2, 33573377, 0, 2, 0,  | 126.464 | 210.47 | 1.75 | 36.88 | 53.36 | 23.95 | 128 |  | 0.09 | wait:1.24 not_selected:1.07 selected:1.00 |
| void moe::moe_gemm<8, 8, 2, 1, 33556481, 1, 2, 0,  | 19.392 | 36.06 | 1.95 | 41.79 | 40.88 | 22.43 | 128 |  | 0.27 | wait:1.46 barrier:1.12 long_scoreboard:1.02 |
| void moe::moe_gemm<8, 4, 1, 1, 33573377, 0, 3, 0,  | 15.04 | 18.05 | 1.26 | 26.2 | 34.08 | 27.39 | 80 |  | 0.75 | wait:1.93 barrier:1.26 long_scoreboard:1.03 |
| void moe::moe_combine<1>(const int *, const float  | 9.312 | 5.4 | 0.61 | 12.65 | 22.21 | 25.68 | 99 |  | 0.91 | long_scoreboard:3.23 barrier:1.36 wait:1.26 |
| void moe::moe_combine<1>(const int *, const float  | 5.12 | 0.06 | 0.01 | 0.24 | 0.17 | 23.87 | 99 |  | 1.48 | long_scoreboard:3.84 no_instruction:1.48 wait:1.36 |
| at::<unnamed>::spin_kernel(long) | 1.696 | 0.0 | 0.0 | 0.04 | 0.0 | 1.6 | 16 |  | 17.85 | no_instruction:17.85 short_scoreboard:6.92 wait:4.62 |
| at::<unnamed>::spin_kernel(long) | 1.696 | 0.0 | 0.0 | 0.04 | 0.0 | 1.62 | 16 |  | 18.85 | no_instruction:18.85 short_scoreboard:6.92 wait:4.62 |

### decode.nx.r9.nsys_T8f (ok)
_decides: o9i chain at T8f (B1 verify, 134.9 us judge): same gap questions at the shape where launch latency weighs most; also the lsk pooler PDL mode (stage-1 question: +5..+8 us in every mode)_

```
replay 0: span   159.58 us  kernel time   215.84 us  idle  -56.26 us  kernels 15
replay 1: span   157.02 us  kernel time   211.58 us  idle  -54.56 us  kernels 15
replay 2: span   156.77 us  kernel time   211.20 us  idle  -54.43 us  kernels 15
METRIC nsys_span_us=157.02
```

### attention.nx.r9.nsys_sv1 (ok)
_decides: design N5: sliding v1 (WV s33/d/f + wv_merge, 10.1 us judge, 16% of the attention gap with the other sliding verify shapes): kernel spans, PDL overlap of the merge, launch gaps. RULE: merge + gap > 3 us -> a one-node sliding verify (cluster merge) is worth building; else per-kernel work_

```
replay 0: span     9.76 us  kernel time    16.42 us  idle   -6.66 us  kernels 2
replay 1: span     9.66 us  kernel time    16.16 us  idle   -6.50 us  kernels 2
replay 2: span     9.66 us  kernel time    16.22 us  idle   -6.56 us  kernels 2
METRIC nsys_span_us=9.66
```

### prefill.nx.ncu.board_fa3_s7 (ok)
_decides: prefill research T4 (H5 go/no-go): FA3 at shape 7 (16K, ctx 64K full, 7.6 ms = 41% of the shape): XU (MUFU exp) pipe vs tensor vs FMA. RULE: XU >= 55% with tensor <= 40% and FMA <= 50% -> an exp-offload FP8 attention kernel (FA4 style) is worth a multi-day effort (+2-3% geo); issue- or smem-bound -> attention stays FA3_

### decode.nx.nsys.board_d1s (ok)
_decides: decode chain on the real layer (d1s, the 46-weight shape): kernel start/end gaps, PDL overlap, graph span S vs the sum of kernel times -> chain share C = 1 - sum / S. Read with decode.nx.lab.chain_tax: C >= 0.25 and h3=CONFIRM -> PDL pre-staging in the layer; C <= 0.10 -> per-kernel work (MoE port) first_

```
replay 0: span    82.91 us  kernel time   118.53 us  idle  -35.62 us  kernels 13
replay 1: span    80.64 us  kernel time   112.10 us  idle  -31.46 us  kernels 13
replay 2: span    81.28 us  kernel time   114.50 us  idle  -33.22 us  kernels 13
METRIC nsys_span_us=81.28
```

### prefill.nx.ncu.board_multi (ok)
_decides: heaviest kernels of the prefill board file r10f4, one import: fast metrics + stall mix per kernel (ncu_multi, every kernel starts with a cold L2). prefill: t1 sliding (Marlin 682 us = 2/3 of the shape), t4 sliding (hybrid: quack + Marlin + dequant), ft s32k sliding (weight 138: nvjet 2569 us x3, quack GEMMs, boundary 830, dequant 553). RULE: Marlin at T=753 < 2.5 TB/s with issue-bound stalls -> the MoE port (moe.nx.port_probe_t753) is the lever; dequant < 3 TB/s -> wider tiles; boundary kernels < 3 TB/s -> research T5 (2-4 rows per program)_

`r10f4_multi.summary.csv` (+ .ncu-rep for the GUI)

| kernel | us | DRAM rd MB | TB/s | dram% | sm% | occ% | regs | SASS KB | no_inst | top stalls |
|---|---|---|---|---|---|---|---|---|---|---|
| kernel_cutlass_kernel_quackepiloguefrontendGemmMod | 2178.848 | 2203.24 | 1.06 | 23.87 | 88.86 | 18.75 | 168 |  | 0.09 | long_scoreboard:5.97 barrier:5.34 mio_throttle:2.04 |
| nvjet_sm90_tst_320x128_64x3_1x2_h_bz_coopB_TNT | 1378.784 | 1149.27 | 0.87 | 20.13 | 93.42 | 14.78 | 168 |  | 0.03 | gmma:4.82 long_scoreboard:3.02 mio_throttle:2.07 |
| nvjet_sm90_tst_192x192_64x4_2x1_v_bz_coopB_TNN | 1377.728 | 1035.3 | 0.79 | 20.32 | 94.5 | 14.81 | 168 |  | 0.05 | gmma:5.24 barrier:3.70 long_scoreboard:3.38 |
| kernel_cutlass_kernel_quackgemm_default_epiGemmDef | 1017.856 | 963.82 | 0.99 | 24.47 | 94.83 | 14.06 | 168 |  | 0.12 | barrier:10.07 mio_throttle:3.56 long_scoreboard:2.85 |
| nvjet_sm90_tst_192x192_64x4_2x1_v_bz_coopB_TNN | 766.016 | 688.05 | 0.94 | 21.49 | 94.58 | 14.74 | 168 |  | 0.06 | gmma:5.71 barrier:3.76 long_scoreboard:2.96 |
| _boundary_kernel | 427.264 | 768.17 | 1.89 | 77.15 | 25.53 | 73.1 | 40 | 6.4 | 0.03 | long_scoreboard:21.71 barrier:9.78 short_scoreboard:5.96 |
| _boundary_kernel | 424.768 | 768.14 | 1.9 | 77.6 | 21.81 | 71.48 | 40 | 6.4 | 0.04 | long_scoreboard:26.68 barrier:11.64 short_scoreboard:6.80 |
| nvjet_sm90_tst_192x192_64x4_2x1_v_bz_coopB_TNN | 372.704 | 140.38 | 0.39 | 22.22 | 85.06 | 14.82 | 168 |  | 0.08 | long_scoreboard:4.12 gmma:4.06 barrier:3.26 |
| kernel_cutlass_kernel_quackepiloguefrontendGemmMod | 353.984 | 451.82 | 1.34 | 29.45 | 91.57 | 13.95 | 168 |  | 0.1 | long_scoreboard:8.69 barrier:3.95 wait:1.71 |
| void cutlass::device_kernel<flash::enable_sm90_or_ | 303.52 | 21.68 | 0.07 | 2.63 | 51.0 | 24.97 | 128 |  | 0.08 | wait:1.52 selected:1.00 long_scoreboard:0.97 |

### bf16.nx.ncu.sglang_poo256 (ok)
_decides: SGLang's own cuBLAS kernel at pooler m256 vs the board's (same bytes, 25.3 us judge): RULE: SGLang's faster per byte -> use F.linear's algo for that bucket at the next freeze_

`sglang_poo256.summary.csv` (+ .ncu-rep for the GUI)

| kernel | us | DRAM rd MB | TB/s | dram% | sm% | occ% | regs | SASS KB | no_inst | top stalls |
|---|---|---|---|---|---|---|---|---|---|---|
| nvjet_sm90_tst_128x64_64x8_1x2_h_bz_TNT | 32.032 | 68.02 | 2.23 | 47.94 | 56.18 | 13.86 | 168 |  | 0.37 | long_scoreboard:9.10 wait:1.77 selected:1.00 |


## Other results: paired duels, probes, P0 / P4

Paired `--vs` runs: speedup = other file's time / this file's time (same process, swapped order, judge statistics), so > 1 means the first file is faster.

| experiment | phase | status | metrics |
|---|---|---|---|
| env.probe_gpu | P0 | ok | one_us_gate=3.2320, two_us_gate=4.4800, overhead_us_gate=1.9840, one_us_nogate=3.2320, overhead_us_nogate=1.9200, flush_512mb_us=125.0560, flush_tbps=4.2930, copy_1gb_tbps=2.7280, read32mb_cold_us=16.2560, read32mb_warm_us=12.8000, sm_mhz_spin=1830.0000, sm_mhz_copy=1830.0000 |
| env.selftest_stats | P0 | ok |  |
| env.triton_smoke | P0 | ok | triton_ok=1.0000 |
| attention.nx.duel_r4a_vs_board_d1 | P2 | ok | speedup=1.0492, status=ok, baseline_mode=paired, prepare_s=0.0000, total_s=82.4000, vs=cand_r10_frozen_fp.py, ci_raw_lo=1.0440, ci=[1.0334, 1.0649], ci_raw=[1.0440, 1.0536] |
| attention.nx.r9.san.wv9 | P2 | ok | san_fB16_memcheck=0.0000, san_fB16_synccheck=0.0000, san_fB16_verdict=CLEAN, san_fB1_memcheck=0.0000, san_fB1_synccheck=0.0000, san_fB1_verdict=CLEAN, san_B2_bn128_racecheck=0.0000, san_B2_bn128_racecheck_other=0.0000, san_B2_bn128_memcheck=0.0000, san_B2_bn128_verdict=CLEAN, san_B1_bn64_racecheck=2688.0000, san_B1_bn64_racecheck_other=0.0000, san_B1_bn64_verdict=CLEAN, san_mxB16_memcheck=0.0000 |
| attention.nx.r9.wide_vs_r10e | P2 | ok | speedup=0.9584, status=ok, baseline_mode=paired, prepare_s=0.0000, total_s=218.4000, vs=cand_r10_frozen_fp.py, ci_raw_lo=0.9552, ci=[0.9440, 0.9728], ci_raw=[0.9552, 0.9610] |
| bf16.nx.r9.sweep_s1 | P2 | ok | speedup=1.3696, status=ok, baseline_mode=cached, prepare_s=87.8000, total_s=96.2000, ci_raw_lo=1.3661, judge_speedup=1.3513, ours_time_median_dpct=4.8900, ours_time_mean_abs_dpct=4.9800, r9_table={('pooler', 1): ('lzk', (2, 1, 0, 0)), ('pooler', 8): ('lzk', (0, 1, 0, 0)), ('pooler', 16): ('lzk', (5, 1, 0, 0)), ('pooler', 32): ('lzk', (39, 2, 1, 0)), ('qkv_gate', 1): ('lzk', (0, 2, 0, 0)), ('qkv_gate', 8): ('lzk', (17, 2, 1, 0)), ('unpooler', 16): ('lzk', (36, 1, 1, 0)), ('unpooler', 32): ('lzk', (39, 1, 1, 0))}, ci=[1.3491, 1.3902], ci_raw=[1.3661, 1.3726] |
| decode.nx.lab.chain_tax | P2 | ok | ct_plain=94.4500, ct_pdl=92.9100, ct_sum_iso=86.9000, ct_ideal=43.5300, ct_tax=7.5500, ct_pdl_saving=1.5400, ct_G=264.0000, ct_reps=30.0000, ct_pre32=85.7400, ct_pre64=87.5000, ct_pre_gain=7.1700, ct_mega=85.6200, ct_mega_gain=0.1300, h3=CONFIRM |
| moe.nx.r9.lab.r16c_dfz | P2 | ok | speedup=1.9722, status=ok, baseline_mode=cached/standin, prepare_s=78.1000, total_s=82.0000, ci_raw_lo=1.8499, judge_speedup=1.9116, ours_time_median_dpct=2.6700, ours_time_mean_abs_dpct=6.6600, fused=fused path ok, lab_bs256=bs256 experts=[27, 23, 26] FULL R1=333.06 d=+0.00 med_d=+0.00 | DFk=344.91 d=+11.85 med_d=+11.82 | DFg=343.07 d=+10.01 med_d=+10.00 | DFz1=348.47 d=+15.41 med_d=+15.47 | DFz2=342.41 d=+9.35 med_d=+9.34 | DFz3=341.88 d=+8.82 med_d=+9.12 rdy_after=0, lab_bs1=bs1 experts=[3, 2, 2] FULL R1=35.90 d=+0.00 med_d=+0.00 | DFk=36.61 d=+0.71 med_d=+0.62 | DFg=37.51 d=+1.61 med_d=+1.65 | DFz1=37.37 d=+1.47 med_d=+1.41 | DFz2=37.53 d=+1.63 med_d=+1.63 | DFz3=37.58 d=+1.68 med_d=+1.63 rdy_after=0, ci=[1.8499, 2.0269], ci_raw=[1.8499, 2.0269] |
| moe.nx.r9.san.r17fe | P2 | ok | san_bs16_racecheck=0.0000, san_bs16_racecheck_other=0.0000, san_bs16_synccheck=0.0000, san_bs16_verdict=CLEAN, san_bs128_racecheck=0.0000, san_bs128_racecheck_other=0.0000, san_bs128_synccheck=0.0000, san_bs128_verdict=CLEAN, san_bs256_racecheck=0.0000, san_bs256_racecheck_other=0.0000, san_bs256_synccheck=0.0000, san_bs256_verdict=CLEAN |
| moe.nx.stress.board_512 | P2 | ok | stress=ALL OK |
| prefill.nx.r9.lab4 | P2 | ok | speedup=1.7004, status=ok, baseline_mode=standin, prepare_s=64.9000, total_s=75.9000, ci_raw_lo=1.6071, judge_speedup=1.4652, ours_time_median_dpct=-9.6500, ours_time_mean_abs_dpct=9.6500, lab_start=LAB start: prepare elapsed 59.7s ck_ok=True, lab_ck_753=LAB ck T=753#0 cold [127, 40, 25, 20, 11, 5, 4, 2, 1] (235 routes) | fx b256 196.6 | fx b1024 239.0 | ck0,1 (8, 2, 16, 8) occ1/1 233.1 (K1 134.2 K2 101.4) d8e-05 | ck2,3 (8, 2, 16, 4) occ1/1 214.1 (K1 109.0 K2 97.4) d8e-05 | ck4,5 (4, 2, 16, 4) occ2/2 223.8 (K1 129.0 K2 104.9) d8e-05 | ck6,7 (8, 2, 16, 8) occ1/1 293.4 (K1 170.0 K2 117.3) d8e-05 | ck8,9 (8, 2, 16, 8) occ1/1 157.2 (K1 102.3 K2 62.3) d1e+00, ci=[1.6071, 1.7259], ci_raw=[1.6071, 1.7075] |
| prefill.nx.r9.san.r10f4 | P2 | ok | san_t753_racecheck=nan, san_t753_memcheck=33.0000, san_t753_verdict=ERRORS, san_t3012_racecheck=nan, san_t3012_memcheck=33.0000, san_t3012_verdict=ERRORS |
| lab.cupti_counters | P4 | ok |  |
| lab.dram_launch_recheck | P4 | ok |  |
| lab.icache_cluster_dram_cuda | P4 | ok |  |

## Time accounting

| phase | experiments | ok | failed/timeout | skipped | actual min | est min |
|---|---|---|---|---|---|---|
| P0 | 3 | 3 | 0 | 0 | 0.3 | 1.7 |
| P1 | 5 | 5 | 0 | 0 | 5.8 | 18.8 |
| P2 | 20 | 20 | 0 | 0 | 50.6 | 92.0 |
| P3 | 17 | 17 | 0 | 0 | 11.6 | 51.0 |
| P4 | 3 | 3 | 0 | 0 | 2.4 | 8.5 |

Per experiment (actual vs estimate, for the next plan):

| name | status | wall s | est s |
|---|---|---|---|
| env.selftest_stats | ok | 11.0 | 10 |
| env.probe_gpu | ok | 7.5 | 60 |
| env.triton_smoke | ok | 2.5 | 30 |
| attention.nx.r9.nearby.r10e | ok | 398.7 | 450 |
| attention.nx.r9.san.wv9 | ok | 270.6 | 280 |
| attention.nx.r9.wide_vs_r10e | ok | 219.6 | 300 |
| env.ncu_smoke | ok | 0.5 | 60 |
| moe.nx.ncu.board_multi | ok | 71.5 | 180 |
| moe.nx.r9.ncu_full_bs256 | ok | 18.0 | 240 |
| bf16.nx.r9.ncu_m128 | ok | 119.1 | 220 |
| attention.nx.r9.ncu_full_wv9_fB16 | ok | 21.0 | 200 |
| decode.nx.r9.nearby.o9i | ok | 486.2 | 500 |
| attention.nx.r9.ncu_multi_verify | ok | 13.5 | 220 |
| prefill.nx.r9.ncu_ck | ok | 161.1 | 300 |
| moe.nx.r9.nearby.r17fe | ok | 23.5 | 240 |
| moe.nx.r9.san.r17fe | ok | 913.9 | 280 |
| prefill.nx.r9.san.r10f4 | ok | 102.5 | 240 |
| prefill.nx.r9.lab4 | ok | 78.0 | 360 |
| moe.nx.r9.lab.r16c_dfz | ok | 82.5 | 260 |
| decode.nx.r9.ncu_multi | ok | 72.0 | 330 |
| env.nsys_smoke | ok | 0.5 | 20 |
| decode.nx.r9.nsys_T128f | ok | 23.0 | 150 |
| prefill.nx.r9.nearby.r10f4 | ok | 31.5 | 330 |
| bf16.nx.calib.board | ok | 23.5 | 130 |
| bf16.nx.r9.sweep_s1 | ok | 97.0 | 360 |
| moe.nx.r9.ncu_dfz_k1 | ok | 37.0 | 260 |
| decode.nx.r9.nsys_T8f | ok | 22.5 | 150 |
| attention.nx.duel_r4a_vs_board_d1 | ok | 83.5 | 140 |
| moe.nx.nearby.board | ok | 35.5 | 280 |
| moe.nx.stress.board_512 | ok | 20.0 | 120 |
| bf16.nx.nearby.board | ok | 24.0 | 200 |
| attention.nx.r9.nsys_sv1 | ok | 12.5 | 100 |
| decode.nx.lab.chain_tax | ok | 39.5 | 110 |
| prefill.nx.ncu.board_fa3_s7 | ok | 27.0 | 170 |
| decode.nx.nearby.board | ok | 27.5 | 320 |
| prefill.nx.nearby.board | ok | 24.0 | 290 |
| attention.nx.nearby.board | ok | 62.5 | 340 |
| decode.nx.nsys.board_d1s | ok | 22.5 | 80 |
| prefill.nx.ncu.board_multi | ok | 60.0 | 260 |
| bf16.nx.nearby.board_edges | ok | 18.5 | 120 |
| moe.nx.calib.board | ok | 28.0 | 240 |
| attention.nx.calib.board | ok | 248.1 | 200 |
| decode.nx.calib.board | ok | 30.0 | 330 |
| prefill.nx.calib.board | ok | 18.5 | 230 |
| bf16.nx.ncu.sglang_poo256 | ok | 15.5 | 120 |
| lab.icache_cluster_dram_cuda | ok | 116.6 | 240 |
| lab.cupti_counters | ok | 19.0 | 120 |
| lab.dram_launch_recheck | ok | 10.5 | 150 |

