# prefill — ours vs vjeux (muse_prefill_layer)

2026-10-27 22:28:00 · NVIDIA H200 (132 SMs, torch 2.14.1+cu130) · 40 replays/shape · 256 MB read flush + 300 µs gate · net of replay overhead

Ratio = ours / vjeux on the same shape (> 1 means vjeux is faster). `w-geomean` is the judge shape: weighted sums per load, then geomean over loads.

| role | file | import s | prepare s | status | geomean µs | ratio vs vjeux | w-geomean |
|---|---|---|---|---|---|---|---|
| ours-r10f5 | `cand_r10_f5.py` | 9.92 | 62.3 | ok | 4244.0832 | 1.161 | 1.181 |
| vjeux | `muse_prefill_layer.py` | 1.96 | 56.57 | ok | 3655.4391 |  |  |

## Per-shape time (µs, net of replay overhead)

| shape | w | ours-r10f5 | vjeux | ours-r10f5 / vjeux |
|---|---|---|---|---|
| batch=1 ctx=80000 dist=soft layer=sliding load=turn 1 page=1 q_len=753 | 46 | 690.54 | 526.66 | 1.311 |
| batch=1 ctx=80000 dist=soft layer=full load=turn 1 page=1 q_len=753 | 16 | 1085.68 | 873.14 | 1.243 |
| batch=4 ctx=80000 dist=soft layer=sliding load=turn 4 page=1 q_len=753 | 46 | 1880.54 | 1626.32 | 1.156 |
| batch=4 ctx=80000 dist=soft layer=full load=turn 4 page=1 q_len=753 | 16 | 3458.21 | 2965.73 | 1.166 |
| batch=1 ctx=0 dist=soft layer=full load=first turn page=1 q_len=16384 | 16 | 9679.70 | 8914.83 | 1.086 |
| batch=1 ctx=32768 dist=soft layer=sliding load=first turn page=1 q_len=16384 | 138 | 9620.62 | 8754.14 | 1.099 |
| batch=1 ctx=32768 dist=soft layer=full load=first turn page=1 q_len=16384 | 16 | 13641.65 | 12231.28 | 1.115 |
| batch=1 ctx=65536 dist=soft layer=full load=first turn page=1 q_len=16384 | 16 | 16994.62 | 15058.14 | 1.129 |

## Kernels per call (one graph replay, CUPTI)

`traced GPU µs` is the sum of kernel durations inside the profiled replay (CUPTI inflates per-kernel times by a few to ~25%, so it can exceed the event-timed `timed µs`); `top share` is the biggest kernel's share of the traced GPU time.

| role | shape | kernels/call | distinct | traced GPU µs | timed µs | top share | biggest kernel |
|---|---|---|---|---|---|---|---|
| ours-r10f5 | batch=1 ctx=80000 dist=soft layer=sliding l... | 21 | 18 | 776.16 | 690.54 | 32.3% | `void ckw::ckw_gemm<2, 1, 128, 4, true, 0, 0, 2, 1...` 250.75 |
| ours-r10f5 | batch=4 ctx=80000 dist=soft layer=sliding l... | 31 | 25 | 2331.78 | 1880.54 | 13.8% | `void ckw::ckw_gemm<2, 1, 128, 8, true, 0, 0, 1, 1...` 322.94 |
| ours-r10f5 | batch=1 ctx=32768 dist=soft layer=sliding l... | 28 | 23 | 9332.73 | 9620.62 | 27.0% | `nvjet_sm90_tst_192x192_64x4_2x1_v_bz_coopB_TNN` 2520.90 |
| vjeux | batch=1 ctx=80000 dist=soft layer=sliding l... | 16 | 15 | 642.46 | 526.66 | 36.3% | `void okc_moe::moe_fused_persistent<0>(okc_moe::Fu...` 232.90 |
| vjeux | batch=4 ctx=80000 dist=soft layer=sliding l... | 14 | 13 | 1715.07 | 1626.32 | 34.4% | `void okc_moe::moe_fused_persistent<1>(okc_moe::Fu...` 590.81 |
| vjeux | batch=1 ctx=32768 dist=soft layer=sliding l... | 14 | 13 | 8404.88 | 8754.14 | 34.6% | `void okc_moe::moe_fused_persistent<1>(okc_moe::Fu...` 2909.17 |

### Shown shape 0: batch=1 ctx=80000 dist=soft layer=sliding load=turn 1 page=1 q_len=753

| # | ours-r10f5: kernel (µs, ×calls, grid, block) | vjeux: kernel (µs, ×calls, grid, block) |
|---|---|---|
| 1 | `void ckw::ckw_gemm<2, 1, 128, 4, true, 0, 0, 2, 1...` 250.75 ×1 [132, 1, 1] [256, 1, 1] | `void okc_moe::moe_fused_persistent<0>(okc_moe::Fu...` 232.90 ×1 [132, 1, 1] [384, 1, 1] |
| 2 | `nvjet_sm90_tst_128x192_64x5_2x1_v_bz_coopB_TNN` 152.00 ×3 [2, 66, 1] [384, 1, 1] | `nvjet_sm90_tst_128x192_64x5_2x1_v_bz_coopB_TNN` 143.68 ×2 [2, 64, 1] [384, 1, 1] |
| 3 | `void ckw::ckw_gemm<2, 1, 128, 4, false, 0, 0, 2, ...` 123.17 ×1 [132, 1, 1] [256, 1, 1] | `void cublasLt::splitKreduce_kernel<32, 16, int, f...` 66.08 ×1 [16, 48, 1] [32, 16, 1] |
| 4 | `nvjet_sm90_tss_64x96_64x10_2x1_v_bz_splitK_NNT` 81.06 ×1 [2, 64, 1] [384, 1, 1] | `nvjet_sm90_tst_112x128_64x7_1x2_h_bz_TNN` 38.88 ×1 [2, 63, 1] [384, 1, 1] |
| 5 | `_boundary_kernel` 41.15 ×2 [753, 1, 1] [512, 1, 1] | `void okc_attn::attn_combine2_kernel<2>(float cons...` 24.48 ×1 [753, 1, 1] [256, 1, 1] |
| 6 | `nvjet_sm90_tst_112x128_64x7_1x2_h_bz_TNN` 39.49 ×1 [2, 63, 1] [384, 1, 1] | `void okc_moe::boundary_kernel<512, true, false, 0...` 22.94 ×1 [753, 1, 1] [512, 1, 1] |
| 7 | `void cutlass::device_kernel<flash::enable_sm90_or...` 28.16 ×1 [132, 1, 1] [512, 1, 1] | `void okc_attn::attn_fwd_kernel<3, 0, false, false...` 22.46 ×1 [32, 4, 1] [512, 1, 1] |
| 8 | `_rownorm_kernel` 13.63 ×1 [753, 1, 1] [256, 1, 1] | `void okc_moe::boundary_kernel<512, false, false, ...` 20.99 ×1 [753, 1, 1] [512, 1, 1] |
| 9 | `_routing_kernel` 12.93 ×1 [48, 1, 1] [128, 1, 1] | `nvjet_sm90_tst_128x128_64x6_1x2_h_bz_TNT` 19.71 ×1 [2, 66, 1] [384, 1, 1] |
| 10 | `_wsum_hc_kernel` 9.76 ×1 [753, 1, 1] [256, 1, 1] | `void okc_moe::moe_gather_kernel<true>(__nv_bfloat...` 13.98 ×1 [1009, 1, 1] [256, 1, 1] |
| 11 | `void cutlass::device_kernel<flash::FlashAttnFwdCo...` 7.42 ×1 [753, 1, 1] [256, 1, 1] | `nvjet_sm90_tss_128x96_64x7_1x2_h_bz_splitK_TNT` 13.41 ×1 [2, 64, 1] [384, 1, 1] |
| 12 | `void cublasLt::splitKreduce_kernel<32, 16, int, f...` 4.19 ×1 [16, 48, 1] [32, 16, 1] | `_combine_kernel` 8.70 ×1 [753, 1, 1] [256, 1, 1] |
| 13 | `_qkpost_kernel` 3.65 ×1 [753, 1, 1] [128, 1, 1] | `okc_moe::moe_route_kernel(float const*, float con...` 6.85 ×1 [48, 1, 1] [512, 1, 1] |
| 14 | `void flash::prepare_varlen_num_blocks_kernel<1, f...` 2.53 ×1 [1, 1, 1] [32, 1, 1] | `void okc_attn::attn_prep_kernel<2>(unsigned char ...` 4.13 ×1 [44, 2, 1] [256, 1, 1] |

- ours-r10f5: 4 more kernels, 6.27 µs, e.g. `_onorm_kernel` 2.18, `ck::ck_scatter(int const*, int, int c...` 1.98, `ck::ck_setup(int const*, int, int*, i...` 1.25, `void at::native::vectorized_elementwi...` 0.86
- vjeux: 1 more kernels, 3.27 µs, e.g. `void okc_moe::qk_prep_kernel<true, fa...` 3.27

### Shown shape 2: batch=4 ctx=80000 dist=soft layer=sliding load=turn 4 page=1 q_len=753

| # | ours-r10f5: kernel (µs, ×calls, grid, block) | vjeux: kernel (µs, ×calls, grid, block) |
|---|---|---|
| 1 | `void ckw::ckw_gemm<2, 1, 128, 8, true, 0, 0, 1, 1...` 322.94 ×1 [132, 1, 1] [256, 1, 1] | `void okc_moe::moe_fused_persistent<1>(okc_moe::Fu...` 590.81 ×1 [132, 1, 1] [384, 1, 1] |
| 2 | `nvjet_sm90_tst_256x152_64x4_1x2_h_bz_coopA_TNT` 319.52 ×2 [2, 66, 1] [384, 1, 1] | `nvjet_sm90_tst_256x152_64x4_1x2_h_bz_coopA_TNT` 318.85 ×2 [2, 66, 1] [384, 1, 1] |
| 3 | `nvjet_sm90_tst_128x256_64x4_2x1_v_bz_coopA_TNN` 283.46 ×1 [2, 66, 1] [384, 1, 1] | `nvjet_sm90_tst_128x256_64x4_2x1_v_bz_coopA_TNN` 288.29 ×1 [2, 66, 1] [384, 1, 1] |
| 4 | `kernel_cutlass_kernel_quackepiloguefrontendGemmMo...` 272.51 ×1 [2, 1, 66] [384, 1, 1] | `nvjet_sm90_tst_192x144_64x5_1x2_h_bz_coopB_TNT` 146.53 ×1 [2, 66, 1] [384, 1, 1] |
| 5 | `_dequant_p_kernel` 224.06 ×2 [2112, 1, 1] [128, 1, 1] | `void okc_moe::boundary_kernel<512, false, false, ...` 78.46 ×1 [3012, 1, 1] [512, 1, 1] |
| 6 | `_boundary_kernel` 167.52 ×2 [3012, 1, 1] [512, 1, 1] | `void okc_moe::boundary_kernel<512, true, false, 0...` 77.09 ×1 [3012, 1, 1] [512, 1, 1] |
| 7 | `void ckw::ckw_gemm<2, 1, 128, 8, false, 0, 0, 1, ...` 161.34 ×1 [132, 1, 1] [256, 1, 1] | `void okc_attn::attn_fwd_kernel<3, 0, false, false...` 60.32 ×1 [32, 2, 4] [512, 1, 1] |
| 8 | `nvjet_sm90_tst_192x144_64x5_1x2_h_bz_coopB_TNT` 146.94 ×1 [2, 66, 1] [384, 1, 1] | `okc_moe::moe_route_kernel(float const*, float con...` 55.97 ×1 [189, 1, 1] [512, 1, 1] |
| 9 | `kernel_cutlass_kernel_quackgemm_default_epiGemmDe...` 145.60 ×1 [2, 1, 66] [384, 1, 1] | `nvjet_sm90_tss_128x104_64x7_4x2_h_bz_TNT` 40.03 ×1 [8, 15, 1] [384, 1, 1] |
| 10 | `_routing_kernel` 82.18 ×1 [189, 1, 1] [128, 1, 1] | `void okc_moe::moe_gather_kernel<true>(__nv_bfloat...` 24.32 ×1 [3268, 1, 1] [256, 1, 1] |
| 11 | `void cutlass::device_kernel<flash::enable_sm90_or...` 62.59 ×1 [132, 1, 1] [512, 1, 1] | `_combine_kernel` 23.87 ×1 [3012, 1, 1] [256, 1, 1] |
| 12 | `nvjet_sm90_tss_128x104_64x7_4x2_h_bz_NNT` 39.65 ×1 [8, 15, 1] [384, 1, 1] | `void okc_moe::qk_prep_kernel<true, false, long lo...` 6.30 ×1 [3012, 1, 1] [128, 1, 1] |
| 13 | `_qgather_kernel` 31.62 ×1 [6024, 1, 1] [128, 1, 1] | `void okc_attn::attn_prep_kernel<2>(unsigned char ...` 4.22 ×1 [44, 2, 4] [256, 1, 1] |
| 14 | `_wsum_hc_kernel` 24.67 ×1 [3012, 1, 1] [256, 1, 1] |  |

- ours-r10f5: 11 more kernels, 47.17 µs, e.g. `_rownorm_kernel` 12.74, `_qkpost_kernel` 7.81, `_qscatter_kernel` 5.63, `void at::native::vectorized_elementwi...` 5.18

### Shown shape 5: batch=1 ctx=32768 dist=soft layer=sliding load=first turn page=1 q_len=16384

| # | ours-r10f5: kernel (µs, ×calls, grid, block) | vjeux: kernel (µs, ×calls, grid, block) |
|---|---|---|
| 1 | `nvjet_sm90_tst_192x192_64x4_2x1_v_bz_coopB_TNN` 2520.90 ×3 [2, 66, 1] [384, 1, 1] | `void okc_moe::moe_fused_persistent<1>(okc_moe::Fu...` 2909.17 ×1 [132, 1, 1] [384, 1, 1] |
| 2 | `kernel_cutlass_kernel_quackepiloguefrontendGemmMo...` 2162.57 ×1 [2, 1, 66] [384, 1, 1] | `nvjet_sm90_tst_176x128_64x5_1x2_h_bz_TNN` 1654.67 ×2 [2, 66, 1] [384, 1, 1] |
| 3 | `nvjet_sm90_tst_320x128_64x3_1x2_h_bz_coopB_TNT` 1483.59 ×1 [2, 66, 1] [384, 1, 1] | `nvjet_sm90_tst_128x160_64x5_2x1_v_bz_TNT` 1452.36 ×1 [2, 66, 1] [384, 1, 1] |
| 4 | `kernel_cutlass_kernel_quackgemm_default_epiGemmDe...` 1011.11 ×1 [1, 1, 132] [384, 1, 1] | `nvjet_sm90_tst_192x192_64x4_2x1_v_bz_coopB_TNN` 768.00 ×1 [2, 66, 1] [384, 1, 1] |
| 5 | `_boundary_kernel` 890.34 ×2 [16384, 1, 1] [512, 1, 1] | `void okc_moe::boundary_kernel<512, true, false, 2...` 475.01 ×1 [16384, 1, 1] [512, 1, 1] |
| 6 | `void cutlass::device_kernel<flash::enable_sm90_or...` 299.75 ×1 [132, 1, 1] [512, 1, 1] | `void okc_moe::boundary_kernel<512, false, false, ...` 312.67 ×1 [16384, 1, 1] [512, 1, 1] |
| 7 | `_dequant_p_kernel` 277.67 ×2 [2112, 1, 1] [128, 1, 1] | `void okc_attn::attn_fwd_kernel<3, 0, false, false...` 297.83 ×1 [683, 2, 1] [512, 1, 1] |
| 8 | `nvjet_sm90_tss_256x128_64x4_1x2_h_bz_coopA_NNT` 177.70 ×1 [2, 66, 1] [384, 1, 1] | `nvjet_sm90_tss_128x256_64x4_2x1_v_bz_coopA_TNN` 176.77 ×1 [2, 66, 1] [384, 1, 1] |
| 9 | `_wsum_hc_kernel` 118.08 ×1 [16384, 1, 1] [256, 1, 1] | `void okc_moe::moe_gather_kernel<true>(__nv_bfloat...` 128.61 ×1 [16640, 1, 1] [256, 1, 1] |
| 10 | `_routing_kernel` 116.48 ×1 [1024, 1, 1] [128, 1, 1] | `_combine_kernel` 125.03 ×1 [16384, 1, 1] [256, 1, 1] |
| 11 | `void ck::ck_gemm<8, 2, 16, 8, true, 0, 1, true>(c...` 81.86 ×1 [132, 1, 1] [256, 1, 1] | `okc_moe::moe_route_kernel(float const*, float con...` 72.32 ×1 [1024, 1, 1] [512, 1, 1] |
| 12 | `_rownorm_kernel` 65.92 ×1 [16384, 1, 1] [128, 1, 1] | `void okc_moe::qk_prep_kernel<true, false, long lo...` 25.25 ×1 [16384, 1, 1] [128, 1, 1] |
| 13 | `void ck::ck_gemm<8, 2, 16, 8, false, 0, 1, true>(...` 40.10 ×1 [132, 1, 1] [256, 1, 1] | `void okc_attn::attn_prep_kernel<2>(unsigned char ...` 7.20 ×1 [288, 2, 1] [256, 1, 1] |
| 14 | `_qkpost_kernel` 31.01 ×1 [16384, 1, 1] [64, 1, 1] |  |

- ours-r10f5: 9 more kernels, 55.68 µs, e.g. `_onorm_kernel` 26.43, `_qscatter_kernel` 16.67, `_hsplit_kernel` 2.69, `void flash::prepare_varlen_num_blocks...` 2.21

Kernel trace files: `h200/vjeux_cmp/results/traces/`. Raw JSON: `h200/vjeux_cmp/results/prefill.json`.
