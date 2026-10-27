# H200 comparison — our rows vs team vjeux (okc-2026 @ 3fa2f6b)

Generated from `h200/vjeux_cmp/results/*.json`. Hardware in the first run: NVIDIA H200 (132 SMs, torch 2.14.1+cu130). Timing: CUDA-graph replay, 256 MB read flush + 300 µs gate before every replay, event median of ≥ 40 replays, net of replay overhead. Ratio = ours / vjeux (> 1: vjeux is faster).

## Headline

| problem | our file | prepare s | geomean µs | ratio vs vjeux | judge-shaped ratio | kernels/call (ours → vjeux) |
|---|---|---|---|---|---|---|
| decode | `cand_o11a_cz_frozen.py` | 10.7 | 211.4233 | **1.139** | 1.145 | 13 → 9 |
| decode | `cand_o12b_frozen.py` | 162.75 | 208.2813 | **1.122** | 1.1258 | 13 → 9 |
| moe | `cand_r19_fc.py` | 2.92 | 108.4918 | **1.1688** | 1.1688 | 3 → 1 |
| moe | `cand_r20_fc.py` | 62.05 | 106.2576 | **1.1448** | 1.1448 | 3 → 1 |
| attention | `cand_r12_frozen_d.py` | 0.0 | 26.9817 | **1.186** | 1.1662 | 1 → 1 |
| prefill | `cand_r10_f5.py` | 62.3 | 4244.0832 | **1.161** | 1.181 | 31 → 14 |
| bf16 | `cand_r12_a.py` | 11.06 | 10.2362 | **1.0796** | 1.0737 | 1 → 1 |

`judge-shaped ratio`: per load the weight-weighted sums, then the geomean over loads — the same shape as the board's speedup, but ours-vs-vjeux instead of ours-vs-SGLang.

## decode — muse_decode_layer

| role | status | import s | prepare s | geomean µs | ratio | w-ratio |
|---|---|---|---|---|---|---|
| ours-o11a | ok | 22.77 | 10.7 | 211.4233 | 1.139 | 1.145 |
| ours-o12b | ok | 9.68 | 162.75 | 208.2813 | 1.122 | 1.1258 |
| vjeux | ok | 0.24 | 331.49 | 185.6288 | — | — |

| shape | ours-o11a µs | ours-o11a/vjeux | ours-o12b µs | ours-o12b/vjeux | vjeux µs |
|---|---|---|---|---|---|
| batch=1 ctx=80000 dist=soft layer=sliding load=decode 1 page=1 | 81.04 | 1.106 | 80.66 | 1.101 | 73.28 |
| batch=1 ctx=80000 dist=soft layer=full load=decode 1 page=1 | 98.74 | 1.150 | 98.51 | 1.147 | 85.87 |
| batch=16 ctx=80000 dist=soft layer=sliding load=decode 16 page=1 spread=agentic | 158.24 | 1.116 | 157.94 | 1.114 | 141.74 |
| batch=16 ctx=80000 dist=soft layer=full load=decode 16 page=1 spread=agentic | 216.61 | 1.122 | 217.62 | 1.128 | 192.99 |
| batch=32 ctx=80000 dist=soft layer=sliding load=decode 32 page=1 spread=agentic | 157.89 | 1.112 | 156.42 | 1.102 | 142.00 |
| batch=32 ctx=80000 dist=soft layer=full load=decode 32 page=1 spread=agentic | 350.13 | 1.065 | 350.06 | 1.065 | 328.62 |
| batch=1 ctx=80000 dist=soft layer=sliding load=verify 1 page=1 q_len=8 | 127.94 | 1.105 | 127.18 | 1.099 | 115.74 |
| batch=1 ctx=80000 dist=soft layer=full load=verify 1 page=1 q_len=8 | 150.10 | 1.103 | 149.33 | 1.097 | 136.08 |
| batch=16 ctx=80000 dist=soft layer=sliding load=verify 16 page=1 q_len=8 spread=agentic | 317.23 | 1.258 | 317.79 | 1.260 | 252.26 |
| batch=16 ctx=80000 dist=soft layer=full load=verify 16 page=1 q_len=8 spread=agentic | 370.93 | 1.164 | 371.25 | 1.165 | 318.77 |
| batch=32 ctx=80000 dist=soft layer=sliding load=verify 32 page=1 q_len=8 spread=agentic | 424.78 | 1.266 | 382.62 | 1.140 | 335.58 |
| batch=32 ctx=80000 dist=soft layer=full load=verify 32 page=1 q_len=8 spread=agentic | 548.14 | 1.118 | 519.90 | 1.060 | 490.30 |

`traced GPU µs` = sum of kernel durations of one graph replay under CUPTI (inflated a few % to ~25% vs the event-timed number); `top share` = biggest kernel's share of that.

| role | shape | kernels/call | distinct | traced GPU µs | timed µs | top share | biggest kernel |
|---|---|---|---|---|---|---|---|
| ours-o11a | batch=1 ctx=80000 dist=soft layer=sliding... | 13 | 12 | 120.10 | 81.04 | 24.3% | `void lsk::lsk_kernel<1, 1, 2, false, 4, true>(uin...` 29.15 |
| ours-o11a | batch=16 ctx=80000 dist=soft layer=slidin... | 13 | 12 | 210.43 | 158.24 | 26.2% | `void moe::moe_gemm<8, 4, 2, 1, 67110913, true, 2,...` 55.20 |
| ours-o11a | batch=32 ctx=80000 dist=soft layer=slidin... | 13 | 12 | 231.26 | 157.89 | 20.9% | `void moe::moe_gemm<8, 2, 2, 2, 67110913, true, 2,...` 48.32 |
| ours-o12b | batch=1 ctx=80000 dist=soft layer=sliding... | 13 | 12 | 116.90 | 80.66 | 24.7% | `void lsk::lsk_kernel<1, 1, 2, false, 4, true>(uin...` 28.86 |
| ours-o12b | batch=16 ctx=80000 dist=soft layer=slidin... | 13 | 12 | 210.59 | 157.94 | 26.2% | `void moe::moe_gemm<8, 4, 2, 1, 67110913, true, 2,...` 55.20 |
| ours-o12b | batch=32 ctx=80000 dist=soft layer=slidin... | 13 | 12 | 228.58 | 156.42 | 21.2% | `void moe::moe_gemm<8, 2, 2, 2, 67110913, true, 2,...` 48.55 |
| vjeux | batch=1 ctx=80000 dist=soft layer=sliding... | 9 | 9 | 94.78 | 73.28 | 30.8% | `void okc::moe_fused<false>(okc::Params)` 29.22 |
| vjeux | batch=16 ctx=80000 dist=soft layer=slidin... | 9 | 9 | 164.67 | 141.74 | 51.4% | `void okc::moe_fused<false>(okc::Params)` 84.67 |
| vjeux | batch=32 ctx=80000 dist=soft layer=slidin... | 10 | 10 | 162.97 | 142.00 | 45.9% | `void okc::moe_fused<false>(okc::Params)` 74.78 |

Top kernels at shape `batch=16 ctx=80000 dist=soft layer=sliding load=decode 16 page=1 sp...`:

| # | ours-o11a (µs ×calls) | ours-o12b (µs ×calls) | vjeux (µs ×calls) |
|---|---|---|---|
| 1 | `void moe::moe_gemm<8, 4, 2, 1, 67110913, tr...` 55.20 ×1 | `void moe::moe_gemm<8, 4, 2, 1, 67110913, tr...` 55.20 ×1 | `void okc::moe_fused<false>(okc::Params)` 84.67 ×1 |
| 2 | `void moe::moe_gemm<8, 2, 2, 1, 67127809, fa...` 47.46 ×1 | `void moe::moe_gemm<8, 2, 2, 1, 67127809, fa...` 48.10 ×1 | `void sk2_kernel<1, 16, 4, 1, 8, 1, 5, true,...` 19.42 ×1 |
| 3 | `void lsk::lsk_kernel<2, 2, 1, false, 3, tru...` 33.63 ×2 | `void lsk::lsk_kernel<2, 2, 1, false, 3, tru...` 33.44 ×2 | `void sk2_kernel<1, 16, 4, 1, 4, 1, 5, true,...` 15.39 ×1 |
| 4 | `void lsk::lsk_kernel<2, 2, 2, false, 2, tru...` 16.03 ×1 | `void lsk::lsk_kernel<2, 2, 2, false, 2, tru...` 15.87 ×1 | `void (anonymous namespace)::attn_kernel<1, ...` 10.50 ×1 |
| 5 | `void moe::moe_combine<true>(int const*, flo...` 13.18 ×1 | `void moe::moe_combine<true>(int const*, flo...` 12.74 ×1 | `void sk2_kernel<1, 16, 3, 1, 4, 2, 5, true,...` 10.40 ×1 |
| 6 | `void sl::sl_kernel<false, 8>(sl::Params)` 11.14 ×1 | `void sl::sl_kernel<false, 8>(sl::Params)` 11.42 ×1 | `_route_split` 7.17 ×1 |

## moe — muse_moe_w4a16

| role | status | import s | prepare s | geomean µs | ratio | w-ratio |
|---|---|---|---|---|---|---|
| ours-r19 | ok | 0.02 | 2.92 | 108.4918 | 1.1688 | 1.1688 |
| ours-r20 | ok | 0.02 | 62.05 | 106.2576 | 1.1448 | 1.1448 |
| vjeux | ok | 0.19 | 175.63 | 92.8206 | — | — |

| shape | ours-r19 µs | ours-r19/vjeux | ours-r20 µs | ours-r20/vjeux | vjeux µs |
|---|---|---|---|---|---|
| bs=1 load=decode 1 sharding=ep8 | 29.42 | 1.301 | 29.71 | 1.313 | 22.62 |
| bs=16 load=decode 16 sharding=ep8 | 113.10 | 1.062 | 112.86 | 1.060 | 106.48 |
| bs=32 load=decode 32 sharding=ep8 | 150.26 | 1.072 | 150.35 | 1.073 | 140.18 |
| bs=8 load=verify 1 sharding=ep8 | 55.70 | 1.115 | 56.34 | 1.128 | 49.95 |
| bs=128 load=verify 16 sharding=ep8 | 211.84 | 1.095 | 211.39 | 1.093 | 193.42 |
| bs=256 load=verify 32 sharding=ep8 | 276.40 | 1.410 | 239.71 | 1.223 | 196.02 |

`traced GPU µs` = sum of kernel durations of one graph replay under CUPTI (inflated a few % to ~25% vs the event-timed number); `top share` = biggest kernel's share of that.

| role | shape | kernels/call | distinct | traced GPU µs | timed µs | top share | biggest kernel |
|---|---|---|---|---|---|---|---|
| ours-r19 | bs=1 load=decode 1 sharding=ep8 | 3 | 3 | 40.93 | 29.42 | 41.1% | `void moe::moe_gemm<8, 8, 2, 1, 2049, true, 2, fal...` 16.83 |
| ours-r19 | bs=32 load=decode 32 sharding=ep8 | 3 | 3 | 198.18 | 150.26 | 52.0% | `void moe::moe_gemm<8, 2, 2, 2, 67110913, true, 2,...` 102.98 |
| ours-r19 | bs=256 load=verify 32 sharding=ep8 | 6 | 6 | 408.61 | 276.40 | 36.4% | `void moe::moe_gemm<8, 2, 2, 2, 67110913, true, 2,...` 148.71 |
| ours-r20 | bs=1 load=decode 1 sharding=ep8 | 3 | 3 | 41.50 | 29.71 | 41.9% | `void moe::moe_gemm<8, 8, 2, 1, 2049, true, 2, fal...` 17.41 |
| ours-r20 | bs=32 load=decode 32 sharding=ep8 | 3 | 3 | 195.65 | 150.35 | 52.9% | `void moe::moe_gemm<8, 2, 2, 2, 67110913, true, 2,...` 103.42 |
| ours-r20 | bs=256 load=verify 32 sharding=ep8 | 2 | 2 | 281.89 | 239.71 | 83.1% | `void wsk::wsk_gemm<4, 1, 4, 4, 32, 1, 0, 1, 0, 2>...` 234.11 |
| vjeux | bs=1 load=decode 1 sharding=ep8 | 1 | 1 | 23.10 | 22.62 | 100.0% | `void okc::moe_fused<false>(okc::Params)` 23.10 |
| vjeux | bs=32 load=decode 32 sharding=ep8 | 1 | 1 | 142.27 | 140.18 | 100.0% | `void okc::moe_fused<false>(okc::Params)` 142.27 |
| vjeux | bs=256 load=verify 32 sharding=ep8 | 1 | 1 | 199.23 | 196.02 | 100.0% | `void okc::moe_fused<true>(okc::Params)` 199.23 |

Top kernels at shape `bs=32 load=decode 32 sharding=ep8`:

| # | ours-r19 (µs ×calls) | ours-r20 (µs ×calls) | vjeux (µs ×calls) |
|---|---|---|---|
| 1 | `void moe::moe_gemm<8, 2, 2, 2, 67110913, tr...` 102.98 ×1 | `void moe::moe_gemm<8, 2, 2, 2, 67110913, tr...` 103.42 ×1 | `void okc::moe_fused<false>(okc::Params)` 142.27 ×1 |
| 2 | `void moe::moe_gemm<8, 2, 2, 2, 67127809, fa...` 72.16 ×1 | `void moe::moe_gemm<8, 2, 2, 2, 67127809, fa...` 70.94 ×1 |  |
| 3 | `void moe::moe_combine<true>(int const*, flo...` 23.04 ×1 | `void moe::moe_combine<true>(int const*, flo...` 21.28 ×1 |  |
| 4 |  |  |  |
| 5 |  |  |  |
| 6 |  |  |  |

## attention — muse_attention_decode

| role | status | import s | prepare s | geomean µs | ratio | w-ratio |
|---|---|---|---|---|---|---|
| ours-r12d | ok | 3.46 | 0.0 | 26.9817 | 1.186 | 1.1662 |
| vjeux | ok | 0.01 | 0.0 | 22.7505 | — | — |

| shape | ours-r12d µs | ours-r12d/vjeux | vjeux µs |
|---|---|---|---|
| batch=1 ctx=80000 dist=soft heads=tp8 layer=sliding load=decode 1 page=1 | 6.14 | 1.223 | 5.02 |
| batch=1 ctx=80000 dist=coherent heads=tp8 layer=full load=decode 1 page=1 | 14.43 | 1.248 | 11.57 |
| batch=16 ctx=80000 dist=soft heads=tp8 layer=sliding load=decode 16 page=1 spread=agentic | 9.41 | 1.167 | 8.06 |
| batch=16 ctx=80000 dist=coherent heads=tp8 layer=full load=decode 16 page=1 spread=agentic | 90.61 | 1.092 | 83.01 |
| batch=32 ctx=80000 dist=soft heads=tp8 layer=sliding load=decode 32 page=1 spread=agentic | 12.38 | 1.240 | 9.98 |
| batch=32 ctx=80000 dist=coherent heads=tp8 layer=full load=decode 32 page=1 spread=agentic | 174.34 | 1.086 | 160.53 |
| batch=1 ctx=80000 dist=soft heads=tp8 layer=sliding load=verify 1 page=1 q_len=8 | 10.43 | 1.468 | 7.10 |
| batch=1 ctx=80000 dist=coherent heads=tp8 layer=full load=verify 1 page=1 q_len=8 | 16.98 | 1.163 | 14.59 |
| batch=16 ctx=80000 dist=soft heads=tp8 layer=sliding load=verify 16 page=1 q_len=8 spread=agentic | 14.59 | 1.249 | 11.68 |
| batch=16 ctx=80000 dist=coherent heads=tp8 layer=full load=verify 16 page=1 q_len=8 spread=agentic | 105.50 | 1.093 | 96.53 |
| batch=32 ctx=80000 dist=soft heads=tp8 layer=sliding load=verify 32 page=1 q_len=8 spread=agentic | 17.71 | 1.188 | 14.91 |
| batch=32 ctx=80000 dist=coherent heads=tp8 layer=full load=verify 32 page=1 q_len=8 spread=agentic | 188.93 | 1.068 | 176.93 |

`traced GPU µs` = sum of kernel durations of one graph replay under CUPTI (inflated a few % to ~25% vs the event-timed number); `top share` = biggest kernel's share of that.

| role | shape | kernels/call | distinct | traced GPU µs | timed µs | top share | biggest kernel |
|---|---|---|---|---|---|---|---|
| ours-r12d | batch=1 ctx=80000 dist=soft heads=tp8 lay... | 1 | 1 | 7.49 | 6.14 | 100.0% | `void sl::sl_kernel<false, 8, 0, false, false, tru...` 7.49 |
| ours-r12d | batch=16 ctx=80000 dist=soft heads=tp8 la... | 1 | 1 | 11.01 | 9.41 | 100.0% | `void sl::sl_kernel<false, 8, 0, false, true, fals...` 11.01 |
| ours-r12d | batch=32 ctx=80000 dist=soft heads=tp8 la... | 1 | 1 | 14.85 | 12.38 | 100.0% | `void sl::sl_kernel<false, 8, 0, true, true, false...` 14.85 |
| vjeux | batch=1 ctx=80000 dist=soft heads=tp8 lay... | 1 | 1 | 5.28 | 5.02 | 100.0% | `void (anonymous namespace)::attn_kernel<1, false,...` 5.28 |
| vjeux | batch=16 ctx=80000 dist=soft heads=tp8 la... | 1 | 1 | 10.21 | 8.06 | 100.0% | `void (anonymous namespace)::attn_kernel<1, false,...` 10.21 |
| vjeux | batch=32 ctx=80000 dist=soft heads=tp8 la... | 1 | 1 | 12.74 | 9.98 | 100.0% | `void (anonymous namespace)::attn_kernel<1, false,...` 12.74 |

Top kernels at shape `batch=16 ctx=80000 dist=soft heads=tp8 layer=sliding load=decode 16...`:

| # | ours-r12d (µs ×calls) | vjeux (µs ×calls) |
|---|---|---|
| 1 | `void sl::sl_kernel<false, 8, 0, false, true...` 11.01 ×1 | `void (anonymous namespace)::attn_kernel<1, ...` 10.21 ×1 |
| 2 |  |  |
| 3 |  |  |
| 4 |  |  |
| 5 |  |  |
| 6 |  |  |

## prefill — muse_prefill_layer

| role | status | import s | prepare s | geomean µs | ratio | w-ratio |
|---|---|---|---|---|---|---|
| ours-r10f5 | ok | 9.92 | 62.3 | 4244.0832 | 1.161 | 1.181 |
| vjeux | ok | 1.96 | 56.57 | 3655.4391 | — | — |

| shape | ours-r10f5 µs | ours-r10f5/vjeux | vjeux µs |
|---|---|---|---|
| batch=1 ctx=80000 dist=soft layer=sliding load=turn 1 page=1 q_len=753 | 690.54 | 1.311 | 526.66 |
| batch=1 ctx=80000 dist=soft layer=full load=turn 1 page=1 q_len=753 | 1085.68 | 1.243 | 873.14 |
| batch=4 ctx=80000 dist=soft layer=sliding load=turn 4 page=1 q_len=753 | 1880.54 | 1.156 | 1626.32 |
| batch=4 ctx=80000 dist=soft layer=full load=turn 4 page=1 q_len=753 | 3458.21 | 1.166 | 2965.73 |
| batch=1 ctx=0 dist=soft layer=full load=first turn page=1 q_len=16384 | 9679.70 | 1.086 | 8914.83 |
| batch=1 ctx=32768 dist=soft layer=sliding load=first turn page=1 q_len=16384 | 9620.62 | 1.099 | 8754.14 |
| batch=1 ctx=32768 dist=soft layer=full load=first turn page=1 q_len=16384 | 13641.65 | 1.115 | 12231.28 |
| batch=1 ctx=65536 dist=soft layer=full load=first turn page=1 q_len=16384 | 16994.62 | 1.129 | 15058.14 |

`traced GPU µs` = sum of kernel durations of one graph replay under CUPTI (inflated a few % to ~25% vs the event-timed number); `top share` = biggest kernel's share of that.

| role | shape | kernels/call | distinct | traced GPU µs | timed µs | top share | biggest kernel |
|---|---|---|---|---|---|---|---|
| ours-r10f5 | batch=1 ctx=80000 dist=soft layer=sliding... | 21 | 18 | 776.16 | 690.54 | 32.3% | `void ckw::ckw_gemm<2, 1, 128, 4, true, 0, 0, 2, 1...` 250.75 |
| ours-r10f5 | batch=4 ctx=80000 dist=soft layer=sliding... | 31 | 25 | 2331.78 | 1880.54 | 13.8% | `void ckw::ckw_gemm<2, 1, 128, 8, true, 0, 0, 1, 1...` 322.94 |
| ours-r10f5 | batch=1 ctx=32768 dist=soft layer=sliding... | 28 | 23 | 9332.73 | 9620.62 | 27.0% | `nvjet_sm90_tst_192x192_64x4_2x1_v_bz_coopB_TNN` 2520.90 |
| vjeux | batch=1 ctx=80000 dist=soft layer=sliding... | 16 | 15 | 642.46 | 526.66 | 36.3% | `void okc_moe::moe_fused_persistent<0>(okc_moe::Fu...` 232.90 |
| vjeux | batch=4 ctx=80000 dist=soft layer=sliding... | 14 | 13 | 1715.07 | 1626.32 | 34.4% | `void okc_moe::moe_fused_persistent<1>(okc_moe::Fu...` 590.81 |
| vjeux | batch=1 ctx=32768 dist=soft layer=sliding... | 14 | 13 | 8404.88 | 8754.14 | 34.6% | `void okc_moe::moe_fused_persistent<1>(okc_moe::Fu...` 2909.17 |

Top kernels at shape `batch=4 ctx=80000 dist=soft layer=sliding load=turn 4 page=1 q_len=753`:

| # | ours-r10f5 (µs ×calls) | vjeux (µs ×calls) |
|---|---|---|
| 1 | `void ckw::ckw_gemm<2, 1, 128, 8, true, 0, 0...` 322.94 ×1 | `void okc_moe::moe_fused_persistent<1>(okc_m...` 590.81 ×1 |
| 2 | `nvjet_sm90_tst_256x152_64x4_1x2_h_bz_coopA_TNT` 319.52 ×2 | `nvjet_sm90_tst_256x152_64x4_1x2_h_bz_coopA_TNT` 318.85 ×2 |
| 3 | `nvjet_sm90_tst_128x256_64x4_2x1_v_bz_coopA_TNN` 283.46 ×1 | `nvjet_sm90_tst_128x256_64x4_2x1_v_bz_coopA_TNN` 288.29 ×1 |
| 4 | `kernel_cutlass_kernel_quackepiloguefrontend...` 272.51 ×1 | `nvjet_sm90_tst_192x144_64x5_1x2_h_bz_coopB_TNT` 146.53 ×1 |
| 5 | `_dequant_p_kernel` 224.06 ×2 | `void okc_moe::boundary_kernel<512, false, f...` 78.46 ×1 |
| 6 | `_boundary_kernel` 167.52 ×2 | `void okc_moe::boundary_kernel<512, true, fa...` 77.09 ×1 |

## bf16 — muse_bf16_proj

| role | status | import s | prepare s | geomean µs | ratio | w-ratio |
|---|---|---|---|---|---|---|
| ours-r12a | ok | 0.1 | 11.06 | 10.2362 | 1.0796 | 1.0737 |
| vjeux | ok | 0.2 | 94.41 | 9.4818 | — | — |

| shape | ours-r12a µs | ours-r12a/vjeux | vjeux µs |
|---|---|---|---|
| layer=qkv_gate load=decode 1 m=1 | 9.97 | 1.105 | 9.02 |
| layer=o load=decode 1 m=1 | 5.68 | 1.099 | 5.17 |
| layer=pooler load=decode 1 m=1 | 15.23 | 1.094 | 13.92 |
| layer=unpooler load=decode 1 m=1 | 4.93 | 1.278 | 3.86 |
| layer=router load=decode 1 m=1 | 4.88 | 1.230 | 3.97 |
| layer=qkv_gate load=decode 16 m=16 | 11.92 | 1.213 | 9.82 |
| layer=o load=decode 16 m=16 | 6.00 | 1.019 | 5.89 |
| layer=pooler load=decode 16 m=16 | 15.30 | 1.058 | 14.46 |
| layer=unpooler load=decode 16 m=16 | 15.25 | 1.066 | 14.30 |
| layer=router load=decode 16 m=16 | 5.41 | 1.060 | 5.10 |
| layer=qkv_gate load=decode 32 m=32 | 12.93 | 1.180 | 10.96 |
| layer=o load=decode 32 m=32 | 6.14 | 1.049 | 5.86 |
| layer=pooler load=decode 32 m=32 | 18.18 | 1.195 | 15.22 |
| layer=unpooler load=decode 32 m=32 | 17.07 | 1.150 | 14.85 |
| layer=router load=decode 32 m=32 | 6.05 | 1.112 | 5.44 |
| layer=qkv_gate load=verify 1 m=8 | 10.67 | 1.108 | 9.63 |
| layer=o load=verify 1 m=8 | 5.95 | 1.042 | 5.71 |
| layer=pooler load=verify 1 m=8 | 15.01 | 1.061 | 14.14 |
| layer=unpooler load=verify 1 m=8 | 4.99 | 1.080 | 4.62 |
| layer=router load=verify 1 m=8 | 5.07 | 0.991 | 5.12 |
| layer=qkv_gate load=verify 16 m=128 | 16.21 | 1.089 | 14.88 |
| layer=o load=verify 16 m=128 | 6.93 | 0.962 | 7.20 |
| layer=pooler load=verify 16 m=128 | 20.59 | 0.953 | 21.60 |
| layer=unpooler load=verify 16 m=128 | 19.22 | 1.010 | 19.02 |
| layer=router load=verify 16 m=128 | 7.60 | 1.185 | 6.42 |
| layer=qkv_gate load=verify 32 m=256 | 18.94 | 0.985 | 19.23 |
| layer=o load=verify 32 m=256 | 8.75 | 0.966 | 9.06 |
| layer=pooler load=verify 32 m=256 | 25.49 | 0.953 | 26.74 |
| layer=unpooler load=verify 32 m=256 | 24.10 | 0.997 | 24.16 |
| layer=router load=verify 32 m=256 | 8.70 | 1.204 | 7.23 |

`traced GPU µs` = sum of kernel durations of one graph replay under CUPTI (inflated a few % to ~25% vs the event-timed number); `top share` = biggest kernel's share of that.

| role | shape | kernels/call | distinct | traced GPU µs | timed µs | top share | biggest kernel |
|---|---|---|---|---|---|---|---|
| ours-r12a | layer=qkv_gate load=decode 1 m=1 | 1 | 1 | 10.62 | 9.97 | 100.0% | `void lzk::lzk_kernel<1, 1, 2, 4, 1>(uint4 const*,...` 10.62 |
| ours-r12a | layer=pooler load=verify 16 m=128 | 1 | 1 | 20.70 | 20.59 | 100.0% | `nvjet_sm90_tst_64x64_64x13_1x2_h_bz_NNT` 20.70 |
| ours-r12a | layer=unpooler load=verify 32 m=256 | 1 | 1 | 23.94 | 24.10 | 100.0% | `nvjet_sm90_tst_128x128_64x6_2x1_v_bz_TNT` 23.94 |
| vjeux | layer=qkv_gate load=decode 1 m=1 | 1 | 1 | 9.63 | 9.02 | 100.0% | `void cgemv_kernel<2, 256, 8192>(unsigned char con...` 9.63 |
| vjeux | layer=pooler load=verify 16 m=128 | 1 | 1 | 20.99 | 21.60 | 100.0% | `void gq_kernel<128, 1, 8, 2>(CUtensorMap_st, CUte...` 20.99 |
| vjeux | layer=unpooler load=verify 32 m=256 | 1 | 1 | 23.71 | 24.16 | 100.0% | `nvjet_sm90_tst_128x128_64x6_2x1_v_bz_NNT` 23.71 |

Top kernels at shape `layer=pooler load=verify 16 m=128`:

| # | ours-r12a (µs ×calls) | vjeux (µs ×calls) |
|---|---|---|
| 1 | `nvjet_sm90_tst_64x64_64x13_1x2_h_bz_NNT` 20.70 ×1 | `void gq_kernel<128, 1, 8, 2>(CUtensorMap_st...` 20.99 ×1 |
| 2 |  |  |
| 3 |  |  |
| 4 |  |  |
| 5 |  |  |
| 6 |  |  |

---
Per-problem detail: [`results/decode.md`](results/decode.md), [`results/moe.md`](results/moe.md), [`results/attention.md`](results/attention.md), [`results/prefill.md`](results/prefill.md), [`results/bf16.md`](results/bf16.md).
