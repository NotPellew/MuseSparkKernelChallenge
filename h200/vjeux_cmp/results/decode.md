# decode — ours vs vjeux (muse_decode_layer)

2026-10-27 22:19:42 · NVIDIA H200 (132 SMs, torch 2.14.1+cu130) · 40 replays/shape · 256 MB read flush + 300 µs gate · net of replay overhead

Ratio = ours / vjeux on the same shape (> 1 means vjeux is faster). `w-geomean` is the judge shape: weighted sums per load, then geomean over loads.

| role | file | import s | prepare s | status | geomean µs | ratio vs vjeux | w-geomean |
|---|---|---|---|---|---|---|---|
| ours-o11a | `cand_o11a_cz_frozen.py` | 22.77 | 10.7 | ok | 211.4233 | 1.139 | 1.145 |
| ours-o12b | `cand_o12b_frozen.py` | 9.68 | 162.75 | ok | 208.2813 | 1.122 | 1.1258 |
| vjeux | `muse_decode_layer.py` | 0.24 | 331.49 | ok | 185.6288 |  |  |

## Per-shape time (µs, net of replay overhead)

| shape | w | ours-o11a | ours-o12b | vjeux | ours-o11a / vjeux | ours-o12b / vjeux |
|---|---|---|---|---|---|---|
| batch=1 ctx=80000 dist=soft layer=sliding load=decode 1 page=1 | 46 | 81.04 | 80.66 | 73.28 | 1.106 | 1.101 |
| batch=1 ctx=80000 dist=soft layer=full load=decode 1 page=1 | 16 | 98.74 | 98.51 | 85.87 | 1.150 | 1.147 |
| batch=16 ctx=80000 dist=soft layer=sliding load=decode 16 page=1 spread=agentic | 46 | 158.24 | 157.94 | 141.74 | 1.116 | 1.114 |
| batch=16 ctx=80000 dist=soft layer=full load=decode 16 page=1 spread=agentic | 16 | 216.61 | 217.62 | 192.99 | 1.122 | 1.128 |
| batch=32 ctx=80000 dist=soft layer=sliding load=decode 32 page=1 spread=agentic | 46 | 157.89 | 156.42 | 142.00 | 1.112 | 1.102 |
| batch=32 ctx=80000 dist=soft layer=full load=decode 32 page=1 spread=agentic | 16 | 350.13 | 350.06 | 328.62 | 1.065 | 1.065 |
| batch=1 ctx=80000 dist=soft layer=sliding load=verify 1 page=1 q_len=8 | 46 | 127.94 | 127.18 | 115.74 | 1.105 | 1.099 |
| batch=1 ctx=80000 dist=soft layer=full load=verify 1 page=1 q_len=8 | 16 | 150.10 | 149.33 | 136.08 | 1.103 | 1.097 |
| batch=16 ctx=80000 dist=soft layer=sliding load=verify 16 page=1 q_len=8 spread=agentic | 46 | 317.23 | 317.79 | 252.26 | 1.258 | 1.260 |
| batch=16 ctx=80000 dist=soft layer=full load=verify 16 page=1 q_len=8 spread=agentic | 16 | 370.93 | 371.25 | 318.77 | 1.164 | 1.165 |
| batch=32 ctx=80000 dist=soft layer=sliding load=verify 32 page=1 q_len=8 spread=agentic | 46 | 424.78 | 382.62 | 335.58 | 1.266 | 1.140 |
| batch=32 ctx=80000 dist=soft layer=full load=verify 32 page=1 q_len=8 spread=agentic | 16 | 548.14 | 519.90 | 490.30 | 1.118 | 1.060 |

## Kernels per call (one graph replay, CUPTI)

`traced GPU µs` is the sum of kernel durations inside the profiled replay (CUPTI inflates per-kernel times by a few to ~25%, so it can exceed the event-timed `timed µs`); `top share` is the biggest kernel's share of the traced GPU time.

| role | shape | kernels/call | distinct | traced GPU µs | timed µs | top share | biggest kernel |
|---|---|---|---|---|---|---|---|
| ours-o11a | batch=1 ctx=80000 dist=soft layer=sliding l... | 13 | 12 | 120.10 | 81.04 | 24.3% | `void lsk::lsk_kernel<1, 1, 2, false, 4, true>(uin...` 29.15 |
| ours-o11a | batch=16 ctx=80000 dist=soft layer=sliding ... | 13 | 12 | 210.43 | 158.24 | 26.2% | `void moe::moe_gemm<8, 4, 2, 1, 67110913, true, 2,...` 55.20 |
| ours-o11a | batch=32 ctx=80000 dist=soft layer=sliding ... | 13 | 12 | 231.26 | 157.89 | 20.9% | `void moe::moe_gemm<8, 2, 2, 2, 67110913, true, 2,...` 48.32 |
| ours-o12b | batch=1 ctx=80000 dist=soft layer=sliding l... | 13 | 12 | 116.90 | 80.66 | 24.7% | `void lsk::lsk_kernel<1, 1, 2, false, 4, true>(uin...` 28.86 |
| ours-o12b | batch=16 ctx=80000 dist=soft layer=sliding ... | 13 | 12 | 210.59 | 157.94 | 26.2% | `void moe::moe_gemm<8, 4, 2, 1, 67110913, true, 2,...` 55.20 |
| ours-o12b | batch=32 ctx=80000 dist=soft layer=sliding ... | 13 | 12 | 228.58 | 156.42 | 21.2% | `void moe::moe_gemm<8, 2, 2, 2, 67110913, true, 2,...` 48.55 |
| vjeux | batch=1 ctx=80000 dist=soft layer=sliding l... | 9 | 9 | 94.78 | 73.28 | 30.8% | `void okc::moe_fused<false>(okc::Params)` 29.22 |
| vjeux | batch=16 ctx=80000 dist=soft layer=sliding ... | 9 | 9 | 164.67 | 141.74 | 51.4% | `void okc::moe_fused<false>(okc::Params)` 84.67 |
| vjeux | batch=32 ctx=80000 dist=soft layer=sliding ... | 10 | 10 | 162.97 | 142.00 | 45.9% | `void okc::moe_fused<false>(okc::Params)` 74.78 |

### Shown shape 0: batch=1 ctx=80000 dist=soft layer=sliding load=decode 1 page=1

| # | ours-o11a: kernel (µs, ×calls, grid, block) | ours-o12b: kernel (µs, ×calls, grid, block) | vjeux: kernel (µs, ×calls, grid, block) |
|---|---|---|---|
| 1 | `void lsk::lsk_kernel<1, 1, 2, false, 4, true>(uin...` 29.15 ×2 [432, 1, 1] [256, 1, 1] | `void lsk::lsk_kernel<1, 1, 2, false, 4, true>(uin...` 28.86 ×2 [432, 1, 1] [256, 1, 1] | `void okc::moe_fused<false>(okc::Params)` 29.22 ×1 [132, 1, 1] [288, 1, 1] |
| 2 | `void moe::moe_gemm<8, 8, 2, 1, 2049, true, 2, fal...` 18.24 ×1 [264, 1, 1] [256, 1, 1] | `void moe::moe_gemm<8, 8, 2, 1, 2049, true, 2, fal...` 16.93 ×1 [264, 1, 1] [256, 1, 1] | `void sk2_kernel<1, 8, 4, 1, 8, 1, 6, true, false,...` 19.74 ×1 [128, 1, 1] [416, 1, 1] |
| 3 | `void moe::moe_gemm<8, 4, 1, 1, 18945, false, 3, f...` 16.26 ×1 [396, 1, 1] [256, 1, 1] | `void moe::moe_gemm<8, 4, 1, 1, 18945, false, 3, f...` 15.30 ×1 [396, 1, 1] [256, 1, 1] | `void sk2_kernel<1, 8, 3, 1, 4, 2, 6, true, false,...` 9.92 ×1 [96, 1, 1] [288, 1, 1] |
| 4 | `void lsk::lsk_kernel<1, 1, 2, true, 2>(uint4 cons...` 8.10 ×1 [128, 1, 1] [256, 1, 1] | `void lsk::lsk_kernel<1, 1, 2, true, 2>(uint4 cons...` 8.26 ×1 [128, 1, 1] [256, 1, 1] | `void (anonymous namespace)::attn_kernel<1, false,...` 6.98 ×1 [32, 1, 1] [128, 1, 1] |
| 5 | `void bnd::attn_bnd<8192>(__nv_bfloat16 const*, fl...` 7.94 ×1 [8, 1, 1] [128, 1, 1] | `void moe::moe_combine<true>(int const*, float con...` 7.84 ×1 [1, 1, 1] [512, 1, 1] | `void sk2_kernel<1, 8, 4, 1, 4, 1, 4, true, false,...` 6.66 ×1 [256, 1, 1] [288, 1, 1] |
| 6 | `void moe::moe_combine<true>(int const*, float con...` 7.84 ×1 [1, 1, 1] [512, 1, 1] | `void bnd::attn_bnd<8192>(__nv_bfloat16 const*, fl...` 7.58 ×1 [8, 1, 1] [128, 1, 1] | `_route_split` 6.62 ×1 [1, 1, 1] [256, 1, 1] |
| 7 | `_skinny_kernel` 6.88 ×1 [128, 1, 1] [128, 1, 1] | `_skinny_kernel` 6.72 ×1 [128, 1, 1] [128, 1, 1] | `_boundary1` 5.50 ×1 [1, 1, 1] [512, 1, 1] |
| 8 | `void sl::sl_kernel<false, 8>(sl::Params)` 6.66 ×1 [16, 1, 1] [256, 1, 1] | `_routing_kernel` 6.72 ×1 [1, 1, 1] [128, 1, 1] | `void sk2_kernel<1, 8, 1, 1, 8, 2, 4, true, false,...` 5.15 ×1 [128, 1, 1] [416, 1, 1] |
| 9 | `_routing_kernel` 6.56 ×1 [1, 1, 1] [128, 1, 1] | `void sl::sl_kernel<false, 8>(sl::Params)` 6.08 ×1 [16, 1, 1] [256, 1, 1] | `_boundary2` 4.99 ×1 [1, 1, 1] [512, 1, 1] |
| 10 | `void bnd::ffn_bnd<8192>(__nv_bfloat16 const*, int...` 5.21 ×1 [8, 1, 1] [128, 1, 1] | `void bnd::ffn_bnd<8192>(__nv_bfloat16 const*, int...` 5.28 ×1 [8, 1, 1] [128, 1, 1] |  |
| 11 | `void lsk::lsk_kernel<1, 1, 2, false, 2>(uint4 con...` 5.02 ×1 [256, 1, 1] [256, 1, 1] | `void lsk::lsk_kernel<1, 1, 2, false, 2>(uint4 con...` 5.15 ×1 [256, 1, 1] [256, 1, 1] |  |
| 12 | `_row_norm_kernel` 2.24 ×1 [1, 1, 1] [256, 1, 1] | `_row_norm_kernel` 2.18 ×1 [1, 1, 1] [256, 1, 1] |  |


### Shown shape 2: batch=16 ctx=80000 dist=soft layer=sliding load=decode 16 page=1 spread=agentic

| # | ours-o11a: kernel (µs, ×calls, grid, block) | ours-o12b: kernel (µs, ×calls, grid, block) | vjeux: kernel (µs, ×calls, grid, block) |
|---|---|---|---|
| 1 | `void moe::moe_gemm<8, 4, 2, 1, 67110913, true, 2,...` 55.20 ×1 [264, 1, 1] [256, 1, 1] | `void moe::moe_gemm<8, 4, 2, 1, 67110913, true, 2,...` 55.20 ×1 [264, 1, 1] [256, 1, 1] | `void okc::moe_fused<false>(okc::Params)` 84.67 ×1 [132, 1, 1] [288, 1, 1] |
| 2 | `void moe::moe_gemm<8, 2, 2, 1, 67127809, false, 2...` 47.46 ×1 [264, 1, 1] [256, 1, 1] | `void moe::moe_gemm<8, 2, 2, 1, 67127809, false, 2...` 48.10 ×1 [264, 1, 1] [256, 1, 1] | `void sk2_kernel<1, 16, 4, 1, 8, 1, 5, true, false...` 19.42 ×1 [128, 1, 1] [416, 1, 1] |
| 3 | `void lsk::lsk_kernel<2, 2, 1, false, 3, true>(uin...` 33.63 ×2 [288, 1, 1] [256, 1, 1] | `void lsk::lsk_kernel<2, 2, 1, false, 3, true>(uin...` 33.44 ×2 [288, 1, 1] [256, 1, 1] | `void sk2_kernel<1, 16, 4, 1, 4, 1, 5, true, false...` 15.39 ×1 [256, 1, 1] [288, 1, 1] |
| 4 | `void lsk::lsk_kernel<2, 2, 2, false, 2, true>(uin...` 16.03 ×1 [256, 1, 1] [256, 1, 1] | `void lsk::lsk_kernel<2, 2, 2, false, 2, true>(uin...` 15.87 ×1 [256, 1, 1] [256, 1, 1] | `void (anonymous namespace)::attn_kernel<1, false,...` 10.50 ×1 [16, 16, 1] [128, 1, 1] |
| 5 | `void moe::moe_combine<true>(int const*, float con...` 13.18 ×1 [16, 1, 1] [512, 1, 1] | `void moe::moe_combine<true>(int const*, float con...` 12.74 ×1 [16, 1, 1] [512, 1, 1] | `void sk2_kernel<1, 16, 3, 1, 4, 2, 5, true, false...` 10.40 ×1 [96, 1, 1] [288, 1, 1] |
| 6 | `void sl::sl_kernel<false, 8>(sl::Params)` 11.14 ×1 [8, 16, 1] [256, 1, 1] | `void sl::sl_kernel<false, 8>(sl::Params)` 11.42 ×1 [8, 16, 1] [256, 1, 1] | `_route_split` 7.17 ×1 [16, 1, 1] [256, 1, 1] |
| 7 | `void bnd::attn_bnd<8192>(__nv_bfloat16 const*, fl...` 7.87 ×1 [8, 16, 1] [128, 1, 1] | `void bnd::attn_bnd<8192>(__nv_bfloat16 const*, fl...` 7.78 ×1 [8, 16, 1] [128, 1, 1] | `void sk2_kernel<1, 16, 4, 1, 4, 1, 4, true, false...` 6.56 ×1 [256, 1, 1] [288, 1, 1] |
| 8 | `_skinny_kernel` 6.75 ×1 [128, 1, 1] [128, 1, 1] | `_routing_kernel` 6.85 ×1 [4, 1, 1] [128, 1, 1] | `_boundary1` 5.47 ×1 [16, 1, 1] [512, 1, 1] |
| 9 | `_routing_kernel` 6.59 ×1 [4, 1, 1] [128, 1, 1] | `void lsk::lsk_kernel<2, 1, 2, true, 2>(uint4 cons...` 6.82 ×1 [128, 1, 1] [256, 1, 1] | `_boundary2` 5.09 ×1 [16, 1, 1] [512, 1, 1] |
| 10 | `void lsk::lsk_kernel<2, 1, 2, true, 2>(uint4 cons...` 6.46 ×1 [128, 1, 1] [256, 1, 1] | `_skinny_kernel` 6.43 ×1 [128, 1, 1] [128, 1, 1] |  |
| 11 | `void bnd::ffn_bnd<8192>(__nv_bfloat16 const*, int...` 3.94 ×1 [8, 16, 1] [128, 1, 1] | `void bnd::ffn_bnd<8192>(__nv_bfloat16 const*, int...` 3.84 ×1 [8, 16, 1] [128, 1, 1] |  |
| 12 | `_row_norm_kernel` 2.18 ×1 [16, 1, 1] [256, 1, 1] | `_row_norm_kernel` 2.11 ×1 [16, 1, 1] [256, 1, 1] |  |


### Shown shape 4: batch=32 ctx=80000 dist=soft layer=sliding load=decode 32 page=1 spread=agentic

| # | ours-o11a: kernel (µs, ×calls, grid, block) | ours-o12b: kernel (µs, ×calls, grid, block) | vjeux: kernel (µs, ×calls, grid, block) |
|---|---|---|---|
| 1 | `void moe::moe_gemm<8, 2, 2, 2, 67110913, true, 2,...` 48.32 ×1 [264, 1, 1] [256, 1, 1] | `void moe::moe_gemm<8, 2, 2, 2, 67110913, true, 2,...` 48.55 ×1 [264, 1, 1] [256, 1, 1] | `void okc::moe_fused<false>(okc::Params)` 74.78 ×1 [132, 1, 1] [576, 1, 1] |
| 2 | `void moe::moe_gemm<8, 2, 2, 2, 67127809, false, 2...` 46.05 ×1 [264, 1, 1] [256, 1, 1] | `void moe::moe_gemm<8, 2, 2, 2, 67127809, false, 2...` 45.95 ×1 [264, 1, 1] [256, 1, 1] | `void sk2_kernel<2, 32, 4, 2, 2, 2, 3, true, false...` 19.97 ×1 [128, 1, 1] [256, 1, 1] |
| 3 | `void lsk::lsk_kernel<4, 1, 1, false, 2>(uint4 con...` 25.47 ×1 [256, 1, 1] [256, 1, 1] | `void lsk::lsk_kernel<4, 1, 1, false, 2>(uint4 con...` 24.32 ×1 [256, 1, 1] [256, 1, 1] | `void sk2_kernel<2, 32, 2, 2, 2, 2, 5, true, false...` 17.22 ×1 [128, 1, 1] [288, 1, 1] |
| 4 | `void moe::moe_combine<true>(int const*, float con...` 22.75 ×1 [32, 1, 1] [512, 1, 1] | `void moe::moe_combine<true>(int const*, float con...` 23.17 ×1 [32, 1, 1] [512, 1, 1] | `void sk2_kernel<2, 32, 3, 1, 4, 2, 4, true, false...` 12.06 ×1 [96, 1, 1] [288, 1, 1] |
| 5 | `_skinny_kernel` 20.51 ×2 [36, 3, 1] [128, 1, 1] | `_skinny_kernel` 20.58 ×2 [36, 3, 1] [128, 1, 1] | `void (anonymous namespace)::attn_kernel<1, false,...` 12.00 ×1 [8, 32, 1] [128, 1, 1] |
| 6 | `void lsk::lsk_kernel<4, 2, 1, false, 2>(uint4 con...` 19.65 ×1 [256, 1, 1] [256, 1, 1] | `void lsk::lsk_kernel<4, 2, 1, false, 2>(uint4 con...` 18.78 ×1 [256, 1, 1] [256, 1, 1] | `void sk2_kernel<2, 32, 2, 2, 2, 2, 3, true, false...` 6.85 ×1 [256, 1, 1] [256, 1, 1] |
| 7 | `void sl::sl_kernel<false, 8, 0>(sl::Params)` 15.33 ×1 [7, 32, 1] [256, 1, 1] | `void sl::sl_kernel<false, 8, 0, true, true, false...` 14.75 ×1 [7, 32, 1] [256, 1, 1] | `_boundary1` 5.22 ×1 [32, 1, 1] [512, 1, 1] |
| 8 | `void lsk::lsk_kernel<4, 1, 1, true, 2>(uint4 cons...` 8.83 ×1 [128, 1, 1] [256, 1, 1] | `void bnd::attn_bnd<8192>(__nv_bfloat16 const*, fl...` 8.51 ×1 [8, 32, 1] [128, 1, 1] | `void sk2_kernel<2, 32, 1, 1, 8, 1, 4, false, true...` 5.22 ×1 [96, 1, 1] [320, 1, 1] |
| 9 | `void bnd::attn_bnd<8192>(__nv_bfloat16 const*, fl...` 8.74 ×1 [8, 32, 1] [128, 1, 1] | `void lsk::lsk_kernel<4, 1, 1, true, 2>(uint4 cons...` 8.26 ×1 [128, 1, 1] [256, 1, 1] | `_boundary2` 5.09 ×1 [32, 1, 1] [512, 1, 1] |
| 10 | `_routing_kernel` 6.62 ×1 [8, 1, 1] [128, 1, 1] | `_routing_kernel` 6.33 ×1 [8, 1, 1] [128, 1, 1] | `_route_split` 4.58 ×1 [32, 1, 1] [256, 1, 1] |
| 11 | `void bnd::ffn_bnd<8192>(__nv_bfloat16 const*, int...` 5.47 ×1 [8, 32, 1] [128, 1, 1] | `void bnd::ffn_bnd<8192>(__nv_bfloat16 const*, int...` 5.79 ×1 [8, 32, 1] [128, 1, 1] |  |
| 12 | `_row_norm_kernel` 3.52 ×1 [32, 1, 1] [256, 1, 1] | `_row_norm_kernel` 3.58 ×1 [32, 1, 1] [256, 1, 1] |  |


Kernel trace files: `h200/vjeux_cmp/results/traces/`. Raw JSON: `h200/vjeux_cmp/results/decode.json`.
