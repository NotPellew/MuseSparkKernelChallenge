# decode — ours vs vjeux (muse_decode_layer)

2026-10-27 22:59:47 · NVIDIA GeForce RTX 5070 Ti (70 SMs, torch 2.14.1+cu130) · 8 replays/shape · 256 MB read flush + 300 µs gate · net of replay overhead · **QUICK**

Ratio = ours / vjeux on the same shape (> 1 means vjeux is faster). `w-geomean` is the judge shape: weighted sums per load, then geomean over loads.

| role | file | import s | prepare s | status | geomean µs | ratio vs vjeux | w-geomean |
|---|---|---|---|---|---|---|---|
| ours-o11a | `cand_o11a_cz_frozen.py` | 0.04 | 2.47 | ok | 425.1152 |  |  |

## Per-shape time (µs, net of replay overhead)

| shape | w | ours-o11a |
|---|---|---|
| batch=1 ctx=80000 dist=soft layer=sliding load=decode 1 page=1 | 46 | 256.05 |
| batch=16 ctx=80000 dist=soft layer=sliding load=decode 16 page=1 spread=agentic | 46 | 536.58 |
| batch=32 ctx=80000 dist=soft layer=sliding load=decode 32 page=1 spread=agentic | 46 | 559.20 |

## Kernels per call (one graph replay, CUPTI)

`traced GPU µs` is the sum of kernel durations inside the profiled replay (CUPTI inflates per-kernel times by a few to ~25%, so it can exceed the event-timed `timed µs`); `top share` is the biggest kernel's share of the traced GPU time.

| role | shape | kernels/call | distinct | traced GPU µs | timed µs | top share | biggest kernel |
|---|---|---|---|---|---|---|---|
| ours-o11a | batch=1 ctx=80000 dist=soft layer=sliding l... | 13 | 11 | 342.85 | 256.05 | 45.9% | `void lsk::lsk_kernel<1, 1, 2, false, 2>(uint4 con...` 157.25 |
| ours-o11a | batch=16 ctx=80000 dist=soft layer=sliding ... | 13 | 12 | 648.31 | 536.58 | 28.7% | `void moe::moe_gemm<8, 4, 2, 1, 67110913, true, 2,...` 185.86 |
| ours-o11a | batch=32 ctx=80000 dist=soft layer=sliding ... | 13 | 12 | 688.68 | 559.20 | 25.3% | `void moe::moe_gemm<8, 2, 2, 2, 67110913, true, 2,...` 174.40 |

### Shown shape 0: 0

| # | ours-o11a: kernel (µs, ×calls, grid, block) |
|---|---|
| 1 | `void lsk::lsk_kernel<1, 1, 2, false, 2>(uint4 con...` 157.25 ×3 [288, 1, 1] [256, 1, 1] |
| 2 | `void moe::moe_gemm<8, 8, 2, 1, 2049, true, 2, fal...` 51.94 ×1 [70, 1, 1] [256, 1, 1] |
| 3 | `void moe::moe_gemm<8, 4, 1, 1, 18945, false, 3, f...` 29.73 ×1 [70, 1, 1] [256, 1, 1] |
| 4 | `void bnd::attn_bnd<8192>(__nv_bfloat16 const*, fl...` 24.26 ×1 [8, 1, 1] [128, 1, 1] |
| 5 | `_skinny_kernel` 23.07 ×1 [128, 1, 1] [128, 1, 1] |
| 6 | `void lsk::lsk_kernel<1, 1, 2, true, 2>(uint4 cons...` 16.93 ×1 [128, 1, 1] [256, 1, 1] |
| 7 | `void bnd::ffn_bnd<8192>(__nv_bfloat16 const*, int...` 10.66 ×1 [8, 1, 1] [128, 1, 1] |
| 8 | `void sl::sl_kernel<false, 8>(sl::Params)` 10.50 ×1 [8, 1, 1] [256, 1, 1] |
| 9 | `void moe::moe_combine<true>(int const*, float con...` 8.89 ×1 [1, 1, 1] [512, 1, 1] |
| 10 | `_routing_kernel` 8.06 ×1 [1, 1, 1] [128, 1, 1] |
| 11 | `_row_norm_kernel` 1.57 ×1 [1, 1, 1] [256, 1, 1] |


### Shown shape 2: 2

| # | ours-o11a: kernel (µs, ×calls, grid, block) |
|---|---|
| 1 | `void moe::moe_gemm<8, 4, 2, 1, 67110913, true, 2,...` 185.86 ×1 [70, 1, 1] [256, 1, 1] |
| 2 | `void lsk::lsk_kernel<2, 2, 2, false, 2>(uint4 con...` 146.40 ×2 [144, 1, 1] [256, 1, 1] |
| 3 | `void moe::moe_gemm<8, 2, 2, 1, 67127809, false, 2...` 104.16 ×1 [70, 1, 1] [256, 1, 1] |
| 4 | `void lsk::lsk_kernel<2, 2, 2, false, 2, true>(uin...` 65.38 ×1 [256, 1, 1] [256, 1, 1] |
| 5 | `void sl::sl_kernel<false, 8>(sl::Params)` 34.15 ×1 [8, 16, 1] [256, 1, 1] |
| 6 | `void bnd::attn_bnd<8192>(__nv_bfloat16 const*, fl...` 24.23 ×1 [8, 16, 1] [128, 1, 1] |
| 7 | `void lsk::lsk_kernel<2, 1, 2, true, 2>(uint4 cons...` 23.78 ×1 [128, 1, 1] [256, 1, 1] |
| 8 | `_skinny_kernel` 22.43 ×1 [128, 1, 1] [128, 1, 1] |
| 9 | `void moe::moe_combine<true>(int const*, float con...` 22.11 ×1 [16, 1, 1] [512, 1, 1] |
| 10 | `_routing_kernel` 14.78 ×1 [4, 1, 1] [128, 1, 1] |
| 11 | `void bnd::ffn_bnd<8192>(__nv_bfloat16 const*, int...` 3.17 ×1 [8, 16, 1] [128, 1, 1] |
| 12 | `_row_norm_kernel` 1.86 ×1 [16, 1, 1] [256, 1, 1] |


### Shown shape 4: 4

| # | ours-o11a: kernel (µs, ×calls, grid, block) |
|---|---|
| 1 | `void moe::moe_gemm<8, 2, 2, 2, 67110913, true, 2,...` 174.40 ×1 [70, 1, 1] [256, 1, 1] |
| 2 | `void lsk::lsk_kernel<4, 1, 1, false, 2>(uint4 con...` 94.24 ×1 [256, 1, 1] [256, 1, 1] |
| 3 | `void moe::moe_gemm<8, 2, 2, 2, 67127809, false, 2...` 93.03 ×1 [70, 1, 1] [256, 1, 1] |
| 4 | `void lsk::lsk_kernel<4, 2, 1, false, 2>(uint4 con...` 82.24 ×1 [256, 1, 1] [256, 1, 1] |
| 5 | `_skinny_kernel` 73.06 ×2 [36, 3, 1] [128, 1, 1] |
| 6 | `void sl::sl_kernel<false, 8, 0>(sl::Params)` 57.63 ×1 [7, 32, 1] [256, 1, 1] |
| 7 | `_routing_kernel` 29.31 ×1 [8, 1, 1] [128, 1, 1] |
| 8 | `void bnd::attn_bnd<8192>(__nv_bfloat16 const*, fl...` 26.66 ×1 [8, 32, 1] [128, 1, 1] |
| 9 | `void moe::moe_combine<true>(int const*, float con...` 23.68 ×1 [32, 1, 1] [512, 1, 1] |
| 10 | `void bnd::ffn_bnd<8192>(__nv_bfloat16 const*, int...` 16.48 ×1 [8, 32, 1] [128, 1, 1] |
| 11 | `void lsk::lsk_kernel<4, 1, 1, true, 2>(uint4 cons...` 16.03 ×1 [128, 1, 1] [256, 1, 1] |
| 12 | `_row_norm_kernel` 1.92 ×1 [32, 1, 1] [256, 1, 1] |


Kernel trace files: `h200/vjeux_cmp/results/traces/`. Raw JSON: `h200/vjeux_cmp/results/decode.json`.
