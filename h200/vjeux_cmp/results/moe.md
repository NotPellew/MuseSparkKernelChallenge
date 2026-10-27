# moe — ours vs vjeux (muse_moe_w4a16)

2026-10-27 23:00:38 · NVIDIA GeForce RTX 5070 Ti (70 SMs, torch 2.14.1+cu130) · 8 replays/shape · 256 MB read flush + 300 µs gate · net of replay overhead · **QUICK**

Ratio = ours / vjeux on the same shape (> 1 means vjeux is faster). `w-geomean` is the judge shape: weighted sums per load, then geomean over loads.

| role | file | import s | prepare s | status | geomean µs | ratio vs vjeux | w-geomean |
|---|---|---|---|---|---|---|---|
| ours-r19 | `cand_r19_fc.py` | 0.01 | 32.44 | ok | 429.0779 |  |  |
| ours-r20 | `cand_r20_fc.py` | 0.01 | 2.98 | ok | 429.2974 |  |  |
| vjeux | `muse_moe_w4a16.py` | 18.3 |  | sm_90a_only |  |  |  |

**vjeux**: `sm_90a_only` — /usr/local/cuda-13.4/bin/nvcc -MD -MF cuda.cuda.o.d -DTORCH_EXTENSION_NAME=okc_moe_w4a16_v216x_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_dq71_sm120 -DTORCH_API_INCLUDE_EXTENSION_H -isystem /home/yannic/Documents/Repos/MuseSp...

## Per-shape time (µs, net of replay overhead)

| shape | w | ours-r19 | ours-r20 |
|---|---|---|---|
| bs=1 load=decode 1 sharding=ep8 | 60 | 73.94 | 73.73 |
| bs=32 load=decode 32 sharding=ep8 | 60 | 643.07 | 644.10 |
| bs=256 load=verify 32 sharding=ep8 | 60 | 1661.47 | 1666.06 |

## Kernels per call (one graph replay, CUPTI)

`traced GPU µs` is the sum of kernel durations inside the profiled replay (CUPTI inflates per-kernel times by a few to ~25%, so it can exceed the event-timed `timed µs`); `top share` is the biggest kernel's share of the traced GPU time.

| role | shape | kernels/call | distinct | traced GPU µs | timed µs | top share | biggest kernel |
|---|---|---|---|---|---|---|---|
| ours-r19 | bs=1 load=decode 1 sharding=ep8 | 3 | 3 | 88.77 | 73.94 | 57.0% | `void moe::moe_gemm<8, 8, 2, 1, 2049, true, 2, fal...` 50.62 |
| ours-r19 | bs=32 load=decode 32 sharding=ep8 | 3 | 3 | 708.01 | 643.07 | 64.2% | `void moe::moe_gemm<8, 2, 2, 2, 67110913, true, 2,...` 454.79 |
| ours-r19 | bs=256 load=verify 32 sharding=ep8 | 3 | 3 | 1844.57 | 1661.47 | 59.6% | `void moe::moe_gemm<8, 4, 1, 1, 1, true, 3, false,...` 1099.36 |
| ours-r20 | bs=1 load=decode 1 sharding=ep8 | 3 | 3 | 87.97 | 73.73 | 58.4% | `void moe::moe_gemm<8, 8, 2, 1, 2049, true, 2, fal...` 51.36 |
| ours-r20 | bs=32 load=decode 32 sharding=ep8 | 3 | 3 | 704.51 | 644.10 | 63.8% | `void moe::moe_gemm<8, 2, 2, 2, 67110913, true, 2,...` 449.15 |
| ours-r20 | bs=256 load=verify 32 sharding=ep8 | 3 | 3 | 1841.20 | 1666.06 | 59.6% | `void moe::moe_gemm<8, 4, 1, 1, 1, true, 3, false,...` 1096.65 |

### Shown shape 0: 0

| # | ours-r19: kernel (µs, ×calls, grid, block) | ours-r20: kernel (µs, ×calls, grid, block) |
|---|---|---|
| 1 | `void moe::moe_gemm<8, 8, 2, 1, 2049, true, 2, fal...` 50.62 ×1 [70, 1, 1] [256, 1, 1] | `void moe::moe_gemm<8, 8, 2, 1, 2049, true, 2, fal...` 51.36 ×1 [70, 1, 1] [256, 1, 1] |
| 2 | `void moe::moe_gemm<8, 4, 1, 1, 18945, false, 3, f...` 29.50 ×1 [70, 1, 1] [256, 1, 1] | `void moe::moe_gemm<8, 4, 1, 1, 18945, false, 3, f...` 28.77 ×1 [70, 1, 1] [256, 1, 1] |
| 3 | `void moe::moe_combine<true>(int const*, float con...` 8.64 ×1 [1, 1, 1] [512, 1, 1] | `void moe::moe_combine<true>(int const*, float con...` 7.84 ×1 [1, 1, 1] [512, 1, 1] |


### Shown shape 2: 2

| # | ours-r19: kernel (µs, ×calls, grid, block) | ours-r20: kernel (µs, ×calls, grid, block) |
|---|---|---|
| 1 | `void moe::moe_gemm<8, 2, 2, 2, 67110913, true, 2,...` 454.79 ×1 [70, 1, 1] [256, 1, 1] | `void moe::moe_gemm<8, 2, 2, 2, 67110913, true, 2,...` 449.15 ×1 [70, 1, 1] [256, 1, 1] |
| 2 | `void moe::moe_gemm<8, 2, 2, 2, 67127809, false, 2...` 228.23 ×1 [70, 1, 1] [256, 1, 1] | `void moe::moe_gemm<8, 2, 2, 2, 67127809, false, 2...` 227.30 ×1 [70, 1, 1] [256, 1, 1] |
| 3 | `void moe::moe_combine<true>(int const*, float con...` 24.99 ×1 [32, 1, 1] [512, 1, 1] | `void moe::moe_combine<true>(int const*, float con...` 28.06 ×1 [32, 1, 1] [512, 1, 1] |


### Shown shape 5: 5

| # | ours-r19: kernel (µs, ×calls, grid, block) | ours-r20: kernel (µs, ×calls, grid, block) |
|---|---|---|
| 1 | `void moe::moe_gemm<8, 4, 1, 1, 1, true, 3, false,...` 1099.36 ×1 [210, 1, 1] [256, 1, 1] | `void moe::moe_gemm<8, 4, 1, 1, 1, true, 3, false,...` 1096.65 ×1 [210, 1, 1] [256, 1, 1] |
| 2 | `void moe::moe_gemm<8, 4, 1, 1, 513, false, 3, fal...` 678.52 ×1 [210, 1, 1] [256, 1, 1] | `void moe::moe_gemm<8, 4, 1, 1, 513, false, 3, fal...` 674.56 ×1 [210, 1, 1] [256, 1, 1] |
| 3 | `void moe::moe_combine<true>(int const*, float con...` 66.69 ×1 [256, 1, 1] [512, 1, 1] | `void moe::moe_combine<true>(int const*, float con...` 69.98 ×1 [256, 1, 1] [512, 1, 1] |


Kernel trace files: `h200/vjeux_cmp/results/traces/`. Raw JSON: `h200/vjeux_cmp/results/moe.json`.
