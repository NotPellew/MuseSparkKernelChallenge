# moe — ours vs vjeux (muse_moe_w4a16)

2026-10-27 22:23:57 · NVIDIA H200 (132 SMs, torch 2.14.1+cu130) · 40 replays/shape · 256 MB read flush + 300 µs gate · net of replay overhead

Ratio = ours / vjeux on the same shape (> 1 means vjeux is faster). `w-geomean` is the judge shape: weighted sums per load, then geomean over loads.

| role | file | import s | prepare s | status | geomean µs | ratio vs vjeux | w-geomean |
|---|---|---|---|---|---|---|---|
| ours-r19 | `cand_r19_fc.py` | 0.02 | 2.92 | ok | 108.4918 | 1.1688 | 1.1688 |
| ours-r20 | `cand_r20_fc.py` | 0.02 | 62.05 | ok | 106.2576 | 1.1448 | 1.1448 |
| vjeux | `muse_moe_w4a16.py` | 0.19 | 175.63 | ok | 92.8206 |  |  |

## Per-shape time (µs, net of replay overhead)

| shape | w | ours-r19 | ours-r20 | vjeux | ours-r19 / vjeux | ours-r20 / vjeux |
|---|---|---|---|---|---|---|
| bs=1 load=decode 1 sharding=ep8 | 60 | 29.42 | 29.71 | 22.62 | 1.301 | 1.313 |
| bs=16 load=decode 16 sharding=ep8 | 60 | 113.10 | 112.86 | 106.48 | 1.062 | 1.060 |
| bs=32 load=decode 32 sharding=ep8 | 60 | 150.26 | 150.35 | 140.18 | 1.072 | 1.073 |
| bs=8 load=verify 1 sharding=ep8 | 60 | 55.70 | 56.34 | 49.95 | 1.115 | 1.128 |
| bs=128 load=verify 16 sharding=ep8 | 60 | 211.84 | 211.39 | 193.42 | 1.095 | 1.093 |
| bs=256 load=verify 32 sharding=ep8 | 60 | 276.40 | 239.71 | 196.02 | 1.410 | 1.223 |

## Kernels per call (one graph replay, CUPTI)

`traced GPU µs` is the sum of kernel durations inside the profiled replay (CUPTI inflates per-kernel times by a few to ~25%, so it can exceed the event-timed `timed µs`); `top share` is the biggest kernel's share of the traced GPU time.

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

### Shown shape 0: bs=1 load=decode 1 sharding=ep8

| # | ours-r19: kernel (µs, ×calls, grid, block) | ours-r20: kernel (µs, ×calls, grid, block) | vjeux: kernel (µs, ×calls, grid, block) |
|---|---|---|---|
| 1 | `void moe::moe_gemm<8, 8, 2, 1, 2049, true, 2, fal...` 16.83 ×1 [264, 1, 1] [256, 1, 1] | `void moe::moe_gemm<8, 8, 2, 1, 2049, true, 2, fal...` 17.41 ×1 [264, 1, 1] [256, 1, 1] | `void okc::moe_fused<false>(okc::Params)` 23.10 ×1 [132, 1, 1] [288, 1, 1] |
| 2 | `void moe::moe_gemm<8, 4, 1, 1, 18945, false, 3, f...` 16.16 ×1 [396, 1, 1] [256, 1, 1] | `void moe::moe_gemm<8, 4, 1, 1, 18945, false, 3, f...` 15.78 ×1 [396, 1, 1] [256, 1, 1] |  |
| 3 | `void moe::moe_combine<true>(int const*, float con...` 7.93 ×1 [1, 1, 1] [512, 1, 1] | `void moe::moe_combine<true>(int const*, float con...` 8.32 ×1 [1, 1, 1] [512, 1, 1] |  |


### Shown shape 2: bs=32 load=decode 32 sharding=ep8

| # | ours-r19: kernel (µs, ×calls, grid, block) | ours-r20: kernel (µs, ×calls, grid, block) | vjeux: kernel (µs, ×calls, grid, block) |
|---|---|---|---|
| 1 | `void moe::moe_gemm<8, 2, 2, 2, 67110913, true, 2,...` 102.98 ×1 [264, 1, 1] [256, 1, 1] | `void moe::moe_gemm<8, 2, 2, 2, 67110913, true, 2,...` 103.42 ×1 [264, 1, 1] [256, 1, 1] | `void okc::moe_fused<false>(okc::Params)` 142.27 ×1 [132, 1, 1] [576, 1, 1] |
| 2 | `void moe::moe_gemm<8, 2, 2, 2, 67127809, false, 2...` 72.16 ×1 [264, 1, 1] [256, 1, 1] | `void moe::moe_gemm<8, 2, 2, 2, 67127809, false, 2...` 70.94 ×1 [264, 1, 1] [256, 1, 1] |  |
| 3 | `void moe::moe_combine<true>(int const*, float con...` 23.04 ×1 [32, 1, 1] [512, 1, 1] | `void moe::moe_combine<true>(int const*, float con...` 21.28 ×1 [32, 1, 1] [512, 1, 1] |  |


### Shown shape 5: bs=256 load=verify 32 sharding=ep8

| # | ours-r19: kernel (µs, ×calls, grid, block) | ours-r20: kernel (µs, ×calls, grid, block) | vjeux: kernel (µs, ×calls, grid, block) |
|---|---|---|---|
| 1 | `void moe::moe_gemm<8, 2, 2, 2, 67110913, true, 2,...` 148.71 ×1 [264, 1, 1] [256, 1, 1] | `void wsk::wsk_gemm<4, 1, 4, 4, 32, 1, 0, 1, 0, 2>...` 234.11 ×1 [132, 1, 1] [640, 1, 1] | `void okc::moe_fused<true>(okc::Params)` 199.23 ×1 [132, 1, 1] [576, 1, 1] |
| 2 | `void moe::moe_gemm<8, 2, 2, 2, 67127809, false, 2...` 112.90 ×1 [264, 1, 1] [256, 1, 1] | `void moe::moe_combine<true>(int const*, float con...` 47.78 ×1 [256, 1, 1] [512, 1, 1] |  |
| 3 | `void mkw::mkw_gemm<2, 1, 128, 8, false, 1>(mkw::A...` 59.71 ×1 [132, 1, 1] [256, 1, 1] |  |  |
| 4 | `void mkw::mkw_gemm<2, 1, 128, 8, true, 1>(mkw::Args)` 50.21 ×1 [132, 1, 1] [256, 1, 1] |  |  |
| 5 | `void moe::moe_combine<true>(int const*, float con...` 34.27 ×1 [256, 1, 1] [512, 1, 1] |  |  |
| 6 | `mkw::mkw_split(int const*, int, int, int, int, int*)` 2.82 ×1 [1, 1, 1] [1024, 1, 1] |  |  |


Kernel trace files: `h200/vjeux_cmp/results/traces/`. Raw JSON: `h200/vjeux_cmp/results/moe.json`.
