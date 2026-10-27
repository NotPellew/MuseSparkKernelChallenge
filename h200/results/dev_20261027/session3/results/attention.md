# attention — ours vs vjeux (muse_attention_decode)

2026-10-27 22:25:19 · NVIDIA H200 (132 SMs, torch 2.14.1+cu130) · 40 replays/shape · 256 MB read flush + 300 µs gate · net of replay overhead

Ratio = ours / vjeux on the same shape (> 1 means vjeux is faster). `w-geomean` is the judge shape: weighted sums per load, then geomean over loads.

| role | file | import s | prepare s | status | geomean µs | ratio vs vjeux | w-geomean |
|---|---|---|---|---|---|---|---|
| ours-r12d | `cand_r12_frozen_d.py` | 3.46 | 0.0 | ok | 26.9817 | 1.186 | 1.1662 |
| vjeux | `muse_attention_decode.py` | 0.01 | 0.0 | ok | 22.7505 |  |  |

## Per-shape time (µs, net of replay overhead)

| shape | w | ours-r12d | vjeux | ours-r12d / vjeux |
|---|---|---|---|---|
| batch=1 ctx=80000 dist=soft heads=tp8 layer=sliding load=decode 1 page=1 | 46 | 6.14 | 5.02 | 1.223 |
| batch=1 ctx=80000 dist=coherent heads=tp8 layer=full load=decode 1 page=1 | 16 | 14.43 | 11.57 | 1.248 |
| batch=16 ctx=80000 dist=soft heads=tp8 layer=sliding load=decode 16 page=1 spread=agentic | 46 | 9.41 | 8.06 | 1.167 |
| batch=16 ctx=80000 dist=coherent heads=tp8 layer=full load=decode 16 page=1 spread=agentic | 16 | 90.61 | 83.01 | 1.092 |
| batch=32 ctx=80000 dist=soft heads=tp8 layer=sliding load=decode 32 page=1 spread=agentic | 46 | 12.38 | 9.98 | 1.240 |
| batch=32 ctx=80000 dist=coherent heads=tp8 layer=full load=decode 32 page=1 spread=agentic | 16 | 174.34 | 160.53 | 1.086 |
| batch=1 ctx=80000 dist=soft heads=tp8 layer=sliding load=verify 1 page=1 q_len=8 | 46 | 10.43 | 7.10 | 1.468 |
| batch=1 ctx=80000 dist=coherent heads=tp8 layer=full load=verify 1 page=1 q_len=8 | 16 | 16.98 | 14.59 | 1.163 |
| batch=16 ctx=80000 dist=soft heads=tp8 layer=sliding load=verify 16 page=1 q_len=8 spread=agentic | 46 | 14.59 | 11.68 | 1.249 |
| batch=16 ctx=80000 dist=coherent heads=tp8 layer=full load=verify 16 page=1 q_len=8 spread=agentic | 16 | 105.50 | 96.53 | 1.093 |
| batch=32 ctx=80000 dist=soft heads=tp8 layer=sliding load=verify 32 page=1 q_len=8 spread=agentic | 46 | 17.71 | 14.91 | 1.188 |
| batch=32 ctx=80000 dist=coherent heads=tp8 layer=full load=verify 32 page=1 q_len=8 spread=agentic | 16 | 188.93 | 176.93 | 1.068 |

## Kernels per call (one graph replay, CUPTI)

`traced GPU µs` is the sum of kernel durations inside the profiled replay (CUPTI inflates per-kernel times by a few to ~25%, so it can exceed the event-timed `timed µs`); `top share` is the biggest kernel's share of the traced GPU time.

| role | shape | kernels/call | distinct | traced GPU µs | timed µs | top share | biggest kernel |
|---|---|---|---|---|---|---|---|
| ours-r12d | batch=1 ctx=80000 dist=soft heads=tp8 layer... | 1 | 1 | 7.49 | 6.14 | 100.0% | `void sl::sl_kernel<false, 8, 0, false, false, tru...` 7.49 |
| ours-r12d | batch=16 ctx=80000 dist=soft heads=tp8 laye... | 1 | 1 | 11.01 | 9.41 | 100.0% | `void sl::sl_kernel<false, 8, 0, false, true, fals...` 11.01 |
| ours-r12d | batch=32 ctx=80000 dist=soft heads=tp8 laye... | 1 | 1 | 14.85 | 12.38 | 100.0% | `void sl::sl_kernel<false, 8, 0, true, true, false...` 14.85 |
| vjeux | batch=1 ctx=80000 dist=soft heads=tp8 layer... | 1 | 1 | 5.28 | 5.02 | 100.0% | `void (anonymous namespace)::attn_kernel<1, false,...` 5.28 |
| vjeux | batch=16 ctx=80000 dist=soft heads=tp8 laye... | 1 | 1 | 10.21 | 8.06 | 100.0% | `void (anonymous namespace)::attn_kernel<1, false,...` 10.21 |
| vjeux | batch=32 ctx=80000 dist=soft heads=tp8 laye... | 1 | 1 | 12.74 | 9.98 | 100.0% | `void (anonymous namespace)::attn_kernel<1, false,...` 12.74 |

### Shown shape 0: batch=1 ctx=80000 dist=soft heads=tp8 layer=sliding load=decode 1 page=1

| # | ours-r12d: kernel (µs, ×calls, grid, block) | vjeux: kernel (µs, ×calls, grid, block) |
|---|---|---|
| 1 | `void sl::sl_kernel<false, 8, 0, false, false, tru...` 7.49 ×1 [16, 1, 1] [256, 1, 1] | `void (anonymous namespace)::attn_kernel<1, false,...` 5.28 ×1 [32, 1, 1] [128, 1, 1] |


### Shown shape 2: batch=16 ctx=80000 dist=soft heads=tp8 layer=sliding load=decode 16 page=1 spread=agentic

| # | ours-r12d: kernel (µs, ×calls, grid, block) | vjeux: kernel (µs, ×calls, grid, block) |
|---|---|---|
| 1 | `void sl::sl_kernel<false, 8, 0, false, true, fals...` 11.01 ×1 [6, 16, 1] [256, 1, 1] | `void (anonymous namespace)::attn_kernel<1, false,...` 10.21 ×1 [16, 16, 1] [128, 1, 1] |


### Shown shape 4: batch=32 ctx=80000 dist=soft heads=tp8 layer=sliding load=decode 32 page=1 spread=agentic

| # | ours-r12d: kernel (µs, ×calls, grid, block) | vjeux: kernel (µs, ×calls, grid, block) |
|---|---|---|
| 1 | `void sl::sl_kernel<false, 8, 0, true, true, false...` 14.85 ×1 [7, 32, 1] [256, 1, 1] | `void (anonymous namespace)::attn_kernel<1, false,...` 12.74 ×1 [8, 32, 1] [128, 1, 1] |


Kernel trace files: `h200/vjeux_cmp/results/traces/`. Raw JSON: `h200/vjeux_cmp/results/attention.json`.
