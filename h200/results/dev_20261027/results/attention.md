# attention — ours vs vjeux (muse_attention_decode)

2026-10-27 23:05:13 · NVIDIA GeForce RTX 5070 Ti (70 SMs, torch 2.14.1+cu130) · 8 replays/shape · 256 MB read flush + 300 µs gate · net of replay overhead · **QUICK**

Ratio = ours / vjeux on the same shape (> 1 means vjeux is faster). `w-geomean` is the judge shape: weighted sums per load, then geomean over loads.

| role | file | import s | prepare s | status | geomean µs | ratio vs vjeux | w-geomean |
|---|---|---|---|---|---|---|---|
| ours-r12d | `cand_r12_frozen_d.py` | 0.68 | 0.0 | ok | 18.5008 |  |  |
| vjeux | `muse_attention_decode.py` | 0.0 | 0.0 | sm_90a_only | None |  |  |

**vjeux**: `sm_90a_only` — 

## Per-shape time (µs, net of replay overhead)

| shape | w | ours-r12d |
|---|---|---|
| batch=1 ctx=80000 dist=soft heads=tp8 layer=sliding load=decode 1 page=1 | 46 | 6.42 |
| batch=16 ctx=80000 dist=soft heads=tp8 layer=sliding load=decode 16 page=1 spread=agentic | 46 | 20.48 |
| batch=32 ctx=80000 dist=soft heads=tp8 layer=sliding load=decode 32 page=1 spread=agentic | 46 | 48.19 |

## Kernels per call (one graph replay, CUPTI)

`traced GPU µs` is the sum of kernel durations inside the profiled replay (CUPTI inflates per-kernel times by a few to ~25%, so it can exceed the event-timed `timed µs`); `top share` is the biggest kernel's share of the traced GPU time.

| role | shape | kernels/call | distinct | traced GPU µs | timed µs | top share | biggest kernel |
|---|---|---|---|---|---|---|---|
| ours-r12d | batch=1 ctx=80000 dist=soft heads=tp8 layer... | 1 | 1 | 13.25 | 6.42 | 100.0% | `void sl::sl_kernel<false, 8, 0, false, false, tru...` 13.25 |
| ours-r12d | batch=16 ctx=80000 dist=soft heads=tp8 laye... | 1 | 1 | 24.16 | 20.48 | 100.0% | `void sl::sl_kernel<false, 8, 0, false, true, fals...` 24.16 |
| ours-r12d | batch=32 ctx=80000 dist=soft heads=tp8 laye... | 1 | 1 | 53.79 | 48.19 | 100.0% | `void sl::sl_kernel<false, 8, 0, true, true, false...` 53.79 |

### Shown shape 0: batch=1 ctx=80000 dist=soft heads=tp8 layer=sliding load=decode 1 page=1

| # | ours-r12d: kernel (µs, ×calls, grid, block) |
|---|---|
| 1 | `void sl::sl_kernel<false, 8, 0, false, false, tru...` 13.25 ×1 [8, 1, 1] [256, 1, 1] |


### Shown shape 2: batch=16 ctx=80000 dist=soft heads=tp8 layer=sliding load=decode 16 page=1 spread=agentic

| # | ours-r12d: kernel (µs, ×calls, grid, block) |
|---|---|
| 1 | `void sl::sl_kernel<false, 8, 0, false, true, fals...` 24.16 ×1 [6, 16, 1] [256, 1, 1] |


### Shown shape 4: batch=32 ctx=80000 dist=soft heads=tp8 layer=sliding load=decode 32 page=1 spread=agentic

| # | ours-r12d: kernel (µs, ×calls, grid, block) |
|---|---|
| 1 | `void sl::sl_kernel<false, 8, 0, true, true, false...` 53.79 ×1 [7, 32, 1] [256, 1, 1] |


Kernel trace files: `h200/vjeux_cmp/results/traces/`. Raw JSON: `h200/vjeux_cmp/results/attention.json`.
