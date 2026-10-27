# prefill — ours vs vjeux (muse_prefill_layer)

2026-10-27 23:02:44 · NVIDIA GeForce RTX 5070 Ti (70 SMs, torch 2.14.1+cu130) · 8 replays/shape · 256 MB read flush + 300 µs gate · net of replay overhead · **QUICK**

Ratio = ours / vjeux on the same shape (> 1 means vjeux is faster). `w-geomean` is the judge shape: weighted sums per load, then geomean over loads.

| role | file | import s | prepare s | status | geomean µs | ratio vs vjeux | w-geomean |
|---|---|---|---|---|---|---|---|
| ours-r10f5 | `cand_r10_f5.py` | 0.02 | 30.34 | check_failed | 76172.208 |  |  |

**ours-r10f5**: `check_failed` — 

Kernel trace files: `h200/vjeux_cmp/results/traces/`. Raw JSON: `h200/vjeux_cmp/results/prefill.json`.
