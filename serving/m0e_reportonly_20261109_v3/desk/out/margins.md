# Main job's t32 and t1024 margins (desk, read only; no verdict)

Source: `h200/results/m0e_20261109T130658Z/raw_results/20_part_b/run/items/` (20 records, md5s in margins.json). Bounds: bias 0.130, excess 2.70e-3 (MAIN_BLOCK_BOUNDS, both runs).

| run | clean max bias / bound (item) | clean max excess / bound (item) | smallest defect / bound (item, defect) | defects below bound |
|---|---|---|---|---|
| t32 | 0.270 (L17.r5) | 0.088 (L17.r5) | 3.58x (L17.r0, Q-expert) | 0 of 100 |
| t1024 | 0.607 (L24.r5) | 0.130 (L52.r7) | 3.38x (L17.r2, Q-expert) | 0 of 100 |

## Per item

| item | run | clean bias frac | clean excess frac | smallest defect factor (defect) |
|---|---|---|---|---|
| L17.r0 | t32 | 0.091 | 0.040 | 3.58x (Q-expert) |
| L17.r0 | t1024 | 0.102 | 0.078 | 3.57x (Q-expert) |
| L17.r1 | t32 | 0.004 | 0.037 | 3.58x (Q-expert) |
| L17.r1 | t1024 | 0.318 | 0.116 | 3.58x (Q-expert) |
| L17.r2 | t32 | 0.007 | 0.034 | 3.59x (Q-expert) |
| L17.r2 | t1024 | 0.211 | 0.071 | 3.38x (Q-expert) |
| L17.r3 | t32 | 0.118 | 0.043 | 3.59x (Q-expert) |
| L17.r3 | t1024 | 0.118 | 0.081 | 3.58x (Q-expert) |
| L17.r4 | t32 | 0.161 | 0.034 | 3.59x (Q-expert) |
| L17.r4 | t1024 | 0.163 | 0.122 | 3.59x (Q-expert) |
| L17.r5 | t32 | 0.270 | 0.088 | 3.62x (Q-expert) |
| L17.r5 | t1024 | 0.259 | 0.100 | 3.73x (Q-expert) |
| L17.r6 | t32 | 0.002 | 0.036 | 3.60x (Q-expert) |
| L17.r6 | t1024 | 0.034 | 0.074 | 3.59x (Q-expert) |
| L17.r7 | t32 | 0.003 | 0.034 | 3.58x (Q-expert) |
| L17.r7 | t1024 | 0.148 | 0.072 | 3.58x (Q-expert) |
| L44.r0 | t32 | 0.019 | 0.064 | 3.58x (Q-expert) |
| L44.r0 | t1024 | 0.106 | 0.080 | 3.58x (Q-expert) |
| L44.r1 | t32 | 0.010 | 0.060 | 3.59x (Q-expert) |
| L44.r1 | t1024 | 0.063 | 0.091 | 3.59x (Q-expert) |
| L44.r2 | t32 | 0.126 | 0.059 | 3.58x (Q-expert) |
| L44.r2 | t1024 | 0.124 | 0.094 | 3.59x (Q-expert) |
| L44.r3 | t32 | 0.006 | 0.056 | 3.58x (Q-expert) |
| L44.r3 | t1024 | 0.017 | 0.089 | 3.58x (Q-expert) |
| L44.r4 | t32 | 0.003 | 0.075 | 3.59x (Q-expert) |
| L44.r4 | t1024 | 0.060 | 0.093 | 3.59x (Q-expert) |
| L44.r5 | t32 | 0.006 | 0.066 | 3.58x (Q-expert) |
| L44.r5 | t1024 | 0.016 | 0.089 | 3.58x (Q-expert) |
| L44.r6 | t32 | 0.005 | 0.055 | 3.58x (Q-expert) |
| L44.r6 | t1024 | 0.061 | 0.094 | 3.59x (Q-expert) |
| L44.r7 | t32 | 0.005 | 0.059 | 3.60x (Q-expert) |
| L44.r7 | t1024 | 0.068 | 0.088 | 3.59x (Q-expert) |
| L6.r3 | t32 | 0.005 | 0.025 | 3.58x (Q-expert) |
| L6.r3 | t1024 | 0.017 | 0.046 | 3.58x (Q-expert) |
| L24.r5 | t32 | 0.180 | 0.038 | 3.62x (Q-expert) |
| L24.r5 | t1024 | 0.607 | 0.063 | 3.61x (Q-expert) |
| L38.r1 | t32 | 0.005 | 0.051 | 3.58x (Q-expert) |
| L38.r1 | t1024 | 0.246 | 0.089 | 3.58x (Q-expert) |
| L52.r7 | t32 | 0.052 | 0.041 | 3.58x (Q-expert) |
| L52.r7 | t1024 | 0.059 | 0.130 | 3.58x (Q-expert) |
