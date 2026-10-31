# floors A (earlier measured) vs floors B (this window, h200/results/floors_b) -- MEASURED, side by side

floors_b smi.csv is INVALID as a whole under P4 (SM 1440-1830, sw_power_cap 3/25 busy samples); the graphfloor pass alone was VALID (17 busy samples, 1830 MHz, no cap) -- KernelLab has not ruled whether a per-pass reading is allowed; tables are built with BOTH sets and never mixed.

| MB | A TB/s (earlier) | B TB/s (window B) | B/A |
|---|---|---|---|
| 0.5 | 0.7622 | 0.9191 | 1.206 |
| 1 | 1.1574 | 1.4205 | 1.227 |
| 2 | 1.8382 | 2.2321 | 1.214 |
| 4 | 2.7174 | 2.8409 | 1.045 |
| 8 | 3.0120 | 3.1250 | 1.038 |
| 12.6 | 3.3654 | 3.4539 | 1.026 |
| 16 | 3.4965 | 3.5461 | 1.014 |
| 28.5 | 3.7899 | 3.8892 | 1.026 |
| 32 | 3.8610 | 3.8911 | 1.008 |
| 48 | 3.9894 | 4.0214 | 1.008 |
| 61 | 4.0995 | 4.1127 | 1.003 |
| 64 | 4.1152 | 4.1322 | 1.004 |
| 87 | 4.1795 | 4.2021 | 1.005 |
| 128 | 4.2667 | 4.2988 | 1.008 |
| 172 | 4.2727 | 4.3717 | 1.023 |
| 256 | 4.3302 | 4.3255 | 0.999 |
| 347 | 4.3778 | 4.3840 | 1.001 |
| 520 | 4.4248 | 4.4212 | 0.999 |
| 660 | 4.4146 | 4.4099 | 0.999 |
| 1024 | 4.4512 | 4.4596 | 1.002 |

no-op launch (tt-noop-v1): A 0.55 us (cited, k-graphfloor job 0204 slope 0.55-0.59 PDL, 0.66 plain; raw file not in repo); B 0.476 us (modes {'0': 0.631, '1': 0.484, '2': 0.476}: 0 = plain 0.631, 1 = PDL 0.484, 2 = 0.476; smallest over modes)

gemm_rate (bf16 cuBLAS, floors_b/gemm_rate.json, graph-replay incl. launch, 1-3 % at m=753): not wired into tt-stream; see README.

## effect on the built tables (floorsA vs floorsB; same inputs)

| table | rows | rows with floor_achievable differing > 1 % | max rel diff | rows whose floor_kind differs | rows ranked differently (top-10 by gain_achievable) |
|---|---|---|---|---|---|
| windowB_bf16_r13hybrid | 192 | 14 | 3.5 % | 0 | 0 |
| windowB_prefill_hard2b | 467 | 17 | 13.5 % | 0 | 0 |
| windowB_ft1_attention_hard3 | 36 | 2 | 3.3 % | 0 | 0 |
| windowB_ft1_decode_stack10 | 346 | 30 | 18.4 % | 0 | 0 |
| windowB_ft1_decode_v2bw4 | 332 | 26 | 18.4 % | 0 | 0 |
| windowB_ft1_moe_c1b | 59 | 0 | 0.5 % | 0 | 0 |
