# stream curves: job 0245 (USED in the final tables) vs window B bw pass (NOT used: P4 INSUFFICIENT in its step-stamp window) -- MEASURED

| MB | job 0245 TB/s (used) | window B bw pass TB/s (not used) | ratio |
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

no-op launch (tt-noop-v1): USED = window B graphfloor 0.476 us (modes {'0': 0.631, '1': 0.484, '2': 0.476}: 0 plain, 1 PDL, 2); NOT used = earlier cited 0.55 us (k-graphfloor job 0204, raw file not in repo)

gemm_rate (bf16 cuBLAS, h200/results/floors_b/gemm_rate.json): window P4 INSUFFICIENT (8 < 10 busy samples, frozen tool); the samples present are clock-perturbed (SM 1440-1830 MHz, SW power cap in 3/8 busy samples); unused, not wired into any table.

