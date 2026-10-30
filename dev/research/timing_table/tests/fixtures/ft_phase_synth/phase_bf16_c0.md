### bf16 shape 0: layer=qkv_gate load=decode 1 m=1  (weight 62, TASK floor  us)
nsys span 54.56 us over 25 replays; clean kernel times from the node trace (alignment: name)
| # | kernel | clean us | load | smem_load | dequant | mma | compute_alu | epilogue_store | barrier_wait | pdl_wait | atomics_merge | other | samples | mma loops | wait loops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | _skinny_kernel | 54.56 | 21.82 | 0.00 | 0.00 | 0.00 | 16.37 | 10.91 | 0.00 | 0.00 | 0.00 | 5.46 | 100 LOW | 0 | 0 |

shape totals (sum over kernels of phase us, ncu-proportion x clean time): load 21.82, compute_alu 16.37, epilogue_store 10.91, other 5.46  [sum 54.56 us]

### bf16 shape 14: layer=router load=decode 32 m=32  (weight 62, TASK floor  us)
nsys span 15.04 us over 25 replays; clean kernel times from the node trace (alignment: name)
| # | kernel | clean us | load | smem_load | dequant | mma | compute_alu | epilogue_store | barrier_wait | pdl_wait | atomics_merge | other | samples | mma loops | wait loops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | void at::native::vectorized_elementwise_kernel< | 0.54 | 0.22 | 0.00 | 0.00 | 0.00 | 0.16 | 0.11 | 0.00 | 0.00 | 0.00 | 0.05 | 100 LOW | 0 | 0 |
| | *gap -> [1]* | 0.19 | | | | | | | | | | | | | |
| 1 | _skinny_kernel | 14.30 | 5.72 | 0.00 | 0.00 | 0.00 | 4.29 | 2.86 | 0.00 | 0.00 | 0.00 | 1.43 | 100 LOW | 0 | 0 |

shape totals (sum over kernels of phase us, ncu-proportion x clean time): load 5.94, compute_alu 4.45, epilogue_store 2.97, other 1.48  [sum 14.85 us]

### bf16 shape 20: layer=qkv_gate load=verify 16 m=128  (weight 62, TASK floor  us)
nsys span 73.98 us over 25 replays; clean kernel times from the node trace (alignment: name)
| # | kernel | clean us | load | smem_load | dequant | mma | compute_alu | epilogue_store | barrier_wait | pdl_wait | atomics_merge | other | samples | mma loops | wait loops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s | 73.15 | 10.72 | 3.22 | 18.76 | 15.54 | 0.00 | 5.63 | 11.52 | 3.48 | 2.95 | 1.34 | 273 LOW | 1 | 0 |
| | *gap -> [1]* | 0.54 | | | | | | | | | | | | | |

shape totals (sum over kernels of phase us, ncu-proportion x clean time): load 10.72, smem_load 3.22, dequant 18.76, mma 15.54, epilogue_store 5.63, barrier_wait 11.52, pdl_wait 3.48, atomics_merge 2.95, other 1.34  [sum 73.15 us]

