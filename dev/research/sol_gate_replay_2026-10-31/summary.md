| source | track | rows | min t/floor | at shape | max speedup vs SGLang | flags |
|---|---|---|---|---|---|---|
| dev/research/windowB_results_2026-10-31 | attention | 8 | 1.322 | batch 32, ctx 80000, layer full, spread agentic | n/a | - |
| dev/research/windowB_results_2026-10-31 | bf16 | 60 | 0.958 | m 16, layer unpooler | n/a | {'SUSPECT_FLOOR': 8} |
| dev/research/windowB_results_2026-10-31 | decode | 20 | 1.538 | batch 32, ctx 80000, layer full, spread agentic | n/a | - |
| dev/research/windowB_results_2026-10-31 | moe | 8 | 1.719 | bs 16, sharding ep8 | n/a | - |
| dev/research/windowB_results_2026-10-31 | prefill | 16 | 1.501 | batch 4, ctx 80000, layer full, q_len 753 | n/a | - |
| ft1 | attention | 36 | 1.323 | batch 32, ctx 80000, heads tp8, layer full, page 1, spread agentic, dist coherent | 4.52 | - |
| ft1 | decode | 72 | 1.468 | batch 16, ctx 80000, layer full, page 1, spread agentic, dist soft | 2.73 | - |
| ft1 | moe | 18 | 1.494 | bs 128, sharding ep8 | 3.10 | - |
| ft2 | bf16 | 30 | 1.001 | layer pooler, m 1 | n/a | - |
| ft2 | prefill | 8 | 1.498 | batch 4, ctx 80000, dist soft, layer full, page 1, q_len 753 | n/a | - |
| s10_def_ab | decode | 432 | 1.436 | batch 1, ctx 80000, layer full, page 1, q_len 8, dist soft | n/a | - |
| s10v_d32s_bal | decode | 48 | 2.004 | batch 32, ctx 80000, layer sliding, page 1, spread agentic, dist soft | n/a | - |
| s10v_def_ab | decode | 288 | 1.433 | batch 1, ctx 80000, layer full, page 1, q_len 8, dist soft | n/a | - |
| s8d_def_ab | decode | 288 | 1.457 | batch 1, ctx 80000, layer full, page 1, q_len 8, dist soft | n/a | - |
| s8e_def_ab | decode | 288 | 1.455 | batch 1, ctx 80000, layer full, page 1, q_len 8, dist soft | n/a | - |
| s9_def_ab | decode | 288 | 1.440 | batch 1, ctx 80000, layer full, page 1, q_len 8, dist soft | n/a | - |

total rows 1908, flagged 8, skipped files 158
