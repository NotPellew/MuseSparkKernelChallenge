# np2w T=32 vs T=33 nsys graph-node spans

MEASURED on okc-h200p, job 0509-nearby-step1; 20 cold-L2 replays per shape, first two excluded from medians.
Durations are nsys kernel durations. `launch/PDL residual` = graph span - sum(kernel durations), so it includes gaps minus overlap; it is not a standalone launch measurement.

## T=32 sliding

Median span: 163.296 us; 10 graph nodes; 18 replays.

| # | category | kernel | grid | duration us | increment us | gap to next us |
|---:|---|---|---:|---:|---:|---:|
| 0 | qkv | `sk2_kernel` | 96 | 11.392 | 11.392 | -0.384 |
| 1 | attention | `attn_kernel` | 8 | 10.336 | 10.208 | -2.112 |
| 2 | o | `sk2_kernel` | 256 | 6.736 | 4.880 | -0.208 |
| 3 | boundaries | `_boundary1` | 32 | 5.152 | 4.960 | -2.304 |
| 4 | pooler+router | `sk2_kernel` | 128 | 16.352 | 14.112 | -0.304 |
| 5 | pooler+router | `sk2_kernel` | 96 | 5.632 | 5.392 | -0.416 |
| 6 | route | `_route_split` | 32 | 4.624 | 4.240 | -0.464 |
| 7 | MoE | `moe_fused` | 132 | 90.208 | 89.408 | -5.024 |
| 8 | unpooler | `sk2_kernel` | 128 | 18.720 | 13.856 | -0.448 |
| 9 | boundaries | `_boundary2` | 32 | 5.152 | 4.848 |  |

## T=32 full

Median span: 304.048 us; 10 graph nodes; 18 replays.

| # | category | kernel | grid | duration us | increment us | gap to next us |
|---:|---|---|---:|---:|---:|---:|
| 0 | qkv | `sk2_kernel` | 96 | 11.264 | 11.264 | -0.464 |
| 1 | attention | `attn_kernel` | 264 | 169.873 | 169.424 | -2.864 |
| 2 | o | `sk2_kernel` | 256 | 6.976 | 4.176 | -0.191 |
| 3 | boundaries | `_boundary1` | 32 | 5.040 | 4.864 | -2.176 |
| 4 | pooler+router | `sk2_kernel` | 128 | 16.256 | 13.984 | -0.337 |
| 5 | pooler+router | `sk2_kernel` | 96 | 5.696 | 5.328 | -0.641 |
| 6 | route | `_route_split` | 32 | 4.608 | 3.968 | -0.416 |
| 7 | MoE | `moe_fused` | 132 | 72.432 | 72.448 | -4.816 |
| 8 | unpooler | `sk2_kernel` | 128 | 18.576 | 13.919 | -0.496 |
| 9 | boundaries | `_boundary2` | 32 | 5.088 | 4.672 |  |

## T=33 sliding

Median span: 176.656 us; 11 graph nodes; 18 replays.

| # | category | kernel | grid | duration us | increment us | gap to next us |
|---:|---|---|---:|---:|---:|---:|
| 0 | qkv | `nvjet_sm90_tst_64x40_64x16_4x1_v_bz_splitK_TNT` | 4 | 12.496 | 12.496 | +0.768 |
| 1 | qkv | `cublasLt` | 72 | 1.968 | 2.752 | +0.432 |
| 2 | attention | `attn_kernel` | 8 | 10.016 | 10.496 | +0.448 |
| 3 | o | `nvjet_sm90_tss_64x40_64x16_2x1_v_bz_TNT` | 2 | 7.216 | 7.824 | +0.400 |
| 4 | boundaries | `_boundary1` | 33 | 4.880 | 5.264 | +0.608 |
| 5 | pooler+router | `nvjet_sm90_tss_64x40_64x16_4x1_v_bz_splitK_TNT` | 4 | 22.544 | 23.712 | +0.640 |
| 6 | pooler+router | `cublasLt` | 144 | 2.432 | 3.056 | +0.400 |
| 7 | route | `_route` | 33 | 4.720 | 5.216 | +0.464 |
| 8 | MoE | `moe_fused` | 132 | 78.272 | 78.385 | +0.720 |
| 9 | unpooler | `nvjet_sm90_tss_64x40_64x16_2x1_v_bz_TNT` | 2 | 20.848 | 21.888 | +0.320 |
| 10 | boundaries | `_boundary2` | 33 | 5.264 | 5.568 |  |

## T=33 full

Median span: 345.745 us; 11 graph nodes; 18 replays.

| # | category | kernel | grid | duration us | increment us | gap to next us |
|---:|---|---|---:|---:|---:|---:|
| 0 | qkv | `nvjet_sm90_tst_64x40_64x16_4x1_v_bz_splitK_TNT` | 4 | 12.592 | 12.592 | +0.896 |
| 1 | qkv | `cublasLt` | 72 | 1.984 | 2.848 | +0.464 |
| 2 | attention | `attn_kernel` | 264 | 175.345 | 176.144 | +0.304 |
| 3 | o | `nvjet_sm90_tss_64x40_64x16_2x1_v_bz_TNT` | 2 | 7.008 | 7.392 | +0.416 |
| 4 | boundaries | `_boundary1` | 33 | 4.864 | 5.249 | +0.656 |
| 5 | pooler+router | `nvjet_sm90_tss_64x40_64x16_4x1_v_bz_splitK_TNT` | 4 | 22.400 | 23.103 | +0.592 |
| 6 | pooler+router | `cublasLt` | 144 | 2.352 | 3.088 | +0.528 |
| 7 | route | `_route` | 33 | 4.736 | 5.488 | +0.416 |
| 8 | MoE | `moe_fused` | 132 | 82.400 | 82.433 | +0.832 |
| 9 | unpooler | `nvjet_sm90_tss_64x40_64x16_2x1_v_bz_TNT` | 2 | 20.944 | 21.888 | +0.272 |
| 10 | boundaries | `_boundary2` | 33 | 5.248 | 5.521 |  |

## Stage attribution: T=33 minus T=32

| layer | category | T=32 us | T=33 us | delta us |
|---|---|---:|---:|---:|
| sliding | qkv | 11.392 | 14.448 | +3.056 |
| sliding | o | 6.736 | 7.216 | +0.480 |
| sliding | pooler+router dense | 22.080 | 24.992 | +2.912 |
| sliding | unpooler | 18.720 | 20.848 | +2.128 |
| sliding | dense total | 59.104 | 68.128 | +9.024 |
| sliding | MoE | 90.208 | 78.272 | -11.936 |
| sliding | norm-gate | 0.000 | 0.000 | +0.000 |
| sliding | attention | 10.336 | 10.016 | -0.320 |
| sliding | route | 4.624 | 4.720 | +0.096 |
| sliding | boundaries | 10.288 | 10.176 | -0.112 |
| sliding | other | 0.000 | 0.000 | +0.000 |
| sliding | launch/PDL residual | -11.904 | 5.168 | +17.072 |
| sliding | span | 163.296 | 176.656 | +13.361 |

| full | qkv | 11.264 | 14.592 | +3.328 |
| full | o | 6.976 | 7.008 | +0.032 |
| full | pooler+router dense | 21.952 | 24.736 | +2.784 |
| full | unpooler | 18.576 | 20.944 | +2.368 |
| full | dense total | 59.024 | 67.520 | +8.496 |
| full | MoE | 72.432 | 82.400 | +9.968 |
| full | norm-gate | 0.000 | 0.000 | +0.000 |
| full | attention | 169.873 | 175.345 | +5.472 |
| full | route | 4.608 | 4.736 | +0.128 |
| full | boundaries | 10.144 | 10.112 | -0.032 |
| full | other | 0.000 | 0.000 | +0.000 |
| full | launch/PDL residual | -12.688 | 5.008 | +17.696 |
| full | span | 304.048 | 345.745 | +41.697 |

