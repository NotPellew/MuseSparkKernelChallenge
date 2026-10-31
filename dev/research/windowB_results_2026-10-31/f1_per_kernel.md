# F1 per-kernel split (MEASURED, desk, from h200/results/f1_spans/*_cuda_gpu_trace.csv)

Plain node duration medians (µs) per kernel position over the kept replays (first 2 of 20 dropped); PDL overlap NOT resolved (not rule A/B); a node trace, not P1. Span = first kernel start -> last kernel end, as `compare.txt`. np2cb = np2c re-run (noise/drift reference).

## batch 1, ctx 80000, layer sliding, page 1, dist soft (T=1)
| variant | span | kernels (name [role]: µs) |
|---|---|---|
| np2c | 82.59 | sk2<1,8,3,1,4,2,6> [qkv] 10.00; attn_kernel<1, 0, 13> [attn] 5.94; sk2<1,8,4,1,4,1,4> [o] 6.08; _boundary1 [glue] 5.52; sk2<1,8,4,1,8,1,6> [pooler] 18.45; _route_split [glue] 6.51; okc::moe_fused<0> [moe] 30.90; sk2<1,8,1,1,8,2,4> [unpooler] 5.50; _boundary2 [glue] 5.12 |
| np2d | 82.30 | sk2<1,8,3,1,4,2,6> [qkv] 9.89; attn_kernel<1, 0, 13> [attn] 5.81; sk2<1,8,4,1,4,1,4> [o] 6.00; _boundary1 [glue] 5.55; sk2<1,8,4,1,8,1,6> [pooler] 18.43; _route_split [glue] 6.22; okc::moe_fused<0> [moe] 30.91; sk2<1,8,1,1,8,2,4> [unpooler] 9.92 |
| np2f | 84.02 | at::native::vectorized_elementwise_kernel<4, at::native::Fil [unmapped] 0.70; sk2<1,8,3,1,4,2,6> [qkv] 10.11; attn_kernel<1, 0, 13> [attn] 5.50; sk2<1,8,4,1,4,1,4> [o] 10.18; sk2<1,8,4,1,8,1,6> [pooler] 17.86; _route_split [glue] 6.40; okc::moe_fused<0> [moe] 30.83; sk2<1,8,1,1,8,2,4> [unpooler] 9.66 |
| np2cb | 82.56 | sk2<1,8,3,1,4,2,6> [qkv] 10.02; attn_kernel<1, 0, 13> [attn] 5.82; sk2<1,8,4,1,4,1,4> [o] 6.03; _boundary1 [glue] 5.52; sk2<1,8,4,1,8,1,6> [pooler] 18.59; _route_split [glue] 6.34; okc::moe_fused<0> [moe] 30.77; sk2<1,8,1,1,8,2,4> [unpooler] 5.33; _boundary2 [glue] 5.02 |

## batch 1, ctx 80000, layer full, page 1, dist soft (T=1)
| variant | span | kernels (name [role]: µs) |
|---|---|---|
| np2c | 88.30 | sk2<1,8,3,1,4,2,6> [qkv] 9.95; attn_kernel<1, 0, 11> [attn] 11.14; sk2<1,8,4,1,4,1,4> [o] 6.62; _boundary1 [glue] 5.50; sk2<1,8,4,1,8,1,6> [pooler] 18.62; _route_split [glue] 6.35; okc::moe_fused<0> [moe] 30.83; sk2<1,8,1,1,8,2,4> [unpooler] 5.38; _boundary2 [glue] 5.06 |
| np2d | 87.82 | sk2<1,8,3,1,4,2,6> [qkv] 9.74; attn_kernel<1, 0, 11> [attn] 11.30; sk2<1,8,4,1,4,1,4> [o] 6.59; _boundary1 [glue] 5.44; sk2<1,8,4,1,8,1,6> [pooler] 18.59; _route_split [glue] 6.19; okc::moe_fused<0> [moe] 30.67; sk2<1,8,1,1,8,2,4> [unpooler] 9.65 |
| np2f | 90.69 | at::native::vectorized_elementwise_kernel<4, at::native::Fil [unmapped] 0.64; sk2<1,8,3,1,4,2,6> [qkv] 10.14; attn_kernel<1, 0, 11> [attn] 10.85; sk2<1,8,4,1,4,1,4> [o] 9.95; sk2<1,8,4,1,8,1,6> [pooler] 21.86; _route_split [glue] 6.38; okc::moe_fused<0> [moe] 30.80; sk2<1,8,1,1,8,2,4> [unpooler] 9.58 |
| np2cb | 87.92 | sk2<1,8,3,1,4,2,6> [qkv] 10.03; attn_kernel<1, 0, 11> [attn] 11.20; sk2<1,8,4,1,4,1,4> [o] 6.56; _boundary1 [glue] 5.52; sk2<1,8,4,1,8,1,6> [pooler] 18.69; _route_split [glue] 6.35; okc::moe_fused<0> [moe] 30.48; sk2<1,8,1,1,8,2,4> [unpooler] 5.18; _boundary2 [glue] 5.01 |

## batch 16, ctx 80000, layer sliding, page 1, spread agentic, dist soft (T=16)
| variant | span | kernels (name [role]: µs) |
|---|---|---|
| np2c | 137.62 | sk2<1,16,3,1,4,2,5> [qkv] 10.30; attn_kernel<1, 0, 1> [attn] 8.53; sk2<1,16,4,1,4,1,4> [o] 6.24; _boundary1 [glue] 5.34; sk2<1,16,4,1,8,1,5> [pooler] 18.45; _route_split [glue] 6.34; okc::moe_fused<0> [moe] 71.66; sk2<1,16,4,1,4,1,5> [unpooler] 14.83; _boundary2 [glue] 5.15 |
| np2d | 144.67 | sk2<1,16,3,1,4,2,5> [qkv] 10.05; attn_kernel<1, 0, 1> [attn] 8.66; sk2<1,16,4,1,4,1,4> [o] 6.37; _boundary1 [glue] 5.42; sk2<1,16,4,1,8,1,5> [pooler] 18.46; _route_split [glue] 7.01; okc::moe_fused<0> [moe] 71.71; sk2<1,16,4,2,2,2,4> [unmapped] 25.89 |
| np2f | 151.10 | at::native::vectorized_elementwise_kernel<4, at::native::Fil [unmapped] 0.83; sk2<1,16,3,1,4,2,5> [qkv] 10.18; attn_kernel<1, 0, 1> [attn] 8.26; sk2<1,16,4,1,4,1,4> [o] 14.53; sk2<1,16,4,1,8,1,5> [pooler] 22.10; _route_split [glue] 6.51; okc::moe_fused<0> [moe] 71.60; sk2<1,16,4,2,2,2,4> [unmapped] 25.90 |
| np2cb | 137.15 | sk2<1,16,3,1,4,2,5> [qkv] 10.19; attn_kernel<1, 0, 1> [attn] 8.62; sk2<1,16,4,1,4,1,4> [o] 6.19; _boundary1 [glue] 5.34; sk2<1,16,4,1,8,1,5> [pooler] 18.51; _route_split [glue] 6.88; okc::moe_fused<0> [moe] 71.50; sk2<1,16,4,1,4,1,5> [unpooler] 14.82; _boundary2 [glue] 5.15 |

## batch 16, ctx 80000, layer full, page 1, spread agentic, dist soft (T=16)
| variant | span | kernels (name [role]: µs) |
|---|---|---|
| np2c | 228.46 | sk2<1,16,3,1,4,2,5> [qkv] 10.29; attn_kernel<1, 1, 0> [attn] 88.93; sk2<1,16,4,1,4,1,4> [o] 6.40; _boundary1 [glue] 5.62; sk2<1,16,4,1,8,1,5> [pooler] 18.88; _route_split [glue] 6.54; okc::moe_fused<0> [moe] 82.27; sk2<1,16,4,1,4,1,5> [unpooler] 14.74; _boundary2 [glue] 5.06 |
| np2d | 235.38 | sk2<1,16,3,1,4,2,5> [qkv] 10.02; attn_kernel<1, 1, 0> [attn] 89.06; sk2<1,16,4,1,4,1,4> [o] 6.62; _boundary1 [glue] 5.47; sk2<1,16,4,1,8,1,5> [pooler] 18.74; _route_split [glue] 6.70; okc::moe_fused<0> [moe] 82.46; sk2<1,16,4,2,2,2,4> [unmapped] 25.76 |
| np2f | 241.02 | at::native::vectorized_elementwise_kernel<4, at::native::Fil [unmapped] 0.83; sk2<1,16,3,1,4,2,5> [qkv] 10.21; attn_kernel<1, 1, 0> [attn] 88.58; sk2<1,16,4,1,4,1,4> [o] 15.01; sk2<1,16,4,1,8,1,5> [pooler] 26.08; _route_split [glue] 6.53; okc::moe_fused<0> [moe] 82.27; sk2<1,16,4,2,2,2,4> [unmapped] 25.66 |
| np2cb | 228.27 | sk2<1,16,3,1,4,2,5> [qkv] 10.30; attn_kernel<1, 1, 0> [attn] 88.93; sk2<1,16,4,1,4,1,4> [o] 6.11; _boundary1 [glue] 5.57; sk2<1,16,4,1,8,1,5> [pooler] 18.72; _route_split [glue] 6.56; okc::moe_fused<0> [moe] 82.56; sk2<1,16,4,1,4,1,5> [unpooler] 14.99; _boundary2 [glue] 5.10 |

## batch 32, ctx 80000, layer sliding, page 1, spread agentic, dist soft (T=32)
| variant | span | kernels (name [role]: µs) |
|---|---|---|
| np2c | 176.11 | sk2<2,32,3,1,4,2,4> [qkv] 11.30; attn_kernel<1, 0, 1> [attn] 10.26; sk2<2,32,2,2,2,2,3> [o] 6.45; _boundary1 [glue] 5.06; sk2<2,32,2,2,2,2,5> [unpooler] 16.40; sk2<2,32,1,1,8,1,4> [router] 5.33; _route_split [glue] 4.70; okc::moe_fused<0> [moe] 103.71; sk2<2,32,4,2,2,2,3> [pooler] 18.38; _boundary2 [glue] 5.15 |
| np2d | 191.30 | sk2<2,32,3,1,4,2,4> [qkv] 11.52; attn_kernel<1, 0, 1> [attn] 10.30; sk2<2,32,2,2,2,2,3> [o] 6.40; _boundary1 [glue] 5.06; sk2<2,32,2,2,2,2,5> [unpooler] 16.32; sk2<2,32,1,1,8,1,4> [router] 5.41; _route_split [glue] 4.59; okc::moe_fused<0> [moe] 102.88; sk2<2,32,4,2,2,2,3> [pooler] 34.91 |
| np2f | 202.69 | at::native::vectorized_elementwise_kernel<4, at::native::Fil [unmapped] 0.96; sk2<2,32,3,1,4,2,4> [qkv] 11.46; attn_kernel<1, 0, 1> [attn] 9.94; sk2<2,32,2,2,2,2,3> [o] 19.30; sk2<2,32,2,2,2,2,5> [unpooler] 27.94; sk2<2,32,1,1,8,1,4> [router] 5.34; _route_split [glue] 4.61; okc::moe_fused<0> [moe] 102.85; sk2<2,32,4,2,2,2,3> [pooler] 35.02 |
| np2cb | 175.60 | sk2<2,32,3,1,4,2,4> [qkv] 11.31; attn_kernel<1, 0, 1> [attn] 10.18; sk2<2,32,2,2,2,2,3> [o] 6.43; _boundary1 [glue] 5.06; sk2<2,32,2,2,2,2,5> [unpooler] 16.37; sk2<2,32,1,1,8,1,4> [router] 5.28; _route_split [glue] 4.64; okc::moe_fused<0> [moe] 103.86; sk2<2,32,4,2,2,2,3> [pooler] 18.53; _boundary2 [glue] 5.14 |

## batch 32, ctx 80000, layer full, page 1, spread agentic, dist soft (T=32)
| variant | span | kernels (name [role]: µs) |
|---|---|---|
| np2c | 320.88 | sk2<2,32,3,1,4,2,4> [qkv] 11.58; attn_kernel<1, 1, 0> [attn] 170.43; sk2<2,32,2,2,2,2,3> [o] 6.74; _boundary1 [glue] 5.10; sk2<2,32,2,2,2,2,5> [unpooler] 16.19; sk2<2,32,1,1,8,1,4> [router] 5.41; _route_split [glue] 4.67; okc::moe_fused<0> [moe] 89.23; sk2<2,32,4,2,2,2,3> [pooler] 18.40; _boundary2 [glue] 5.10 |
| np2d | 336.59 | sk2<2,32,3,1,4,2,4> [qkv] 11.26; attn_kernel<1, 1, 0> [attn] 170.13; sk2<2,32,2,2,2,2,3> [o] 6.66; _boundary1 [glue] 5.06; sk2<2,32,2,2,2,2,5> [unpooler] 16.18; sk2<2,32,1,1,8,1,4> [router] 5.39; _route_split [glue] 4.64; okc::moe_fused<0> [moe] 88.82; sk2<2,32,4,2,2,2,3> [pooler] 34.86 |
| np2f | 346.40 | at::native::vectorized_elementwise_kernel<4, at::native::Fil [unmapped] 0.83; sk2<2,32,3,1,4,2,4> [qkv] 11.55; attn_kernel<1, 1, 0> [attn] 169.71; sk2<2,32,2,2,2,2,3> [o] 19.81; sk2<2,32,2,2,2,2,5> [unpooler] 27.78; sk2<2,32,1,1,8,1,4> [router] 5.33; _route_split [glue] 4.67; okc::moe_fused<0> [moe] 88.54; sk2<2,32,4,2,2,2,3> [pooler] 34.96 |
| np2cb | 320.43 | sk2<2,32,3,1,4,2,4> [qkv] 11.42; attn_kernel<1, 1, 0> [attn] 170.21; sk2<2,32,2,2,2,2,3> [o] 6.75; _boundary1 [glue] 5.07; sk2<2,32,2,2,2,2,5> [unpooler] 16.13; sk2<2,32,1,1,8,1,4> [router] 5.34; _route_split [glue] 4.64; okc::moe_fused<0> [moe] 89.31; sk2<2,32,4,2,2,2,3> [pooler] 18.29; _boundary2 [glue] 5.15 |

## batch 1, ctx 80000, layer sliding, page 1, q_len 8, dist soft (T=8)
| variant | span | kernels (name [role]: µs) |
|---|---|---|
| np2c | 104.02 | sk2<1,8,3,1,4,2,6> [qkv] 10.22; attn_kernel<8, 0, 15> [attn] 8.58; sk2<1,8,4,1,4,1,4> [o] 7.52; _boundary1 [glue] 5.18; sk2<1,8,4,1,8,1,6> [pooler] 18.30; _route_split [glue] 6.43; okc::moe_fused<0> [moe] 48.50; sk2<1,8,1,1,8,2,4> [unpooler] 4.51; _boundary2 [glue] 5.22 |
| np2d | 105.38 | sk2<1,8,3,1,4,2,6> [qkv] 9.89; attn_kernel<8, 0, 15> [attn] 8.56; sk2<1,8,4,1,4,1,4> [o] 7.39; _boundary1 [glue] 5.44; sk2<1,8,4,1,8,1,6> [pooler] 18.61; _route_split [glue] 6.48; okc::moe_fused<0> [moe] 48.69; sk2<1,8,1,1,8,2,4> [unpooler] 10.18 |
| np2f | 108.46 | at::native::vectorized_elementwise_kernel<4, at::native::Fil [unmapped] 0.70; sk2<1,8,3,1,4,2,6> [qkv] 10.13; attn_kernel<8, 0, 15> [attn] 7.36; sk2<1,8,4,1,4,1,4> [o] 11.65; sk2<1,8,4,1,8,1,6> [pooler] 17.68; _route_split [glue] 6.45; okc::moe_fused<0> [moe] 48.72; sk2<1,8,1,1,8,2,4> [unpooler] 10.18 |
| np2cb | 103.58 | sk2<1,8,3,1,4,2,6> [qkv] 10.24; attn_kernel<8, 0, 15> [attn] 8.43; sk2<1,8,4,1,4,1,4> [o] 7.10; _boundary1 [glue] 5.25; sk2<1,8,4,1,8,1,6> [pooler] 18.34; _route_split [glue] 6.48; okc::moe_fused<0> [moe] 48.38; sk2<1,8,1,1,8,2,4> [unpooler] 4.56; _boundary2 [glue] 5.25 |

## batch 1, ctx 80000, layer full, page 1, q_len 8, dist soft (T=8)
| variant | span | kernels (name [role]: µs) |
|---|---|---|
| np2c | 104.74 | sk2<1,8,3,1,4,2,6> [qkv] 10.00; attn_kernel<8, 0, 11> [attn] 15.17; sk2<1,8,4,1,4,1,4> [o] 7.14; _boundary1 [glue] 5.18; sk2<1,8,4,1,8,1,6> [pooler] 18.69; _route_split [glue] 6.40; okc::moe_fused<0> [moe] 43.36; sk2<1,8,1,1,8,2,4> [unpooler] 4.62; _boundary2 [glue] 5.12 |
| np2d | 107.22 | sk2<1,8,3,1,4,2,6> [qkv] 9.86; attn_kernel<8, 0, 11> [attn] 15.23; sk2<1,8,4,1,4,1,4> [o] 7.14; _boundary1 [glue] 5.39; sk2<1,8,4,1,8,1,6> [pooler] 18.83; _route_split [glue] 6.43; okc::moe_fused<0> [moe] 43.54; sk2<1,8,1,1,8,2,4> [unpooler] 10.08 |
| np2f | 110.85 | at::native::vectorized_elementwise_kernel<4, at::native::Fil [unmapped] 0.64; sk2<1,8,3,1,4,2,6> [qkv] 9.95; attn_kernel<8, 0, 11> [attn] 14.82; sk2<1,8,4,1,4,1,4> [o] 11.30; sk2<1,8,4,1,8,1,6> [pooler] 18.13; _route_split [glue] 6.46; okc::moe_fused<0> [moe] 43.76; sk2<1,8,1,1,8,2,4> [unpooler] 9.94 |
| np2cb | 105.12 | sk2<1,8,3,1,4,2,6> [qkv] 10.08; attn_kernel<8, 0, 11> [attn] 15.15; sk2<1,8,4,1,4,1,4> [o] 7.09; _boundary1 [glue] 5.15; sk2<1,8,4,1,8,1,6> [pooler] 18.62; _route_split [glue] 6.50; okc::moe_fused<0> [moe] 43.55; sk2<1,8,1,1,8,2,4> [unpooler] 4.54; _boundary2 [glue] 5.22 |

## batch 16, ctx 80000, layer sliding, page 1, q_len 8, spread agentic, dist soft (T=128)
| variant | span | kernels (name [role]: µs) |
|---|---|---|
| np2c | 251.07 | qb_4d509bcf5bddaa48::qb_kernel<64, 36, 128, 3, 8, 539, 5, 0> [qkv] 14.02; attn_kernel<8, 0, 3> [attn] 11.68; ol_projection<128, 128, 4, 3, 1, 1, 1> [o] 7.01; _boundary1 [glue] 5.55; nvjet_sm90_tss_96x64_64x10_4x2_h_bz_TNN [dense_group] 26.27; _route [glue] 4.93; okc::moe_fused<1> [moe] 149.90; nvjet_sm90_tst_128x64_64x8_1x2_h_bz_NNT [unpooler] 21.36; _boundary2 [glue] 5.87 |
| np2d | 250.15 | qb_4d509bcf5bddaa48::qb_kernel<64, 36, 128, 3, 8, 539, 5, 0> [qkv] 14.00; attn_kernel<8, 0, 3> [attn] 11.44; ol_projection<128, 128, 4, 3, 1, 1, 1> [o] 6.67; _boundary1 [glue] 5.50; nvjet_sm90_tss_96x64_64x10_4x2_h_bz_TNN [dense_group] 26.18; _route [glue] 4.88; okc::moe_fused<1> [moe] 149.84; nvjet_sm90_tst_128x64_64x8_1x2_h_bz_NNT [unpooler] 21.33; _boundary2 [glue] 5.81 |
| np2f | 249.46 | qb_4d509bcf5bddaa48::qb_kernel<64, 36, 128, 3, 8, 539, 5, 0> [qkv] 13.94; attn_kernel<8, 0, 3> [attn] 11.55; ol_projection<128, 128, 4, 3, 1, 1, 1> [o] 6.69; _boundary1 [glue] 5.54; nvjet_sm90_tss_96x64_64x10_4x2_h_bz_TNN [dense_group] 26.11; _route [glue] 4.88; okc::moe_fused<1> [moe] 148.62; nvjet_sm90_tst_128x64_64x8_1x2_h_bz_NNT [unpooler] 21.36; _boundary2 [glue] 5.79 |
| np2cb | 249.52 | qb_4d509bcf5bddaa48::qb_kernel<64, 36, 128, 3, 8, 539, 5, 0> [qkv] 14.08; attn_kernel<8, 0, 3> [attn] 11.78; ol_projection<128, 128, 4, 3, 1, 1, 1> [o] 6.72; _boundary1 [glue] 5.57; nvjet_sm90_tss_96x64_64x10_4x2_h_bz_TNN [dense_group] 26.66; _route [glue] 4.93; okc::moe_fused<1> [moe] 148.90; nvjet_sm90_tst_128x64_64x8_1x2_h_bz_NNT [unpooler] 21.23; _boundary2 [glue] 5.81 |

## batch 16, ctx 80000, layer full, page 1, q_len 8, spread agentic, dist soft (T=128)
| variant | span | kernels (name [role]: µs) |
|---|---|---|
| np2c | 335.44 | qb_4d509bcf5bddaa48::qb_kernel<64, 36, 128, 3, 8, 539, 5, 0> [qkv] 13.78; attn_kernel<8, 1, 0> [attn] 101.66; ol_projection<128, 128, 4, 3, 1, 1, 1> [o] 7.02; _boundary1 [glue] 5.58; nvjet_sm90_tss_96x64_64x10_4x2_h_bz_TNN [dense_group] 25.94; _route [glue] 4.86; okc::moe_fused<1> [moe] 145.23; nvjet_sm90_tst_128x64_64x8_1x2_h_bz_NNT [unpooler] 21.39; _boundary2 [glue] 5.76 |
| np2d | 336.30 | qb_4d509bcf5bddaa48::qb_kernel<64, 36, 128, 3, 8, 539, 5, 0> [qkv] 13.81; attn_kernel<8, 1, 0> [attn] 101.54; ol_projection<128, 128, 4, 3, 1, 1, 1> [o] 7.06; _boundary1 [glue] 5.66; nvjet_sm90_tss_96x64_64x10_4x2_h_bz_TNN [dense_group] 26.03; _route [glue] 4.91; okc::moe_fused<1> [moe] 145.10; nvjet_sm90_tst_128x64_64x8_1x2_h_bz_NNT [unpooler] 21.54; _boundary2 [glue] 5.79 |
| np2f | 336.27 | qb_4d509bcf5bddaa48::qb_kernel<64, 36, 128, 3, 8, 539, 5, 0> [qkv] 13.81; attn_kernel<8, 1, 0> [attn] 102.06; ol_projection<128, 128, 4, 3, 1, 1, 1> [o] 6.85; _boundary1 [glue] 5.63; nvjet_sm90_tss_96x64_64x10_4x2_h_bz_TNN [dense_group] 26.00; _route [glue] 4.93; okc::moe_fused<1> [moe] 145.50; nvjet_sm90_tst_128x64_64x8_1x2_h_bz_NNT [unpooler] 21.38; _boundary2 [glue] 5.82 |
| np2cb | 336.53 | qb_4d509bcf5bddaa48::qb_kernel<64, 36, 128, 3, 8, 539, 5, 0> [qkv] 13.97; attn_kernel<8, 1, 0> [attn] 101.87; ol_projection<128, 128, 4, 3, 1, 1, 1> [o] 7.14; _boundary1 [glue] 5.63; nvjet_sm90_tss_96x64_64x10_4x2_h_bz_TNN [dense_group] 25.97; _route [glue] 4.90; okc::moe_fused<1> [moe] 145.73; nvjet_sm90_tst_128x64_64x8_1x2_h_bz_NNT [unpooler] 21.18; _boundary2 [glue] 5.86 |

## batch 32, ctx 80000, layer sliding, page 1, q_len 8, spread agentic, dist soft (T=256)
| variant | span | kernels (name [role]: µs) |
|---|---|---|
| np2c | 319.97 | nvjet_sm90_tst_72x64_64x12_1x1_v_bz_TNN [qkv] 18.11; attn_kernel<8, 0, 3> [attn] 14.90; rl_early_projection<256, 64, 5, 7, 1, 1, 1> [o] 8.88; _boundary1 [glue] 9.87; nvjet_sm90_tss_80x128_64x8_4x2_h_bz_TNN [dense_group] 32.94; _route [glue] 5.89; okc::moe_fused<1> [moe] 191.33; nvjet_sm90_tst_128x128_64x6_1x1_v_bz_coopA_NNN [unpooler] 25.33; _boundary2 [glue] 8.48 |
| np2d | 320.64 | nvjet_sm90_tst_72x64_64x12_1x1_v_bz_TNN [qkv] 18.24; attn_kernel<8, 0, 3> [attn] 14.91; rl_early_projection<256, 64, 5, 7, 1, 1, 1> [o] 9.01; _boundary1 [glue] 9.82; nvjet_sm90_tss_80x128_64x8_4x2_h_bz_TNN [dense_group] 32.86; _route [glue] 5.82; okc::moe_fused<1> [moe] 192.18; nvjet_sm90_tst_128x128_64x6_1x1_v_bz_coopA_NNN [unpooler] 25.39; _boundary2 [glue] 8.35 |
| np2f | 320.14 | nvjet_sm90_tst_72x64_64x12_1x1_v_bz_TNN [qkv] 18.14; attn_kernel<8, 0, 3> [attn] 14.91; rl_early_projection<256, 64, 5, 7, 1, 1, 1> [o] 8.96; _boundary1 [glue] 9.79; nvjet_sm90_tss_80x128_64x8_4x2_h_bz_TNN [dense_group] 33.06; _route [glue] 5.82; okc::moe_fused<1> [moe] 191.39; nvjet_sm90_tst_128x128_64x6_1x1_v_bz_coopA_NNN [unpooler] 25.50; _boundary2 [glue] 8.38 |
| np2cb | 319.54 | nvjet_sm90_tst_72x64_64x12_1x1_v_bz_TNN [qkv] 18.03; attn_kernel<8, 0, 3> [attn] 14.86; rl_early_projection<256, 64, 5, 7, 1, 1, 1> [o] 8.70; _boundary1 [glue] 9.81; nvjet_sm90_tss_80x128_64x8_4x2_h_bz_TNN [dense_group] 33.12; _route [glue] 5.92; okc::moe_fused<1> [moe] 191.22; nvjet_sm90_tst_128x128_64x6_1x1_v_bz_coopA_NNN [unpooler] 25.49; _boundary2 [glue] 8.45 |

## batch 32, ctx 80000, layer full, page 1, q_len 8, spread agentic, dist soft (T=256)
| variant | span | kernels (name [role]: µs) |
|---|---|---|
| np2c | 484.42 | nvjet_sm90_tst_72x64_64x12_1x1_v_bz_TNN [qkv] 17.86; attn_kernel<8, 1, 0> [attn] 187.30; rl_early_projection<256, 64, 5, 7, 1, 1, 1> [o] 8.83; _boundary1 [glue] 9.55; nvjet_sm90_tss_80x128_64x8_4x2_h_bz_TNN [dense_group] 32.91; _route [glue] 5.83; okc::moe_fused<1> [moe] 184.13; nvjet_sm90_tst_128x128_64x6_1x1_v_bz_coopA_NNN [unpooler] 25.39; _boundary2 [glue] 8.38 |
| np2d | 485.04 | nvjet_sm90_tst_72x64_64x12_1x1_v_bz_TNN [qkv] 18.11; attn_kernel<8, 1, 0> [attn] 187.10; rl_early_projection<256, 64, 5, 7, 1, 1, 1> [o] 8.83; _boundary1 [glue] 9.65; nvjet_sm90_tss_80x128_64x8_4x2_h_bz_TNN [dense_group] 33.07; _route [glue] 5.89; okc::moe_fused<1> [moe] 184.30; nvjet_sm90_tst_128x128_64x6_1x1_v_bz_coopA_NNN [unpooler] 25.74; _boundary2 [glue] 8.42 |
| np2f | 485.09 | nvjet_sm90_tst_72x64_64x12_1x1_v_bz_TNN [qkv] 18.11; attn_kernel<8, 1, 0> [attn] 187.70; rl_early_projection<256, 64, 5, 7, 1, 1, 1> [o] 8.82; _boundary1 [glue] 9.59; nvjet_sm90_tss_80x128_64x8_4x2_h_bz_TNN [dense_group] 33.06; _route [glue] 5.89; okc::moe_fused<1> [moe] 183.90; nvjet_sm90_tst_128x128_64x6_1x1_v_bz_coopA_NNN [unpooler] 25.58; _boundary2 [glue] 8.42 |
| np2cb | 484.08 | nvjet_sm90_tst_72x64_64x12_1x1_v_bz_TNN [qkv] 18.14; attn_kernel<8, 1, 0> [attn] 187.30; rl_early_projection<256, 64, 5, 7, 1, 1, 1> [o] 8.64; _boundary1 [glue] 9.54; nvjet_sm90_tss_80x128_64x8_4x2_h_bz_TNN [dense_group] 32.77; _route [glue] 5.82; okc::moe_fused<1> [moe] 184.64; nvjet_sm90_tst_128x128_64x6_1x1_v_bz_coopA_NNN [unpooler] 25.25; _boundary2 [glue] 8.35 |
