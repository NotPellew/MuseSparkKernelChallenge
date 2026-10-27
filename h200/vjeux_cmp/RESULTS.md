# H200 comparison — our rows vs team vjeux (okc-2026 @ 3fa2f6b)

Generated from `h200/vjeux_cmp/results/*.json`. Hardware in the first run: NVIDIA GeForce RTX 5070 Ti (70 SMs, torch 2.14.1+cu130). Timing: CUDA-graph replay, 256 MB read flush + 300 µs gate before every replay, event median of ≥ 40 replays, net of replay overhead. Ratio = ours / vjeux (> 1: vjeux is faster).

## Headline

| problem | our file | prepare s | geomean µs | ratio vs vjeux | judge-shaped ratio | kernels/call (ours → vjeux) |
|---|---|---|---|---|---|---|
| decode | `cand_o11a_cz_frozen.py` | 2.47 | 425.1152 | **—** | — | 13 → — |
| moe | `cand_r19_fc.py` | 32.44 | 429.0779 | **—** | — | 3 → — |
| moe | `cand_r20_fc.py` | 2.98 | 429.2974 | **—** | — | 3 → — |
| attention | `cand_r12_frozen_d.py` | 0.0 | 18.5008 | **—** | — | 1 → — |
| prefill | `cand_r10_f5.py` | 30.34 | 76172.208 | **—** | — | — |
| bf16 | `cand_r12_a.py` | 1.04 | 99.555 | **—** | — | 1 → — |

`judge-shaped ratio`: per load the weight-weighted sums, then the geomean over loads — the same shape as the board's speedup, but ours-vs-vjeux instead of ours-vs-SGLang.

## decode — muse_decode_layer

| role | status | import s | prepare s | geomean µs | ratio | w-ratio |
|---|---|---|---|---|---|---|
| ours-o11a | ok | 0.04 | 2.47 | 425.1152 | — | — |

`traced GPU µs` = sum of kernel durations of one graph replay under CUPTI (inflated a few % to ~25% vs the event-timed number); `top share` = biggest kernel's share of that.

| role | shape | kernels/call | distinct | traced GPU µs | timed µs | top share | biggest kernel |
|---|---|---|---|---|---|---|---|
| ours-o11a | batch=1 ctx=80000 dist=soft layer=sliding... | 13 | 11 | 342.85 | 256.05 | 45.9% | `void lsk::lsk_kernel<1, 1, 2, false, 2>(uint4 con...` 157.25 |
| ours-o11a | batch=16 ctx=80000 dist=soft layer=slidin... | 13 | 12 | 648.31 | 536.58 | 28.7% | `void moe::moe_gemm<8, 4, 2, 1, 67110913, true, 2,...` 185.86 |
| ours-o11a | batch=32 ctx=80000 dist=soft layer=slidin... | 13 | 12 | 688.68 | 559.20 | 25.3% | `void moe::moe_gemm<8, 2, 2, 2, 67110913, true, 2,...` 174.40 |

Top kernels at shape `batch=16 ctx=80000 dist=soft layer=sliding load=decode 16 page=1 sp...`:

| # | ours-o11a (µs ×calls) |
|---|---|
| 1 | `void moe::moe_gemm<8, 4, 2, 1, 67110913, tr...` 185.86 ×1 |
| 2 | `void lsk::lsk_kernel<2, 2, 2, false, 2>(uin...` 146.40 ×2 |
| 3 | `void moe::moe_gemm<8, 2, 2, 1, 67127809, fa...` 104.16 ×1 |
| 4 | `void lsk::lsk_kernel<2, 2, 2, false, 2, tru...` 65.38 ×1 |
| 5 | `void sl::sl_kernel<false, 8>(sl::Params)` 34.15 ×1 |
| 6 | `void bnd::attn_bnd<8192>(__nv_bfloat16 cons...` 24.23 ×1 |

## moe — muse_moe_w4a16

| role | status | import s | prepare s | geomean µs | ratio | w-ratio |
|---|---|---|---|---|---|---|
| ours-r19 | ok | 0.01 | 32.44 | 429.0779 | — | — |
| ours-r20 | ok | 0.01 | 2.98 | 429.2974 | — | — |
| vjeux | sm_90a_only | 18.3 | — | — | — | — |

- **vjeux** `sm_90a_only`: /usr/local/cuda-13.4/bin/nvcc -MD -MF cuda.cuda.o.d -DTORCH_EXTENSION_NAME=okc_moe_w4a16_v216x_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_dq71_sm120 -DTORCH_API_INCLUDE_EXTENSION_H -isy...

`traced GPU µs` = sum of kernel durations of one graph replay under CUPTI (inflated a few % to ~25% vs the event-timed number); `top share` = biggest kernel's share of that.

| role | shape | kernels/call | distinct | traced GPU µs | timed µs | top share | biggest kernel |
|---|---|---|---|---|---|---|---|
| ours-r19 | bs=1 load=decode 1 sharding=ep8 | 3 | 3 | 88.77 | 73.94 | 57.0% | `void moe::moe_gemm<8, 8, 2, 1, 2049, true, 2, fal...` 50.62 |
| ours-r19 | bs=32 load=decode 32 sharding=ep8 | 3 | 3 | 708.01 | 643.07 | 64.2% | `void moe::moe_gemm<8, 2, 2, 2, 67110913, true, 2,...` 454.79 |
| ours-r19 | bs=256 load=verify 32 sharding=ep8 | 3 | 3 | 1844.57 | 1661.47 | 59.6% | `void moe::moe_gemm<8, 4, 1, 1, 1, true, 3, false,...` 1099.36 |
| ours-r20 | bs=1 load=decode 1 sharding=ep8 | 3 | 3 | 87.97 | 73.73 | 58.4% | `void moe::moe_gemm<8, 8, 2, 1, 2049, true, 2, fal...` 51.36 |
| ours-r20 | bs=32 load=decode 32 sharding=ep8 | 3 | 3 | 704.51 | 644.10 | 63.8% | `void moe::moe_gemm<8, 2, 2, 2, 67110913, true, 2,...` 449.15 |
| ours-r20 | bs=256 load=verify 32 sharding=ep8 | 3 | 3 | 1841.20 | 1666.06 | 59.6% | `void moe::moe_gemm<8, 4, 1, 1, 1, true, 3, false,...` 1096.65 |

Top kernels at shape `bs=32 load=decode 32 sharding=ep8`:

| # | ours-r19 (µs ×calls) | ours-r20 (µs ×calls) |
|---|---|---|
| 1 | `void moe::moe_gemm<8, 2, 2, 2, 67110913, tr...` 454.79 ×1 | `void moe::moe_gemm<8, 2, 2, 2, 67110913, tr...` 449.15 ×1 |
| 2 | `void moe::moe_gemm<8, 2, 2, 2, 67127809, fa...` 228.23 ×1 | `void moe::moe_gemm<8, 2, 2, 2, 67127809, fa...` 227.30 ×1 |
| 3 | `void moe::moe_combine<true>(int const*, flo...` 24.99 ×1 | `void moe::moe_combine<true>(int const*, flo...` 28.06 ×1 |
| 4 |  |  |
| 5 |  |  |
| 6 |  |  |

## attention — muse_attention_decode

| role | status | import s | prepare s | geomean µs | ratio | w-ratio |
|---|---|---|---|---|---|---|
| ours-r12d | ok | 0.68 | 0.0 | 18.5008 | — | — |
| vjeux | sm_90a_only | 0.0 | 0.0 | None | — | — |

- **vjeux** `sm_90a_only`: 

`traced GPU µs` = sum of kernel durations of one graph replay under CUPTI (inflated a few % to ~25% vs the event-timed number); `top share` = biggest kernel's share of that.

| role | shape | kernels/call | distinct | traced GPU µs | timed µs | top share | biggest kernel |
|---|---|---|---|---|---|---|---|
| ours-r12d | batch=1 ctx=80000 dist=soft heads=tp8 lay... | 1 | 1 | 13.25 | 6.42 | 100.0% | `void sl::sl_kernel<false, 8, 0, false, false, tru...` 13.25 |
| ours-r12d | batch=16 ctx=80000 dist=soft heads=tp8 la... | 1 | 1 | 24.16 | 20.48 | 100.0% | `void sl::sl_kernel<false, 8, 0, false, true, fals...` 24.16 |
| ours-r12d | batch=32 ctx=80000 dist=soft heads=tp8 la... | 1 | 1 | 53.79 | 48.19 | 100.0% | `void sl::sl_kernel<false, 8, 0, true, true, false...` 53.79 |

Top kernels at shape `batch=16 ctx=80000 dist=soft heads=tp8 layer=sliding load=decode 16...`:

| # | ours-r12d (µs ×calls) |
|---|---|
| 1 | `void sl::sl_kernel<false, 8, 0, false, true...` 24.16 ×1 |
| 2 |  |
| 3 |  |
| 4 |  |
| 5 |  |
| 6 |  |

## prefill — muse_prefill_layer

| role | status | import s | prepare s | geomean µs | ratio | w-ratio |
|---|---|---|---|---|---|---|
| ours-r10f5 | check_failed | 0.02 | 30.34 | 76172.208 | — | — |

- **ours-r10f5** `check_failed`: 

`traced GPU µs` = sum of kernel durations of one graph replay under CUPTI (inflated a few % to ~25% vs the event-timed number); `top share` = biggest kernel's share of that.

| role | shape | kernels/call | distinct | traced GPU µs | timed µs | top share | biggest kernel |
|---|---|---|---|---|---|---|---|

## bf16 — muse_bf16_proj

| role | status | import s | prepare s | geomean µs | ratio | w-ratio |
|---|---|---|---|---|---|---|
| ours-r12a | ok | 0.02 | 1.04 | 99.555 | — | — |
| vjeux | failed | 6.97 | — | — | — | — |

- **vjeux** `failed`:     const int rg = rb * RG + warp % R

`traced GPU µs` = sum of kernel durations of one graph replay under CUPTI (inflated a few % to ~25% vs the event-timed number); `top share` = biggest kernel's share of that.

| role | shape | kernels/call | distinct | traced GPU µs | timed µs | top share | biggest kernel |
|---|---|---|---|---|---|---|---|
| ours-r12a | layer=qkv_gate load=decode 1 m=1 | 1 | 1 | 61.06 | 53.25 | 100.0% | `_skinny_kernel` 61.06 |
| ours-r12a | layer=pooler load=verify 16 m=128 | 1 | 1 | 99.94 | 96.26 | 100.0% | `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s1...` 99.94 |
| ours-r12a | layer=unpooler load=verify 32 m=256 | 1 | 1 | 196.92 | 192.51 | 100.0% | `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s1...` 196.92 |

Top kernels at shape `layer=pooler load=verify 16 m=128`:

| # | ours-r12a (µs ×calls) |
|---|---|
| 1 | `void cutlass::Kernel2<cutlass_80_tensorop_b...` 99.94 ×1 |
| 2 |  |
| 3 |  |
| 4 |  |
| 5 |  |
| 6 |  |

---
Per-problem detail: [`results/decode.md`](results/decode.md), [`results/moe.md`](results/moe.md), [`results/attention.md`](results/attention.md), [`results/prefill.md`](results/prefill.md), [`results/bf16.md`](results/bf16.md).
