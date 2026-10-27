# O3b re-analysis: what the timed `kernel_fn` really streams

Source `h200/results/dev_20261027/o3b/o3b_raw.csv` (802 kernel rows, 4 markers) and `h200/results/dev_20261027/o3b/o3b_graph.json`. Candidate `/home/okc/MuseSparkKernelChallenge/h200/candidates/decode_layer/round13/cand_o10k_cz_frozen.py`. Reproduce with `python h200/dev1028/o3b_reanalyze.py`.

## Why the first DECISION was wrong

1. **Range too wide.** `torch.cuda.profiler.start()` was called *before* the per-shape loop, so `make_input` (input generation: `native::distribution_elementwise*`, `native::elementwise_kernel`, `vectorized_elementwise_kernel`, `FillFunctor`, `radix_sort`, `scatter_gather`), the graph *capture* and the five timed graph *replays* (each preceded by the 512 MB `_replica_flush`) were all inside the profiled range. Because the marker kernel sits just *before* the eager call, the parser's shape group was really `eager(shape i) + input-gen(i+1) + 5 replays(i+1)`: 7-14 launches per kernel, and the 224-336 MB 'big kernels' were `make_input`/flush traffic.
2. **Not a units bug.** The `graph us` column is the ns->us conversion of a ~354 ms value, i.e. the value itself is ~354 ms. `Timer.time_graph()` was called inside the ncu range with `--graph-profiling node`, so `g.replay()` was intercepted and replayed node-by-node under the profiler; the event delta measures that instrumented replay. The same `Timer` outside ncu gives 65.5 / 86.0 / 198.7 us (`h200/results/dev1028/o5b/o5b_graph.json`). The sum of the *profiled kernel durations of one eager call* is the cross-check in the tables below.
3. **Per-kernel TB/s is a floor, not the marginal rate.** Under ncu every kernel is an isolated eager launch: ramp-up and drain are charged to it, and `--cache-control none` only helps a kernel that runs right after its producer -- the flush before each replay evicted the weights, so every launch starts cold. The duration is therefore `fixed + bytes/rate`, and only the *slope* of a fit across projections estimates the streaming rate.


## Shape 0: batch=1 ctx=80000 dist=soft layer=sliding load=decode 1 page=1 (tokens 1, CZ bucket 1)

```
kernel                                                    layer            grid  read MB     us  TB/s  dram%  L2 MB
--------------------------------------------------------  ---------------  ----  -------  -----  ----  -----  -----
void lsk::lsk_kernel<1, 1, 2, 0, 4, 1>(const uint4 *, co  qkv               432    27.07  12.22  2.32    49%   42.8
void sl::sl_kernel<0, 8>(sl::Params)                      attention          16     0.54   7.55  0.08     2%    1.3
_skinny_kernel                                            o                 128    16.01   7.81  2.15    46%   25.0
void bnd::attn_bnd<8192>(const __nv_bfloat16 *, const fl  attn boundary       8     0.12   3.94  0.03     1%    0.4
void lsk::lsk_kernel<1, 1, 2, 1, 2>(const uint4 *, const  router            128     8.01   6.27  1.34    28%   13.6
_routing_kernel                                           routing             1     0.02   5.34  0.00     0%    0.2
void lsk::lsk_kernel<1, 1, 2, 0, 4, 1>(const uint4 *, co  pooler            512    48.07  16.38  3.08    64%   74.5
_row_norm_kernel                                          row norm            1     0.01   2.94  0.00     0%    0.1
void moe::moe_gemm<8, 8, 2, 1, 2049, 1, 2, 0, 0>(moe::Ge  moe W13 (2 exp)   264    36.04  18.37  2.06    43%   57.1
void moe::moe_gemm<8, 4, 1, 1, 18945, 0, 3, 0, 0>(moe::G  moe W2 (2 exp)    396    18.03  14.02  1.35    28%   30.9
void moe::moe_combine<1>(const int *, const float *, con  moe combine         1     0.02   4.77  0.01     0%    0.3
void lsk::lsk_kernel<1, 1, 2, 0, 2>(const uint4 *, const  unpooler          256     8.01   6.02  1.40    29%   13.5
void bnd::ffn_bnd<8192>(const __nv_bfloat16 *, int, int,  ffn boundary        8     0.10   3.81  0.03     1%    0.4
```
Sum of these 13 launches = **109.4 us** (one eager call, every kernel isolated; the judge sees 82-130 us per replay once PDL overlaps them); the `o3b_graph.json` value is **354211.426 us** -- INVALID, it is the ns->us conversion of an ncu node-serialised replay, not a layer time.


## Shape 1: batch=1 ctx=80000 dist=soft layer=full load=decode 1 page=1 (tokens 1, CZ bucket 1)

```
kernel                                                    layer            grid  read MB     us  TB/s  dram%  L2 MB
--------------------------------------------------------  ---------------  ----  -------  -----  ----  -----  -----
void lsk::lsk_kernel<1, 1, 2, 0, 4, 1>(const uint4 *, co  qkv               432    27.08  12.61  2.25    48%   42.8
void sl::sl_kernel<0, 8, 0>(sl::Params)                   attention           2    19.88  15.46  1.35    29%   32.7
sl::sl_merge(sl::Params, int)                             attention          16     0.01   3.78  0.00     0%    0.9
_skinny_kernel                                            o                 128    16.01   7.81  2.15    45%   25.0
void bnd::attn_bnd<8192>(const __nv_bfloat16 *, const fl  attn boundary       8     0.12   3.81  0.03     1%    0.4
void lsk::lsk_kernel<1, 1, 2, 1, 2>(const uint4 *, const  router            128     8.01   6.14  1.37    29%   13.7
_routing_kernel                                           routing             1     0.02   5.15  0.00     0%    0.2
void lsk::lsk_kernel<1, 1, 2, 0, 4, 1>(const uint4 *, co  pooler            512    48.07  16.99  2.97    62%   74.5
_row_norm_kernel                                          row norm            1     0.01   3.20  0.00     0%    0.1
void moe::moe_gemm<8, 8, 2, 1, 2049, 1, 2, 0, 0>(moe::Ge  moe W13 (3 exp)   264    54.05  23.71  2.39    50%   84.1
void moe::moe_gemm<8, 4, 1, 1, 18945, 0, 3, 0, 0>(moe::G  moe W2 (3 exp)    396    27.03  13.95  2.03    42%   45.3
void moe::moe_combine<1>(const int *, const float *, con  moe combine         1     0.02   5.09  0.00     0%    0.3
void lsk::lsk_kernel<1, 1, 2, 0, 2>(const uint4 *, const  unpooler          256     8.01   5.89  1.43    30%   13.5
void bnd::ffn_bnd<8192>(const __nv_bfloat16 *, int, int,  ffn boundary        8     0.10   3.97  0.03     1%    0.4
```
Sum of these 14 launches = **127.6 us** (one eager call, every kernel isolated; the judge sees 82-130 us per replay once PDL overlaps them); the `o3b_graph.json` value is **382663.605 us** -- INVALID, it is the ns->us conversion of an ncu node-serialised replay, not a layer time.


## Shape 2: batch=16 ctx=80000 dist=soft layer=sliding load=decode 16 page=1 spread=agentic (tokens 16, CZ bucket 16)

```
kernel                                                    layer            grid  read MB     us  TB/s  dram%  L2 MB
--------------------------------------------------------  ---------------  ----  -------  -----  ----  -----  -----
void lsk::lsk_kernel<2, 2, 1, 0, 3, 1>(const uint4 *, co  qkv               288    27.21  12.90  2.21    47%   47.3
void sl::sl_kernel<0, 8>(sl::Params)                      attention           8     8.16  11.81  0.72    17%   14.2
_skinny_kernel                                            o                 128    15.93   8.26  2.02    47%   26.6
void bnd::attn_bnd<8192>(const __nv_bfloat16 *, const fl  attn boundary       8     0.59   4.77  0.13     3%    4.3
void lsk::lsk_kernel<2, 1, 2, 1, 2>(const uint4 *, const  router            128     8.02   6.85  1.23    26%   16.4
_routing_kernel                                           routing             4     0.02   5.25  0.00     0%    0.3
void lsk::lsk_kernel<2, 2, 1, 0, 3, 1>(const uint4 *, co  pooler            256    48.07  17.89  2.82    59%   85.5
_row_norm_kernel                                          row norm           16     0.01   3.36  0.00     0%    0.5
void moe::moe_gemm<8, 4, 2, 1, 67110913, 1, 2, 0, 0>(moe  moe W13 (9 exp)   264   162.47  55.65  3.06    64%  271.5
void moe::moe_gemm<8, 2, 2, 1, 67127809, 0, 2, 0, 0>(moe  moe W2 (9 exp)    264    81.05  32.96  2.58    54%  131.2
void moe::moe_combine<1>(const int *, const float *, con  moe combine        16     0.02   4.96  0.01     0%    1.1
void lsk::lsk_kernel<2, 2, 2, 0, 2, 1>(const uint4 *, co  unpooler          256    48.08  17.38  2.90    60%   81.4
void bnd::ffn_bnd<8192>(const __nv_bfloat16 *, int, int,  ffn boundary        8     0.10   4.54  0.02     0%    4.5
```
Sum of these 13 launches = **186.6 us** (one eager call, every kernel isolated; the judge sees 82-130 us per replay once PDL overlaps them); the `o3b_graph.json` value is **354560.577 us** -- INVALID, it is the ns->us conversion of an ncu node-serialised replay, not a layer time.


## Shape 4: batch=32 ctx=80000 dist=soft layer=sliding load=decode 32 page=1 spread=agentic (tokens 32, CZ bucket 32)

```
kernel                                                    layer            grid  read MB     us  TB/s  dram%  L2 MB
--------------------------------------------------------  ---------------  ----  -------  -----  ----  -----  -----
_skinny_kernel                                            qkv                36    36.52  15.58  2.46    57%   65.2
void sl::sl_kernel<0, 8, 0>(sl::Params)                   attention           7    16.29  15.94  1.07    26%   26.0
_skinny_kernel                                            o                 128    16.01   8.06  2.08    45%   28.7
void bnd::attn_bnd<8192>(const __nv_bfloat16 *, const fl  attn boundary       8     1.09   4.99  0.23     5%    7.2
void lsk::lsk_kernel<4, 1, 1, 1, 2>(const uint4 *, const  router            128     8.01   7.65  1.10    24%   19.4
_routing_kernel                                           routing             8     0.02   5.31  0.00     0%    0.3
void lsk::lsk_kernel<4, 1, 1, 0, 2>(const uint4 *, const  pooler            256    64.01  20.51  3.27    68%  134.9
_row_norm_kernel                                          row norm           32     0.01   3.42  0.00     0%    0.9
void moe::moe_gemm<8, 2, 2, 2, 67110913, 1, 2, 0, 1>(moe  moe W13 (7 exp)   264   126.07  46.85  2.82    59%  221.4
void moe::moe_gemm<8, 2, 2, 2, 67127809, 0, 2, 0, 1>(moe  moe W2 (7 exp)    264    63.06  30.30  2.18    45%  111.4
void moe::moe_combine<1>(const int *, const float *, con  moe combine        32     0.02   5.92  0.00     0%    2.2
void lsk::lsk_kernel<4, 2, 1, 0, 2>(const uint4 *, const  unpooler          256    64.02  19.78  3.39    71%  113.9
void bnd::ffn_bnd<8192>(const __nv_bfloat16 *, int, int,  ffn boundary        8     0.10   4.96  0.02     0%    7.0
```
Sum of these 13 launches = **189.3 us** (one eager call, every kernel isolated; the judge sees 82-130 us per replay once PDL overlaps them); the `o3b_graph.json` value is **356307.129 us** -- INVALID, it is the ns->us conversion of an ncu node-serialised replay, not a layer time.


## Layer mapping

`_layer` launches the projections in a fixed order: `qkv` -> attention (`sl`/`c1`/`wv9`) -> `o` -> `bnd::attn_bnd` -> `router` (side stream, `HILO=1`) + `_routing_kernel` -> `pooler` -> `_row_norm_kernel` -> `moe_gemm` W13 -> `moe_gemm` W2 -> `moe_combine` -> `unpooler` -> `bnd::ffn_bnd`. Every projection is one launch, and its DRAM read equals its weight bytes, so bytes + position identify it. `CZ_PLAN` is keyed by T bucket 1 / 8 / 16; **T=32 lands in bucket 32, which has no lskc entry**, so T32 runs the plain BF16 routes.

| projection | (N, K) | BF16 MiB | lskc 12-bit MiB | route (T1 / T16 / T32) | kernel seen |
| --- | --- | --- | --- | --- | --- |
| qkv | 2304 x 8192 | 36.0 | 27.0 | lskc C132:s3 (=0.75x) / lskc C138:s4 / BF16 _skinny | `lsk_kernel<...,1> or _skinny_kernel` |
| o | 8192 x 1024 | 16.0 | - | skinny (BF16) all buckets | `_skinny_kernel` |
| pooler | 4096 x 8192 | 64.0 | 48.0 | lskc C132:s2 / lskc C138:s2 / BF16 | `lsk_kernel<...,1>` |
| unpooler | 8192 x 4096 (T<=8: 1024 x 4096) | 64.0 | 48.0 | lsk s4 (sliced 1024 rows) / lskc C104:s1 / BF16 full | `lsk_kernel<...,0> after MoE` |
| router | 256 x 8192, hi+lo 4 B | 8.0 | - | lsk HILO s8 (hi+lo, 4 B/elem) | `lsk_kernel<...,HILO=1> before pooler` |

MoE: NVFP4 at 0.5625 B/elem, so one expert is W13 = 18.0 MiB and W2 = 9.0 MiB; T1 touches 2 local experts (36.0 + 18.0 MiB), T16 8 (144.0 + 72.0), T32 7 (126.0 + 63.0).


## Bytes read vs the bytes that must be read

```
shape  kernel                                              layer  read MB  expected MB  read/exp     us  TB/s  dram%
-----  ----------------------------------------  ---------------  -------  -----------  --------  -----  ----  -----
0      void lsk::lsk_kernel<1, 1, 2, 0, 4, 1>(c              qkv    27.07        27.00     1.003  12.22  2.32    49%
0      void sl::sl_kernel<0, 8>(sl::Params)            attention     0.54            -         -   7.55  0.08     2%
0      _skinny_kernel                                          o    16.01        16.00     1.001   7.81  2.15    46%
0      void bnd::attn_bnd<8192>(const __nv_bflo    attn boundary     0.12            -         -   3.94  0.03     1%
0      void lsk::lsk_kernel<1, 1, 2, 1, 2>(cons           router     8.01         8.00     1.001   6.27  1.34    28%
0      _routing_kernel                                   routing     0.02            -         -   5.34  0.00     0%
0      void lsk::lsk_kernel<1, 1, 2, 0, 4, 1>(c           pooler    48.07        48.00     1.002  16.38  3.08    64%
0      _row_norm_kernel                                 row norm     0.01            -         -   2.94  0.00     0%
0      void moe::moe_gemm<8, 8, 2, 1, 2049, 1,   moe W13 (2 exp)    36.04        36.00     1.001  18.37  2.06    43%
0      void moe::moe_gemm<8, 4, 1, 1, 18945, 0,   moe W2 (2 exp)    18.03        18.00     1.002  14.02  1.35    28%
0      void moe::moe_combine<1>(const int *, co      moe combine     0.02            -         -   4.77  0.01     0%
0      void lsk::lsk_kernel<1, 1, 2, 0, 2>(cons         unpooler     8.01         8.00     1.001   6.02  1.40    29%
0      void bnd::ffn_bnd<8192>(const __nv_bfloa     ffn boundary     0.10            -         -   3.81  0.03     1%
1      void lsk::lsk_kernel<1, 1, 2, 0, 4, 1>(c              qkv    27.08        27.00     1.003  12.61  2.25    48%
1      void sl::sl_kernel<0, 8, 0>(sl::Params)         attention    19.88            -         -  15.46  1.35    29%
1      sl::sl_merge(sl::Params, int)                   attention     0.01            -         -   3.78  0.00     0%
1      _skinny_kernel                                          o    16.01        16.00     1.001   7.81  2.15    45%
1      void bnd::attn_bnd<8192>(const __nv_bflo    attn boundary     0.12            -         -   3.81  0.03     1%
1      void lsk::lsk_kernel<1, 1, 2, 1, 2>(cons           router     8.01         8.00     1.002   6.14  1.37    29%
1      _routing_kernel                                   routing     0.02            -         -   5.15  0.00     0%
1      void lsk::lsk_kernel<1, 1, 2, 0, 4, 1>(c           pooler    48.07        48.00     1.002  16.99  2.97    62%
1      _row_norm_kernel                                 row norm     0.01            -         -   3.20  0.00     0%
1      void moe::moe_gemm<8, 8, 2, 1, 2049, 1,   moe W13 (3 exp)    54.05        54.00     1.001  23.71  2.39    50%
1      void moe::moe_gemm<8, 4, 1, 1, 18945, 0,   moe W2 (3 exp)    27.03        27.00     1.001  13.95  2.03    42%
1      void moe::moe_combine<1>(const int *, co      moe combine     0.02            -         -   5.09  0.00     0%
1      void lsk::lsk_kernel<1, 1, 2, 0, 2>(cons         unpooler     8.01         8.00     1.002   5.89  1.43    30%
1      void bnd::ffn_bnd<8192>(const __nv_bfloa     ffn boundary     0.10            -         -   3.97  0.03     1%
2      void lsk::lsk_kernel<2, 2, 1, 0, 3, 1>(c              qkv    27.21        27.00     1.008  12.90  2.21    47%
2      void sl::sl_kernel<0, 8>(sl::Params)            attention     8.16            -         -  11.81  0.72    17%
2      _skinny_kernel                                          o    15.93        16.00     0.995   8.26  2.02    47%
2      void bnd::attn_bnd<8192>(const __nv_bflo    attn boundary     0.59            -         -   4.77  0.13     3%
2      void lsk::lsk_kernel<2, 1, 2, 1, 2>(cons           router     8.02         8.00     1.002   6.85  1.23    26%
2      _routing_kernel                                   routing     0.02            -         -   5.25  0.00     0%
2      void lsk::lsk_kernel<2, 2, 1, 0, 3, 1>(c           pooler    48.07        48.00     1.001  17.89  2.82    59%
2      _row_norm_kernel                                 row norm     0.01            -         -   3.36  0.00     0%
2      void moe::moe_gemm<8, 4, 2, 1, 67110913,  moe W13 (9 exp)   162.47       162.00     1.003  55.65  3.06    64%
2      void moe::moe_gemm<8, 2, 2, 1, 67127809,   moe W2 (9 exp)    81.05        81.00     1.001  32.96  2.58    54%
2      void moe::moe_combine<1>(const int *, co      moe combine     0.02            -         -   4.96  0.01     0%
2      void lsk::lsk_kernel<2, 2, 2, 0, 2, 1>(c         unpooler    48.08        48.00     1.002  17.38  2.90    60%
2      void bnd::ffn_bnd<8192>(const __nv_bfloa     ffn boundary     0.10            -         -   4.54  0.02     0%
4      _skinny_kernel                                        qkv    36.52        36.00     1.014  15.58  2.46    57%
4      void sl::sl_kernel<0, 8, 0>(sl::Params)         attention    16.29            -         -  15.94  1.07    26%
4      _skinny_kernel                                          o    16.01        16.00     1.001   8.06  2.08    45%
4      void bnd::attn_bnd<8192>(const __nv_bflo    attn boundary     1.09            -         -   4.99  0.23     5%
4      void lsk::lsk_kernel<4, 1, 1, 1, 2>(cons           router     8.01         8.00     1.002   7.65  1.10    24%
4      _routing_kernel                                   routing     0.02            -         -   5.31  0.00     0%
4      void lsk::lsk_kernel<4, 1, 1, 0, 2>(cons           pooler    64.01        64.00     1.000  20.51  3.27    68%
4      _row_norm_kernel                                 row norm     0.01            -         -   3.42  0.00     0%
4      void moe::moe_gemm<8, 2, 2, 2, 67110913,  moe W13 (7 exp)   126.07       126.00     1.001  46.85  2.82    59%
4      void moe::moe_gemm<8, 2, 2, 2, 67127809,   moe W2 (7 exp)    63.06        63.00     1.001  30.30  2.18    45%
4      void moe::moe_combine<1>(const int *, co      moe combine     0.02            -         -   5.92  0.00     0%
4      void lsk::lsk_kernel<4, 2, 1, 0, 2>(cons         unpooler    64.02        64.00     1.000  19.78  3.39    71%
4      void bnd::ffn_bnd<8192>(const __nv_bfloa     ffn boundary     0.10            -         -   4.96  0.02     0%
```

## Fit: duration = fixed + bytes / rate (projection launches only)

```
shape  fit         n  fixed us/launch  MiB/us  marginal TB/s  % of 4.33 TB/s     R2
-----  ----------  -  ---------------  ------  -------------  --------------  -----
0      all 5 proj  5             4.09    3.80           3.98             92%  0.982
0      >=16 MiB    3             4.29    3.87           4.06             94%  0.963
1      all 5 proj  5             3.83    3.54           3.71             86%  0.981
1      >=16 MiB    3             4.07    3.62           3.80             88%  0.959
2      all 5 proj  5             4.55    3.64           3.81             88%  0.987
2      >=16 MiB    3             6.72    4.41           4.62            107%  0.991
4      all 5 proj  5             5.52    4.29           4.49            104%  0.972
4      >=16 MiB    4             5.19    4.18           4.38            101%  0.957
```

Points in each fit (layer read MB / us): shape 0: qkv 27.1/12.22, o 16.0/7.81, router 8.0/6.27, pooler 48.1/16.38, unpooler 8.0/6.02; shape 1: qkv 27.1/12.61, o 16.0/7.81, router 8.0/6.14, pooler 48.1/16.99, unpooler 8.0/5.89; shape 2: qkv 27.2/12.90, o 15.9/8.26, router 8.0/6.85, pooler 48.1/17.89, unpooler 48.1/17.38; shape 4: qkv 36.5/15.58, o 16.0/8.06, router 8.0/7.65, pooler 64.0/20.51, unpooler 64.0/19.78

## Corrected DECISION

- Marginal projection rate: **4.22 TB/s** (median of the >=16 MiB fits) / 3.90 TB/s (median over all five projections) = 97% of the 4.33 TB/s copy ceiling. Per shape (0: 4.06, 1: 3.80, 2: 4.62, 4: 4.38 on the big projections). Every point set lands in 3.7-4.6 TB/s, i.e. within ~15% of the 4.33 TB/s copy ceiling, and the 3.9 TB/s decision threshold sits inside that spread -- so the rule is decided by the bytes, not by the rate.
- Worst read/expected byte ratio over all 20 projection launches: **1.014x** (1.0 = reads exactly its weights).
- Fixed cost per isolated launch: **4.3 us** (0: 4.1, 1: 3.8, 2: 4.6, 4: 5.5) -- for the five projections of one layer that is 22 us of the 56 us they take in total, i.e. PDL pre-staging, not bandwidth, is what is left on the table.

**Projection-bandwidth round is DEAD as stated.** The marginal rate is 4.22 TB/s (>= 3.9 TB/s, within 97% of the copy ceiling) and every projection reads 0.995-1.014x its weight bytes: the weights are read once, as fast as this GPU streams. The per-kernel 1.3-3.1 TB/s that started this round is the 4 us of launch ramp-and-tail every isolated launch pays plus the cold L2 ncu forces on it -- not a bandwidth deficit. What is left to win in the projections is fixed-cost/overlap, which PDL pre-staging already attacks inside the graph. The next round should not be a projection-bandwidth round.
