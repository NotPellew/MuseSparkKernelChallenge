# O3 re-analysis: inter-kernel gaps of the timed graph replay only

Source `h200/results/dev_20261027/o3/o3_cuda_gpu_trace.csv` (3489 kernel rows, 12 markers, 60 flush rows), `h200/results/dev_20261027/o3/o3_manifest.json`. Candidate `/home/okc/MuseSparkKernelChallenge/h200/candidates/decode_layer/round13/cand_o10k_cz_frozen.py`. Reproduce with `python h200/dev1028/o3_reanalyze.py`.

## Why the first DECISION was wrong

`o3_nsys_parse.py` cut a replay at the next `_replica_flush`, so the *last* chunk of every shape was `5th replay + next shape's make_input + graph capture + its warm-up eager calls`. The reported pair `at::native::vectorized_elementwise_kernel -> [CUDA memcpy Device-to-Host]` is entirely inside that tail: `vectorized_elementwise` is input generation and the D2H copy is the capture-time output copy. Neither kernel exists in the timed `kernel_fn`, so the 644.26 us 'gap' is not a launch gap between our kernels at all. The trace itself is fine; only the segmentation was wrong. Every table below keeps the maximal prefix of our own kernels of each replay and stops at the gate / the first input-gen kernel. One `native::` row does sit *inside* the graph of shapes 8-11 (a 1.12 us `FillFunctor<float>` from a torch op the candidate calls); it is kept on the timeline because dropping it would fabricate a gap.

Rows dropped per replay chunk (gate + the next shape's input-gen/capture tail): shape 0: 1,1,1,1,133; shape 1: 1,1,1,1,191; shape 2: 1,1,1,1,195; shape 3: 1,1,1,1,249; shape 4: 1,1,1,1,253; shape 5: 1,1,1,1,130; shape 6: 1,1,1,1,132; shape 7: 1,1,1,1,198; shape 8: 1,1,1,1,202; shape 9: 1,1,1,1,256; shape 10: 1,1,1,1,256; shape 11: 1,1,1,1,0

## Per shape (median over the 5 replays, all streams, our kernels only)

`span` = last our-kernel end - first start; `busy` = union of our kernel intervals; `idle` = span - busy; `ovl` = sum(durations) - busy (PDL pre-staging + the router stream). `judge us` is the event-timed replay from the manifest (includes graph-launch overhead).

```
i   shape                                   reps  nkern  span us  busy us  idle us  idle%  ovl us  ovl%  judge us  streams
--  --------------------------------------  ----  -----  -------  -------  -------  -----  ------  ----  --------  -------
0   batch=1 ctx=80000 dist=soft layer=slid     5     13    80.96    79.42     1.18     1%   34.91   44%      83.9        2
1   batch=1 ctx=80000 dist=soft layer=full     5     14    98.37    96.64     1.73     2%   37.09   38%     101.6        2
2   batch=16 ctx=80000 dist=soft layer=sli     5     13   158.94   157.50     1.41     1%   50.75   32%     162.0        2
3   batch=16 ctx=80000 dist=soft layer=ful     5     13   217.98   216.13     1.82     1%   41.66   19%     221.1        2
4   batch=32 ctx=80000 dist=soft layer=sli     5     13   158.40   156.93     1.54     1%   62.46   40%     161.4        2
5   batch=32 ctx=80000 dist=soft layer=ful     5     13   395.65   394.14     1.54     0%   67.07   17%     398.8        2
6   batch=1 ctx=80000 dist=soft layer=slid     5     14   128.38   126.88     1.63     1%   63.04   50%     131.4        2
7   batch=1 ctx=80000 dist=soft layer=full     5     15   150.72   149.25     1.31     1%   50.50   34%     153.7        2
8   batch=16 ctx=80000 dist=soft layer=sli     5     15   316.90   313.70     3.20     1%   84.58   27%     319.8        2
9   batch=16 ctx=80000 dist=soft layer=ful     5     17   370.94   368.29     2.72     1%   92.58   25%     374.0        2
10  batch=32 ctx=80000 dist=soft layer=sli     5     15   445.86   442.53     3.81     1%  120.64   27%     449.0        2
11  batch=32 ctx=80000 dist=soft layer=ful     5     15   626.82   623.81     3.01     0%   83.68   13%     629.9        2
```

## Largest inter-kernel gaps (median over replays, our kernels only)

```
i   prev -> next                                              gap us  of span  reps
--  --------------------------------------------------------  ------  -------  ----
0   bnd::attn_bnd -> lsk::lsk_kernel                            0.58       1%   5/5
0   sl::sl_kernel -> _skinny_kernel                             0.26       0%   5/5
0   lsk::lsk_kernel -> _row_norm_kernel                         0.22       0%   5/5
0   moe::moe_combine -> lsk::lsk_kernel                         0.16       0%   5/5
1   lsk::lsk_kernel -> sl::sl_kernel                            0.64       1%   5/5
1   bnd::attn_bnd -> lsk::lsk_kernel                            0.45       0%   5/5
1   lsk::lsk_kernel -> _row_norm_kernel                         0.19       0%   5/5
1   sl::sl_merge -> _skinny_kernel                              0.16       0%   5/5
1   moe::moe_combine -> lsk::lsk_kernel                         0.16       0%   5/5
2   bnd::attn_bnd -> lsk::lsk_kernel                            0.45       0%   5/5
2   moe::moe_combine -> lsk::lsk_kernel                         0.38       0%   5/5
2   lsk::lsk_kernel -> _row_norm_kernel                         0.22       0%   5/5
2   sl::sl_kernel -> _skinny_kernel                             0.19       0%   5/5
2   lsk::lsk_kernel -> bnd::ffn_bnd                             0.16       0%   5/5
3   lsk::lsk_kernel -> c1::dec_kernel                           0.54       0%   5/5
3   bnd::attn_bnd -> lsk::lsk_kernel                            0.45       0%   5/5
3   moe::moe_combine -> lsk::lsk_kernel                         0.45       0%   5/5
3   lsk::lsk_kernel -> _row_norm_kernel                         0.19       0%   5/5
3   lsk::lsk_kernel -> bnd::ffn_bnd                             0.13       0%   5/5
4   _skinny_kernel -> sl::sl_kernel                             0.61       0%   5/5
4   bnd::attn_bnd -> lsk::lsk_kernel                            0.45       0%   5/5
4   lsk::lsk_kernel -> _row_norm_kernel                         0.16       0%   5/5
4   sl::sl_kernel -> _skinny_kernel                             0.13       0%   5/5
4   moe::moe_combine -> lsk::lsk_kernel                         0.10       0%   5/5
5   _skinny_kernel -> c1::dec_kernel                            0.61       0%   5/5
5   bnd::attn_bnd -> lsk::lsk_kernel                            0.45       0%   5/5
5   lsk::lsk_kernel -> _row_norm_kernel                         0.16       0%   5/5
5   moe::moe_combine -> lsk::lsk_kernel                         0.13       0%   5/5
5   c1::dec_kernel -> _skinny_kernel                            0.06       0%   5/5
6   lsk::lsk_kernel -> wv8::wv_kernel                           0.58       0%   5/5
6   bnd::attn_bnd -> lsk::lsk_kernel                            0.45       0%   5/5
6   wv8::wv_merge -> _skinny_kernel                             0.16       0%   5/5
6   lsk::lsk_kernel -> _row_norm_kernel                         0.16       0%   5/5
6   moe::moe_combine -> lsk::lsk_kernel                         0.16       0%   5/5
7   bnd::attn_bnd -> lsk::lsk_kernel                            0.48       0%   5/5
7   _qkv_post_kernel -> wv9::wv9_kernel                         0.35       0%   5/5
7   lsk::lsk_kernel -> _row_norm_kernel                         0.19       0%   5/5
7   wv9::wv_merge -> _skinny_kernel                             0.16       0%   5/5
7   moe::moe_combine -> lsk::lsk_kernel                         0.16       0%   5/5
8   nvjet_sm90_tst_96x64_64x10_4x2_h_bz_splitK_TNN -> cublas    0.77       0%   5/5
8   cublasLt::splitKreduce_kernel -> sl::sl_kernel              0.45       0%   5/5
8   sl::sl_kernel -> nvjet_sm90_tst_128x64_64x8_1x2_h_bz_TNT    0.42       0%   5/5
8   _attn_boundary_kernel -> at::native::vectorized_elementw    0.42       0%   5/5
8   moe::moe_combine -> nvjet_sm90_tst_128x64_64x8_1x2_h_bz_    0.42       0%   5/5
9   moe::moe_combine -> nvjet_sm90_tst_128x64_64x8_1x2_h_bz_    0.61       0%   5/5
9   _attn_boundary_kernel -> at::native::vectorized_elementw    0.48       0%   5/5
9   _qkv_post_kernel -> wv9::wv9_kernel                         0.38       0%   5/5
9   _routing_kernel -> moe::moe_gemm                            0.38       0%   5/5
9   nvjet_sm90_tst_96x64_64x10_4x2_h_bz_splitK_TNN -> cublas    0.29       0%   5/5
10  nvjet_sm90_tst_96x64_64x10_2x4_h_bz_TNN -> _qkv_post_ker    0.74       0%   5/5
10  _qkv_post_kernel -> wv9::wv9_kernel                         0.70       0%   5/5
10  wv9t::merge_t -> nvjet_sm90_tst_128x128_64x6_2x1_v_bz_TN    0.45       0%   5/5
10  _routing_kernel -> moe::moe_gemm                            0.45       0%   5/5
10  moe::moe_combine -> nvjet_sm90_tst_128x128_64x6_2x1_v_bz    0.45       0%   5/5
11  nvjet_sm90_tst_96x64_64x10_2x4_h_bz_TNN -> _qkv_post_ker    0.67       0%   5/5
11  moe::moe_combine -> nvjet_sm90_tst_128x128_64x6_2x1_v_bz    0.51       0%   5/5
11  _skinny_kernel -> _routing_kernel                           0.45       0%   1/5
11  _qkv_post_kernel -> wv9::wv9_kernel                         0.42       0%   5/5
11  _attn_boundary_kernel -> at::native::vectorized_elementw    0.42       0%   5/5
```

## Gap ranking over all 12 shapes

```
prev -> next                                                  median us  max us   n
------------------------------------------------------------  ---------  ------  --
nvjet_sm90_tst_96x64_64x10_2x4_h_bz_TNN -> _qkv_post_kernel        0.74    0.83  10
lsk::lsk_kernel -> sl::sl_kernel                                   0.64    0.67   5
_skinny_kernel -> sl::sl_kernel                                    0.61    0.61   5
_skinny_kernel -> c1::dec_kernel                                   0.61    0.83   5
lsk::lsk_kernel -> wv8::wv_kernel                                  0.58    0.80   5
lsk::lsk_kernel -> c1::dec_kernel                                  0.54    0.58   5
nvjet_sm90_tst_96x64_64x10_4x2_h_bz_splitK_TNN -> cublasLt::       0.53    0.99  10
moe::moe_combine -> nvjet_sm90_tst_128x128_64x6_2x1_v_bz_TNT       0.50    0.90  10
bnd::attn_bnd -> lsk::lsk_kernel                                   0.45    1.31  40
cublasLt::splitKreduce_kernel -> sl::sl_kernel                     0.45    0.54   5
moe::moe_combine -> nvjet_sm90_tst_128x64_64x8_1x2_h_bz_NNT        0.45    1.15  10
wv9t::merge_t -> nvjet_sm90_tst_128x128_64x6_2x1_v_bz_TNT          0.45    0.54   5
```

## Corrected DECISION

- Largest median inter-kernel gap of the timed replay: **0.74 us** `nvjet_sm90_tst_96x64_64x10_2x4_h_bz_TNN -> _qkv_post_kernel` (10 replay observations, 0.4% of the 190 us median replay).
- 7 of 32 adjacent kernel pairs reach the 0.5 us floor, but the largest of them is 0.74 us and the median across shapes is 0.61 us. Total idle is 1.74 us per replay (1% of span), and 30% of kernel time is already overlapped (PDL pre-staging + the router side stream).
- Cross-check: the replayed span reproduces the judge's event-timed replay from the manifest within a few percent on all 12 shapes (e.g. 80.96 vs 83.9 us, 395.65 vs 398.8 us), so the segmentation is right. nsys `--cuda-graph-trace=node` launches every graph node separately, so these gaps are an upper bound on the real replay's gaps.

**No fusion boundary clears the bar; the 644.26 us DECISION line is an artefact and must be withdrawn.** With only the timed graph-replay kernels counted, the largest median inter-kernel gap over all 32 adjacent pairs is **0.74 us** (`nvjet_sm90_tst_96x64_64x10_2x4_h_bz_TNN -> _qkv_post_kernel`), i.e. 0.4% of the 190 us median replay, and total idle is 1.74 us (1%). The old `at::native::vectorized_elementwise_kernel -> [CUDA memcpy Device-to-Host]` gap was input generation plus a capture-time output copy of the *next* shape -- 133-256 rows of `make_input` and the warm-up eager calls that o3_nsys_parse.py attached to the last replay of each shape, entirely outside the timed `kernel_fn`. Decode is not launch/fusion-bound: the chain is 99% busy with PDL overlap on the projections, so the next round should be bandwidth/fixed-cost inside the projections (O3B_REANALYSIS.md), not inter-kernel fusion.

## Rerun

The trace can answer this: no rerun needed. The parser is fixed (`o3_nsys_parse.py` now cuts a replay at the first non-`kernel_fn` kernel), so the next capture reports the right numbers without any driver change. If a fresh capture is ever wanted:

```
OKC_DEV1028_NSYS=1 bash h200/dev1028/o3.sh        # nsys + CSV + parse, ~6 GPU min
```

