# O5b re-analysis: does the pooler re-read x from DRAM?

Source `h200/results/dev_20261027/o5b/o5b_raw.csv` (240 ncu kernel rows), `h200/results/dev_20261027/o5b/o5b_graph.json`. Candidate `r11b_cand_r11_b.py` (board row, not `dev/r12/cand_r12_a.py`). Reproduce with `python h200/dev1028/o5b_reanalyze.py`.

## Why the first DECISION was wrong

`o5b_pooler_bytes.py` called `torch.cuda.profiler.start()` once for the whole process, so the marker-delimited group of shape i contained `eager(i)` **plus** `make_input(i+1)`, the graph capture of shape i+1, five cold-L2 replays of i+1 and its check. The parse summed `dram__bytes_read.sum` over that whole group: five 512 MiB `_replica_flush` kernels alone contribute 2560 MiB, plus 64 MB input-generator writes (and the f64 reference GEMM reads 252-300 MB). The reported read-W of 819.86 MB at m=16 is that mixture, not the pooler: it scales with what the *next* shape's replays touched, not with x.

The pooler projection itself is a single row right after each marker, and it reads its weights once:

```
m    pooler kernel                                    us  DRAM read MiB  W MiB  (read-W)/x  old group total MiB  flush rows
---  --------------------------------------------  -----  -------------  -----  ----------  -------------------  ----------
16   void lzk::lzk_kernel<2, 1, 3, 2, 1>(const ui  18.62          48.45  48.00        1.81               3225.9           5
32   void lzk::lzk_kernel<4, 2, 1, 2, 2>(const ui  19.68          48.67  48.00        1.34               3460.9           5
256  nvjet_sm90_tst_80x128_64x8_4x2_h_bz_TNN       35.39          68.02  64.00        1.00                 68.0           0
```

## Pooler projection only (one launch per `kernel_fn` call)

```
m                         route  DRAM read MB   W MB  read-W MB   x MB  (read-W)/x   L2 MB  lts/dram     us  dram%
---  --------------------------  ------------  -----  ---------  -----  ----------  ------  --------  -----  -----
16           lskc C138 (12-bit)         50.80  50.33       0.47  0.262        1.81   98.16      1.93  18.62    63%
32           lskc C108 (12-bit)         51.03  50.33       0.70  0.524        1.34  103.10      2.02  19.68    54%
256  cublas_t BF16 (board r11b)         71.32  67.11       4.21  4.194        1.00  164.43      2.31  35.39    57%
```
`x` = m x 8192 BF16. Pooler weights are 4096 x 8192: 67.11 MB BF16, 50.33 MB when the route stores lskc 12-bit (0.75 B/elem). Passes = 1, the pooler is one launch per `kernel_fn`.


Fit over the 3 shapes: `read - W = 0.95 * x + 0.21 MB`. A slope of 1 means x crosses DRAM once; a slope of 0 means x is served from L2 and the residual is fixed metadata (scales, routing indices).


## Corrected DECISION

- Residual over the weights of the pooler launch, per shape: m=16: 0.47 MB (1.81x x, 0.9% of W), m=32: 0.70 MB (1.34x x, 1.4% of W), m=256: 4.21 MB (1.00x x, 6.3% of W). `read - W >= 0.5 x x` holds at **3/3** shapes, so x does leave L2.
- The fit is the cross-check: `read - W = 0.95 * x + 0.21 MB` -- slope 1.0 means exactly one pass of x through DRAM, and that is what the three shapes show. There is no multi-pass re-read anywhere.
- Scale, which is what the first DECISION got wrong: the largest residual is **4.21 MB** = 6.3% of the weights. The old '819.86 MB = 3279.45x x' was the group total (5 x 512 MiB `_replica_flush` = 2560 MiB, plus `make_input` and the f64 reference), not the pooler; the pooler row reads its weights plus one pass of x, and `lts/dram` ~2 says half of its L2 requests already hit.

**x IS re-read from DRAM, but once, and it is 1% of the traffic: the headline as stated is dead.** Per launch the pooler reads W + 1.0x x (0.47 / 0.70 / 4.21 MB at m=16/32/256), i.e. 0.9% / 1.4% / 6.3% over its weights -- not 3279x x. Prefetching or pinning x in L2 can win at most that residual: ~0.5-0.7 MB per launch at the scored small-m shapes (well under 1 us of DRAM time at 4.3 TB/s, i.e. inside the 4 us launch fixed cost) and ~1 us at m=256. **The x-residency round is not worth a kernel change at m=16/32; at most it is a 1-6% bandwidth trim at m=256, where the current row's route differs anyway.**

## Rerun

This trace already answers m=16/32 (the routes the current row `dev/r12/cand_r12_a.py` uses: pooler `lskc C138` at m=16 and `lskc C108` at m=32, identical to the board row). m=256 does not transfer: the board row runs `cublas_t` with `LT_FROZEN` while the current row runs `cublas_t` with `R12_LT (66,17,1,0,0,0)` -- a different kernel shape. The driver now puts one profiler range around ONE eager `kernel_fn` call per m (marker and graph replays outside):

```
OKC_DEV1028_OUT=$PWD/h200/results/dev_20261027/o5b \
    bash h200/dev1028/o5b.sh --reps 5 --cand dev/r12/cand_r12_a.py      # ncu + parse, ~3 GPU min
```

Worth ~3 GPU minutes only if the m=128/256 pooler is still a candidate (it would settle whether the 6% x re-read at m=256 survives the route change); it cannot change the m=16/32 verdict, which is what the scored small-m shapes use.

