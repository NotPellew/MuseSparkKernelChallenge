# bf16_proj round 5 (track bf16_r5, 2026-10-24 13:50-15:30 UTC)

Files: `h200/candidates/bf16_r5/round5/` (provenance + sha256 in `SOURCES.json`); sources in `dev/r5/` (check log in
`dev/r5/NOTES.md`). Lever tried: H2 (Hopper wgmma GEMM for BF16 m128/256) + H3 (router hi+lo in one kernel, no fill,
deterministic split-K), as one new CUDA kernel family "wg". No compression (parked).

## Result
- **Submit candidate stays r3f1** (r2g + tmap router). Pin `10_r3f1_frozen.py` is byte-identical to
  `dev/r3/cand_r3f1.py` (sha256 c5f0b751...). **First check of the exact file: b5810d1e483e47f4 = 1.277x [1.258, 1.296]**,
  9/9, prepare 50.6 s. The same table also ran inside 6 sweep checks (1.289, 1.290, 1.282, 1.288, 1.282, 1.284; the
  sweeps adopted nothing). Board r2g: 1.270x. Expected gain vs r2g ~+0.4..1% (router m32/64/128 -0.3..0.7 us), inside
  the +-1.5% interval of a single run.
- wg adopted nothing: it is correct on the H200 (every candidate in 4 checks passed the precision check at three m per
  bucket, probe rows exact) but 0.7-2.5 us slower than the incumbent on every shape.

## wg in one paragraph
Swap-AB: W rows on wgmma M (64 per consumer warpgroup, 1-2 warpgroups, 1-2 row blocks each), all m tokens on wgmma N
(8/16/32/64/128/256); W either as 2-D TMA tiles of the row-major weight or prepacked in prepare() into 8 KB 64x64
blocks already in the 128B-swizzled smem layout and loaded with 1-D `cp.async.bulk` (P); x via a 2-D TMA tensor map
(OOB rows zero); mbarrier ring, one producer thread; router = hi and lo tiles into one FP32 accumulator (HL); split-K
over S CTAs per row tile, reduced either through FP32 slots in a global workspace + per-tile monotonic counter (P),
with all slot loads in flight (F), or inside a thread-block cluster over DSMEM (C). Local sm_120 runs an mma.sync +
ldmatrix emulation of the consumer step on the same smem tiles (everything but wgmma testable locally).

## Measured on the judge (in-run ev us, ~4.8 us empty-graph base included; best wg vs incumbent)
| shape | incumbent | best wg | config |
|---|---|---|---|
| qkv128 | 19.7-20.2 addmm | 20.5-21.0 | W0 BM128 2WG S6 P |
| poo128 | 26.2-26.9 cublas_t | 27.3-28.3 | W3 BM64 S2 P |
| unp128 | 22.3-22.5 cublas_t | 24.1-24.7 | W3 BM64 S1 P |
| qkv256 / poo256 | 22.5-23.0 / 32.1-33.6 | 27.2-27.7 / 34.9-36.3 | W2/W4 |
| rou128 / rou256 | 11.1-11.5 / 12.2-12.6 tmap | 12.7-13.1 / 15.9-17.2 | W7 S16 P / W8 |
| rou32 / rou16 | 9.4-9.9 tmap / 8.8-9.3 lsk | 10.8-11.0 / 10.3-10.4 | W5 / W10 S16 C |
| BF16 m<=32 (16 shapes) | lsk / cuBLAS / Triton | +0.7 (unp32) .. +2.5 | NT 8/16/32 |
- Prepacked W (1-D bulk copies of contiguous 8 KB blocks) beats 2-D TMA tiles of the row-major W by 0.6-1.4 us at the
  same config (DRAM locality: a TMA tile is 64-128 rows x 128 B, each row 8-16 KB apart). Useful elsewhere.
- BM128 with two consumer warpgroups is consistently slower than BM64 with one; BM256 (W1) far slower.
- Null-mode probes (no loads, no MMA): S=1 kernels cost 5.25-7.5 us ev (scattered 2-byte BF16 epilogue stores cost
  ~0.5-1 us per 590 KB output); split-K S16 adds +2.2..2.7 us, S6 at BM128 +4.5 us, with nothing to reduce.
- F (staged reduce with all loads in flight) is 1.2-1.8 us SLOWER than the plain slot reduce; C (cluster DSMEM) about
  equal to P at S<=16 and much worse with large clusters at 1 CTA/SM (co-scheduling). So the extra fixed cost of the
  S-CTA tiles is not only the global round trips.

## What to run on the rental (ncu answers what 4 checks could not)
1. Tournament entry: `10_r3f1_frozen.py` vs the board r2g (`bf16_proj/10_r2g.py`), paired; expect r3f1 >= r2g
   (router shapes -0.3..0.7 us). This is the round-5 submit candidate.
2. `_lab_r5_wg_forced.py` (wg forced on 16 shapes, falls back where it cannot run): ncu one replay per shape for wg vs
   the incumbent kernel (`profile_one.py --shape ...`): gpu__time_duration vs graph time, sm__cycles_active.avg,
   dram__throughput, lts__t_sectors_srcunit_tex_op_read (L2 traffic of x re-reads), smsp__pcsamp stall reasons
   (long_scoreboard / barrier / membar / sleeping), launch__* (grid, smem, registers). Questions: where do the ~2 us
   go on unp1 (W15 S8 C 10.5 vs lsk 8.4) and qkv128 (W0 S6 P 20.5 vs addmm 19.7): ramp (first TMA / descriptor fetch),
   epilogue stores, split-K exchange, or per-CTA launch with ~200 KB smem.
3. Optional: `_lab_r5d_wg_sweep.py` (in-prepare sweep, ~80 s prepare) to re-time all wg configs on the rental GPU.
