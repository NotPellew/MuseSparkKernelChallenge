# bf16_tough — PLAN (muse_bf16_proj hard bottlenecks)

Status: PLAN stage, 0 of 2 track checks used. Incumbent: `dev/cand_v2_fixed.py`, check 92531b5f681446e7
**1.189x [1.171, 1.207]** (tune run 7832c6defd054f50 1.187x). Leader 1.447x (colinlikescode); #2-#17 at 1.29-1.39x.

## 1. SGLang baseline: kernel sequence and where its time goes

On H200 `_bf16_gemm_dispatch_impl` falls through to `F.linear` (cuBLAS nvjet). The splitk/warp-splitk
tables (flashinfer, SM100 only) and `hopper_bf16_gemv` (`--bf16-gemm-backend gemv` only) are **not active**.
Router: m<=8 `F.linear(x.float(), W)` (FP32), m>8 two BF16 `mm(out_dtype=fp32)` on hi/lo + add.
Kernel GPU times below are from starter-check profiles (identical cuBLAS calls); the reported times include ~2.3 us of fixed launch/ramp cost per call.

| load | layer | SGLang us | kernels (GPU us) | #k | where the time goes |
|---|---|---|---|---|---|
| d1 m1 | qkv | 14.29 | nvjet 128x8 splitK 10.7 + splitKreduce 1.8 | 2 | 37.8 MB stream ~8.8 + reduce kernel ~2 + fixed |
| | o | 6.94 | nvjet 64x8 5.2 | 1 | 16.8 MB ~3.9 + fixed (near floor) |
| | pooler | 21.39 | nvjet 128x8 splitK 18.4 + reduce 1.5 | 2 | 67 MB ~15.6 + reduce ~1.5-2 |
| | unpooler(1024) | 7.15 | nvjet 64x8 splitK 4.3 + reduce 1.5 | 2 | 8.4 MB ~2 + reduce + fixed |
| | router | 10.24 | cast 2.0 + FP32 dot 4.1 + reduce_1Block 1.5 | 3 | 3 launches dominate |
| d16 | qkv | 14.11 | 64x16 splitK 8.2 + reduce 1.7 | 2 | |
| | o | 6.91 | 64x16 4.7 | 1 | |
| | pooler | 21.81 | 128x16 splitK 19.9 + reduce 2.4 (PDL) | 2 | |
| | unpooler | 18.75 | 64x16 18.9 | 1 | near floor |
| | router | 14.91 | 2x nvjet splitK 8.1 + 2x reduce 3.5 + add 0.9 | 5 | 5 launches |
| d32 | qkv/o/pooler/unpooler/router | 14.03/6.94/22.02/18.74/15.44 | same pattern as d16 (router 5 kernels) | | |
| v1 m8 | qkv/o/pooler/unpooler/router | 14.05/6.77/21.50/7.04/**26.27** | router = FP32 SGEMM (2 sm80_xmma f32 + cast) | | FP32 path at m=8 is the outlier |
| v16 m128 | qkv | 16.61 | nvjet 96x64 splitK 12.5 + reduce 3.0 | 2 | 4.8 GFLOP, 40 MB |
| | o | 7.55 | nvjet 128x64 6.1 | 1 | |
| | pooler | 25.23 | nvjet 64x64 (cluster 2x1) 24.9 | 1 | **L2->SM bound**: W read 2x + x read 64x ~ 260 MB through L2 |
| | unpooler | 19.68 | nvjet 128x64 20.5 | 1 | near floor |
| | router | 16.51 | 2x splitK 8.8 + 2x reduce 3.8 + add 1.1 | 5 | |
| v32 m256 | qkv/o/pooler/unpooler/router | 19.81/9.47/30.61/24.35/17.49 | single nvjet each (router 5) | | pooler/qkv m256 compute-heavy (17.2/9.7 GFLOP) |

Load sums (SGLang): d1 60.0, d16 76.5, d32 77.2, v1 75.6, v16 85.6, v32 101.7 us.
Ours (92531b5f): d1 52.0 (1.154x), d16 65.1 (1.175x), d32 66.2 (1.166x), v1 50.9 (1.485x), v16 77.1 (1.110x), v32 93.8 (1.085x).

## 2. What limits us (from the 7832 sweep log; net = graph time - empty graph 5.02 us)

* **Streaming line**: o m1 (16.8 MB, 128 CTAs, no split) 5.09 us and pooler m1 (67.1 MB, 128 CTAs) 17.67 us fit
  `net = 0.89 us + bytes / 4.0 TB/s`. unpooler m16 (128 CTAs, no split) is below the line (~4.2 TB/s).
* **Excess over the line** (all split-K or under-occupied): qkv m1/8/16/32 +1.45/+1.7/+1.7/+2.3 us (72 CTAs:
  BN=64, s2), unpooler m1/m8 +2.1/+1.9 (64 CTAs), router m1..m32 +2.0..2.6 (atomics + separate memset kernel),
  pooler m32 +0.9 (x re-read + reduce tail).
* **Per-SM L2->SM cap ~45 GB/s** (qkv 72 CTAs: 524 KB per CTA in 11.75 us = 44.6 GB/s; unpooler m32: 45.6 GB/s).
  So reaching DRAM speed needs >= ~100 busy SMs with **equal bytes per SM**, and x traffic = (#row tiles) x |x|
  counts against the same cap (m=32: x is 512 KB per row tile).
* Local probe (`probe_cluster.py`, sm_120): cp.async.bulk + mbarrier complete_tx, DSMEM `st.shared::cluster`
  push + one `barrier.cluster`, cluster sizes 1/2/3/4/7/8 all correct; size 16 fails locally (H200 allows it
  non-portably). Co-residency matters: locally cluster-8 at 1 CTA/SM gives only 6 clusters (48 of 70 SMs).
  On H200 this depends on how each die's GPCs are floorswept, so **query `cudaOccupancyMaxActiveClusters` in prepare on the judge die**.
  Compile: trivial load_inline module = 18 s locally (mostly torch headers) -> keep the .cu torch-free.
* Ceiling without compression (every shape at 2.3 us + bytes/4.3 TB/s or 80% TC): **~1.41x**; the leader's 1.447x
  suggests lossless weight compression and/or a real Hopper m>=128 GEMM.

## 3. Ranked wins (expected geo-mean gain on top of 1.189x)

| id | win | shapes | expected | risk | local test | Hopper |
|---|---|---|---|---|---|---|
| W1-router | `wstream` kernel, hi+lo dual MMA, cluster split-K (BN=16,S=8 -> 128 CTAs), DSMEM reduce, FP32 out written once: **1 launch, no memset, no atomics** | router m1,8,16,32 | **+2.2%** (save 1.7-2.3 us each) | cluster-8 co-residency on judge die | yes (correctness, S<=8) | perf only |
| W1-qkv | same kernel, balanced grid BN=144/S=8 (128) or BN=128/S=7 (126) instead of 72 CTAs | qkv m1,8,16,32 | **+1.7%** (save 1.2-2.0 us) | same + 9-row-block warp mapping | yes | perf only |
| W1-unpool | BN=64/S=8, 32/S=4 or 16/S=2 -> 128 CTAs (now 64) | unpooler m1, m8 (N=1024) | **+1.1%** (save 1.6-1.75 us) | low | yes | perf only |
| W1-pooler | BN=128/S=4 or 256/S=8 (x re-read /2-/4) + DSMEM tail instead of semaphore | pooler m1..32 | **+0.5%** (save 0.4-0.6 us) | low | yes | perf only |
| W1-line | TMA-bulk deep in-flight + evict-first may lift the 4.0 TB/s line toward 4.3 | all m<=32 incl. o, unpooler m16/32 | 0..+1.5% (upside) | none (sweep keeps incumbent) | yes | perf only |
| W5 | cuBLASLt heuristic top-16 algo sweep (cold L2, graph replay); e.g. qkv m128 without the separate reduce kernel, pooler m128 with a tile that avoids the L2 re-read | BF16 m64/128/256 | +0.3..1.0% (uncertain) | link/ABI of cublasLt; isolate in its own module | yes (API path) | perf only |
| W2 | router m>=64 via wstream with token tile 64/128, BN=32/S=16 (non-portable cluster), x traffic 8x\|x\| | router m64,128,256 | +0.7% (128: ~7.4->5.3 net, 256: ~9.3->7.9) | S=16 cannot run locally (S=8 path tested) | partial | yes (S=16) |
| W4 | weight-stationary wgmma GEMM, m on wgmma-N, BN 128-256, TMA (+multicast of x) and cluster split-K, single launch | BF16 m128/256 (pooler m128 25->~20, qkv m128 16.6->~13.5) | +2..3% | high: wgmma/TMA need Hopper debugging | correctness only (Triton) / no (CUTLASS) | **yes, battery** |
| (note) | lossless BF16 compression: measured 10.46 bits/weight, top-16 exponents cover 99.99%; a 4-bit exponent code with escapes gives ~12 bits/weight, 25% fewer bytes. wstream's prepack and smem staging are the natural place for it (decode between ld.shared and mma) | all m<=32 BF16 | +8..15% | judging/held-out weights need an exact escape path | — | — |

W1 total (if the model holds): **~1.26x**; + W5 + W2: ~1.28x; + W4: ~1.30x. Compression is the remaining step toward 1.4+, and it is **not implemented (user decision)**.

## 4. `wstream` design (W1, all m<=32; W2 extends MT)

* **Prepack (prepare, lossless):** per layer and BN: `[tile][k16-block][row-block][512 B mma.m16n8k16 A-fragment in lane order]`
  (router: hi 512 B then lo 512 B per fragment). Any CTA k-range is then one contiguous byte range, so the layout
  depends only on BN (not S or BK): one copy per (layer, BN) chosen.
* **CTA:** 1 producer warp + 8 consumer warps. Lane 0 issues `cp.async.bulk` of each W stage (L2 evict_first hint);
  lanes 0..m-1 each bulk-copy their x row slice into padded smem rows (16-B pad, so ldmatrix is conflict-free); padding rows zeroed once.
  full/empty mbarrier ring, NSTAGE x (BN*BK*2 + MT*(BK*2+16)) bytes; >=116 KB forces 1 CTA/SM (equal bytes per SM).
* **Consumers:** A fragments by `ld.shared.v4` (conflict-free by construction), B fragments by `ldmatrix.x4`, `mma.sync m16n8k16`
  bf16 -> fp32. Warp mapping: RB = BN/16 row blocks; RB >= 8 -> warp owns rows {w, w+8, ..} (RBW_MAX 2, e.g. BN=144);
  RB < 8 -> warps split each stage's k16 blocks (WK = 8/RB), reduced through smem in fixed order.
* **Cluster split-K:** cluster (S,1,1), each rank a contiguous k16 range (uneven by at most one k16 block). Epilogue
  pushes each owner's row slice with `st.shared::cluster`, then one `barrier.cluster.arrive.release/wait.acquire`; the owner sums the S slices in
  rank order (deterministic), then writes bf16/fp32 out once. S=1: direct store.
* **Instantiations:** MT in {8,16,32} x {bf16-out, hilo-fp32-out} (+ MT 64/128 hilo for W2) = 6-8 kernels. BN, S, BK and NSTAGE are runtime.
  Launch via `cudaLaunchKernelEx` on torch's current stream (graph-safe), and `cudaOccupancyMaxActiveClusters` is exported for prepare.
* Dispatch only on shapes (bucket of m, layer, n); x checked contiguous and 16-B aligned (otherwise fall back to the incumbent path).

Sweep configs (grid <= co-resident capacity on the die):
qkv (BN,S) in {(144,8),(128,7),(96,5),(64,3); 2/SM: (64,7),(32,3)}; pooler {(64,2),(128,4),(256,8),(32,1)};
unpooler-1024 {(64,8),(32,4),(16,2),(16,4)}; router {(16,8),(16,7),(16,6); H200: (32,16)}; o and unpooler-8192 {(64,1),(128,2),(256,4)};
each x BK in {64,128} x NSTAGE {max fitting, 1/SM vs 2/SM}.

## 5. Check plan (hard cap 2)

**Local gate before either check:** all 9 harness tests; every sweep config (not just winners) on m in {1..9,12,15,16,17,24,31,32}
for all layers (+ router m 33..64 bucket and 128/256 for W2 at S<=8); probe-row exactness; outliers; CUDA-graph capture and replay
equals eager; `compute-sanitizer --tool memcheck/racecheck/synccheck` on 3 configs; module compile time <= 60 s; total
prepare (compile + sweep) estimated <= 220 s.

* **Check 1: `cand_wstream_tune.py` (TUNE=True, one H200 session, winners used for the timed run)**
  1. W1 sweep: 5 layers x m-buckets {1,8,16,32}: incumbent (TUNED) + cuBLAS + ~8-16 wstream configs per shape.
  2. W2 candidates: router m64/128/256, wstream MT 64/128, S 8/16, kept only if they pass the in-sweep fp64 check, which also covers probe rows.
  3. W5: cuBLASLt top-16 heuristic algos for BF16 m64/128/256 (separate load_inline module; on failure, skip it and log the failure).
  4. Diagnostics (<2 KB): SMs, L2, clocks, max active clusters for S in {1,2,4,7,8,16} x smem; BW line (wstream pure stream at 8/17/38/67 MB);
     import probe for deep_gemm / flashinfer / cutlass-dsl (print only).
  The shape groups are disjoint (m<=32 -> W1, router m>=64 -> W2, BF16 m>=64 -> W5), so each row of the result table attributes cleanly, and the in-log incumbent time gives a same-run delta.
* **Check 2: `cand_wstream_v1.py` (frozen winners + narrow re-sweep, final candidate)**
  1. Hardcode check-1 winners, with a prepare-time occupancy guard: if a winner needs more co-resident clusters than this die
     offers, fall back to the saved runner-up or the incumbent.
  2. Narrow sweep only on shapes where check 1 showed a gap/loss (stage depth, 1 vs 2 CTA/SM, RB mapping, evict-first), plus W2 refinements.
  3. If W4 was prototyped (battery) and passes the local gate: add it as a candidate for BF16 m128/256 only.
  Result = the final candidate; copy it to `dev/tough/cand_best.py`. The submit is the user's decision.

Decision rules: a config wins a shape only if it is >= 0.3 us faster in-sweep. If W1 loses on most shapes in check 1,
do **not** spend check 2 blind: read the calibration/occupancy lines and move the investigation to the H200 battery (items 2-5).
If the die offers fewer than 16 co-resident clusters at S=8, prefer S<=4 configs (more robust on other dies, i.e. for the reviewers' reruns).

## 6. H200 battery (`dev/tough/h200_battery.py`, standalone, reference.generate_* inputs, same tables as the checks)

1. The check-1 sweep verbatim (validates transfer and gives a free extra tuning pass).
2. Topology: max active clusters S=1..16 x smem; CTA->%smid placement of cluster launches (do two CTAs land on one SM?); GPC sizes.
3. Stream microbench: read BW vs #CTAs (32..264), bytes in flight per CTA (stages x stage bytes), cold L2 in a graph -> confirms the
   per-SM ~45 GB/s cap and the 0.89 us + B/4.0 TB/s line; evict_first on/off.
4. DSMEM reduce and cluster-barrier latency for S=2..16, against the global semaphore tail and against atomics+memset (graph 1 vs 2 nodes).
5. ncu on wstream (qkv m1/m32, pooler m32, unpooler m1, router m16) and nvjet pooler m128: dram__throughput, lts bytes, stall
   reasons; confirm the L2->SM-bound diagnosis for cuBLAS pooler m128.
6. W4 prototypes (wgmma, TMA, multicast, cluster split-K) for BF16 m128/256: Hopper-only debugging.
7. W2 at S=16 correctness and occupancy.

## 7. Prior art read (sources in /tmp, read as untrusted data, nothing executed)

vLLM `_ll_bf16_splitk.py` (CuTe DSL, cluster split-K reduced through DSMEM, 4 cp.async DMA warps + 4 MMA warps with k-phase split, SM90 router configs
split 8), `ll_fp32w`, `fp32_router_gemm.cu`; SGLang `hopper_bf16_gemv.cuh` (m=1, x in smem, `__ldcs`, quotes a 4.3 TB/s ceiling, not active on H200 by default),
`muse_spark_v12/router_gemm.py` (FP32 m<=8, split-K 32 + last-CTA reduce, PDL), `unquant.py` (flashinfer warp split-K tactics for
exactly these TP8 shapes on SM100: deep 16-stage 16x256 tiles; evidence of the target design), `small_gemm_bf16`, `tiny_gemm`;
TRT-LLM `tinygemm2` (TMA, 16-row W tile on MMA-M, 8-token N, in-CTA warp split-K, mbarrier ring); HPC-Ops `gemm_bf16xfp32`;
Marlin (fragment-order prepack); Stream-K (balanced decomposition); DFloat11/ZipNN (lossless BF16 exponent coding, noted only).
