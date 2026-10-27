# Pre-submit review: dev/r2/cand_r2g.py (check 90e5719608d64036, 1.270x [1.251, 1.289])

Reviewer: Opus, 2026-10-24. Board file: submission.py (4b1fbcd40e464cb7, 1.192x). **Verdict: clean, no issues found.**

## 1. Proof the file is what the check ran
- `python3 dev/okc_hash.py 90e5719608d64036 dev/r2/cand_r2g.py` -> `MATCH ... status=done`.
- `cmp dev/r2/cand_r2g.py dev/r2/cand_best.py` -> identical.
- Board: `okc_hash.py 4b1fbcd40e464cb7 submission.py` -> MATCH.

## 2. Frozen state (FIN_TUNE assigned twice)
- `FIN_TUNE = True` (l.1599, fin.py) is rebound to `False` at l.1790 (tables_g.py, the last module-level assignment).
  `LSK_TUNE = False` (l.822) and `SK_TUNE = False` (l.1052) are assigned once each. `_post_prepare`, `_lsk_post` and
  `_sk_post` read all three, plus `LSK_TABLE`/`TMA_TABLE`/`SK_TABLE`, as module globals at call time, so the final
  (tables_g) bindings apply. The loaded module prints `FIN_TUNE False LSK_TUNE False SK_TUNE False`.
- The only `_graph_time` calls (l.920/928, 1317/1325, 1712/1720) are inside `_lsk_sweep`/`_sk_sweep`/`_fin_sweep`, which
  run only under those three flags. Nothing runs at import except definitions and the `hpc` import probe.
- On the H200 itself: the judge log has 0 `FIN `/`LSK `/`SK ` sweep lines, and prepare took 32.4 s (19.2 s of that is the
  lsk nvcc build). The `[table+]` line equals tables_g exactly (cross-checked by script).
- What prepare does in the final state: repacking, compile/warm (`_try_choice`), the PREC_GUARD accuracy check
  (`_prec_bad_ms`, no timing) and `cudaOccupancyMaxActiveClusters` queries. None of it times anything.

## 3. Rules / integrity (both lenses, line by line)
- Weights: `lp` = `_lsk_pack` is a pure view/permute of BF16 (I checked the index math against the mma.m16n8k16
  A-fragment layout). `wt` (cublas_t) = `W.t().contiguous()` in BF16, a lossless transposed copy. Router = BF16 hi + lo
  (+ the hpc-scaled lo, fallback only); the original FP32 router is kept. No FP32 copy of any BF16 weight. Probe rows are
  exact to 0.0 on every BF16 layer, and the router's are 2.5e-6 (the expected hi+lo error).
- Accumulation: lsk = mma.sync bf16 -> f32, an FP32 cross-warp smem sum and an FP32 DSMEM cluster sum in fixed rank
  order, rounded once. sk = FP32 workspace partials summed in fixed order. TMA = tl.dot FP32 acc; router = FP32 atomics
  into a `torch.zeros` output. The skinny rou128 path is the same as on the board. Activations stay BF16.
- addmm / cublas_t precision on the H200 (judge `[prec]`): every choice has `bad 0`; the worst is addmm at 2.3e-4 vs
  F.linear's 1.7e-4. The profile shows single-kernel nvjet FP32-accumulate GEMMs with no BF16 splitK reduce.
- kernel_fn: no host syncs. `lsk_launch` returns the launch error code with no sync. TMA x-descriptors are rebuilt
  every call; only weight descriptors are cached. Branches are on shape/config only. Nothing derived from x is cached.
  Allocations are shape-only.
- No reference import, no harness/frame access, no subprocess/network in our code. load_inline (nvcc) and the
  flashinfer JIT are the allowed compile routes (NOTES.md:461).
- Not an issue: dead sweep code (LSK/SK/FIN sweeps, `_sk_cands`, `_fin_cands`) remains in the file but is unreachable in
  the final state. Stripping it would only help human readers.

## 4. Local tests (RTX 5070 Ti sm_120, all via dev/gpurun)
- `gate.py --mock`: ALL OK (9 tests, 260 nearby, graph). Note that the local table differs from the H200's: the cluster
  entries fail the 70-SM occupancy guard, and TMA/sk need fewer stages on 99 KB smem.
- `FORCE_LSK=1 gate_force.py --mock`: ALL OK.
- Forced-H200-table test (/tmp/rv_r2g/force_test.py). It installs the exact `[table+]` (lsk cluster entries, TMA
  o8/16/32/64 + rou32/64/256, sk qkv32, skinny rou128, cublas_t/addmm), with Triton stages stepped down only for smem.
  It runs **every m 1..256 + 257/300/384/512 x 5 layers x {normal, outliers} eager: 2600/2600 pass**. Graph replay on 59
  m values x 5 layers with 4 replays of fresh inputs each (self-resetting workspaces, replay == eager, bit-identical
  same-input replays on the BF16 layers): **295/295 pass**.
- compute-sanitizer on the forced table at the bucket edges (m 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65, 128, 129,
  256): memcheck **0** device errors. The only API errors are from Triton's own `loadBinary`. racecheck and synccheck on
  all lsk entries (incl. S = 2/4/8 clusters): **0** hazards, **0** errors.
- Nearby-m timing (local, relative only): each entry's time is flat across its bucket (m = lo, mid, bucket), with no
  pathological specialization. m > 256 uses default cuBLAS / router two_mm, the same as the board file.
- Cluster guard: `_lsk_post` drops an lsk entry (keeping the Triton/cuBLAS incumbent) whenever
  `cudaOccupancyMaxActiveClusters` < the number of clusters. Clusters are gang-scheduled and there is no inter-cluster
  dependency, so the guard only affects performance, never correctness.

## 5. Per-shape: this check vs the board run (judge µs, speedup)
All 6 loads improve: d1 1.165->1.320, d16 1.190->1.240, d32 1.171->1.223, v1 1.465->1.667, v16 1.117->1.152,
v32 1.082->1.091. 25/30 shapes are faster.
Largest gains: unp1 +30.6%, unp8 +27.2%, rou8 +22.0%, rou1 +19.1%, qkv8 +17.5%, qkv1 +15.9%, rou256 +13.5%,
rou32 +12.7%, pool1 +8.7%, pool8 +8.4%.
Lower speedup:
- o128 -3.2%, o256 -3.2%, qkv256 -2.1%, unp256 -1.9%. These run the identical cuBLAS call in both files: same nvjet
  kernels, with profile GPU times within 0.2 µs on o128/o256/qkv256 and 0.8 µs on unp256. The same code spans
  0.966-1.046x across the 14 runs on record, so these are judge noise, not regressions.
- unp16 -0.9% (time 18.00 -> 17.98 µs; cublas_t replaces the skinny kernel). cublas_t ranges 1.018-1.040x across the r2
  runs, against 0.999-1.027x for skinny, so this is neutral to slightly positive.
- Versus the fallback r2e (1.276x): r2g's extra entries win on their own shapes (qkv32 sk 1.081 vs 1.012, poo32 lsk
  1.143 vs 1.108). The aggregate difference is noise.

## Issues
None.
