CLEAN

## Issues

No BLOCKER, MAJOR, or MINOR issues found. No fix is indicated by this review.

Candidate reviewed: `problems/decode_layer/cand_r4c_frozen.py`, SHA-256 `5c208a556f74605ad1f4511079b16e516b95dd14cfc35f7845e22ad300163889`. I diffed it against `cand_f1b_bf16nw.py`, inspected the r4b->r4c delta separately, and read the supplied c853a7a6f2624424 profiles (13/13, 1.618x).

## Evidence

### Weight and activation precision

- The active MoE norm weight remains the original BF16 tensor at `problems/decode_layer/cand_r4c_frozen.py:2832`; K3 loads it as BF16 and forms `1 + w` in FP32 at `:2176-2179`. The r4c-only delta also converts the retained mega/SSQ interface to BF16 at `:1169`, `:1703-1704`, and `:2407-2408`. There is no remaining FP32 `post_expert_norm` copy or `data_ptr<float>()` for it.
- That mega/SSQ path is unreachable: `_ms_MVARIANTS` is empty at `:2521` and cleared again at `:2827`, there is no `ext.mega` call, and the generated sm_90a SASS contains only the ten requested `moe_gemm` variants and the two PDL/non-PDL `moe_combine` instantiations.
- NVFP4 payloads and FP8 scales are losslessly permuted at `:2619-2644`; global scales were already FP32. LSK packs at `:3486-3518` and cuBLAS-T copies at `:7066-7070` remain BF16. Router hi/lo is BF16 with FP32 accumulation (`:2935`, `:3000-3001`, `:7033-7036`). SL keeps cached K/V in FP8 and queries in FP16, which is finer than the permitted E4M3 floor.
- The FP32 alpha/beta arrays at `:7011-7015` and `:7039-7040` are the nonlinear residual-coefficient precomputation performed by SGLang itself (`problems/decode_layer/baseline.py:161-164`), not widened copies of the BF16 gate weights. Effective norm weights are stored BF16 at `cand_r4c_frozen.py:7041-7045`.

### PDL and sm_90a SASS

- MoE K1/K2 issue only routing-metadata and weight reads before `griddepcontrol.wait`; their activation reads follow it (`:2002-2046`). K3 reads `y` only after the wait through non-hoistable loads (`:2180-2191`). SASS confirms strong GPU loads of K3's dependent rows after `ACQBULK`.
- All eight LSK variants have zero global loads before the first wait, only constant weight loads between the two wait sites, and coherent activation loads after the second. This matches `:3005-3028`. Cluster split-K writes each rank's partial into rank 0's shared memory, synchronizes at `:3066-3067`, and only then reads rank 0's local buffer at `:3068-3076`; peer shared-memory lifetime is therefore safe.
- SL's early PDL copies are limited to sequence/page-table data and cached rows older than the new tokens (`:5099-5137`). Q, new K/V, and gate projection data are read after the wait (`:5139-5169`). SASS shows only those metadata/old-KV operations before `ACQBULK` and the projection loads after it.
- Cluster boundaries load only alpha/beta/norm weights before their wait and predecessor outputs after it (`:3235-3245`, `:3274-3289`, `:3318-3325`). Their DSMEM reduction synchronizes at `:3189` before reading the replicated partials.

### cp.async, barriers, and graph behavior

- The MoE shared-memory weight ring performs `cp.async.wait_group` followed by `__syncwarp()` before consuming a stage, and another warp sync before refill (`:1460-1471`).
- SL has the required second `cp.async.wait_group 0`, a `__syncthreads()`, the new-token shared-memory store, and another `__syncthreads()` at `:5213-5218`. sm_90a SASS independently shows `DEPBAR`, `BAR.SYNC`, `STS.64`, `BAR.SYNC` in that order. Its second cluster arrival/wait pair protects remote shared-memory reads before CTA exit (`:5351-5352`, `:5386-5387`, `:5441`).
- SL shape and span fallbacks are shape-derived at `:5611-5673`; short/empty tiles still reach all cluster barriers. Side-stream joins precede pre-expert norm/K1 at `:5960-5969`, and gate-side work joins before the o projection at `:5903-5905`.
- Frozen tuning flags are false, and no input-value host branch, output cache, reference import, timing/harness access, network, or process launch exists in `kernel_fn`.

## Independent local validation

All local execution used `dev/gpurun` and `.venv-judge/bin/python`; no `okc` command was run.

- `local_check.py --cases small --graph`: eager and fresh-input graph PASS for B1 sliding ctx10 and B3 full ctx6000, q_len8, outliers.
- Six shapes, each captured once and replayed 100 times with a new seed, fresh tensor contents, cold L2, and full `reference.check_implementation` after every replay. All used SL; LSK QKV was forced to early-trigger PDL mode 2 where applicable. Result: **0/600 bad**:
  - B1 decode, sliding ctx10.
  - B2 verify, sliding ctx17, mixed spread, page1, `kv_scale=0.015625`.
  - B16 decode, sliding ctx127, mixed spread, page1.
  - B1 verify, sliding ctx2048, page1, soft keys.
  - B16 verify (T128), sliding ctx63, mixed spread, page1, soft keys; exercises cuBLAS-T and both MoE cp.async rings.
  - B32 decode (T32), sliding ctx127, mixed spread, page1; exercises the unrolled split-K reduction and SL.
- Candidate-filtered compute-sanitizer racecheck covered all ten instantiated MoE GEMM variants, MoE combine, every LSK variant, SL decode/verify with 8 warps, SL verify with 16 warps, and all three cluster boundaries. The final launch also forced generic-scale MoE variants. Result: **0 hazards displayed (0 errors, 0 warnings)**.

Local execution was sm_120 without FA3. Thus the SL/MoE/LSK/boundary paths were exercised locally and cross-compiled to sm_90a for the load-order audit; H200 FA3 execution itself is covered by the supplied passing judge check, not independently re-run here. No existing candidate or source file was modified.
