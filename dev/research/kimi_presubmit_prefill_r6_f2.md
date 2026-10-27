# Independent second-opinion pre-submit review — `cand_r6_f2.py`

**VERDICT: CLEAN — I found no submission-blocking correctness or rules issue.**

Reviewed the exact file with SHA-256 `ea29e0ba1e4e848fc03797ad020e1060c695af03e10a8b52b65397a0d58aca7f`, against `cand_r4_f4.py` and the fused-MoE source `cand_r14_fm.py`. The supplied judge result is check `9f1d82a361104f4a`: 5/5 tests, all eight scored shapes, 1.317951x. I did not run `okc`, did not read any `PRESUBMIT_*opus*` file, and did not modify the candidate or another existing source file.

## Issues

None. No severity/`file:line`/fix entries are required.

## Diff and live-plan audit

The r4-to-r6 diff is 2001 insertions and 5 deletions, dominated by the fused-MoE block and its plan/prepare integration. Existing attention, KV handling, dense projections, router, and BF16 norm paths are unchanged. The live frozen table is at `problems/prefill_layer/cand_r6_f2.py:3888-3890`:

- Bucket 753: `hf` threshold 128, cold `b256`, all-fused through T=512, second-stream overlap at `cand_r6_f2.py:3890`.
- Bucket 3012: `hf` threshold 128, cold `b1024` (`:3890`).
- Bucket 16384: the same hybrid with cold-token compaction (`:3890`), using C=4096 at large T from `:2917-2920`.

The `_FX_CUDA`, `_FX_HOST`, and `_FX_PYBIND` strings are byte-identical to `CUDA_SRC`, `HOST_TMPL`, and `PYBIND` in `problems/moe_w4a16/cand_r14_fm.py`; I checked this programmatically. The port adds one K2 instantiation and the prefill driver/compaction code rather than silently changing the reviewed device source.

## CUDA-graph and fresh-input safety

### Hot/cold split and compaction stay on device

`_hsplit_kernel` and `_hcnt_kernel` (`cand_r6_f2.py:949-967`) derive cold/hot IDs and hot counts from the current device histogram. `_moe_hybrid_fx` invokes them at `:2927-2934`; there is no host read of an expert count.

All host choices are shape-only:

- `C = min(T, 32 * threshold)` above 4096 tokens and `C = T` otherwise (`:2916-2920`). With unique top-8 experts per token, a cold expert has at most `threshold` distinct tokens, so 32 cold experts can affect at most `32 * threshold` tokens. The compact buffer cannot overflow.
- Compaction uses fixed-shape `any`, `cumsum`, `where`, `scatter_`, and `index_select` operations (`:2935-2945`). `used` is computed on device from `csum[-1]`; it is not converted to a Python scalar. Unused compact rows get IDs of -1.
- `_fx_pick` depends only on `bs` and prepared configuration/shared-memory limits (`:2825-2839`). Occupancy is precomputed for every feasible variant and T=1..4096 at `:2808-2815`, so no occupancy query is left for the timed call.
- Quack output buffers have fixed `T * 8` rows (`:913-929`), and both quack GEMM calls remain unconditional in the hybrid. The SM90 config is static-persistent (`:900-903`). Zero-hot and zero-cold calls execute the same captured library sequence.

I trapped `Tensor.item/cpu/tolist/numpy`, scalar `__int__`/`__float__`, and `torch.cuda.synchronize` during eager warmup and graph capture. None fired in any core, large-T, or adversarial capture.

### The second stream forks and joins correctly

At `cand_r6_f2.py:2951-2962`, the side stream waits for all split/compaction work on the main stream, runs only cold K1/K2, and is joined before `_wsum_hf_kernel`. The hot dequant/quack path stays on the main stream. The cold path does not share the hot path's dequant scratch or quack cursor.

`yf`, `x_f`, and `ids_f` receive the appropriate eager `record_stream` calls; these calls are skipped during capture (`:2959-2962`). The intermediate K1 buffer is used only on the side stream. Captured second-stream graphs passed fresh-input replays with cold-only, hot-only, mixed, threshold-changing, and zero-route distributions, which exercises both ordering and allocator lifetime rather than merely capture success.

### Nothing derived from an earlier call is consumed

- Every layer call zeros the route histogram before routing (`:3034-3039`).
- `_quack_y` performs both dequant launches on every call (`:920-923`). The timed table has no `deqside`, so `predeq` is false (`:3040`).
- `_dequant_kernel` skips only experts whose current device count is zero and rewrites every row of every currently routed hot expert (`:592-605`). Cold experts do not read that scratch; they use the packed NVFP4 bank.
- Split IDs, hot counts, compact mappings, quack position maps, fused inter/y, and final outputs are newly allocated and written per call. Quack cursors are reset by `_qalign_kernel` (`:869-877`).

Before every replay I NaN-poisoned both persistent dequant buffers. I also NaN/sentinel-poisoned floating-point/integer `torch.empty` and `empty_like` allocations inside the captured graph, so unused rows could not silently inherit a previous replay. Every reported replay passed after this poisoning and a 512 MiB cold-L2 flush.

## Precision and weight storage

- The five source norm vectors remain exact BF16 copies at `cand_r6_f2.py:3986-3991`; `1 + w` is formed in FP32 inside the compute kernels, including the fused weighted sum at `:2892` and `nw1p4` at `:1830-1835`. The fused host wrapper requires the BF16 norm tensor at `:2478-2481` and `:2565-2567`.
- Dense matrices remain BF16. Original NVFP4 codes and E4M3 scales remain at their given dtypes (`:3994-4000`). The fragment repack uses int32 words containing the same 4-bit codes and uint8 scales (`:2625-2650`), not an FP32 weight replica.
- I inverted the fragment and row permutations for W13 and W2 of expert 3. Every code matched the canonical original nibbles (with the documented zero-scale canonicalization), and every scale byte matched exactly. Prepared dense/norm tensors also matched the source tensors exactly.
- K1's intermediate activation is BF16 (`:2848`). K2 materializes FP32 GEMM accumulators/y (`:2849`) before FP32 post-norm arithmetic and BF16 final output (`:2892-2907`); this is higher-precision accumulation, not lower-precision compute or a widened weight store. The BF16 activation inputs and intermediate remain BF16.
- KV remains FP8 and the attention implementation is unchanged from r4, including full-context/window coverage and the zero-filled contiguous-KV tail. No sparse-attention path was introduced.

The only top-level FP32 tensors are the original router/bias and global scales, residual coefficients, and RoPE frequencies. There is no FP32 copy of a BF16 weight.

## PDL and asynchronous-ring audit (literal sm_90a SASS)

I generated the exact 18-variant source and compiled it with CUDA 13.4 for `compute_90a/sm_90a`, using the candidate's optimization flags and line information. I then audited source provenance in `nvdisasm -gi` and instructions in `cuobjdump -sass`.

- All **9 K2 variants** have an `ACQBULK` wait and **zero dependent inter loads before it**. No dependent inter load uses a non-coherent `.nc`/constant path. This includes the added adaptive K2 and the generic-scale K2.
- PW variants have only the expected plain weight prologue loads before the wait: 5 or 10 depending on DSS/RB. These originate from prepared W2 codes/scales, not K1's output.
- PDL K3 has 16 independent pre-wait loads (IDs/routing weights), all 16 dependent y vector loads after `ACQBULK`, and no dependent load before it (`:2251-2303`).
- All **6 XR2 shared-ring variants** have an unpredicated `DEPBAR` before each named `BAR.SYNC`, with no vector shared read between the wait and barrier: 0 errors. The per-warp cp.async weight ring also waits before reading and synchronizes again before refill (`:1409-1420`).
- SASS contains no `GLOBALTIMER`. `MOE_TIM` is off, `FX_FEATURES` disables the unused timing/fused-combine machinery (`:2704`), and no lab probe variant is live.

The audit reported `SASS SUMMARY K2 9 expected 9 K3 1 errors 0 globaltimer False` and `RING SASS SUMMARY kernels 6 expected 6 errors 0`.

## Frozen / no-autotune / forbidden-operation checks

`TUNE=False` at `cand_r6_f2.py:136` and `LAB=False` at `:3961`. `prepare()` calls `_validate_frozen`, not `_tune` (`:4034-4038`). Validation chooses fallbacks only for correctness failures; it does not call `_graph_time` or select by timing. `load_inline` is confined to prepare.

Quack autotuning is bypassed: GEMM1 supplies `tuned=False` and an explicit config (`:926-927`), and GEMM2 calls `gemm_tuned.fn` directly with an explicit config (`:929`). I installed traps before candidate import for `Autotuner.__call__`, executor construction/shared-executor access, `ProcessPoolExecutor`, and `pool_scope`. None fired during import, frozen validation, capture, or replay.

No reference import, timing patch, harness access, network, or process creation appears in the timed path. The candidate's own `_moe_reference` is a local numerical helper used in prepare validation, not an import of the judge reference.

## Judge-like replay results

Each row used one graph capture, fresh reference-generated inputs, a 512 MiB cold-L2 flush before every replay, NaN-poisoned persistent scratch and captured allocations, and the real `reference.check_implementation` after every replay.

| Case(s) | Result | Coverage |
|---|---:|---|
| T=1,2,3,4,5,6,7,8 | 16/16 pass | Two fresh replays each; small-T fused path and sliced unpooler |
| T=300 | 2/2 pass | All-fused below-513 branch |
| T=513 | 2/2 pass | First hybrid shape above the all-fused cutoff |
| T=753 | 2/2 pass | `b256` cold path plus second stream |
| T=1000, page 64, kv_scale 1/64 | 2/2 pass | Same bucket, non-unit KV scale and paged cache |
| T=1506 | 2/2 pass | Confirmed bucket 753 |
| T=1507 | 2/2 pass | Confirmed switch to bucket 3012 / `b1024` |
| T=3012 (B=4) | 2/2 pass | Batched `b1024` hybrid |
| T=4096 | 2/2 pass | Local sm_120 shared-memory fallback; literal H200 path discussed below |
| T=6000 | 2/2 pass | Large-T compaction executed at C=2048; residual errors 3.620e-02 and 3.550e-02 within bounds 0.082 and 0.081 |

Thus all **34 full-layer replays passed**, with finite outputs and passing routing/cache/row checks.

### Adversarial MoE-only graphs

Each series was captured once and then replayed with new activations, top-k weights, and route distributions. Counts were checked exactly and output against the FP32-accumulation torch MoE reference.

| T / routing pattern | Relative L2 | Result |
|---|---:|---|
| 753, spread all-cold | 6.409e-03 | pass |
| 753, all hot on expert 0 / expert 31 | 5.155e-03 / 5.182e-03 | pass |
| 753, counts 128/129/127 | 4.850e-03 | pass |
| 753, swapped 129/128/127 | 4.848e-03 | pass |
| 753, no local routes | 0 | exact zero |
| 753, all 32 hot | 5.138e-03 | pass |
| 753, mixed hot+cold | 5.794e-03 | pass |
| 6000, exactly 2048 occupied compact rows | 4.758e-03 | pass |
| 6000, threshold 64/65/63 | 4.872e-03 | pass |
| 6000, mixed hot+compacted cold | 4.949e-03 | pass |
| 6000, no local routes | 0 | exact zero |

All **12 adversarial graph checks passed**. These explicitly prove that a capture-time distribution is not frozen into later routing decisions.

Separately, the literal threshold-128 compaction metadata operations passed **15/15 CPU checks** at T=4097, 6000, and 16384: zero-cold, 512 tokens with eight cold routes each, all-hot, exactly 4096 cold tokens, and mixed hot/cold. Every cold route mapped to its original token/slot and expert, including exactly 4096 occupied compact rows.

## Literal-H200 evidence and local substitutions

The supplied H200 log (`problems/prefill_layer/profiles/cand_r6_f2.9f1d82a361104f4a.log:1-9`) shows `fx_ok=True` and successful frozen validation for `hf` at 753, 3012, and 16384, with no fallback. Its profile contains the expected fused K1/K2 kernels and the 16K compacted cold path. The check passed the official T=4096 test and every scored 16K repetition. I did not independently rerun H200 or make a local performance claim.

Local execution used the track's graph-capturable FA3 stand-in and an sm_120 quack configuration. Marlin was unavailable locally and was replaced only where a fallback required it. These substitutions do not replace the new fused cold path being reviewed.

sm_120 has a smaller shared-memory limit than H200: the fused routing allocation at T/C=4096 does not fit, so the local T=4096 full-layer case exercised the candidate's shape-only `hy` fallback (`_fx_pick=None`) and passed. To execute the same compaction math locally, the T=6000 tests used threshold 64, hence C=2048; the literal C=4096 mapping was checked separately as above. The literal H200 run covers T=4096 and 16K with the actual `hf` plans. These are coverage limitations of the local GPU, not candidate fallbacks observed on H200.

**Bottom line:** the r6 fused-MoE port is graph-safe, fresh-input safe, precision-compliant, and correct across the requested scored/nearby, threshold, adversarial, second-stream, and compaction coverage. No fix is indicated by this review.
