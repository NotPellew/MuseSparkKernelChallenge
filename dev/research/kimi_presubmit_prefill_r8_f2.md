CLEAN — no submission-blocking correctness, graph-safety, freshness, precision, or rules issue found.

# Independent second-opinion pre-submit review — `cand_r8_f2.py`

Reviewed the exact file with SHA-256 `d1b877bd41b8a44b02b50cc66d6c2c164442fe2a08282ca1fabf6c5b7e196964`, against `cand_r6_f2.py` and the round-8 notes. The supplied judge result is check `773bf78c3cb44b0e`: 5/5 tests, all eight scored shapes, 1.424x [1.402, 1.445]. I did not run `okc`, did not read any `PRESUBMIT_*opus*` file, and did not modify the candidate or another existing source file. Temporary review drivers were deleted; this report is the only added file.

## Issues

None. There are no severity/`file:line`/fix entries to report.

## Diff and live-plan audit

The round-8 diff is confined to the five stated changes: persistent dequant, quack pre-gather/config options, GEMM tile choices, 3012 overlap, and per-bucket small-kernel warp counts. The frozen table is at `problems/prefill_layer/cand_r8_f2.py:3977-3979`:

- Bucket 753: pre-gathered G1 `(128,256,c2)` with static persistence, G2 `(128,192,c2)`, cold `b256`, all-fused through T=512, overlap 132.
- Bucket 3012: pre-gathered dynamic-persistent pingpong G1 `(128,192,c2)`, dynamic-persistent pingpong G2 `(128,208,c2)`, cold `b1024`, overlap 132.
- Bucket 16384: the prior hot/cold plan and quack tiles remain; rownorm uses 4 warps and qkpost 2.
- All dequant buckets use `(16,512,4,16)`: 16 rows x 512 K, 4 warps, 16 programs per SM.

The supplied H200 log shows `fx_ok=True` and successful frozen validation of all three live plans without fallback (`profiles/cand_r8_f2.773bf78c3cb44b0e.log:1-9`). Its profile contains `_dequant_p_kernel` on every scored shape.

## CUDA-graph and fresh-input safety

### Persistent dequant work is device-derived

`_dequant_p_kernel` (`cand_r8_f2.py:854-876`) reads the current call's device counts, computes `hot`, inclusive ranks, `nhot`, and total work in Triton, and maps each work item to a unique expert/row/K tile. No count or total is read on the host. `_dequant` chooses a fixed grid from the SM count (`:892-908`); `_num_sms` caches only a device property (`:171-175`), not input data.

Every routed hot expert is fully rewritten on every `_quack_y` call (`:1003-1006`). Untouched/cold experts are not read through that scratch. The live `hf` plans do not enable `deqside`, so there is no skipped dequant in the timed path. The route histogram is zeroed before every routing call (`:3124-3128`), and quack cursors are reset by `_qalign_kernel` (`:936-944`).

Direct tests ran the exact `(16,512,4,16)` kernel against the prior grid dequant with counts `[3,0,5,0]`, then `[0,7,0,2]`. Both new hot sets were bit-exact and every cold row retained its NaN poison. This checks both tile coverage and reconstruction of the work list after routing changes.

### Pre-gather sizes and quack dynamic persistence are graph-safe

`_qgather_kernel` reads `cu[E]` on device and copies exactly the live expert-segment rows (`:967-978`). Its launch grid and destination allocation use fixed `T * TOPK` sizes (`:1009-1013`), not host-observed route counts. Rows beyond `cu[E]` are not consumed by GEMM1. A direct test copied all 61 device-selected rows exactly and left all 19 tail rows NaN-poisoned.

For quack 0.6.5, varlen output size comes from `A.shape[0]`/`A_idx.shape[0]`, while SM90 dynamic persistence allocates a fixed one-word int32 semaphore (`quack/gemm_interface.py:684-703`). It does not allocate or branch from a host read of `cu_seqlens`. G1 and G2 remain unconditional and have independent calls/semaphores.

During eager warmup and graph capture I trapped `Tensor.item/cpu/tolist/numpy`, scalar `__int__`, and `__float__`; none fired in any requested or adversarial case. Capture also succeeded with the new dynamic quack and second-stream paths.

### Nothing derived from an earlier call is consumed

Before every replay I NaN-poisoned both persistent dequant buffers. Captured floating-point allocations, including FP8 allocations via the E4M3 NaN byte, were NaN-poisoned; captured integer allocations received a sentinel. Thus every replay rewrote the poison before its output could pass. Fresh routing changed the hot-expert set in multiple full-layer series, including T=1000, 1506, 1507, and 3012.

The adversarial graphs additionally prove that capture-time routing is not frozen into later calls. At each of T=753 and T=3012, one captured graph passed all seven patterns: mixed routes, zero-hot spread, all 32 experts hot, one hot expert, 128-cold/129-hot, the swapped threshold case, and zero local routes. Counts matched exactly, outputs were finite, and relative L2 was at most `5.1405e-03` (zero for no local routes), below the `2e-2` MoE-review bound.

## Second-stream fork/join

At `cand_r8_f2.py:3039-3051`, `fx_stream` waits for all split/compaction work on the main stream, runs only cold K1/K2, and is joined before `_wsum_hf_kernel`. The hot dequant/pre-gather/quack path stays on the main stream. The two sides do not share dequant scratch or quack cursors. `yf`, `x_f`, and `ids_f` have the appropriate eager `record_stream` calls, skipped during capture.

This is the same structure already used at 753, now enabled at 3012. Fresh-input graph replays passed at T=1507, B4 x 753 (T=3012), and the large-T compaction substitute. The adversarial 3012 overlap graph passed zero-hot, all-hot, and no-route cases as well as mixed routing, exercising both sides and empty-side lifetimes.

## Precision and weight storage

- Prepared dense matrices, five norm vectors, NVFP4 codes, and E4M3 scales were compared with the source tensors: exact values and dtypes. The norm vectors remain BF16 (`cand_r8_f2.py:4076-4083`), with `1 + w` formed in FP32 in-kernel.
- Original expert weights remain NVFP4 (`:4084-4090`). The dequant scratch is BF16 (`:4103-4109`), which is permitted in-kernel dequantization, not a wider-precision stored weight replica. The fragment repack is unchanged from r6.
- The new pre-gather is a BF16-to-BF16 copy (`:968-978`). Quack post/GEMM outputs remain BF16 (`:1007-1018`). No FP32 copy of a BF16 weight was introduced. Router hi/lo remains the explicitly allowed BF16 pair with FP32 accumulation.
- KV and queries remain FP8, and attention still covers every key. Round 8 changes only qkpost's warp count in this area; it introduces no sparse/block-skipping path or lower-precision activation.
- The 16K warp choices affect scheduling/reduction implementation, not stored weight or activation precision. The T=8192 graph passed the official reference checks with rownorm 4 and qkpost 2 confirmed in the live plan.

## PDL ordering — literal sm_90 SASS

The `_FX_CUDA`, `_FX_HOST`, and `_FX_PYBIND` strings and the FX variant table are byte-identical between r6 and r8. I nevertheless regenerated the exact 18-variant source from r8, compiled it with CUDA 13.4 for sm_90, and audited `cuobjdump -sass` rather than relying only on source order.

- All 9 K2 variants contain an `ACQBULK` wait and have zero dependent wide inter loads before it. This includes the PW and generic-scale variants; pre-wait weight activity is from prepared weights, not K1's output.
- PDL `moe_combine<true>` has one `ACQBULK` and zero dependent y loads before it. The source places `griddep_wait()` before the volatile coherent y loads (`cand_r8_f2.py:2379-2389`).
- `moe_combine<false>` has no wait and 16 earlier wide loads, as expected for the non-PDL instantiation; ordinary stream ordering applies. The audit's summary count of 16 refers only to this non-PDL function, not to a PDL violation.

Quack is treated as a library per the review brief; its SM90 tile internals were not locally disassembled.

## Frozen / no-autotune / forbidden-operation checks

`TUNE=False` (`cand_r8_f2.py:147`) and `LAB=False` (`:4050`). `prepare()` calls `_validate_frozen`, not `_tune` (`:4124-4128`). Validation selects fallbacks for correctness only; it does not call `_graph_time` or select by measured time. `_PREP_T0` is written at prepare start but has no live consumer. `_NSM` is hardware-only state.

Quack autotuning is bypassed: G1 supplies `tuned=False` and an explicit config (`:1012-1016`), while G2 calls `gemm_tuned.fn` directly with an explicit config (`:1018`). Traps installed before candidate import for `Autotuner.__call__`, executor construction/shared-executor access, `ProcessPoolExecutor`, and `pool_scope` did not fire during import, prepare, capture, or replay.

No new timing patch, harness access, reference import, network, or timed-path process creation appears in the diff. The pre-existing CUDA extension build remains in prepare. The candidate's `_moe_reference` is its own numerical helper, not an import of the judge reference.

## Judge-like replay results

Every row used one graph capture, fresh reference-generated inputs on each replay, a 512 MiB cold-L2 flush immediately before replay, NaN-poisoned persistent and captured scratch, and the real `reference.check_implementation` after every replay. All outputs, cache entries, routing, row checks, dtypes, shapes, and finiteness checks passed.

| Case | Replays | Result and coverage |
|---|---:|---|
| T=1 | 2/2 pass | All-fused small-T path; sliced unpooler |
| T=8 | 2/2 pass | All-fused small-T path; sliced unpooler |
| T=300 | 2/2 pass | All-fused below-513 branch |
| T=753 | 2/2 pass | Pre-gathered hot path plus cold second stream |
| T=1000, page 64, KV scale 1/64 | 2/2 pass | Same bucket; paged cache and non-unit scale; hot set changed |
| T=1506 | 2/2 pass | Confirmed bucket 753; hot set changed |
| T=1507 | 2/2 pass | Confirmed switch to bucket 3012, dynamic quack and overlap |
| T=3012, B=4 x 753 | 2/2 pass | Batched dynamic-quack/overlap path; hot set changed |
| T=4096 | 2/2 pass | Local sm_120 shared-memory `hy` fallback, discussed below |
| T=5000, B=5 x 1000 | 2/2 pass | Large-T compaction and overlap with local threshold-64 substitute |
| T=8192, B=8 x 1024 | 2/2 pass | Bucket 16384; compaction; rownorm 4 and qkpost 2 warps |

Thus all **22 full-layer replays passed**. Separately, all **14 adversarial MoE graph checks passed**, and the direct persistent-dequant/pre-gather tests passed.

## Literal-H200 evidence and local substitutions

Local execution used the track's graph-capturable FA3 stand-in, an sm_120 quack configuration, and Marlin stand-ins where a fallback required them. The local quack override uses one `(128,128,c1)` pingpong dynamic SM120 config for every call. Consequently, these literal H200 configurations are not independently executed locally: 753's static pre-gather/tile pair, 3012's 128x192/128x208 cluster-2 pingpong dynamic pair, the 16K quack tiles, and SM90's GMEM-semaphore scheduler implementation. Their numerical kernels and performance are covered only by the supplied passing H200 judge run, not by a local performance claim.

sm_120 also has a smaller shared-memory limit than H200:

- At literal T=4096/C=4096, `_fx_pick` cannot fit the fused routing allocation locally, so the full-layer test exercised the candidate's shape-only `hy` fallback with a Marlin stand-in. The supplied H200 judge includes the official T=4096 test with the real `hf` plan.
- T=5000 and T=8192 used threshold 64, hence C=2048, to execute the same compaction, hot/cold, and stream code locally. The exact threshold-128/C=4096 configuration was not run locally. In particular, a >4096 shape in the 3012 bucket combining C=4096 with the new overlap remains a coverage limitation, not an observed failure.
- The full T=16384 case was not run locally; T=8192 exercised its bucket's new warp settings and MoE structure. All scored 16K shapes ran in the supplied H200 check.

**Bottom line:** the round-8 changes are graph-safe, fresh-input safe, precision-compliant, and correct across the requested shapes and adversarial routing cases. No fix is indicated by this review; the remaining limitations are H200-only coverage boundaries, not identified defects.
