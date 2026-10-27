# Independent second-opinion pre-submit review — `cand_r4_f4.py`

**VERDICT: CLEAN — I found no submission-blocking correctness or rules issue.**

Reviewed the exact file with SHA-256 `3eb8bc3ded61bb04374d1e483fe6f11b0bfa09c3386cd0519b4f6e0d291341b1`, against `cand_f1_nw.py`. I did not run `okc` or modify the candidate.

## Issues

None.

## Prior fixes survived

### BF16 norm weights remain BF16

`problems/prefill_layer/cand_r4_f4.py:2008-2015` keeps all five source norm vectors in BF16 and forms `1 + w` only after conversion to FP32 inside the compute kernels (`:465`, `:550`, `:555`, `:964`). The Marlin-facing effective weight is separately BF16 at `:2015`.

I ran `prepare()` and checked both dtype and values against the original weights: all five are exact BF16 copies. Dense matrices are also exact BF16 copies. The only FP32 tensors directly in the prepared top-level state are the FP32 router/bias and global scales, FP32 residual coefficients, and the FP32 RoPE inverse frequencies; none is an upcast BF16 norm weight.

### KV-tail zero-fill is intact and effective

At `cand_r4_f4.py:573-580`, loads are masked by `j < cache_seqlens[b]` with `other=0`, while stores cover every `j < S`. Thus valid rows are copied and the contiguous-KV tail is actively zeroed rather than left uninitialized.

I directly exercised `_kv_gather_kernel` with two requests, 64-token pages, lengths 70 and 129, and NaN-filled FP8 outputs. Every valid byte matched the paged source and every tail byte became zero. This covers uneven tails, not just the scored page-1 cases.

### The `T <= 8` unpooler slice matches the reference

`cand_r4_f4.py:1098-1102` computes only `unpooler[:1024]` and zero-fills the other columns, matching `reference.py:468-472`. Two fresh-input graph replays passed the real `reference.check_implementation` for every `T=1,2,3,4,5,6,7,8`, plus `T=9` as the boundary. This included page-64, outlier, and `kv_scale=1/64` coverage. The small-T router, cache, residual, hidden, and routing checks all passed.

## Round-4 graph-safety and fresh-input audit

### The hybrid split is device-side and value-independent on the host

The current histogram is read only by GPU kernels:

- `_hsplit_kernel` and `_hcnt_kernel` (`cand_r4_f4.py:936-955`) derive cold/hot route IDs and hot counts on device.
- `_qalign_kernel` and `_qscatter_kernel` (`:856-884`) build `cu_seqlens`, token indices, per-row scales, and `posmap` on device.
- `_wsum_h_kernel` (`:957-979`) selects the quack or Marlin row per route on device.

The only host branch in `_moe_hybrid` is `T <= choice[1]` at `:1013`, which depends solely on the static token shape. At `T=3012`, both `_marlin_y` and `_quack_y` are called unconditionally (`:1023-1024`), including zero-cold and zero-hot cases. Their output allocations have fixed `T * 8` row extents; no allocation, grid choice, or Python branch reads a per-call expert count.

The Marlin wrapper is the same graph-captured call sequence as the baseline, merely given `lidc`; its block-size loop depends on `num_tokens`, not routing values (`:990-1008`). Quack receives `cu_seqlens_m` as a device tensor. Its output shapes come from the fixed `A_idx.shape[0]`, and the pinned SM90 configuration is static-persistent (`:887-916`), not selected from live counts.

During capture I trapped `Tensor.item/cpu/tolist/numpy`, scalar `int/float/bool` conversions, and `torch.cuda.synchronize`; none fired. I then replayed one captured hybrid graph through cold-only, disjoint single-hot, threshold-crossing, zero-route, and all-hot distributions. This would expose a host decision frozen from the capture-time distribution.

| Routing at T=3012 | Local routes | Hot experts | Largest expert | MoE relative L2 |
|---|---:|---:|---:|---:|
| Spread, all cold (max 95) | 3012 | 0 | 95 | 4.753e-03 |
| All routes on expert 0 | 3012 | 1 | 3012 | 5.011e-03 |
| All routes moved to expert 31 | 3012 | 1 | 3012 | 5.030e-03 |
| Counts 129 / 128 / 127 | 384 | 1 | 129 | 4.855e-03 |
| Swapped counts 128 / 129 / 127 | 384 | 1 | 129 | 4.877e-03 |
| No local routes | 0 | 0 | 0 | 0 |
| All 32 experts hot | 24096 | 32 | 756 | 5.135e-03 |

Every case matched the FP32-accumulation torch MoE reference within 2% and was finite. Separately, the candidate's real-router prepare validation reported exact per-expert counts on all six fresh routings for each of `qk` and `hy` (no `!cnt` failures). The 128/129 cases explicitly verify the intended `>128` hot threshold.

The quack-only path also passed a captured `T=8000` series: zero routes (exact zero output), all routes on expert 0 (`5.011e-03`), then all routes moved to expert 31 (`5.030e-03`).

### Dequant scratch is rebuilt for the current call, not reused

The timed `predeq` path is inactive: `TUNED` contains no `deqside` entry, so `_plan_for` returns false at `cand_r4_f4.py:1143-1144` and `_layer` leaves `predeq=False` at `:1078`. Consequently `_quack_y` executes both dequant launches on every call at `:907-910`, using the current full histogram for `qk` and the current hot-only histogram for `hy`.

`_dequant_kernel` skips only experts whose current device count is zero (`:588-596`). Cold hybrid experts instead go directly through Marlin's NVFP4 bank. Original packed weights and FP8 block scales remain cloned at their original dtypes (`:2017-2020`); `q_b13`/`q_b2` are only views of the BF16 scratch (`:2036-2040`).

Before every replay I NaN-poisoned both persistent scratch buffers. I also NaN/sentinel-poisoned every `torch.empty`/`empty_like` allocation inside the captured graph, so unused output rows could not silently reuse a previous replay. Selected currently routed/hot experts were then checked bitwise against `_torch_decode` for both `w13` and `w2`; all matched. Expert-0-to-31 routing swaps and zero-route replays passed after this poisoning. I found no path that consumes a previous call's scratch or outputs.

### Precision is preserved

- GEMM1's custom epilogue scales the FP32 accumulator pair before `swiglu` (`cand_r4_f4.py:846-849`). Its `post` activation is explicitly BF16 (`:911`).
- GEMM2's `y` is explicitly BF16 (`:915`), and `gs2` is applied in FP32 in the weighted sum (`:973`, or `:925-926` for quack-only).
- Marlin remains on its NVFP4 path. The BF16 dequant scratch is regenerated inside the timed call as permitted; there is no FP32 weight replica.
- KV storage stays FP8 (`:513-526`). Full and sliding attention still use the whole context/window (`:652-669`); no sparse-attention path was added.

## Frozen / no-autotune / no-process evidence

`TUNE=False` is literal at `cand_r4_f4.py:127`. `prepare()` calls `_validate_frozen`, not `_tune` (`:2043-2047`). The frozen validation makes choices only from correctness failures; it does not call `_graph_time` or select by timing. Later synthetic calls compile the scored variants but perform no sweep.

Quack autotuning is not invoked:

- GEMM1 supplies both `tuned=False` and an explicit config at `:913-914`. In quack's `EpiMod.__call__`, this makes `use_tuner` false.
- GEMM2 calls `gemm_tuned.fn` directly with an explicit config at `:916`, bypassing the `Autotuner.__call__` benchmarking wrapper.
- The lower JIT uses a process pool only when a pool is active; the autotuner activates it in its benchmarking `pool_scope`, which these calls never enter.

I installed runtime traps for quack's autotune entry point, `Autotuner.__call__`, and process-executor construction before importing the candidate. None fired during import, frozen validation, capture, or any replay; the shared executor remained uncreated. No reference import, network, subprocess, timing patch, or harness access appears in the candidate.

## Judge-like replay results

Each row used one graph capture, two fresh reference-generated inputs, a 512 MiB cold-L2 flush before every replay, NaN-poisoned scratch and captured allocations, and the real `reference.check_implementation` after every replay. Errors below are the worst of the two replays; the corresponding bound is shown. Routing and new-KV checks passed as well.

| Case | Frozen MoE path | Residual update error / bound | Hidden error / bound | Result |
|---|---|---:|---:|---|
| T=1..9 (2 each) | bucket 753 | 7.228e-02 / 0.150 | 5.096e-02 / 0.127 | 18/18 pass |
| T=753 | bucket 753 | 5.411e-02 / 0.133 | 3.472e-02 / 0.085 | 2/2 pass |
| T=1500 | bucket 753 | 5.398e-02 / 0.130 | 3.488e-02 / 0.084 | 2/2 pass |
| T=2048 | hybrid | 2.310e-02 / 0.052 | 1.525e-02 / 0.034 | 2/2 pass |
| T=3012 | hybrid | 5.356e-02 / 0.130 | 3.462e-02 / 0.084 | 2/2 pass |
| T=4096 | hybrid | 3.966e-02 / 0.092 | 2.583e-02 / 0.060 | 2/2 pass |
| T=8000 | quack | 2.082e-02 / 0.049 | 1.384e-02 / 0.032 | 2/2 pass |
| T=16384 | quack | 2.029e-02 / 0.048 | 1.344e-02 / 0.032 | 2/2 pass |

The large-T inputs were strongly skewed: at `T=16384`, one replay had 23,697 local routes over 12 experts with 15,392 on the largest; at `T=8000`, another had 11,651 routes over 12 experts with 7,545 on the largest. Thus the replay coverage includes both spread and highly concentrated real router outputs, in addition to the manual adversarial MoE distributions.

## Literal-H200 evidence and local substitutions

Check `1f1d5972f2894d14` passed 5/5 tests and every timed repetition of all eight scored shapes at 1.278065x (`problems/prefill_layer/profiles/cand_r4_f4.1f1d5972f2894d14.txt:1-19`). Its log confirms that the literal `qk` and `hy` choices passed their prepare-time graph validation without falling back (`problems/prefill_layer/profiles/cand_r4_f4.1f1d5972f2894d14.log:1-3`). The profiles show the expected quack GEMM1/GEMM2, hot-only dequant, cold Marlin, and combined weighted sum on the actual H200 path.

Locally, quack 0.6.5 ran on sm_120 with a 128x128 sm_120 config because the literal SM90 tiles are not native to this GPU. FA3 used a graph-capturable torch stand-in, and Marlin (unavailable locally) used a graph-safe fused-NVFP4 stand-in with the same per-route BF16 output contract. I therefore do **not** claim local execution of the literal SM90 configs or Marlin; those are covered by the passing H200 check. All new routing, scratch-lifetime, poison, hot/cold-switch, and reference-check logic passed locally with these substitutions.

**Bottom line:** the round-4 changes are graph-capturable, fresh-input safe, precision-compliant, and correct across the requested scored/nearby, skewed, and small-T coverage. No fix is indicated by this review.
