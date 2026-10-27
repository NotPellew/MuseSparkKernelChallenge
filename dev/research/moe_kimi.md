# NVFP4 W4A16 MoE on H200: research report

## Scope and evidence labels

This answers `dev/research/BRIEF_moe.md` for team NotPellew. I read the repository, the exact public source revisions below, and recent public benchmark material. I did **not** run `okc`, alter any existing repository files, or execute/build any downloaded source. No H200 timing was available locally; the local GPU is sm_120, so all predicted H200 gains are explicitly marked inferred.

- **[V] verified-from-source**: directly read in the cited source, or arithmetic on the cited judge/profile numbers. File and function/line are given.
- **[I] inferred**: an estimate, porting hypothesis, or extrapolation. These are not measured results and must be validated with cold-L2 CUDA-graph replay and fresh routings on H200.

Source revisions used: FlashInfer `946200de1ae9` (tag `v0.7.0.post1`), DeepGEMM `cbe1727eacd` (the image's exact commit), SGLang `a55ab7d5ae1` (the image's exact commit), Humming `db930afa2256`, Chord `7ca91d84a66`, TensorRT-LLM `4ccdca1e849`, vLLM `224b2f54f19`, and HPC-Ops `2a2e2656243` (closest public source; the image's short hash `gab1a402` was not retrievable).

## Executive answer

1. **[V] There is no drop-in, in-image replacement that satisfies all four requirements at once: NVFP4 weights, BF16 activations, SM90, and this task's per-expert RMSNorm before top-k combine.** The only fully compatible expert GEMM path already in the image is the incumbent SGLang NVFP4 Marlin path. FlashInfer's `mm_bf16_fp4` excludes SM90; its SM90 CUTLASS W4A16 MoE is MXFP4 (UE8M0 per 32), not this NVFP4 format (E4M3 per 16 plus FP32 expert scale); DeepGEMM MegaMoE is SM100-only, and its SM90 FP4 paths do not accept BF16 activations.
2. **[V] There is, however, an immediately useful in-image kernel for K3.** SGLang's `FusedPostExpertNormWeightedSumTRTLLM` supports SM90, vectorized BF16 input, CTA clusters, PDL, and joint reduction of up to four expert sums. The incumbent K3 uses one CTA per token and accounts for 7–13% of GPU time. This is the cheapest experiment.
3. **[V] The best public implementation match is Humming, not DeepGEMM.** Humming has an explicit `GROUPED_CONTIGUOUS` test with BF16 activations, E2M1 weights, E4M3 scales per 16, and a tensor secondary scale. Its ModelOpt path preserves those fields rather than requantizing them. Chord adds measured H200 scheduling improvements: WGMMA `wait<1>`, 2–4 CTAs/SM windows, semi-static small-token scheduling, and shape-aware Stream-K.
4. **[I] The route to 2.3× is therefore: quick K3 win, then port Humming's exact-NVFP4 grouped machinery and Chord's schedules into the existing K1/K2 while retaining the incumbent's fused SwiGLU and PDL.** Do not spend the next iteration on Blackwell APIs, a full megakernel, or generic Marlin/Machete substitution. The main engine must raise effective weight bandwidth from 1.2–2.3 TB/s to roughly 3.4–4.0 TB/s; launch savings alone cannot reach the goal.

## 1. What the target requires

The judge score is the geometric mean of per-shape speedups. **[V]** From `problems/moe_w4a16/profiles/cand_tune3_frozen.b8e6315041e5495d.txt:10-17`, the current geometric mean is 1.589×. A uniform 2.3× is sufficient but not necessary.

| bs | SGLang µs | incumbent µs | 4.8 TB/s floor µs | current speedup | current/floor | time for uniform 2.3× |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 77.49 | 36.88 | 11.42 | 2.10× | 3.23× | 33.69 |
| 8 | 142.45 | 88.84 | 37.32 | 1.60× | 2.38× | 61.93 |
| 16 | 191.57 | 132.96 | 52.52 | 1.44× | 2.53× | 83.29 |
| 32 | 204.80 | 167.78 | 70.76 | 1.22× | 2.37× | 89.04 |
| 128 | 460.03 | 279.44 | 101.34 | 1.65× | 2.76× | 200.01 |
| 256 | 620.02 | 375.48 | 108.94 | 1.65× | 3.45× | 269.57 |

**[I] A more useful milestone is the following non-uniform point, which computes to 2.3002×.** It is a target for validation, not a claim that public libraries already achieve it.

| bs | milestone µs | reduction from incumbent | resulting SGLang speedup |
|---|---:|---:|---:|
| 1 | 28 | 24.1% | 2.77× |
| 8 | 60 | 32.5% | 2.37× |
| 16 | 95 | 28.5% | 2.02× |
| 32 | 110 | 34.4% | 1.86× |
| 128 | 190 | 32.0% | 2.42× |
| 256 | 250 | 33.4% | 2.48× |

**[V]** The profile also says where independent gains are available (`...txt:19-71`): K1 is 54–60%, K2 32–34%, and K3 7–13% of kernel time. K3 alone costs 4.9, 9.0, 11.6, 26.5, 29.9, and 27.7 µs at bs 1, 8, 16, 32, 128, and 256 respectively. Thus bs 32 and bs 256 deserve the most GEMM work, while K3 is a meaningful independent lever rather than a 1 µs cleanup.

## 2. In-image APIs: exact verdicts

### 2.1 FlashInfer `mm_bf16_fp4`: not Hopper-capable in this image

**[V]** The exact v0.7.0.post1 signature is:

```python
mm_bf16_fp4(a, b, b_descale, alpha=None, *, backend,
            out_dtype=None, out=None, block_size=16, enable_pdl=True)
prepare_bf16_fp4_weights(b, b_descale, alpha=None, *, backend, block_size=16)
```

Both backend requirement decorators allow only compute capabilities `[100, 103, 110, 120, 121]`; SM90 is absent ([`gemm_bf16_fp4.py:_cudnn_bf16_fp4_requirement` and `_cute_dsl_bf16_fp4_requirement`, lines 64–121](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/flashinfer/gemm/gemm_bf16_fp4.py#L64-L121)). The public operation is dense `a @ dequant(b).T * alpha`, BF16 activation and BF16/FP16 output, not grouped GEMM and no SwiGLU/combine ([`mm_bf16_fp4`, lines 215–274](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/flashinfer/gemm/gemm_bf16_fp4.py#L215-L274)). `prepare` expects a 128x4-swizzled FP8-E4M3 scale buffer and returns a backend-specific weight/scale layout ([lines 130–204](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/flashinfer/gemm/gemm_bf16_fp4.py#L130-L204)).

**Verdict [V]: no SM90 call is possible, so there is no meaningful bs 1–256 performance estimate.** It is not a candidate even for porting Marlin-style grouped calls.

### 2.2 FlashInfer CUTLASS SM90 W4A16: real kernel, wrong FP4 contract for this task

**[V]** FlashInfer does have an SM90 mixed-input MoE: `CutlassW4A16Config` is explicitly “MXFP4-weight × BF16-activation” and `_CUTLASS_W4A16_ARCHS = (90,)` ([`api.py:459-460`](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/flashinfer/fused_moe/api.py#L459-L460) and [`CutlassW4A16Config`, lines 1004–1042](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/flashinfer/fused_moe/api.py#L1004-L1042)). Its high-level restrictions are precomputed routing, `do_finalize=True`, no expert parallelism or shared experts, and hidden/intermediate divisible by 128. The low-level entry is `cutlass_fused_moe(input, token_selected_experts, token_final_scales, fc1_expert_weights, fc2_expert_weights, output_dtype, quant_scales, ..., use_w4_group_scaling=True, activation_type=ActivationType.Swiglu, use_fused_finalize=True, ...)`; the complete signature and workspace API are at [`core.py:1262-1300` and `core.py:1442-1472`](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/flashinfer/fused_moe/core.py#L1262-L1300).

**[V]** The incompatibilities are decisive:

- Its prepare function generates packed E2M1 plus **UE8M0 scales per 32**, then interleaves them ([`prepare_cutlass_w4a16_weights`, lines 1626–1683, and `_quantize_mxfp4_linear`, lines 1577–1623](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/flashinfer/fused_moe/prepare.py#L1577-L1623)). The native launcher fixes `group_size = mxfp4_group_size` and `ElementScale = float_ue8m0_t` ([`moe_gemm_tma_ws_mixed_input_launcher.inl`, lines 181–188](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/launchers/moe_gemm_tma_ws_mixed_input_launcher.inl#L181-L188)); `mxfp4_group_size = 32` ([`mixed_input_utils.hpp:30`](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/csrc/nv_internal/tensorrt_llm/cutlass_extensions/include/cutlass_extensions/detail/collective/mixed_input_utils.hpp#L30)).
- **[I]** E4M3-per-16 scales cannot be losslessly converted to UE8M0-per-32 scales without changing weight values or adding a different scale path. Feeding the challenge's scale bytes as UE8M0 is numerically wrong. Requantizing to MXFP4 would violate the requirement to preserve the supplied NVFP4 weights.
- The high-level runner requires fused finalize, but this task needs RMSNorm **before** weighted combine. That is the same reason SGLang's own TRT-LLM route requests unfinalized output and calls a custom finalize ([SGLang `muse_spark_fp4_moe.py:1-12`](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/srt/layers/muse_spark_fp4_moe.py#L1-L12)).

**Verdict [V]: not callable as a correct replacement, despite being SM90 W4A16.** Its implementation is nevertheless the best in-image reference for register-A WGMMA and TMA; see §4.2. There is no honest direct latency estimate. An NVFP4 port would require changing the scale element, group layout, scale conversion, and per-expert global-scale epilogue, plus exposing unfinalized GEMM2 output.

**[V]** For completeness, FlashInfer's `cute_dsl_fused_moe_bf16` is SM90 and fuses SwiGLU/finalize, but explicitly says unquantized BF16/FP16 weights only ([`sm90_fused_moe.py:328-350`](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/flashinfer/fused_moe/cute_dsl/sm90_fused_moe.py#L328-L350)); `CutlassNvfp4Config` and `CutlassHummingConfig` quantize activations internally and therefore fail the task's BF16-activation rule ([`api.py:1046-1058` and `api.py:1332-1338`](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/flashinfer/fused_moe/api.py#L1046-L1058)).

### 2.3 DeepGEMM: no compatible SM90 W4A16 entry

**[V]** `bf16_mega_moe(y, l1_weights, l2_weights, sym_buffer, ..., activation='swiglu', ...)` requires BF16, contiguous K-major weights and dispatches only `arch_major == 10`; every other architecture reaches `DG_HOST_UNREACHABLE("Unsupported architecture")` ([`mega/__init__.py:329-359`](https://github.com/deepseek-ai/DeepGEMM/blob/cbe1727eacd9ad704795584ce1421dd1f5a8d67e/deep_gemm/mega/__init__.py#L329-L359), [`csrc/apis/mega_moe.hpp:387-488`](https://github.com/deepseek-ai/DeepGEMM/blob/cbe1727eacd9ad704795584ce1421dd1f5a8d67e/csrc/apis/mega_moe.hpp#L387-L488), especially the layout checks at lines 415–426). The caller must supply the symmetric-buffer activation/routing/workspace layout. It fuses SwiGLU and EP communication, not this task's custom per-expert RMSNorm. It is both the wrong architecture and the wrong weight dtype.

**[V]** `cublaslt_nvfp4_gemm_nt(a=(a_data,a_sf), b=(b_data,b_sf), d, c=None)` requires **both** operands as contiguous K-major packed FP4, with scales in the cuBLASLt tiled byte layout `[ceil(MN/128), ceil(K/64), 32, 4, 4]` ([`csrc/apis/gemm.hpp:855-886`](https://github.com/deepseek-ai/DeepGEMM/blob/cbe1727eacd9ad704795584ce1421dd1f5a8d67e/csrc/apis/gemm.hpp#L855-L886)). It is a dense GEMM, with no grouped SwiGLU or custom combine. `fp8_fp4_gemm_nt` and its grouped forms accept FP8 activations on SM90 or FP4 activations on SM100, not BF16 activations ([`csrc/apis/gemm.hpp:161-226`](https://github.com/deepseek-ai/DeepGEMM/blob/cbe1727eacd9ad704795584ce1421dd1f5a8d67e/csrc/apis/gemm.hpp#L161-L226)). The masked BF16 grouped GEMM does run SM90 but requires BF16 A and B ([`csrc/apis/gemm.hpp:740-770`](https://github.com/deepseek-ai/DeepGEMM/blob/cbe1727eacd9ad704795584ce1421dd1f5a8d67e/csrc/apis/gemm.hpp#L740-L770)); materializing BF16 weights in `prepare` would violate the weight-storage rule.

**Verdict [V]: no compatible call or meaningful performance estimate.** `bf16_mega_moe` is not an SM90 option, and FP4/FP8 activation alternatives are outside the rules.

### 2.4 HPC-Ops, TileLang, CUTLASS DSL, and SGLang Marlin

- **[V] HPC-Ops:** the public operator catalog lists grouped FP8 and fused FP8 MoE; 4-bit is roadmap work, not a current W4A16 implementation ([`README.md:154-165` and `README.md:235-239`](https://github.com/Tencent/hpc-ops/blob/2a2e26562433a8ba4b504858f1c938eb7612c901/README.md#L154-L165)). vLLM's adapter likewise asserts FP8 weights ([`hpc_moe.py:28-44`](https://github.com/vllm-project/vllm/blob/224b2f54f19d44bfb96edfe16c6343c7495853d3/vllm/model_executor/layers/fused_moe/hpc_moe.py#L28-L44)). **No candidate.**
- **[I] TileLang and CUTLASS DSL:** these are implementation frameworks, not ready NVFP4 W4A16 MoE implementations. I found no callable SM90 grouped NVFP4×BF16 entry in the checked sources. They remain viable implementation vehicles, but there is no library latency to estimate.
- **[V] SGLang Marlin:** the judge baseline is the compatible incumbent: `prepare_moe_nvfp4_layer_for_marlin`, two `moe_wna16_marlin_gemm` calls, separate `silu_and_mul`, and Triton post-expert norm (`problems/moe_w4a16/baseline.py:62-151`). Replacing it with itself offers no gain.
- **[V] Newer upstream TensorRT-LLM Marlin is not a hidden single-kernel MoE win.** `marlin_nvfp4_moe_gemm` supports SM89–SM99 and BF16×NVFP4 ([`marlin_nvfp4_moe_gemm.cu:249-267`](https://github.com/NVIDIA/TensorRT-LLM/blob/4ccdca1e8492444848a6dfb29f38913354f45a32/cpp/tensorrt_llm/kernels/marlin/marlin_nvfp4_moe_gemm.cu#L249-L267)), but `MarlinFusedMoEBase.run_moe` still performs two GEMMs, a separate activation, and a separate top-k sum ([`base.py:355-437`](https://github.com/NVIDIA/TensorRT-LLM/blob/4ccdca1e8492444848a6dfb29f38913354f45a32/tensorrt_llm/_torch/moe/fused_moe/marlin/base.py#L355-L437)). It does not implement this per-expert RMSNorm and is not exposed by the judge image as a faster alternative.

## 3. Ranked implementation plan and expected gains

All gains below are **[I] estimated reductions in total per-shape latency relative to the incumbent**, not speedups relative to Marlin and not additive. “Step 1” and “Step 3” are alternatives for the finalize; Step 2 already includes much of Step 4's scheduling work. Difficulty means implementation and validation risk, not just lines of code.

| ranked step | bs 1 | bs 8 | bs 16 | bs 32 | bs 128 | bs 256 | difficulty |
|---|---:|---:|---:|---:|---:|---:|---|
| **1. Replace/rewrite K3 using in-image CuTeDSL finalize** | 5–10% | 5–9% | 4–7% | 6–10% | 3–6% | 0–3% | low–medium |
| **2. Port exact-NVFP4 Humming grouped engine + Chord schedules** | 10–25% | 15–30% | 15–30% | 20–35% | 20–35% | 20–35% | high |
| **3. Move z and SSQ into K2; lightweight combine (alternative to Step 1)** | 4–8% | 4–8% | 3–6% | 5–9% | 2–5% | 1–4% | medium |
| **4. Small-M split-K/persistent scheduling and memory/i-cache polish** | 5–15% | 5–15% | 3–10% | 3–10% | 0–5% | 3–8% | medium |
| **5. Cooperative single-kernel mega** | -5–10% | -5–10% | -5–10% | -5–10% | -5–10% | -5–10% | high; not recommended now |

### Step 1 — use the in-image clustered RMSNorm/combine, or port its reduction scheme

**What is verified [V].** The incumbent launches `moe_combine` with `grid = token count`, 512 threads per token (`cand_tune3_frozen.py:645-718`, launch at lines 888–898). At bs 32 that is only 32 CTAs, and each performs eight separate expert reductions. The in-image SGLang class is:

```python
FusedPostExpertNormWeightedSumTRTLLM(
    topk=8, hidden_dim=4096, eps=1e-8, weight_first=True, cluster_size=None)
```

It supports BF16/FP16/FP32 tensors, FP32 accumulation, vectorized 128-bit accesses, and PDL ([`fused_post_expert_norm_weighted_sum_trtllm.py:83-145` and `forward_cute_dsl`, lines 209–345](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/kernels/ops/muse_spark_v12/fused_post_expert_norm_weighted_sum_trtllm.py#L209-L345)). On SM90 it defaults to cluster 8 for M≤32 and cluster 4 for M≤128 ([lines 260–267](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/kernels/ops/muse_spark_v12/fused_post_expert_norm_weighted_sum_trtllm.py#L260-L267)). Its kernel processes four experts per group and uses `_joint` to reduce them together, including DSMEM reduction across CTAs ([`fi_trtllm_moe_finalize_with_rmsnorm_cutedsl.py:474-519`, `kernel`, lines 833–963](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/kernels/ops/muse_spark_v12/fi_trtllm_moe_finalize_with_rmsnorm_cutedsl.py#L833-L963)).

**Concrete integration [I].** Change K2's `y` to BF16 (the SGLang baseline already uses BF16 `cache3`, `baseline.py:132-150`), then call with:

- `gemm2_output = y.view(M*8, 4096)` in the incumbent's direct pair layout;
- `expanded_idx_to_permuted_idx[p] = p` for a local route, else `-1`, computed fresh from each call's `topk_ids` (do not cache it in `state`);
- `expert_weights = topk_weights.float()`;
- `rms_norm_weight = (1 + post_norm_w).to(torch.bfloat16)`;
- preallocated BF16 `output [M,4096]`, `ar_workspace=None`.

Warm each `(M, cluster_size, dtype, PDL)` variant in `prepare` because `_get_compiled_kernel` caches by these parameters ([`fi_trtllm...py:1032-1112`](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/kernels/ops/muse_spark_v12/fi_trtllm_moe_finalize_with_rmsnorm_cutedsl.py#L1032-L1112)). Keep graph nodes below the 1024-block PDL guard (`fused_post_expert...py:34-52`). If the framework wrapper proves awkward under capture, port `_joint` and the cluster decomposition into the existing CUDA `moe_combine`; that is a small change compared with replacing the GEMMs.

**Why the gain is plausible [I].** Clustering increases parallelism at small M, joint reduction removes most serial expert reductions, and BF16 halves K2 output and K3 input traffic. The estimates in the table correspond to roughly 50–80% K3-time savings at bs 1–32, 40–70% at bs 128, and little to 30% at bs 256, where the default cluster is 1 and the existing kernel already has more CTAs. Validate BF16 output accuracy even though the baseline uses it; the incumbent currently keeps FP32 `y` and has substantial accuracy headroom (`problems/moe_w4a16/NOTES.md:41-43`).

### Step 2 — port the exact-NVFP4 Humming grouped engine and Chord's H200 schedules

**[I]** This is the main path to 2.3×. It should replace the **engine inside K1/K2**, not the task's outer three-stage structure.

#### 3.2.1 Why Humming is the exact numeric match

**[V]** Humming's MoE test `grouped-contiguous-nvfp4` leaves `a_dtype` at the default BF16 and sets `b_dtype=float4e2m1`, `bs_dtype=float8e4m3`, `weight_scale_group_size=16`, and `weight_scale_2_type="tensor"` ([`tests/kernels/humming/test_moe.py:26-60` and `test_moe.py:96-103`](https://github.com/vllm-project/humming/blob/db930afa2256cba49b3e46c0589323c3e80b0bfb/tests/kernels/humming/test_moe.py#L96-L103)). Its ModelOpt schema describes exactly packed uint8 `[N,K/2]`, E4M3 `[N,K/16]`, and FP32 tensor scales ([`schema/modelopt.py:39-94`](https://github.com/vllm-project/humming/blob/db930afa2256cba49b3e46c0589323c3e80b0bfb/humming/schema/modelopt.py#L39-L94)). `_convert_humming` retains the FP32 secondary scale when it is per expert ([lines 96–142](https://github.com/vllm-project/humming/blob/db930afa2256cba49b3e46c0589323c3e80b0bfb/humming/schema/modelopt.py#L96-L142)); the epilogue loads that scale by `expert_id` ([`epilogue/pipeline.cuh:161-172`](https://github.com/vllm-project/humming/blob/db930afa2256cba49b3e46c0589323c3e80b0bfb/humming/include/humming/epilogue/pipeline.cuh#L161-L172)).

**[V]** Its direct entry is `humming_gemm(layer_config, inputs, weight, weight_scale, ..., outputs, sorted_ids, expert_ids, num_tokens_padded, expert_layout, locks, top_k, valid_shape_m)` ([`ops/gemm.py:45-100`](https://github.com/vllm-project/humming/blob/db930afa2256cba49b3e46c0589323c3e80b0bfb/humming/ops/gemm.py#L45-L100)). `GROUPED_CONTIGUOUS` uses per-expert offsets and a persistent tile scheduler ([`scheduler.cuh:153-235` and `get_next_block`/`get_streamk_next_block`, lines 254–324](https://github.com/vllm-project/humming/blob/db930afa2256cba49b3e46c0589323c3e80b0bfb/humming/include/humming/scheduler.cuh#L153-L235)). Weight repack is lossless layout transformation (`transform_humming_weight`, [`transform.py:292-425`](https://github.com/vllm-project/humming/blob/db930afa2256cba49b3e46c0589323c3e80b0bfb/humming/transform.py#L292-L425)); scales are transposed/permuted in `transform_humming_weight_scale` ([lines 477–527](https://github.com/vllm-project/humming/blob/db930afa2256cba49b3e46c0589323c3e80b0bfb/humming/transform.py#L477-L527)).

**[V]** Humming is a GEMM library, not a complete drop-in for this task: it does not fuse this SwiGLU or this custom RMSNorm/combine. A direct port of the full call sequence would add an activation kernel and expanded GEMM1 traffic. Therefore, use its grouped GEMM structure and dequant/scheduling inside the incumbent's already fused K1, and keep K3 or Step 1.

#### 3.2.2 Large and medium routed counts: WGMMA with register-A dequant, not another mma.sync clone

**[V]** Humming's WGMMA path loads packed weights into registers, dequantizes there, applies group scales, and issues WGMMA with activations from shared memory ([`WGMMA::transform_b` and `WGMMA::issue`, `wgmma.cuh:82-180`](https://github.com/vllm-project/humming/blob/db930afa2256cba49b3e46c0589323c3e80b0bfb/humming/include/humming/mma/wgmma.cuh#L82-L180)). This is the same operand orientation that Machete explains is required when dequantizing before tensor-core issue: WGMMA can source register values only for operand A, so weights must be A and the computation transposed ([`machete_mainloop.cuh:8-25`](https://github.com/vllm-project/vllm/blob/224b2f54f19d44bfb96edfe16c6343c7495853d3/csrc/quantization/machete/machete_mainloop.cuh#L8-L25)). The current kernel already has the right orientation but uses `mma.sync` and small token tiles, so the meaningful change is **larger-M WGMMA tiles and dequant amortization**, not “WGMMA for its own sake.”

**[V]** Chord shows the next scheduling change: keep one WGMMA group in flight (`wait<1>`) while loading and dequantizing the next stage, then drain with `wait<0>`; it reports 3–6% on gate/up and 1–5% on down ([`docs/optimizations.md:28-38`](https://github.com/novitalabs/chord/blob/7ca91d84a66baea66181af99bab6aace04d39589/docs/optimizations.md#L28-L38)). Its native code has the corresponding `ptx::warpgroup_wait<1>()` in `sm90_w4a16_gemm.cuh` ([lines 499–508](https://github.com/novitalabs/chord/blob/7ca91d84a66baea66181af99bab6aace04d39589/chord_kernels/operator/include/deep_gemm/impls/sm90_w4a16_gemm.cuh#L499-L508)). Chord also measures +3–13% and +5–14% from a bounded 2-CTAs/SM window ([`docs/optimizations.md:51-56`](https://github.com/novitalabs/chord/blob/7ca91d84a66baea66181af99bab6aace04d39589/docs/optimizations.md#L51-L56)).

**[I] Implementation:** for bs 16–256, use one weight tile to serve a materially larger token tile than the current adaptive 8/16/32 rows, so each E2M1→BF16 conversion is reused across more MMA work. Use double-buffered dequant registers and WGMMA `wait<1>`, and cap occupancy only in the measured latency-bound windows. Start with bs 16 and bs 32, where the current speedups are lowest, then bs 128/256. Do not instantiate a large CUTLASS configuration matrix: cold instruction fetch is already a measured cost, and bs 256's current K1 is 75 KB (`problems/moe_w4a16/NOTES.md:64-66`).

#### 3.2.3 Small batches: retain swap-AB, add the missing semi-static and split-K schedules

**[V]** The incumbent already uses weights as A and tokens as B with `mma.sync.m16n8k16`, so Chord's basic swap-AB idea is not new (`cand_tune3_frozen.py:66-84` and `task_body`, lines 287–453). Chord's remaining useful ideas are specific: tile 0 is unconditional and only later 8-token tiles are predicated, giving ptxas a static scheduling anchor; that measured 186 vs 216 µs against a fully dynamic schedule at 9–15 tokens/expert ([`docs/optimizations.md:122-129`](https://github.com/novitalabs/chord/blob/7ca91d84a66baea66181af99bab6aace04d39589/docs/optimizations.md#L122-L129)). Its decode table uses block-M 8/16/24 by tokens per expert and 4 CTAs/SM ([lines 140–147](https://github.com/novitalabs/chord/blob/7ca91d84a66baea66181af99bab6aace04d39589/docs/optimizations.md#L140-L147)).

**[I] Implementation:** make the first populated tile statically issued in the incumbent's `phase_loop`/`task_body`, guard only subsequent tiles, and sweep the Chord-like token windows without forcing a single physical layout across all shapes. For bs 1 and bs 8, split K further (the incumbent currently reaches KS=4) or split a hot expert's work across CTAs until the grid and bytes in flight meet the H200 lab's ≥264-CTA or ≥32 KB/SM threshold (`dev/h200_lab/RESULTS.md:15-16`). At bs 16/32, select split-K from actual output-tile count; disable it once M×N tiles fill the machine, because Chord finds 1–4% losses from unnecessary split/reduction overhead ([`docs/optimizations.md:58-62`](https://github.com/novitalabs/chord/blob/7ca91d84a66baea66181af99bab6aace04d39589/docs/optimizations.md#L58-L62)). Hot-expert split-K is primarily a small-batch and highly skewed-routing tool, not a universal switch.

#### 3.2.4 TMA, multicast, persistent scheduling, and dequant cost

**[V]** FlashInfer's SM90 mixed-input launcher demonstrates the production form of the same architecture: TMA loads with optional multicast, register-A mixed-input WGMMA, and a grouped schedule ([`moe_gemm_tma_ws_mixed_input_launcher.inl:255-266` and load loop 750–833](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/launchers/moe_gemm_tma_ws_mixed_input_launcher.inl#L750-L833)). Its mainloop statically requires A in registers and B from shared-memory descriptors ([`sm90_mma_array...mixed_input_.hpp:311-326`](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/csrc/nv_internal/tensorrt_llm/cutlass_extensions/include/cutlass_extensions/gemm/collective/sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp#L311-L326)). Humming's scheduler likewise provides persistent grouped mapping and Stream-K only for tail waves.

**[I] Implementation:** use TMA for weight and scale tiles when it raises sustained in-flight bytes, with a producer warp/warpgroup and a deep enough ring to reach ≥32 KB/SM. Use activation multicast across N-tile CTAs where legal; this saves L2 activation traffic, not the dominant cold-DRAM weight traffic, so it is a second-order gain. Keep a persistent flat `(expert, token tile, N tile, K slice)` work queue so hot experts cannot strand the last wave. Convert E2M1 and apply E4M3 scale in registers, and apply the FP32 global scale once in the epilogue. Do not dequantize weights to a BF16 global-memory tile: that increases weight traffic and violates the purpose of the format.

**[V] Dequant references:** Marlin uses bit placement plus `__hmul2` for E2M1→BF16 ([vLLM `dequant.h:434-470`](https://github.com/vllm-project/vllm/blob/224b2f54f19d44bfb96edfe16c6343c7495853d3/csrc/quantization/marlin/dequant.h#L434-L470)); the incumbent's L11 layout already reduces this to five shifts plus six LOP3 per eight codes and an exact scale path (`problems/moe_w4a16/NOTES.md:32-38`). There is no native FP4 WGMMA on SM90, so LUT/`prmt` micro-optimization remains useful but is subordinate to occupancy, conversion reuse, and pipeline depth.

#### 3.2.5 What public performance does—and does not—imply

**[V]** Chord's H200 decode tables reach roughly 3.0–3.4 TB/s at 8–64 tokens/expert, with gate/up+down gains of 1.16–1.35× over public Humming's grouped path ([`docs/performance.md:101-119`](https://github.com/novitalabs/chord/blob/7ca91d84a66baea66181af99bab6aace04d39589/docs/performance.md#L101-L119)). Its indexed H200 path reports 1.17–1.33× over the matching public Humming baseline ([`docs/performance.md:46-59`](https://github.com/novitalabs/chord/blob/7ca91d84a66baea66181af99bab6aace04d39589/docs/performance.md#L46-L59)). Humming's newer broad benchmark reports roughly 2× Marlin in several medium/large H200 cases and explicitly uses cold-L2 independent GEMM timing ([vLLM blog, “WnA16” and SVG metadata](https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-10-21-humming.md)).

**[I]** These numbers support 3.4 TB/s as an ambitious but credible engine target, not a guarantee of 2.3× here. Chord uses INT4 group-32 weights and different N/K and expert counts; Humming's chart uses MXFP4, 256 experts, gate/up N=1024/K=7168 and down N=7168/K=512, unlike this task's 32 local experts and N=8192/4096 with K=4096. Therefore the 20–35% estimates in the ranked table assume successful conversion of the mechanisms, not direct reuse of the published ratios. At roughly 3.4–4.0 TB/s plus the K3 win, the §1 milestone is plausible; at 2.5–3.0 TB/s, expect closer to 2.0–2.2×.

### Step 3 — move `z = y*(1+w)` and SSQ into K2, not a full megakernel

**[V]** The incumbent already contains the required device code in its mega path: K2 computes `z` and per-pair `ssq` with FP32 atomics (`cand_tune3_frozen.py:399-426`), and the later combine only applies route weight × `rsqrt(ssq/H + eps)` and sums (`lines 617-641`). This proves the arithmetic decomposition is available in-repository, although the full mega variant did not win (`problems/moe_w4a16/NOTES.md:22`).

**[I] Implementation:** enable that SSQ epilogue in ordinary K2, zero `ssq` before K2, and make K3 a simple weighted sum over `z`. Consider BF16 `z` to halve traffic after checking accuracy. This removes norm-weight multiplication and all SSQ reductions from K3 without a grid-wide barrier. It is an **alternative to Step 1**, not an additional gain to add to it. Retain the best measured finalize; do not combine the estimated percentages.

**[I] Do not prioritize a cooperative single-kernel MoE now.** The existing mega still needs two grid barriers and rereads `z`, while PDL already overlaps partial grids. With graph nodes around 1 µs and GEMMs at only 1.2–2.3 TB/s, global synchronization and a large SASS image are more likely to hurt than help. Revisit a single kernel only after K1/K2 are memory-saturated and K3 is proven to be the remaining bottleneck. The −5–10% entry in the table denotes possible regression as well as possible gain.

### Step 4 — finish with split-K, L2, and instruction-cache tuning

**[I] Concrete order:**

1. **bs 1/8:** increase split-K or hot-expert duplication until enough independent loads are active. The H200 lab shows 132 CTAs ×16 KB gives only 2.0–2.8 TB/s, whereas ≥264 CTAs or ≥32 KB/SM reaches 4.2–4.4 TB/s (`dev/h200_lab/RESULTS.md:15-16`). This is a hard scheduling requirement, not generic “more occupancy.”
2. **bs 16/32:** tune split-K separately for W13 and W2. W13's deep K can justify it; W2 may already have enough M×N tiles. Use the same Stream-K gating logic as Chord rather than always splitting.
3. **All shapes:** prefetch W2 into L2 during K1, and compare `evict_first` for weights that have no reuse against preserving activations. Sweep under the judge's cold-L2 graph replay, not eager execution. These are small expected gains, so they belong after the engine change.
4. **bs 256:** shrink the 75 KB K1 toward the measured ~32 KB instruction-fetch regime. Remove cold dynamic width paths or split them into separate compact instantiations. The measured lab cost is about 2 µs at 32 KB and 31 µs at 128 KB (`dev/h200_lab/RESULTS.md:18-23`), so a 3–8% shape-level estimate is credible if the current kernel is fetch-heavy. Fewer variants also reduce the risk of exceeding the 300 s prepare budget.

## 4. Assessment of the other techniques named in the brief

### 4.1 Marlin and Machete

**[V]** Marlin's MoE kernel already uses striped M×N scheduling, split-K with locks, asynchronous multi-stage loads, register dequantization, and BF16 MMA ([`marlin_template.h:225-265`](https://github.com/vllm-project/vllm/blob/224b2f54f19d44bfb96edfe16c6343c7495853d3/csrc/moe/marlin_moe_wna16/marlin_template.h#L225-L265), slice setup at 356–397, pipelines at 879–964). It is a reasonable baseline, not a new direction.

**[V]** Machete is a dense mixed-input GEMM API, not a grouped/fused MoE API ([`Readme.md:23-45`](https://github.com/vllm-project/vllm/blob/224b2f54f19d44bfb96edfe16c6343c7495853d3/csrc/quantization/machete/Readme.md#L23-L45)). Its main innovation is prepacking weights to WGMMA fragments for wide shared-memory loads, with weights as register-A ([`machete_mainloop.cuh:8-25`](https://github.com/vllm-project/vllm/blob/224b2f54f19d44bfb96edfe16c6343c7495853d3/csrc/quantization/machete/machete_mainloop.cuh#L8-L25)). There is no Machete MoE implementation in the searched vLLM tree.

**[I] Expected direct gain: zero.** Do not replace a working grouped kernel with 32 independent dense Machete calls. Reuse its layout reasoning only if the Humming port needs another register-layout option. The incumbent already follows the important register-A orientation.

### 4.2 TRT-LLM mixed-input CUTLASS (the FlashInfer SM90 path)

**[V]** Technically strong pieces are present: TMA and optional multicast, grouped scheduling, register-A dequant, and fused MoE epilogues. Its scale conversion and groupwise scaling happen in `scale_convertor` and `apply_groupwise_scale` ([`sm90_mma_array...hpp:852-898`](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/csrc/nv_internal/tensorrt_llm/cutlass_extensions/include/cutlass_extensions/gemm/collective/sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp#L852-L898)).

**[I] Port value is real but secondary to Humming.** To use it correctly, one must implement E4M3-per-16 scale conversion, repartition scale storage for 16-value groups, and apply the FP32 global scale per expert, then disable finalize for the custom norm. That is a substantially larger and colder-instruction-footprint project than reusing Humming's already exact schema. Use its TMA/multicast code as a reference rather than starting with its full CUTLASS build.

### 4.3 TensorRT-LLM's newer NVFP4 Marlin

**[V]** It is NVFP4 W4A16 with E4M3 block scales and a **BF16** global-scale pointer, but is still two Marlin GEMMs plus separate activation and combine ([`marlin_nvfp4_moe_template.h:276-278`](https://github.com/NVIDIA/TensorRT-LLM/blob/4ccdca1e8492444848a6dfb29f38913354f45a32/cpp/tensorrt_llm/kernels/marlin/marlin_nvfp4_moe_template.h#L276-L278) and [`marlin_nvfp4_moe_gemm.cu:198-221`](https://github.com/NVIDIA/TensorRT-LLM/blob/4ccdca1e8492444848a6dfb29f38913354f45a32/cpp/tensorrt_llm/kernels/marlin/marlin_nvfp4_moe_gemm.cu#L198-L221)). It also converts FP4 by bit placement and BF16 multiply, not native FP4 compute ([`marlin.cuh:267-314`](https://github.com/NVIDIA/TensorRT-LLM/blob/4ccdca1e8492444848a6dfb29f38913354f45a32/cpp/tensorrt_llm/kernels/marlin/marlin.cuh#L267-L314)). **[I] Expected gain over the incumbent is small and not worth a new dependency.** It does not solve the custom RMSNorm, does not deliver a single-kernel MoE in the sense required here, and would need precision validation if adapted to this task's FP32 expert scales.

### 4.4 Single-kernel MoE and fused W2 combine

**[I]** A fully fused kernel is only attractive after eliminating the memory-latency deficit. The existing mega's grid-wide barriers inhibit the cross-CTA scheduling needed to saturate HBM, and its large instruction image is a liability. The better order is K2-SSQ or clustered finalize first, then reassess. A fused finalize cannot eliminate the mathematical need for all H values before computing a route's RMSNorm; any “no reread” claim must ensure every output tile remains on-chip until all other tiles for that route finish, which risks deadlock or excessive residency constraints.

### 4.5 Options ruled out by the task rather than by performance

- **[V]** FP4/FP8 activation paths (DeepGEMM `fp8_fp4`, FlashInfer NVFP4/Humming, TRT-LLM native NVFP4) violate “activations stay BF16 where SGLang keeps BF16” (`problems/moe_w4a16/TASK.md:72-78`).
- **[V]** Materializing BF16 weights in `prepare` for DeepGEMM BF16 grouped or FlashInfer BF16 MoE violates the weight-storage rule (`problems/moe_w4a16/TASK.md:75-77`).
- **[I]** Requantizing NVFP4 to MXFP4 or INT4 is not lossless and is not an acceptable substitute for an E4M3-per-16 scale path.

## 5. Recommended validation sequence

1. **[I] K3 A/B first:** implement Step 1, check BF16 correctness on all five hard tests plus scored and nearby shapes, then graph-capture and replay fresh inputs. Record K3 time separately; if it is not a clear win, implement Step 3 instead.
2. **[I] Engine spike on bs 16 and bs 32:** build one compact Humming-style WGMMA variant and one current-MMA variant, compare against the incumbent under cold L2. Measure effective weight bandwidth, grid count, in-flight bytes, and SASS size before expanding to all shapes.
3. **[I] Add Chord's semi-static small-M schedule and KS/hot-expert sweep for bs 1/8; then bs 128/256 with larger WGMMA tiles.** Check the required `bs 128 dist=skewed` case and bs 257, not just the scored routing.
4. **[I] Freeze only winning compact variants and rerun paired median ratios.** A 2.3× result requires the aggressive end of Step 2, not merely the presence of Humming/TRT-LLM code. Treat the §1 milestone as the acceptance target and do not add the alternative gains arithmetically.

## Bottom line

**[I] Highest-confidence route:** spend a small experiment on the in-image clustered finalize, then invest in a compact exact-NVFP4 Humming/Chord engine with fused SwiGLU and PDL. Use the FlashInfer CUTLASS source for TMA/multicast details, not its incompatible MXFP4 API. Avoid new dependencies for DeepGEMM, Machete, or upstream Marlin. A strong implementation should plausibly move the score into the 2.0–2.2× range; reaching ≥2.3× specifically requires about 3.4–4.0 TB/s effective weight bandwidth plus the K3 savings and reduced small-batch tails.
