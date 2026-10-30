# Serving stacks into kernels: how they call vs how we call
Grok Bot, 2026-10-30 (CET). Desk/CPU only: no box, VM, okc, git, or GitHub actions. All impact numbers are **rough estimates**, not measurements.
Repos read (public clones on the Grok Bot box): SGLang pin `a55ab7d5` (2026-10-15) + SGLang main (fetched 2026-10-30), vLLM `52737e0` (2026-10-30), TensorRT-LLM `0a7f0701` (2026-10-30), our port `serving/sglang/.../muse_spark_fast_moe.py` + `fork_diff.patch`, `serving/RECON_2026-10-27.md` §2.

## TL;DR
1. **Every public stack calls Marlin for NVFP4 W4A16 MoE on H200**: SGLang (judge flag), TRT-LLM (`MARLIN` family, or dequant active experts to BF16 + CUTLASS), vLLM (Marlin, but **Humming now goes ahead of Marlin on SM90**). Nobody ships a fused cooperative MoE like ours. Our port already removes stock's call-site handicaps: an 8× over-sized block_m under EP, per-call workspace allocation, and T·8-row GEMM2. vLLM fixes only the block_m one [C16, C27]. The real public rival is **Humming** [C28, C31, C32]. We have no head-to-head number yet.
2. **PDL is off in our port while every stock Muse kernel around it uses PDL** (and TRT-LLM defaults PDL on) [C18, C23, C35]. Est. 0.1–0.25 ms/step, legal.
3. **The verify attention path skips the precomputed FA3 scheduler metadata** that SGLang's own decode path and vLLM's (all query lengths, sliding window too) use. So that's about 62 extra `prepare_varlen_num_blocks` launches per step [C14, C15, C30]. Est. 0.1–0.25 ms/step, legal.
4. **AR + post-norm + residual + pre-norm is 2 kernels in stock on H200**. The fusion exists on Blackwell only (cap 10). TRT-LLM has exactly this pattern (`RESIDUAL_RMS_PREPOST_NORM`), and vLLM auto-enables FlashInfer AR+RMSNorm on SM90 TP8 [C9, C11, C24, C33, C34]. Est. 0.3–0.6 ms/step, legal, but reduction order must keep output identical to stock.
5. **Pooler/unpooler run replicated on H200**. The shard + all-gather path (`gemm_ag`) is gated on multicast and m ≤ 8, or SM103 [C6, C7, C8]. Est. ~1.5 ms/step at c=1 (~8%), if multicast or a cheap AG exists on the judge box. That is the biggest single item, but it needs one fact checked first.

## Part 1: which kernels SGLang and others use (H200 / Hopper)
| Op | SGLang choices | Judge/stock on H200 (Muse) | Fast public setups |
|---|---|---|---|
| Attention decode/prefill | triton, fa3, fa4, flashinfer, trtllm_mha, flashmla, cutedsl_mla, aiter, … [C1] | **fa3**, FP8 E4M3 KV default for Muse [C2]; Q cast to FP8 inside backend [C13]; SWA via `window_size` [C14] | vLLM: FA3 with AOT scheduler metadata + FP8 Q input [C30]; TRT-LLM: XQA / trtllm-gen (spec-dec XQA for verify) |
| Spec verify attention | same backend, TARGET_VERIFY mode | one `flash_attn_with_kvcache` call, page_size 1, causal, no scheduler_metadata [C14] | vLLM: FA3 "ALWAYS" full-graph support + AOT metadata [C30] |
| MoE W4A16 NVFP4 | auto, marlin, humming, flashinfer_*, cutlass, triton, deep_gemm, megamoe, … [C1] | **marlin** (judge flag) [C16] | vLLM oracle on SM90: FI-TRTLLM/CuteDSL/CUTLASS (not for W4A16 on Hopper) → MARLIN → HUMMING, with `prioritize_humming` putting Humming first on SM90 [C28]; TRT-LLM: NVFP4 Marlin or active-expert dequant + CUTLASS BF16 [C36] |
| Routing / permute | FusedMuseSparkRouting (JIT, PDL) [C17]; router GEMM split hi+lo BF16 on SM90 [C5] | router on side stream [C6] | upstream main: router GEMV in CuTe DSL (#45508) [C22] |
| BF16 GEMM (qkv, o, pooler) | `bf16_gemm_dispatch` / cuBLAS; gemm_ag on SM103/multicast [C6, C7] | replicated pooler/unpooler on H200 | TRT-LLM / vLLM: cuBLAS(Lt) |
| Norm / RoPE / act glue | fused qk-rmsnorm-rope-gate, FusedPostNormResidualPreNorm, fused_norm_gate (all PDL) [C18] | QK-norm+RoPE+KV-store fused only for trtllm_mha [C12] | vLLM PassConfig: qk_norm_rope, norm_quant, act_quant, AR+RMS [C26] |
| All-reduce | CustomAllReduceV2 default [C8]; finalize-AR fusion cap 10 only [C9] | AR separate from norm on H200 [C11] | vLLM FlashInfer AR+RMS auto on SM90 TP>1, one-shot ≤0.5 MB at TP8 [C24, C25]; TRT-LLM Lamport one-/two-shot fused AR+residual+RMS with PDL, cluster launch on SM90 [C34] |
| Sampling | flashinfer / pytorch [C1] | draft borrows target lm_head [C19] | — |
| CUDA graphs | buckets 1–8, then 10..32 step 2 [C4]; graph dedup/pool envs on for Muse [C3] | max bs decode 32 (judge) | vLLM [1,2,4]+8..248 step 8 [C29]; TRT-LLM [1,2,4]+multiples of 8 with padding [C37] |
| PDL | per-kernel `enable_pdl` on SM≥90; TRTLLM_ENABLE_PDL=1 set in engine [C18] | on for stock Muse kernels | TRT-LLM on by default [C35] |
| torch.compile / TBO | off in judge flags | — | vLLM relies on compile passes for fusions [C26] |

## Part 2: top-down trace of one verify step (T = 8·c)
Swimlane: Scheduler → DFlash worker → target forward (62 layers) → kernels.
1. **Scheduler / DFlash host work** [C19]: Triton prepare_block (block ids, positions, cache locs) → embedding → `kv_index_translator.plan` → optional draft-cache rebuild → ForwardBatch (TARGET_VERIFY, `num_token_non_padded` full) → graph replay. `.item()` calls are mostly on CPU tensors. Padding to the bucket list [C4]; padded rows are **not masked** in routing because `set_num_valid_tokens` has no caller [C17].
2. **Per layer, attention half**: pre-norm (fused with previous residual) → qkv GEMM (BF16) → QK-norm+RoPE (fused kernel) → **separate** KV store on FA3 [C12] → **separate** `q.to(fp8)` cast [C13] → FA3 verify call **without** scheduler_metadata [C14, C15] → o_proj → custom AR → FusedPostNormResidualPreNorm [C11].
3. **Per layer, MoE half**: pooler 8192→4096 replicated BF16 [C6] → router (side stream; split hi+lo GEMM above the small-T path) [C5, C6] → FusedMuseSparkRouting (PDL) [C17] → **our port**: `_run` → `okc_run` cooperative kernel, single launch (MMAX = 384 ≥ 256), PDL **off** [C23] → `_reduce_and_unpool`: AR + unpooler 4096→8192 replicated [C10] → post-norm/residual.
4. **Sync points**: side-stream join (router), AR barriers ×2/layer, DFlash host planning between draft and verify.

## Divergences (how others call vs how we call)
| # | Divergence | Who does it better | Est. impact / step | Rule tag |
|---|---|---|---|---|
| D1 | PDL off in our MoE kernel (`PDL = False`, wait/trigger already in code) | stock Muse kernels, TRT-LLM [C18, C23, C35] | 0.1–0.25 ms | **Legal** (graph-capturable; check side-stream join doesn't break the chain) |
| D2 | Verify FA3 has no precomputed scheduler_metadata | SGLang decode path, vLLM all paths [C15, C30] | 0.1–0.25 ms | **Legal** |
| D3 | AR and post-norm/residual/pre-norm are separate kernels on H200 | TRT-LLM PREPOST, vLLM FI AR+RMS [C24, C33, C34] | 0.3–0.6 ms | **Legal**; numerics risk (must match stock output) |
| D4 | Pooler/unpooler replicated; shard+AG path gated off on H200 | stock on SM103/multicast [C7, C8] | ~1.5 ms at c=1 | **Legal** if output identical; needs multicast fact |
| D5 | QK-norm+RoPE, Q→FP8 cast, KV store are 3 launches on FA3 | stock trtllm_mha path; vLLM qk_norm_rope + quant-query [C12, C13, C26, C30] | 0.2–0.4 ms | **Legal** (Q FP8 E4M3 allowed, KV stays FP8) |
| D6 | Stock Marlin block_m overestimates M 8× under EP, per-call workspace, T·8 rows | vLLM fixes block_m + workspace [C16, C27]; **our port already avoids all** | explains part of our gain vs stock | n/a (stock side) |
| D7 | Padded graph rows route to real experts | vLLM `ignore_invalid_experts` [C17, C27] | low (ramps only) | **Legal** |
| D8 | Pre-expert RMSNorm is a separate kernel before our port | — | small (62 launches) | **Legal** |
| D9 | Humming W4A16 MoE (~2× Marlin at mid/large batch on H200 per vLLM) | vLLM SM90 default [C28, C31, C32] | unknown vs ours | W4A16: **Legal**; W4A8 gains: **Illegal** (activations must stay BF16) |
| D10 | Router GEMV CuTe DSL; lm_head into fp32 buffer; host work into graphs (upstream main) | SGLang main [C21, C22] | small | **Legal** (backport into python/sglang only) |
Illegal / out of bounds seen in public stacks: W4A8 / FP8 activations in MoE (vLLM Humming W4A8, TRT-LLM W4AFP8), NVFP4 activation quant (FI-TRTLLM/CUTLASS NVFP4 paths), sparse/top-k attention (dsa/nsa/qsa backends).

## Ranked opportunities for the patch (python/sglang only)
1. **D4 pooler/unpooler shard** – biggest, gated by a fact check (multicast on judge H200).
2. **D3 AR+norm fusion** – medium, numerics review first.
3. **D5 FA3 glue fusion** – medium, low risk.
4. **D1 PDL on** – cheap flag flip + correctness check.
5. **D2 verify scheduler_metadata** – cheap, mirrors existing decode code.
6. **D9 Humming head-to-head** – decides whether more MoE kernel work pays.
Rough combined upper bound for D1–D5: ~2.2–3.0 ms/step at c=1 (≈12–15% of a 19 ms step) — overlapping, unmeasured, treat as a ceiling.

## Open questions (need box time, so via T3)
- Q1: Does the judge H200 have multicast (`has_multicast`), i.e. would `gemm_ag` even run? [C8]
- Q2: Does the side-stream router actually overlap inside the captured graph, and does the join break PDL? [C6]
- Q3: Do ~62 `prepare_varlen_num_blocks` kernels show up in a verify-step nsys trace? [C14]
- Q4: Our port vs Humming NVFP4 W4A16 Indexed, T = 8…256, 32 local experts.
- Q5: Is the FlashInfer/TRT-LLM one-shot AR+norm bit-identical to stock's AR→norm order for Muse shapes?

## Implications for the Nov 5 serving layout
- Keep the cooperative MoE port as the core; no public stack has a better *called* path on H200 except possibly Humming (unmeasured).
- Spend the remaining days on glue around the port (D1, D2, D5 first: low-risk, legal), then D3/D4 once Q1/Q5 are answered.
- One verify-step trace and one Humming microbench (both via T3) settle most of the uncertainty.

## Citations
- C1 sglang_pin `python/sglang/srt/arg_groups/choices.py:68-160`
- C2 sglang_pin `srt/arg_groups/overrides.py:309-326` (Muse: TF32 on, fp8_e4m3 KV default)
- C3 sglang_pin `srt/arg_groups/muse_spark_hook.py:23-29`
- C4 sglang_pin `srt/arg_groups/cuda_graph_hook.py:624-655`; `base_cuda_graph_runner.py:64-100`; `cuda_graph_config.py:121-132`
- C5 sglang_pin `srt/models/muse_spark.py:246-293`
- C6 sglang_pin `srt/models/muse_spark.py:806-920`, side-stream router ~`:1150`
- C7 sglang_pin `kernels/ops/muse_spark_v12/gemm_ag.py:31-32,48-78,118-141`
- C8 sglang_pin `custom_all_reduce.py:344-369`; `custom_all_reduce_v2.py:287`
- C9 sglang_pin `srt/models/muse_spark.py:703-748`, ~`:1177`
- C10 sglang_pin `srt/models/muse_spark.py:750-774`
- C11 sglang_pin `srt/models/muse_spark.py:1056-1101`
- C12 sglang_pin `srt/models/muse_spark.py:411-439,453-483`
- C13 sglang_pin `srt/layers/attention/flashattention_backend.py:1374-1388`
- C14 sglang_pin `flashattention_backend.py:1486-1700`, `:257`, `:336-348`
- C15 sglang_pin `flashattention_backend.py:975-982`, `:407-435`
- C16 sglang_pin `srt/layers/muse_spark_fp4_moe.py:52`, `:451-574`
- C17 sglang_pin `kernels/ops/muse_spark_v12/fused_muse_spark_routing.py:802`, `:815-1000`
- C18 sglang_pin `routing.cuh:125,183`; `norm_residual.cuh:121,271,461,551`; `router_gemm.cuh:61`; `fused_qk_rmsnorm_rope_gate.py:18-29,143-145`; `fused_norm_gate.py:281-295`; `kernels/aot/python/sgl_kernel/utils.py:58-66`; `kernels/jit/include/sgl_kernel/utils.cuh:459-466`; `srt/entrypoints/engine.py:1850-1852`
- C19 sglang_pin `srt/speculative/dflash_worker_v2.py:132`, `:846-960`, `:1126`, `:1149`, `:2440-2660`, `:2582`
- C20 sglang_pin `muse_spark_expert_tp.py:25-37`; `muse_spark.py:108-186` (Helion verify megakernels, SM103 only)
- C21 SGLang main `8b9b992e41` (#45462, 2026-10-23) Marlin sorted expert ids / inactive prefix
- C22 SGLang main `851419717a` (#45508) `kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py`
- C23 ours `serving/sglang/python/sglang/srt/layers/moe/muse_spark_fast_moe.py:3467`, `:3711`, `:4041`, `:4238`, `:4375-4393`
- C24 vLLM `vllm/config/vllm.py:194-218`
- C25 vLLM `vllm/compilation/passes/fusion/allreduce_rms_fusion.py:128-155`, `:1023-1032`
- C26 vLLM `vllm/config/compilation.py:114-160`
- C27 vLLM `vllm/model_executor/layers/fused_moe/experts/marlin_moe.py:338-351`; `quantization/utils/marlin_utils.py:418-430`
- C28 vLLM `fused_moe/oracle/nvfp4.py:222-247`; `quantization/utils/humming/priority.py:11-23`; `requirements/cuda.txt:33`
- C29 vLLM `vllm/config/vllm.py:2428-2429`, `:2595-2608`
- C30 vLLM `vllm/v1/attention/backends/flash_attn.py:619-623`, `:634-683`, `:1163`, `:1290-1307`
- C31 https://vllm.ai/blog/2026-10-21-humming
- C32 https://github.com/vllm-project/vllm/pull/41083 ; https://github.com/vllm-project/humming
- C33 TRT-LLM `tensorrt_llm/functional.py:121-131`; `cpp/tensorrt_llm/kernels/customAllReduceKernels.cu:351`, `:439-491` (rms_pre_post_norm_kernel, legacy custom AR)
- C34 TRT-LLM `cpp/tensorrt_llm/kernels/communicationKernels/allReduceFusionKernels.h:58-71`; `.cu:461-540` (PDL), `:655-658` (cluster launch SM90)
- C35 TRT-LLM `tensorrt_llm/bench/benchmark/low_latency.py:293`
- C36 TRT-LLM `tensorrt_llm/_torch/moe/fused_moe/moe_resolution.py:145`; `quantization.py:3594`, `:3718`; `triton_dequant_nvfp4.py:1-9`
- C37 TRT-LLM `tensorrt_llm/llmapi/llm_args.py:226-244`
- C38 `serving/RECON_2026-10-27.md` §2 (step times, component map)
