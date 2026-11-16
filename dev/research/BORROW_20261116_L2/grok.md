# Borrow search, grok, 2026-11-16, lever L2

Search only. Nothing here was timed on our H200. Every number is **CLAIMED** by its source, or arithmetic on public shapes, unless marked otherwise. No measurement in this note.

Judge base is SGLang `297e54fd` (v0.5.23). Line numbers below are from that commit unless a later commit is named. Licenses are the GitHub license API on 2026-11-16: SGLang Apache-2.0, vLLM Apache-2.0. TensorRT-LLM, Megatron-LM, and PyTorch returned `NOASSERTION`, so those are ideas only.

Public checkpoint shapes used for the byte arithmetic (`text_config` in the tiny-model ref of `meta-models/Muse-Spark-Open-816B-A42B-NVFP4`): `hidden_size` 8192, `moe_hidden_size` 4096. Each replicated GEMM is `8192 × 4096 × 2 = 64 MiB` of BF16 weight. The headroom note's "~67 MB" is the same pair.

## Answer first

1. **Copy the token-shard helpers, and do not turn the flag on.** [layernorm_sp.py](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/layers/layernorm_sp.py) `sp_entry_scatter` (L111-128) and `sp_exit_gather` (L131-143). Apache-2.0. A replicated `[T, H]` is padded with `ceil_align` to a multiple of TP, sliced locally (`tensor_split`), and later `all_gather_into_tensor` plus `narrow` drops the pad. That is the L2 row shard for the pooler and the unpooler. **Effort:** small, inside `MuseSpark1xMoE` only. **Risk:** `--enable-layernorm-sp` must stay off. The hook requires `--moe-runner-backend flashinfer_trtllm` ([layernorm_sp_hook.py](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/arg_groups/layernorm_sp_hook.py) L167-170), and Marlin raises in `forward_dispatched` ([muse_spark_fp4_moe.py](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py) L270-276): "Launch without sequence-parallel prefill on SM80-SM90." Setting `sp_active` also sends the MoE into `_forward_sp_experts` (muse_spark.py L888-918), which is FlashInfer A2A or MegaMoE, not v2e's Marlin path. L2 has to shard the two GEMMs while `sp_active` stays false.

2. **Gate it the way `--layernorm-sp-min-tokens` gates full SP.** [PR #48947](https://github.com/sgl-project/sglang/pull/48947), commit `a8ff994853` (2026-11-12, Apache-2.0). Small EXTEND passes are slower sequence-parallel than replicated, because the collectives cost about the same per layer at every size. On their GB300 TP4 / EP4 MegaMoE + DFLASH run, replicated was faster below 1024 tokens (**CLAIMED** −14.4% TTFT at 128 tokens, −17.3% at 256, −7.0% at 512, about a tie at 1024-1280). The threshold must be a captured prefill CUDA-graph bucket, or at or above the largest bucket: inside the graph the entry sees the bucket, and the exit outside the graph sees the real count. `runs_sp` at the base (L76-85) is EXTEND only, and the docstring says a Python write of `sp_active` inside the captured region is stale on replay. **Effort:** the same predicate, local to the two GEMMs, EXTEND and `T` above the custom-all-reduce crossover. **Risk:** a threshold that is not a capture bucket replays the wrong path. Their number is GB300 MegaMoE, not H200 Marlin.

3. **Call NCCL reduce-scatter and all-gather, not CustomAllReduce and not `gemm_ag`.** `GroupCoordinator.reduce_scatter_tensor` (parallel_state.py L1134-1151) and `all_gather_into_tensor` (L1363-1372). On CUDA the reduce-scatter goes to PyNCCL or c10d. Custom all-reduce v2 is a different op: default cap `SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB` is documented as 16 MB (custom_all_reduce_v2.py L114-125). Legacy custom all-reduce caps at 8 MiB (`_MAX_CAR_SIZE = 8192 * 1024`, custom_all_reduce.py L42). `gemm_ag_supported` ([muse_spark_all_gather.py](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/kernels/ops/communication/muse_spark_all_gather.py) L50-83) is a column split of a replicated GEMM through the multicast push workspace: `m <= 512`, and for `m > 8` it also requires world 4 or 8, `N in {4096, 8192}`, and compute capability `(10, 3)`. The pooler call site repeats the SM103 check (muse_spark.py L811-817). That is lever L3, not L2. There is no `tensor_model_parallel_reduce_scatter` in communication_op.py; the group method is the one SP already uses. **Effort:** three collectives around the existing GEMMs. **Risk:** at sizes that still fit custom all-reduce, NCCL reduce-scatter can lose to the stock all-reduce. At T = 16384 the expert tensor is 128 MiB BF16, already past both custom caps, so stock is already NCCL there.

4. **vLLM's Inkling prefill is the same shape, measured on a different model.** [Blog](https://vllm.ai/blog/2026-11-12-inkling2-small), [thread](https://x.com/vllm_project/status/2120992730134520226) (2026-11-12). Apache-2.0 for vLLM code; the blog is the claim. Under TP every rank was repeating the short conv, residual mix, and RMSNorm on all tokens. They reduce-scatter, run that work on one slice, and all-gather before the next GEMM. **CLAIMED** −22% of an 8K prefill step at TP4 and −26% at TP8, and 1.3-1.9 GiB freed per GPU. Hardware in the recipe is GB200, not H200, and the repeated work is not Muse's 64 MiB pooler. The older fusion doc ([v0.19.1](https://docs.vllm.ai/en/v0.19.1/design/fusions/)) says `enable_sp` does not itself speed the model up: it exists so AsyncTP (`fuse_gemm_comms`) can overlap the GEMM with the collective, **CLAIMED** 7-10%. That overlap keeps the full FLOP count. L2's win is skipping 7/8 of two replicated GEMMs, which column-parallel fused GEMM does not do. A later Chinese mirror **CLAIMS** the pass only turns on for SM90 and `hidden_size >= 8192` above `sp_min_token_num`. The current English fusions page no longer lists `enable_sp`, so that gate is not something to copy blindly. **Effort:** idea plus the min-token lesson. **Risk:** porting the Inductor pass fights our patch cap and does not shard `nn.Linear` pooler weights.

5. **Keep the shard closed before the layer returns, so DFLASH and verify stay on the replicated stream.** At the base, DFLASH aux taps are gathered back only when `runs_sp` is true, and the comment says the draft wants every prompt token in replicated order (muse_spark.py L1303-1318, `set_dflash_layers_to_capture` L1336-1340). Verify is `TARGET_VERIFY`, not `EXTEND`, so `runs_sp` is false. L2 should all-gather the unpooler output before `MuseSpark1xMoE.forward` returns. Then the residual, the aux taps, and the verify pass never see a shard. Full upstream SP is the other design: it leaves the stream sharded across the whole layer and depends on that gather. **Effort:** none beyond item 1, if the all-gather is inside `_reduce_and_unpool`. **Risk:** a shard that leaks past the MoE changes DFLASH and the next layer's attention. [#48947](https://github.com/sgl-project/sglang/pull/48947) still runs DFLASH on GB300 with the flag on, but only because the gather exists, and their accuracy is **CLAIMED** gsm8k 97.35-97.65% against 97.57-97.73% stock on short prompts that took the replicated path.

## What L2 should do, given the code

Stock order in `MuseSpark1xMoE` at `297e54fd`, with `sp_active` false:

- Pooler, full T, replicated weight: `bf16_gemm_dispatch` (L819-821). `gemm_ag` does not run on H200.
- Router and pre-expert norm on that full tensor. The norm is per row.
- Experts. With TP8/EP8, `moe_tp_size` is 1 (expert TP of the torch MoE is rejected unless the checkpoint is int4, L479-484). Each rank's local experts write a partial `[T, 4096]`. `_reduce_and_unpool` (L715-739) all-reduces that, then the unpooler GEMM to `[T, 8192]`.

L2, only for EXTEND above the gate:

1. Each rank GEMMs its `T/8` rows of the pooler (same weight, same row math).
2. All-gather `[T, 4096]` so v2e's expert path still sees every token.
3. Replace the expert all-reduce with reduce-scatter along rows. Each rank then holds the summed `[T/8, 4096]`.
4. Unpooler on those rows, then all-gather `[T, 8192]`.

Pre-expert RMSNorm can stay on the local rows before the pooler all-gather. It does not cross a TP sum. The post-expert norm stays where stock puts it, inside the expert, before the sum across experts. Do not norm the reduce-scatter output before that sum is complete (team rule O1/N2). The unpooler is a GEMM after the row's sum.

`sp_active` stays false the whole time. Otherwise the Marlin path is not the one that runs.

## Bytes, CLAIMED, not measured

Per rank, ring lower bound, TP8, BF16:

| Collective | Tensor | Bytes moved |
|---|---|---|
| Stock all-reduce | `[T, 4096]` | `2 × (7/8) × T × 4096 × 2` |
| L2 all-gather pooler | `[T, 4096]` | `(7/8) × T × 4096 × 2` |
| L2 reduce-scatter | `[T, 4096]` | `(7/8) × T × 4096 × 2` |
| L2 all-gather unpooler | `[T, 8192]` | `(7/8) × T × 8192 × 2` |

L2 moves twice the stock all-reduce. The new term is the unpooler gather: today that GEMM is local after the all-reduce and sends nothing. At T = 16384, stock is 224 MiB/rank and L2 is 448 MiB/rank. The headroom note's "~0.6 ms extra" is the same order as 224 extra MiB if the link actually delivers a few hundred GB/s. It is still **CLAIMED**. If the collectives serialize with the remaining 1/8 GEMM, the 7/8 FLOP cut (2.2 TFLOP replicated, about 1.9 TFLOP saved) can shrink or disappear. cuBLAS may also pick another algorithm on `T/8` rows than on `T` rows. Same math per row, not the same rounding.

Captured buffers, if the prefill graph holds the max chunk: 128 MiB for `[16384, 4096]` and 256 MiB for `[16384, 8192]`. **CLAIMED** inside the +2 GB cap, and they compete with v2e's scratch if both are live.

## Pitfalls

- **CUDA graph.** `runs_sp`'s docstring (L79-81): do not trust `get_forward().sp_active` outside the captured region. #48947's bucket rule is the one that matches entry and exit. A host `if T > N` inside the captured forward is baked into the graph. Put the decision on the bucket size, or keep the branch outside capture. NCCL collectives are capturable when the same communicator and stream are used. Custom all-reduce has its own capture path (`_IS_CAPTURING` in parallel_state.py) and does not implement this reduce-scatter.
- **Custom all-reduce vs NCCL.** Prefill expert outputs above the 16 MB v2 cap already use NCCL. Decode and small verify fit custom all-reduce and must not enter L2. H200 NVLink does not make `gemm_ag` legal: the capability check is `(10, 3)`.
- **Padding.** `sp_entry_scatter` zero-pads to a multiple of 8. 16384 divides evenly. A 753-token extend is 753 mod 8 = 1, so pad to 760 and `narrow` back. Chunked prefill is one EXTEND per chunk; pad that chunk, not the whole prompt. Padding rows have to be zero on every rank or the reduce-scatter sum is wrong. Drop them before the result is returned.
- **DFLASH and verify.** Verify and decode stay on the replicated path if the gate is EXTEND-only, matching `runs_sp`. Small chunks, prefix-cache hits, and short follow-ups are the cases #48947 measured as slower. Do not leave aux hidden states sharded. Historical DFLASH docs also turned the overlap scheduler off ([#23553](https://github.com/sgl-project/sglang/pull/23553) review note; [#16818](https://github.com/sgl-project/sglang/pull/16818) shipped spec-v1 only). Two-batch overlap is lever L10, not this one, and v2e's single scratch already refuses it.
- **Attention DP and pipeline parallel.** The hook rejects both for full SP (L172-190). L2 uses the TP group only. Do not invent a DP-attention variant. The DP path (`_forward_dp_attention`, L751) all-reduces a gathered global batch and is a different layout.

## Full list

### SGLang, Apache-2.0, code we can adapt with attribution

| Item | Where | What it gives | Use |
|---|---|---|---|
| Entry scatter and exit gather | `layernorm_sp.py` L111-143 at `297e54fd` | Pad, local slice, all-gather, drop pad | **Code.** The L2 shard. |
| `runs_sp` | L76-85 at the base; token argument added in `a8ff994853` | EXTEND only; later, only above a token threshold | **Code.** The gate. Decode and verify omit the count and never enter. |
| `column_parallel_g_matmul` / `row_parallel_gbar_matmul` | `layernorm_sp.py` L206 and L238 | Fused all-gather+GEMM and GEMM+reduce-scatter via `torch.ops.symm_mem`, or a CUTLASS path for flagged Muse linears | **Not the pooler.** Those linears are column- or row-parallel. The pooler weight is replicated (`nn.Linear`, full `N` on every rank). Fusing comm into it does not divide the FLOPs by 8. |
| Group collectives | `parallel_state.py` `reduce_scatter_tensor` L1134, `all_gather_into_tensor` L1363; wrappers in `communication_op.py` have all-gather (L80) and no reduce-scatter wrapper | The calls L2 should make | **Code.** Use the group, not a new communicator. |
| Min-tokens commit | [#48947](https://github.com/sgl-project/sglang/pull/48947) `a8ff994853`. Files: `layernorm_sp.py`, `muse_spark.py`, `arg_groups/fields/parallel.py`, `layernorm_sp_hook.py`, `layer_boundary/stage.py` | Why small extends stay replicated, and the capture-bucket invariant | **Code** for the check. **CLAIMED** GB300 numbers above. Not a flag we can pass on the Marlin launch. |
| Original LayerNorm SP | [#30915](https://github.com/sgl-project/sglang/pull/30915) (MartinHua, merged around 2026-08). arXiv:2205.05198 | All-reduce equals reduce-scatter plus all-gather, same bytes, norms run on `1/tp` of the tokens | **Idea**, already in the base. **CLAIMED** on that PR: 2×H100 prefill 0.28173 to 0.27180 s (−3.5%); 2×B200 −5.6%, and the fused symmetric-memory kernels were the win (plain collectives were neutral); an earlier 8×H100 revision **CLAIMED** −16.5% prefill and −27.7% activation on Qwen3-32B at 32K. Qwen3 dense, not Muse, not our H200. |
| Marlin refusal and the runner check | `muse_spark_fp4_moe.py` L270-276; hook L140-170 | Proof the flag cannot be enabled on H200 Marlin. MegaMoE wants SM100 and, when selected, breakable prefill graphs (hook L74-92 in the current tree; the base already requires `flashinfer_trtllm`) | Do not port MegaMoE or the A2A dispatcher. |
| `gemm_ag` | `kernels/ops/communication/muse_spark_all_gather.py` L33-83; pooler L811-817; unpooler L731-737 | Column-sharded GEMM plus multicast gather, m ≤ 512, SM103 for the 4096/8192 case | Out for L2. It is L3. |
| DFLASH gather | muse_spark.py L1303-1318 | Replicated token order for the draft | Leave it unused by keeping L2 inside the MoE. |
| Breakable prefill graph | [SGLang blog](https://www.sglang.io/blog/breakable-cuda-graph), 2026-08-27. **CLAIMED** up to 1.93× prefill vs eager, BCG 1.70×, on gpt-oss-120b TP4 and on GB300 | How a captured prefill can split around an op that will not capture | **Idea.** #48947's server command uses `--cuda-graph-backend-prefill breakable`. Whether the H200 judge does is not something this search measured. A graph break around the three collectives is the fallback if capture rejects NCCL. |
| Prefill context parallel | [docs](https://docs.sglang.io/docs/advanced_features/prefill_cp), 2026-11-12 | Attention tokens split across a CP group, KV all-gather. A Qwen3 example is Hopper, CP2 × TP2 × EP4 | Different lever. It does not shard the pooler. Docs say the CP × breakable-graph path wants `zigzag`, `trtllm_mha`, PP=1. Not a Muse H200 recipe. |
| Two-batch overlap | [#4068](https://github.com/sgl-project/sglang/pull/4068), DeepSeek / DeepEP | Overlap one batch's collective with another's GEMM | L10. Comments on A100/A10 said the overlap was hard to see. Do not stack it into the L2 patch. |

### vLLM, Apache-2.0

| Item | Where | What it gives | Use |
|---|---|---|---|
| Inkling sequence-parallel prefill | [blog](https://vllm.ai/blog/2026-11-12-inkling2-small), [X](https://x.com/vllm_project/status/2120992730134520226) | **CLAIMED** −22% / −26% on 8K prefill, TP4 / TP8, GB200. The repeated work is conv + residual + RMSNorm, then an all-gather into the next GEMM | Closest public measurement of "stop repeating token-local work." Not our GEMMs, not H200. |
| `enable_sp` and AsyncTP | [v0.19.1 fusions](https://docs.vllm.ai/en/v0.19.1/design/fusions/). Passes were `vllm/compilation/passes/fusion/sequence_parallelism.py` and collective fusion. [#25277](https://github.com/vllm-project/vllm/issues/25277) | SP rewrites all-reduce + RMSNorm into reduce-scatter + local norm + all-gather so AsyncTP can fuse. **CLAIMED** AsyncTP 7-10%. SP alone is the setup, not the win. Issue discusses padding `num_tokens` to TP versus uneven reduce-scatter, and piecewise compile breaking on dynamic shapes | **Idea.** Do not depend on torch.compile. Our patch is eager Python around two GEMMs. |
| All-reduce + RMSNorm fusion, current docs | [fusions](https://docs.vllm.ai/en/latest/design/fusions/) `fuse_allreduce_rms` | Hopper and Blackwell, small `num_tokens`, FlashInfer. **CLAIMED** 5-20%. Max fused tensor 64 MB for TP2 | The opposite end of the size range from L2. Do not fuse a norm into the expert reduction. |
| NVFP4 all-gather GEMM | [#41882](https://github.com/vllm-project/vllm/pull/41882) | Fuses all-gather of FP4 activations into the GEMM. **CLAIMED** total throughput +0.89% at 1024 tokens up to +13.54% at 32768, TP4. Reduce-scatter side not enabled for NVFP4 | Blackwell activations. Not our BF16 pooler. Shows the gain growing with T, which matches "only large prefill." |

### TensorRT-LLM, Megatron, PyTorch: ideas only

GitHub license API returned `NOASSERTION` for these three. No code copied.

| Item | Where | What it says | Use |
|---|---|---|---|
| All-gather + reduce-scatter MoE | [MoE perf guide](https://nvidia.github.io/TensorRT-LLM/1.4.0rc3/developer-guide/moe-perf-guide.html), strategy `ALLGATHER` when `moe_tp_size != 1` | An all-to-all cannot serve expert tensor parallel, so they all-gather tokens and reduce-scatter outputs. Default `AUTO` picks this when MoE TP is on. CUDA graph is a separate table for MNNVL and DeepEP | Same algebra as L2's expert combine. Their fast paths are GB200 MNNVL. Not a kernel to vendor. |
| Helix | [blog](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog22_Helix_Parallelism_Scaling_Multi_Million_Token_Decoding_with_KV_Cache_Sharding.md) | Sequence parallel for attention, TP for the FFN. **CLAIMED** up to 32× concurrency and 1.8× interactivity at 1M on GB300 NVL72 | Decode KV sharding. Not prefill pooler. |
| Megatron SP | [arXiv:2205.05198](https://arxiv.org/abs/2205.05198) | The identity SGLang cites in the module docstring | The idea we already have in `layernorm_sp.py`. Training code stays out. |
| Muse on TPU v7 | [PyTorch blog](https://pytorch.org/blog/optimizing-muse-spark-open-on-tpu-v7-with-sglang-torchtpu/), 2026-11-10. [SGLang post](https://x.com/sgl_project/status/2120610064813985871) | Between layers each device keeps 512 of 4096 tokens. Norms and residual run on 1/8. Attention all-reduce becomes reduce-scatter. Routing all-gathers expert ids. MoE combine is an all-to-all they **CLAIM** is an eighth of the all-gather it replaces. A separate pair-exchange **CLAIMED** 440 to 384 ms on a 4096-token chunk; that sentence is the pair exchange plus smaller changes, not the SP section alone | The public Muse statement of replicated token-local work. Pallas, eight TPU devices. Their all-to-all combine is what we cannot do on Marlin: Marlin still needs every token on every rank. |

### Posts

No public H200 Muse serving patch for token-sharded pooler or unpooler turned up. The serving board is private. Posts that name the challenge do not describe this lever.

| Post | What it actually says |
|---|---|
| [LMSYS, Muse Spark Open day 0](https://www.lmsys.org/blog/2026-10-15-meta-muse-spark-open/) | Sequence parallel plus NVFP4 MegaMoE for prefill. Pooler, unpooler, and boundary norm otherwise run on the full batch on every TP rank. Their launch is Blackwell, `flashinfer_trtllm`, `--enable-layernorm-sp`. The norm stays before the route-weighted sum, which is the same order O1/N2 cares about. |
| [SGLang cookbook](https://docs.sglang.io/cookbook/autoregressive/Meta/MuseSparkOpen) | H200 NVFP4 selects Marlin. LayerNorm-SP enables MegaMoE for NVFP4 on data-center Blackwell when EP = TP > 1. That sentence is why the flag is off for us. |
| [@vllm_project, 2026-11-12](https://x.com/vllm_project/status/2120992730134520226) | The −22–26% line. Inkling, not Muse. |
| [@sgl_project, 2026-11-11](https://x.com/sgl_project/status/2120610064813985871) | TPU v7 Muse: fused MoE and sequence parallelism for large prompts. No H200 number. |
| [@bitcoinduke, 2026-11-13](https://x.com/bitcoinduke/status/2121148307829358782) | Serving-track rules (8×H200, lossless, check budget). No technique. |
| [@Yuchenj_UW, 2026-11-13](https://x.com/Yuchenj_UW/status/2121307422421827791) | Kernel-board rank. No serving SP note. |

## What not to do

- Do not pass `--enable-layernorm-sp` on the judge launch. The process raises on Marlin before it serves.
- Do not set `sp_active` around a local shard. The MoE forward treats that flag as "A2A or MegaMoE."
- Do not point the pooler at `gemm_ag`. Wrong split (columns, not rows), wrong chip, and `m` stops at 512.
- Do not replace the expert all-reduce with custom all-reduce v2. It is not a row reduce-scatter, and the prefill tensor does not fit the 16 MB cap.
- Do not norm between the partial expert sums and the finished reduce-scatter.
- Do not enter L2 on decode, verify, or a small EXTEND. #48947's whole point is that those get slower.
