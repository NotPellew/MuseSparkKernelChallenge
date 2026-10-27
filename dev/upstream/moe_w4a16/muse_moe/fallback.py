"""The fall-back path: SGLang's existing NVFP4 Marlin MoE pipeline for Muse Spark, for everything the kernels do not cover
(hidden/expert widths other than 4096, more than 32 local experts, non-BF16 activations, a build failure).

This is a port of problems/moe_w4a16/baseline.py (SGLang commit a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f,
MuseSpark1xFp4Experts._forward_marlin after the pre-expert norm): prepare_moe_nvfp4_layer_for_marlin at load time, then
moe_align_block_size -> moe_wna16_marlin_gemm (W13, FP32 reduce) -> silu_and_mul -> moe_wna16_marlin_gemm (W2) ->
fused_post_expert_norm_weighted_sum. It exists only so that the package is usable stand-alone; inside SGLang the fall-back is
simply the code that is already there.

It could NOT be run where this package was developed (no SGLang / sgl_kernel in that image, nothing was downloaded): it is a
transcription of the imports and calls of baseline.py and is therefore untested here. tests/test_correctness.py exercises the
fall-back plumbing of MuseMoE with a stand-in callable.
"""
from __future__ import annotations

import types

import torch

N_EXPERTS = 256
TOP_K = 8
# MuseSpark1xFp4Experts' candidates, smallest first.
BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
POST_NORM_EPS = 1e-8


def _imports():
    # lazy: importing this package must not require SGLang
    from sgl_kernel.scalar_type import scalar_types
    from sglang.kernels.ops.activation.activation import silu_and_mul
    from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
    from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import fused_post_expert_norm_weighted_sum
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
    from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin

    return (scalar_types, silu_and_mul, moe_wna16_marlin_gemm, fused_post_expert_norm_weighted_sum, moe_align_block_size,
            marlin_make_workspace, prepare_moe_nvfp4_layer_for_marlin)


class SglangMarlinFallback:
    """Callable (hidden_states, topk_ids, topk_weights) -> bf16 [bs, H] over the same local experts as the MoeWeights."""

    def __init__(self, w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w, local_start: int = 0):
        (self._scalar_types, self._silu_and_mul, self._marlin_gemm, self._post_norm_sum, self._align, make_ws, prep) = _imports()
        device = w13.device
        count = w13.shape[0]
        layer = types.SimpleNamespace(
            quant_config=types.SimpleNamespace(group_size=16),
            moe_runner_config=types.SimpleNamespace(is_gated=True),
            intermediate_size_per_partition=w13.shape[1] // 2,
            params_dtype=torch.bfloat16,
            w13_weight=w13.contiguous(), w2_weight=w2.contiguous(),
            w13_weight_scale=w13_sf.contiguous(), w2_weight_scale=w2_sf.contiguous(),
            w13_weight_scale_2=w13_gs.contiguous(), w2_weight_scale_2=w2_gs.contiguous())
        prep(layer)
        self.expert_map = None
        if count != N_EXPERTS:
            self.expert_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=device)
            self.expert_map[local_start:local_start + count] = torch.arange(count, dtype=torch.int32, device=device)
        self.bank = dict(w13=layer.w13_weight.data, w13_s=layer.w13_weight_scale.data, w13_gs=layer.w13_weight_scale_2.data,
                         w2=layer.w2_weight.data, w2_s=layer.w2_weight_scale.data, w2_gs=layer.w2_weight_scale_2.data)
        self.count, self.size_n = count, layer.intermediate_size_per_partition
        self.workspace = make_ws(device, max_blocks_per_sm=4)
        # MuseSpark1xFp4Experts binds the effective (1 + w) weight of the post-expert norm.
        self.norm_w = (post_norm_w.float() + 1.0).to(torch.bfloat16)
        torch.cuda.synchronize()

    def __call__(self, hidden_states, topk_ids, topk_weights):
        bank, size_n = self.bank, self.size_n
        x = hidden_states.contiguous()
        num_tokens, size_k = x.shape
        gemm1_n = 2 * size_n
        local_ids = topk_ids.to(torch.int32)
        if self.expert_map is not None:
            local_ids = self.expert_map[local_ids]
        local_ids = local_ids.contiguous()
        topk_weights = topk_weights.to(torch.float32).contiguous()
        for block_size_m in BLOCK_SIZE_M_CANDIDATES:
            if num_tokens * TOP_K / self.count / block_size_m < 0.9:
                break
        if num_tokens == 1 and self.expert_map is None:
            from sglang.kernels.ops.moe.moe_align_single_token import moe_align_single_token

            sorted_ids, block_experts, n_padded = moe_align_single_token(local_ids, block_size_m)
        else:
            sorted_ids, block_experts, n_padded = self._align(
                local_ids, block_size_m, N_EXPERTS if self.expert_map is not None else self.count)
        cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
        cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
        cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
        cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
        common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=self.expert_map is not None,
                      b_q_type=self._scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                      use_fp32_reduce=True, is_zp_float=False)
        ws = self.workspace
        cache1 = self._marlin_gemm(
            x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
            sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
            size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
        self._silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
        y = self._marlin_gemm(
            cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
            sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
            size_m=num_tokens * TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, TOP_K, size_k)
        return self._post_norm_sum(
            y, topk_weights, norm_weight=self.norm_w, eps=POST_NORM_EPS, weight_first=True, slot_expert_ids=local_ids)
