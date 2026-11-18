"""Compile the same Triton JIT keys as the serving wrappers without launching them.

The CUDA compiler, options, argument binder and cache writer are Triton's own.
Only the active target and the decision to launch are replaced. Meta tensors
carry shape, dtype and storage offset, including the odd, 8-byte bounds slices.
"""
from unittest.mock import patch

import torch
from triton.backends.compiler import GPUTarget
from triton.runtime.driver import driver
from triton.runtime.jit import JITFunction, MockTensor
from sglang.kernels.jit.utils.arch import override_jit_cuda_arch

from sglang.kernels.ops.attention.pa_page_table import _build_pa_page_table
from sglang.kernels.ops.attention.position import compute_position_triton
from sglang.kernels.ops.attention.trtllm_mha_page_table import build_trtllm_mha_page_table
from sglang.kernels.ops.memory.common import get_last_loc_triton, write_req_to_token_pool_triton
from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import FusedQKNorm
from sglang.kernels.ops.moe.moe_align_small_numel import moe_align_small_numel
from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import fused_post_expert_norm_weighted_sum
from sglang.srt.layers.moe.muse_spark_wgs import finalize, route_plan
from sglang.srt.models import _box6_marks as marks


class TargetOnly:
    def get_current_device(self):
        return 0

    def get_current_stream(self, device):
        return 0

    def get_current_target(self):
        return GPUTarget("cuda", 90, 32)


class Argument(MockTensor):
    def __init__(self, meta):
        super().__init__(meta.dtype, meta.shape)
        self.offset = meta.storage_offset() * meta.element_size()

    def data_ptr(self):
        return 256 + self.offset


def tensor(shape, dtype):
    return torch.empty(shape, device="meta", dtype=dtype)


def compile_shapes():
    i32, i64 = torch.int32, torch.int64
    bf16, fp8, f32 = torch.bfloat16, torch.float8_e4m3fn, torch.float32
    # page_size=1 in the judge log. The target ReqToTokenPool adds four to
    # context_len; include the unpadded bound for the compact warm graph.
    for stride in (98308, 98304):
        reqs = tensor((5, stride), i32)
        for size in (1, 2, 3, 4):
            indices = tensor(size, i64)
            lens = tensor(size, i64)
            for seq_dtype in (i32, i64):
                seq = tensor(size, seq_dtype)
                write_req_to_token_pool_triton[(size,)](
                    reqs, indices, tensor(size, torch.uint64), lens, seq,
                    lens, tensor(16384, i64), stride)
                compute_position_triton(seq, seq, 16384)
                get_last_loc_triton(reqs, indices, seq)
            for index_dtype in (i32, i64):
                req_ids = tensor(size, index_dtype)
                page_table = tensor((size, 98304), i32)
                build_trtllm_mha_page_table(reqs, req_ids, tensor(size,i32), page_table, 1)
                _build_pa_page_table(reqs, req_ids, lens, tensor(8, i32), 4096,
                                     size, 98304, "meta")
    for begin, end in marks._pairs:
        for marker in (begin, end):
            marker[(1,)](tensor(1, i32), num_warps=1)

    norm = FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=1e-5)
    # The scheduler and Breakable CUDAGraph warmup have different shapes and
    # page-pool capacities. Triton specializes ordinary ints by divisibility.
    for size in (1, 2, 3, 4, 32, 256, 8624, 8704, 16384):
        qkv = tensor((size, 2304), bf16)
        for pos_type in (i64,):
            pos = tensor(size, pos_type)
            for capacity in (114688, 114689):
                kv = tensor((capacity, 2, 64), fp8)
                for idx_type in (i32, i64):
                    store = (kv, kv, tensor(size, idx_type))
                    norm._forward_triton(qkv, kv_store=store)
                    for cs in (bf16, f32):
                        norm._forward_triton(qkv, pos, tensor((98304, 64), cs), store)
        norm._forward_triton(qkv)
        norm._forward_triton(qkv, pos, tensor((98304, 64), f32))

    for size in (1, 2, 3, 4):
        ids = tensor((size, 8), i32)
        block_size = 8
        max_blocks = ids.numel()
        moe_align_small_numel(ids, 257, block_size, tensor(max_blocks * block_size, i32),
                              tensor(max_blocks, i32), tensor(1, i32))

    for size in (1536, 8624, 8704, 16384):
        ids = tensor((size, 8), i32)
        positions = tensor((size, 8), i32)
        scores = tensor((size, 8), f32)
        y = tensor((24576, 4096), f32)
        out = tensor((size, 4096), bf16)
        bounds = tensor((8, 2), i32)
        route_plan.compatible_rows(ids, 0, 32, 64, 24576)
        prefix = route_plan.count_tiles(ids, 0, 32)
        route_plan.make_rows(ids, prefix, 0, 2048, 64)
        for leaf in (0, 1):
            finalize.route_norm_pass(y, positions, scores, out, bounds[leaf], eps=1e-8, programs=528)
        finalize.route_norm_weighted_sum(y, positions, scores, out, eps=1e-8)
        weights = tensor(4096, f32)
        experts = tensor((size, 8, 4096), bf16)
        for weight in (weights, weights.to(bf16)):
            for ids_arg in (None, ids):
                fused_post_expert_norm_weighted_sum(experts, scores, weight, eps=1e-8,
                                                     slot_expert_ids=ids_arg)
        fused_post_expert_norm_weighted_sum(experts, scores.to(bf16), apply_norm=False,
                                             slot_expert_ids=ids, round_product=True)


def main():
    original_run = JITFunction.run
    variants = set()

    def compile_only(kernel, *args, grid, warmup=False, **kwargs):
        args = [Argument(x) if isinstance(x,torch.Tensor) else x for x in args]
        result = original_run(kernel, *args, grid=grid, warmup=True, **kwargs)
        if result.hash not in variants:
            print("TRITON", result.name, result.hash, flush=True)
            variants.add(result.hash)
        return result

    driver.set_active(TargetOnly())
    with override_jit_cuda_arch(9,0,"a"), patch.object(JITFunction, "run", compile_only):
        compile_shapes()
    print("TRITON_COMPLETE", len(variants), flush=True)


if __name__ == "__main__":
    main()
