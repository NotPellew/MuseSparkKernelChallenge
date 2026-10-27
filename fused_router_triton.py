"""Local fused BF16 hi+lo → FP32 router GEMM (Triton + packed fallback).

Experimental — not wired into submission.py unless local bench is promising.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 128}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 128}, num_warps=8, num_stages=4),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def _gemm_bf16xfp32_kernel(
    A_ptr,
    B_hi_ptr,
    B_lo_ptr,
    C_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bhk,
    stride_bhn,
    stride_blk,
    stride_bln,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    bhi_ptrs = B_hi_ptr + offs_k[:, None] * stride_bhk + offs_n[None, :] * stride_bhn
    blo_ptrs = B_lo_ptr + offs_k[:, None] * stride_blk + offs_n[None, :] * stride_bln

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, tl.cdiv(K, BLOCK_K)):
        k_remaining = K - k0 * BLOCK_K
        a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < k_remaining)
        b_mask = (offs_k[:, None] < k_remaining) & (offs_n[None, :] < N)

        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b_hi = tl.load(bhi_ptrs, mask=b_mask, other=0.0)
        b_lo = tl.load(blo_ptrs, mask=b_mask, other=0.0)

        acc = tl.dot(a, b_hi, acc)
        acc = tl.dot(a, b_lo, acc)

        a_ptrs += BLOCK_K * stride_ak
        bhi_ptrs += BLOCK_K * stride_bhk
        blo_ptrs += BLOCK_K * stride_blk

    c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def gemm_bf16xfp32(x: torch.Tensor, hi_t: torch.Tensor, lo_t: torch.Tensor) -> torch.Tensor:
    """y = x@hi_t + x@lo_t fused (bf16→fp32)."""
    M, K = x.shape
    _, N = hi_t.shape
    x = x.contiguous()
    hi_t = hi_t.contiguous()
    lo_t = lo_t.contiguous()
    out = torch.empty((M, N), device=x.device, dtype=torch.float32)
    grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),)
    _gemm_bf16xfp32_kernel[grid](
        x, hi_t, lo_t, out, M, N, K,
        x.stride(0), x.stride(1),
        hi_t.stride(0), hi_t.stride(1),
        lo_t.stride(0), lo_t.stride(1),
        out.stride(0), out.stride(1),
    )
    return out


def gemm_bf16xfp32_packed(x: torch.Tensor, packed_t: torch.Tensor, n: int) -> torch.Tensor:
    """One mm on [K, 2N] packed (hi|lo), then add halves."""
    y = torch.mm(x, packed_t, out_dtype=torch.float32)
    return y[:, :n] + y[:, n:]


def gemm_bf16xfp32_hybrid(x, hi_t, lo_t, packed_t, n, switch_m: int = 24):
    """Use 2×mm for tiny M (packed regresses locally at m=16); packed above."""
    if x.shape[0] <= switch_m:
        acc = torch.mm(x, hi_t, out_dtype=torch.float32)
        acc = acc + torch.mm(x, lo_t, out_dtype=torch.float32)
        return acc
    return gemm_bf16xfp32_packed(x, packed_t, n)
