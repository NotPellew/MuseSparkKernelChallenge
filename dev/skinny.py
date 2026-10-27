"""Skinny-M GEMM for x[m,k] @ W[n,k].T with m <= 64 (swap-AB + in-kernel split-K reduce).

The weight tile is the MMA's M side (BLOCK_N rows of W), x^T is the MMA's N side (BLOCK_M = m padded
to 16/32/64). K is split over SPLIT_K programs; each writes an FP32 partial to a workspace and bumps a
per-N-tile counter; the last one to arrive sums the partials in a fixed order (deterministic), writes
the output and resets the counter. One launch, no separate reduce kernel.

HILO: the router's FP32 weight as BF16 hi + lo, both dotted against the same x tile into one FP32 acc.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _skinny_kernel(
    x_ptr, w_ptr, w2_ptr, out_ptr, ws_ptr, cnt_ptr,
    M, N, k_per_split,
    stride_xm, stride_wn, stride_om,
    BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr, HILO: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    k0 = pid_k * k_per_split
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k)[None, :]
    w2_ptrs = w2_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k)[None, :]
    x_ptrs = x_ptr + offs_m[None, :] * stride_xm + (k0 + offs_k)[:, None]
    m_mask = offs_m[None, :] < M

    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for _ in range(0, k_per_split // BLOCK_K):
        xt = tl.load(x_ptrs, mask=m_mask, other=0.0)
        w = tl.load(w_ptrs)
        acc = tl.dot(w, xt, acc)
        if HILO:
            w2 = tl.load(w2_ptrs)
            acc = tl.dot(w2, xt, acc)
            w2_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
        x_ptrs += BLOCK_K

    out_ptrs = out_ptr + offs_m[None, :] * stride_om + offs_n[:, None]
    if SPLIT_K == 1:
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask)
    else:
        part = ws_ptr + (offs_n[:, None] * SPLIT_K + pid_k) * BLOCK_M + offs_m[None, :]
        tl.store(part, acc)
        tl.debug_barrier()
        count = tl.atomic_add(cnt_ptr + pid_n, 1, sem="acq_rel", scope="gpu")
        if count == SPLIT_K - 1:
            tot = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
            for s in range(SPLIT_K):
                tot += tl.load(ws_ptr + (offs_n[:, None] * SPLIT_K + s) * BLOCK_M + offs_m[None, :],
                               cache_modifier=".cg")
            tl.store(out_ptrs, tot.to(out_ptr.dtype.element_ty), mask=m_mask)
            tl.atomic_xchg(cnt_ptr + pid_n, 0, sem="relaxed", scope="gpu")


def block_m_for(m: int) -> int:
    return 16 if m <= 16 else (32 if m <= 32 else 64)


class Workspace:
    """Per-layer FP32 partials + zeroed counters, allocated once (untimed)."""

    def __init__(self, n: int, max_split: int, device):
        self.ws = torch.empty(n * max_split * 64, dtype=torch.float32, device=device)
        self.cnt = torch.zeros(n, dtype=torch.int32, device=device)


def skinny_mm(x, w, cfg, wsp: Workspace, w2=None, out_dtype=torch.bfloat16, out=None):
    """cfg = (BLOCK_N, BLOCK_K, SPLIT_K, num_warps, num_stages)."""
    m, k = x.shape
    n = w.shape[0]
    bn, bk, split, nw, ns = cfg
    bm = block_m_for(m)
    kps = k // split
    assert n % bn == 0 and k % split == 0 and kps % bk == 0 and m <= 64
    if out is None:
        out = torch.empty((m, n), dtype=out_dtype, device=x.device)
    _skinny_kernel[(n // bn, split)](
        x, w, w if w2 is None else w2, out, wsp.ws, wsp.cnt,
        m, n, kps, x.stride(0), w.stride(0), out.stride(0),
        BLOCK_N=bn, BLOCK_M=bm, BLOCK_K=bk, SPLIT_K=split, HILO=w2 is not None,
        num_warps=nw, num_stages=ns,
    )
    return out
