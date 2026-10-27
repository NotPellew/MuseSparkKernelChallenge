# okc: problem=muse_bf16_proj
"""Router hybrid: FP32 / HPC fuse / 2×mm hi+lo.

Router dispatch (m = tokens):
  m <= 8          → FP32 F.linear (matches MuseSpark1xRouter)
  8 < m <= 128    → hpc.gemm_bf16xfp32 when available (else Triton / 2×mm)
  m > 128         → two torch.mm hi+lo (HPC loses at m=256 on H200)

BF16 layers: plain matmul (near nvjet parity).
"""

from __future__ import annotations

from typing import Any, Callable, Optional, TypedDict

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    _HAS_TRITON = False

try:
    import hpc as _hpc  # may exist in some SGLang images; not listed in okc rules

    _HAS_HPC = True
except Exception:
    _hpc = None
    _HAS_HPC = False


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor  # bfloat16 [8192, 1024]
    pooler: torch.Tensor  # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor  # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int  # output width; the unpooler's is 1024 up to 8 tokens (this GPU's slice), else 8192
    k: int
    layer: str  # which weight: "qkv_gate", "o", "pooler", "unpooler" or "router"


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [m, k]
    config: Config


# MuseSpark1xRouter switches to the split BF16 GEMMs above this many tokens.
ROUTER_FP32_MAX_TOKENS = 8

# HPC fuse wins at m=16/32/128; loses at m=256 → fall back to 2×mm above this.
ROUTER_HPC_MAX_TOKENS = 128

# HPC-Ops scale: W ≈ W_high + W_low / 256 (better lo mantissa than bare residual).
_HPC_SCALE = 1.0 / 256.0

_ROUTER_WARMUP_MS = (9, 16, 32, 64, 128, 256, 512, 1000)


if _HAS_TRITON:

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
        """y = x @ hi + x @ lo fused: one X tile, both BF16 TC dots, FP32 acc."""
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

            # Two BF16 Tensor-Core MMAs into the same FP32 accumulator (HPC-Ops idea).
            acc = tl.dot(a, b_hi, acc)
            acc = tl.dot(a, b_lo, acc)

            a_ptrs += BLOCK_K * stride_ak
            bhi_ptrs += BLOCK_K * stride_bhk
            blo_ptrs += BLOCK_K * stride_blk

        c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        tl.store(c_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))

    def _triton_gemm_bf16xfp32(
        x: torch.Tensor, hi_t: torch.Tensor, lo_t: torch.Tensor
    ) -> torch.Tensor:
        M, K = x.shape
        _, N = hi_t.shape
        # Fixed Hopper-ish tiles (no autotune → CUDA-graph safe after prepare warmup).
        if M <= 32:
            BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages = 16, 64, 64, 4, 3
        elif M <= 128:
            BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages = 32, 64, 64, 4, 3
        else:
            BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages = 64, 64, 64, 8, 4

        out = torch.empty((M, N), device=x.device, dtype=torch.float32)
        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _gemm_bf16xfp32_kernel[grid](
            x,
            hi_t,
            lo_t,
            out,
            M,
            N,
            K,
            x.stride(0),
            x.stride(1),
            hi_t.stride(0),
            hi_t.stride(1),
            lo_t.stride(0),
            lo_t.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return out

else:  # pragma: no cover

    def _triton_gemm_bf16xfp32(x, hi_t, lo_t):
        raise RuntimeError("triton unavailable")


def _two_mm(x: torch.Tensor, hi_t: torch.Tensor, lo_t: torch.Tensor) -> torch.Tensor:
    acc = torch.mm(x, hi_t, out_dtype=torch.float32)
    acc += torch.mm(x, lo_t, out_dtype=torch.float32)
    return acc


def _pick_router_impl() -> tuple[str, Optional[Callable]]:
    """Choose fused path once at import/prepare; never branch on tensor values in kernel_fn."""
    if _HAS_HPC:
        return "hpc", None
    if _HAS_TRITON:
        return "triton", _triton_gemm_bf16xfp32
    return "two_mm", _two_mm


_ROUTER_PATH, _ = _pick_router_impl()


def prepare(weights: Weights) -> dict[str, Any]:
    """Untimed. Contiguous copies + router FP32 → BF16 hi/lo (+ optional HPC /256 pack)."""
    state: dict[str, Any] = {name: w.contiguous() for name, w in weights.items()}
    router = weights["router"]
    device = router.device

    # Residual split for 2×mm / Triton (always kept — hybrid uses it for m > HPC max).
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state["router_hi_t"] = hi.t().contiguous()  # [k, n]
    state["router_lo_t"] = lo.t().contiguous()

    path = _ROUTER_PATH
    state["router_path"] = path
    state["router_hpc_max"] = ROUTER_HPC_MAX_TOKENS

    if path == "hpc":
        # HPC-Ops layout: W_high/W_low are [n, k]; scale = 1/256.
        w_high = hi.contiguous()
        w_low = ((router - hi.float()) / _HPC_SCALE).to(torch.bfloat16).contiguous()
        state["router_w_high"] = w_high
        state["router_w_low"] = w_low
        state["router_scale"] = float(_HPC_SCALE)
        state["router_split_flag"] = _hpc.get_gemm_bf16xfp32_workspace(router.shape[0])
        # Warm HPC for hybrid mid range + 2×mm for large m (CUDA-graph friendly).
        hpc_ms = tuple(m for m in _ROUTER_WARMUP_MS if ROUTER_FP32_MAX_TOKENS < m <= ROUTER_HPC_MAX_TOKENS)
        twomm_ms = tuple(m for m in _ROUTER_WARMUP_MS if m > ROUTER_HPC_MAX_TOKENS)
        for m in hpc_ms:
            x = torch.zeros((m, router.shape[1]), device=device, dtype=torch.bfloat16)
            y = _hpc.gemm_bf16xfp32(
                x,
                state["router_w_high"],
                state["router_w_low"],
                state["router_scale"],
                True,
                True,
                state["router_split_flag"],
            )
            assert y.shape == (m, router.shape[0]) and y.dtype == torch.float32
        for m in twomm_ms:
            x = torch.zeros((m, router.shape[1]), device=device, dtype=torch.bfloat16)
            y = _two_mm(x, state["router_hi_t"], state["router_lo_t"])
            assert y.shape == (m, router.shape[0]) and y.dtype == torch.float32
        print(
            f"[muse_bf16_proj] router path=hybrid "
            f"m<=8:fp32  8<m<={ROUTER_HPC_MAX_TOKENS}:hpc  else:two_mm "
            f"warmed hpc={hpc_ms} two_mm={twomm_ms}"
        )
        return state

    if path == "triton":
        hi_t = state["router_hi_t"]
        lo_t = state["router_lo_t"]
        x0 = torch.randn((32, router.shape[1]), device=device, dtype=torch.bfloat16)
        y_ref = _two_mm(x0, hi_t, lo_t)
        y_tr = _triton_gemm_bf16xfp32(x0, hi_t, lo_t)
        max_err = (y_tr - y_ref).abs().max().item()
        if max_err > 1e-2:
            print(f"[muse_bf16_proj] triton smoke failed max_err={max_err}; falling back to two_mm")
            state["router_path"] = "two_mm"
            return state
        for m in _ROUTER_WARMUP_MS:
            x = torch.zeros((m, router.shape[1]), device=device, dtype=torch.bfloat16)
            y = _triton_gemm_bf16xfp32(x, hi_t, lo_t)
            assert y.shape == (m, router.shape[0])
        print(
            f"[muse_bf16_proj] router path=triton_fused_bf16xfp32 "
            f"smoke_max_err={max_err:.3e} warmed m={_ROUTER_WARMUP_MS}"
        )
        return state

    print("[muse_bf16_proj] router path=two_mm (no hpc/triton)")
    return state


def kernel_fn(data: Inputs, state: dict[str, Any]) -> torch.Tensor:
    """x @ W[:n].T — BF16 for projections; hybrid FP32/HPC/2×mm for router."""
    x, cfg = data["x"], data["config"]
    layer = cfg["layer"]

    if layer != "router":
        return x @ state[layer][: cfg["n"]].T

    m = x.shape[0]
    if m <= ROUTER_FP32_MAX_TOKENS:
        return F.linear(x.float(), state["router"])

    path = state["router_path"]
    # Hybrid: HPC only in the mid band where job 8d3d… beat 2×mm; large m → 2×mm.
    if path == "hpc" and m <= state.get("router_hpc_max", ROUTER_HPC_MAX_TOKENS):
        return _hpc.gemm_bf16xfp32(
            x.contiguous(),
            state["router_w_high"],
            state["router_w_low"],
            state["router_scale"],
            True,
            True,
            state["router_split_flag"],
        )
    if path == "triton":
        return _triton_gemm_bf16xfp32(x.contiguous(), state["router_hi_t"], state["router_lo_t"])
    return _two_mm(x, state["router_hi_t"], state["router_lo_t"])
