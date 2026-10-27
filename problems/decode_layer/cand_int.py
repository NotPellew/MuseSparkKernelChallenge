# okc: problem=muse_decode_layer
"""Muse Spark decoder layer: SGLang's FA3 and Marlin experts, with the projections and all the glue
rewritten as a short chain of Triton kernels (PDL-launched).

Decode shapes (q_len 1) run the attention track's fused attention kernel (K1, below) between a plain
qkv GEMM and a plain o GEMM; verify blocks keep FA3. Kernel chain per call with FA3 (T <= 32):
  qkv     skinny swap-AB split-K GEMM; the last-arriving CTA of each 64-row head tile applies the
          per-head RMSNorm, interleaved RoPE (partner rows re-read from the split-K workspace), and
          writes q as FP8, k and v as FP8 at cache_loc (slot 0 is live), the gate as BF16
  FA3     flash_attn_with_kvcache, exactly as SGLang calls it
  o       skinny GEMM whose prologue applies the per-head RMSNorm x sigmoid(gate)
  attn-boundary   post-norm + gated residual + pre-FFN norm (one CTA per token)
  side stream:    router (BF16 hi/lo dual-dot, FP32 atomics) + routing (sigmoid, biased top-8,
                  renormalize, global and local expert ids)
  pooler  skinny GEMM;  pre-expert norm (one CTA per token)
  experts SGLang moe_align_block_size + two moe_wna16_marlin_gemm + silu_and_mul, unchanged
  post-expert norm weighted sum (one kernel at every T)
  unpooler skinny GEMM (this GPU's 1024 rows up to 8 tokens)
  ffn-boundary    post-FFN norm + gated residual + next pre-attention norm (zero columns folded in)
Above 32 tokens the big GEMMs are cuBLAS and the fused prologue/epilogue become standalone kernels.

Rounding follows SGLang: bf16 projection outputs, bf16 q before FP8, bf16 k/v before the cache
scale, bf16 post-norm branches, bf16 (1 + w) weights, bf16 h as the router input.

TUNE (check runs only): prepare() times whole-layer variants per token bucket on synthetic inputs
(CUDA-graph replay, cold L2), self-checks each variant against the all-cuBLAS plan, prints a table
and uses the winners.
"""
from __future__ import annotations

import math
import time
from typing import Any, TypedDict

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice
except Exception:  # pragma: no cover
    from triton.language.extra.cuda import libdevice

try:
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    _HAS_FA3 = True
except Exception:
    flash_attn_with_kvcache = None
    _HAS_FA3 = False
try:
    from sgl_kernel.scalar_type import scalar_types
    from sglang.kernels.ops.activation.activation import silu_and_mul
    from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
    from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin

    _HAS_MARLIN = True
except Exception:
    _HAS_MARLIN = False


class Weights(TypedDict):
    qkv_gate: torch.Tensor
    o: torch.Tensor
    attn_residual_gate: torch.Tensor
    pre_ffn_norm: torch.Tensor
    router: torch.Tensor
    router_bias: torch.Tensor
    pooler: torch.Tensor
    pre_expert_norm: torch.Tensor
    w13: torch.Tensor
    w13_sf: torch.Tensor
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    w2_gs: torch.Tensor
    post_expert_norm: torch.Tensor
    unpooler: torch.Tensor
    post_ffn_norm: torch.Tensor
    ffn_residual_gate: torch.Tensor
    next_pre_attn_norm: torch.Tensor


class Config(TypedDict):
    batch: int
    q_len: int
    tokens: int
    hidden: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    window: int
    rope_theta: float
    qk_scale_factor: float
    sm_scale: float
    kv_scale: float
    n_experts: int
    top_k: int
    local_experts: int


class Inputs(TypedDict):
    stream: torch.Tensor
    attn_input: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    positions: torch.Tensor
    cache_loc: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    scheduler_metadata: torch.Tensor | None
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    local_start: torch.Tensor
    config: Config


HIDDEN = 8192
D_EXPERT = 4096
HQ, HKV, HD = 16, 2, 64
Q_SIZE = HQ * HD
QKV_N = 2304
N_HEAD_TILES = QKV_N // HD  # 36: q 0-15, k 16-17, v 18-19, gate 20-35
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
UNPOOL_SLICE = 1024
SLICED_MAX_TOKENS = 8
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
ROUTER_MULT = 0.1767766952966369
ROUTE_EPS = 1e-15
ROPE_THETA = 500_000.0
FP8 = torch.float8_e4m3fn
BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)

TUNE = True
SELF_CHECK_LOCAL = False  # local testing: run the warm-up self-check without FA3/Marlin
TUNE_BUDGET_S = 130.0
TUNE_REPS = 21
BUCKETS = (1, 8, 16, 32, 64, 128, 256)
WS_FLOATS = 16 * 2**20  # 64 MB split-K workspace
N_COUNTERS = 1 << 16
NUM_SMS = 132
MOM_MAX_T = 32  # the boundary moments path is used up to this many tokens
ALIGN_MAX_T = 8  # routing + moe_align in one program up to this many tokens (slower above, check 1)
ROUTE_BT = 4  # tokens per routing program
# constexpr copies for the Triton kernels
C_HQ = tl.constexpr(HQ)
C_HKV = tl.constexpr(HKV)
C_HD = tl.constexpr(HD)
C_QS = tl.constexpr(Q_SIZE)
C_NHT = tl.constexpr(N_HEAD_TILES)


# ============================================================================ Triton kernels


@triton.jit
def _pdl(USE_PDL: tl.constexpr):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _l2_prefetch_rows(w_ptr, offs_n, stride_wn, k0, nbytes):
    """cp.async.bulk.prefetch.L2 of nbytes from each weight row's K-range start (no data dependency on the
    previous kernel, so it is issued before griddepcontrol.wait)."""
    ptrs = w_ptr + offs_n.to(tl.int64) * stride_wn + k0
    sz = tl.zeros_like(offs_n) + nbytes
    tl.inline_asm_elementwise("cp.async.bulk.prefetch.L2.global [$1], $2;\n\tmov.u32 $0, 0;", "=r,l,r",
                              [ptrs, sz], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _skinny_mainloop(x_ptr, w_ptr, w2_ptr, M, kb0, kb1, stride_xm, stride_wn, offs_n, offs_m,
                     BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
                     HILO: tl.constexpr, EVICT: tl.constexpr):
    offs_k = tl.arange(0, BLOCK_K)
    k0 = kb0 * BLOCK_K
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k)[None, :]
    w2_ptrs = w2_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k)[None, :]
    x_ptrs = x_ptr + offs_m[None, :] * stride_xm + (k0 + offs_k)[:, None]
    m_mask = offs_m[None, :] < M
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for _ in range(kb0, kb1):
        xt = tl.load(x_ptrs, mask=m_mask, other=0.0)
        if EVICT:
            w = tl.load(w_ptrs, eviction_policy="evict_first")
        else:
            w = tl.load(w_ptrs)
        acc = tl.dot(w, xt, acc)
        if HILO:
            if EVICT:
                w2 = tl.load(w2_ptrs, eviction_policy="evict_first")
            else:
                w2 = tl.load(w2_ptrs)
            acc = tl.dot(w2, xt, acc)
            w2_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
        x_ptrs += BLOCK_K
    return acc


@triton.jit
def _moments(val, offs_n, offs_m, M, s_ptr, al_ptr, be_ptr, mom_ptr, H: tl.constexpr):
    """Per-token partial moments of the post-attention boundary from one [cols, tokens] tile of a:
    sum a^2, sum (alpha s)^2, sum alpha beta s a, sum (beta a)^2 (FP32 atomics into mom [T, 4])."""
    m_ok = offs_m < M
    a = val.to(tl.bfloat16).to(tl.float32)
    sv = tl.load(s_ptr + offs_m[None, :] * H + offs_n[:, None], mask=m_ok[None, :], other=0.0)
    al = tl.load(al_ptr + offs_n)[:, None]
    be = tl.load(be_ptr + offs_n)[:, None]
    sa = al * sv
    ba = be * a
    tl.atomic_add(mom_ptr + offs_m * 4 + 0, tl.sum(a * a, axis=0), mask=m_ok, sem="relaxed", scope="gpu")
    tl.atomic_add(mom_ptr + offs_m * 4 + 1, tl.sum(sa * sa, axis=0), mask=m_ok, sem="relaxed", scope="gpu")
    tl.atomic_add(mom_ptr + offs_m * 4 + 2, tl.sum(sa * ba, axis=0), mask=m_ok, sem="relaxed", scope="gpu")
    tl.atomic_add(mom_ptr + offs_m * 4 + 3, tl.sum(ba * ba, axis=0), mask=m_ok, sem="relaxed", scope="gpu")


@triton.jit
def _splitk_finish(acc, out_ptr, ws_ptr, cnt_ptr, M, split, stride_om, offs_nl, offs_ml, offs_n, offs_m,
                   tile, pid_k, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, ATOMIC: tl.constexpr,
                   s_ptr, al_ptr, be_ptr, mom_ptr, MOM: tl.constexpr, H: tl.constexpr):
    out_ptrs = out_ptr + offs_m[None, :] * stride_om + offs_n[:, None]
    m_mask = offs_m[None, :] < M
    if ATOMIC:
        tl.atomic_add(out_ptrs, acc, mask=m_mask, sem="relaxed", scope="gpu")
    elif split == 1:
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask)
        if MOM:
            _moments(acc, offs_n, offs_m, M, s_ptr, al_ptr, be_ptr, mom_ptr, H)
    else:
        base = ws_ptr + tile * (split * BLOCK_N * BLOCK_M)
        idx = offs_nl[:, None] * BLOCK_M + offs_ml[None, :]
        tl.store(base + pid_k * (BLOCK_N * BLOCK_M) + idx, acc)
        tl.debug_barrier()
        count = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel", scope="gpu")
        if count == split - 1:
            tot = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
            for s in range(split):
                tot += tl.load(base + s * (BLOCK_N * BLOCK_M) + idx, cache_modifier=".cg")
            tl.store(out_ptrs, tot.to(out_ptr.dtype.element_ty), mask=m_mask)
            if MOM:
                _moments(tot, offs_n, offs_m, M, s_ptr, al_ptr, be_ptr, mom_ptr, H)
            tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")


@triton.jit
def _bnd_mainloop(a_ptr, s_ptr, al_ptr, be_ptr, wp_ptr, mom_ptr, s1_ptr, w_ptr, w2_ptr, M, kb0, kb1, stride_wn,
                  offs_n, offs_m, write_s1, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
                  HILO: tl.constexpr, EVICT: tl.constexpr, H: tl.constexpr):
    """Skinny mainloop whose x tiles are the post-attention boundary computed on the fly from the o output
    a (bf16), the stream s and the per-token moments: s1 = alpha s + beta bf16(a r1),
    h = bf16(s1 r2 (1 + w)). Optionally stores s1 (for the FFN boundary)."""
    m_ok = offs_m < M
    m0 = tl.load(mom_ptr + offs_m * 4 + 0, mask=m_ok, other=1.0)
    m1 = tl.load(mom_ptr + offs_m * 4 + 1, mask=m_ok, other=1.0)
    m2 = tl.load(mom_ptr + offs_m * 4 + 2, mask=m_ok, other=0.0)
    m3 = tl.load(mom_ptr + offs_m * 4 + 3, mask=m_ok, other=0.0)
    r1 = tl.rsqrt(m0 / H + 1e-8)
    r2 = tl.rsqrt((m1 + 2.0 * r1 * m2 + r1 * r1 * m3) / H + 1e-5)
    offs_k = tl.arange(0, BLOCK_K)
    k0 = kb0 * BLOCK_K
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k)[None, :]
    w2_ptrs = w2_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k)[None, :]
    xoff = offs_m[None, :] * H + (k0 + offs_k)[:, None]
    m_mask = m_ok[None, :]
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for kb in range(kb0, kb1):
        kk = kb * BLOCK_K + offs_k
        av = tl.load(a_ptr + xoff, mask=m_mask, other=0.0).to(tl.float32)
        sv = tl.load(s_ptr + xoff, mask=m_mask, other=0.0)
        al = tl.load(al_ptr + kk)[:, None]
        be = tl.load(be_ptr + kk)[:, None]
        wp = tl.load(wp_ptr + kk).to(tl.float32)[:, None]
        nb = (av * r1[None, :]).to(tl.bfloat16).to(tl.float32)
        s1 = al * sv + be * nb
        if write_s1:
            tl.store(s1_ptr + xoff, s1, mask=m_mask)
        xt = (s1 * r2[None, :] * wp).to(tl.bfloat16)
        if EVICT:
            w = tl.load(w_ptrs, eviction_policy="evict_first")
        else:
            w = tl.load(w_ptrs)
        acc = tl.dot(w, xt, acc)
        if HILO:
            if EVICT:
                w2 = tl.load(w2_ptrs, eviction_policy="evict_first")
            else:
                w2 = tl.load(w2_ptrs)
            acc = tl.dot(w2, xt, acc)
            w2_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
        xoff += BLOCK_K
    return acc


@triton.jit
def _skinny_kernel(x_ptr, w_ptr, w2_ptr, out_ptr, ws_ptr, cnt_ptr, M, N, nkb, split,
                   stride_xm, stride_wn, stride_om, s_ptr, al_ptr, be_ptr, wp_ptr, mom_ptr, s1_ptr,
                   BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, HILO: tl.constexpr,
                   EVICT: tl.constexpr, ATOMIC: tl.constexpr, USE_PDL: tl.constexpr, PF: tl.constexpr = 0,
                   BND: tl.constexpr = False, S1: tl.constexpr = False, MOM: tl.constexpr = False,
                   H: tl.constexpr = 8192):
    """out[m, n] = x[m, :] @ w[n, :] (+ x @ w2[n, :] with HILO), W rows on the MMA's M side."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    offs_nl = tl.arange(0, BLOCK_N)
    offs_ml = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + offs_nl
    offs_m = pid_m * BLOCK_M + offs_ml
    kb0 = pid_k * nkb // split
    kb1 = (pid_k + 1) * nkb // split
    if PF > 0:
        if pid_m == 0:
            _l2_prefetch_rows(w_ptr, offs_n, stride_wn, kb0 * BLOCK_K, tl.minimum(PF, (kb1 - kb0) * BLOCK_K * 2))
    _pdl(USE_PDL)
    if BND:
        acc = _bnd_mainloop(x_ptr, s_ptr, al_ptr, be_ptr, wp_ptr, mom_ptr, s1_ptr, w_ptr, w2_ptr, M, kb0, kb1,
                            stride_wn, offs_n, offs_m, S1 and (pid_n == 0), BLOCK_N, BLOCK_M, BLOCK_K, HILO, EVICT,
                            H)
    else:
        acc = _skinny_mainloop(x_ptr, w_ptr, w2_ptr, M, kb0, kb1, stride_xm, stride_wn, offs_n, offs_m,
                               BLOCK_N, BLOCK_M, BLOCK_K, HILO, EVICT)
    tile = pid_m * tl.num_programs(0) + pid_n
    _splitk_finish(acc, out_ptr, ws_ptr, cnt_ptr, M, split, stride_om, offs_nl, offs_ml, offs_n, offs_m,
                   tile, pid_k, BLOCK_N, BLOCK_M, ATOMIC, s_ptr, al_ptr, be_ptr, mom_ptr, MOM, H)


@triton.jit
def _qkv_head_epilogue(x, xp, head, offs_d, offs_m, M, q8_ptr, gate_ptr, stride_g, kc_ptr, vc_ptr, loc_ptr,
                       pos_ptr, invf_ptr, ksc_ptr, vsc_ptr, eps,
                       ROPE: tl.constexpr, SCALED: tl.constexpr, WRITE_GATE: tl.constexpr):
    """x, xp: one head's [64 dims, BLOCK_M tokens] projection (bf16-valued fp32) and its RoPE partner
    rows (dim ^ 1). q heads -> FP8 q; k, v heads -> FP8 cache rows at cache_loc; gate heads -> bf16."""
    m_ok = offs_m < M
    m_mask = m_ok[None, :]
    if head < C_HQ + C_HKV:
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / 64.0 + eps)
        y = x * rstd[None, :]
        if ROPE:
            # SGLang's FusedQKNorm rotates the bf16-rounded normed rows.
            y = y.to(tl.bfloat16).to(tl.float32)
            yp = (xp * rstd[None, :]).to(tl.bfloat16).to(tl.float32)
            pos = tl.load(pos_ptr + offs_m, mask=m_ok, other=0).to(tl.float32)
            invf = tl.load(invf_ptr + offs_d // 2)
            ang = pos[None, :] * invf[:, None]
            c = libdevice.cos(ang)
            s = libdevice.sin(ang)
            even = (offs_d % 2 == 0)[:, None]
            y = tl.where(even, y * c - yp * s, yp * s + y * c)
        y = y.to(tl.bfloat16).to(tl.float32)
        if head < C_HQ:
            dst_q = q8_ptr + offs_m[None, :] * C_QS + head * C_HD + offs_d[:, None]
            tl.store(dst_q, y.to(tl.float8e4nv), mask=m_mask)
        else:
            if SCALED:
                y = (y / tl.load(ksc_ptr)).to(tl.bfloat16).to(tl.float32)
            y = tl.minimum(tl.maximum(y, -448.0), 448.0)
            loc = tl.load(loc_ptr + offs_m, mask=m_ok, other=0)
            dst_k = kc_ptr + loc[None, :] * (C_HKV * C_HD) + (head - C_HQ) * C_HD + offs_d[:, None]
            tl.store(dst_k, y.to(tl.float8e4nv), mask=m_mask)
    elif head < C_HQ + 2 * C_HKV:
        yv = x
        if SCALED:
            yv = (yv / tl.load(vsc_ptr)).to(tl.bfloat16).to(tl.float32)
        yv = tl.minimum(tl.maximum(yv, -448.0), 448.0)
        loc_v = tl.load(loc_ptr + offs_m, mask=m_ok, other=0)
        dst_v = vc_ptr + loc_v[None, :] * (C_HKV * C_HD) + (head - C_HQ - C_HKV) * C_HD + offs_d[:, None]
        tl.store(dst_v, yv.to(tl.float8e4nv), mask=m_mask)
    else:
        if WRITE_GATE:
            dst_g = gate_ptr + offs_m[None, :] * stride_g + (head - C_HQ - 2 * C_HKV) * C_HD + offs_d[:, None]
            tl.store(dst_g, x.to(tl.bfloat16), mask=m_mask)


@triton.jit
def _qkv_kernel(x_ptr, w_ptr, ws_ptr, cnt_ptr, q8_ptr, gate_ptr, stride_g, kc_ptr, vc_ptr, loc_ptr, pos_ptr,
                invf_ptr, ksc_ptr, vsc_ptr, M, nkb, split, stride_xm, stride_wn, eps, head0,
                BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, ROPE: tl.constexpr, SCALED: tl.constexpr,
                EVICT: tl.constexpr, USE_PDL: tl.constexpr):
    """qkv projection with the per-head epilogue. Grid (head tiles from head0, split, m tiles); the
    partials always go through the workspace so the last arriver can read the RoPE partner rows."""
    _pdl(USE_PDL)
    head = tl.program_id(0) + head0
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    offs_d = tl.arange(0, C_HD)
    offs_ml = tl.arange(0, BLOCK_M)
    offs_n = head * C_HD + offs_d
    offs_m = pid_m * BLOCK_M + offs_ml
    kb0 = pid_k * nkb // split
    kb1 = (pid_k + 1) * nkb // split
    acc = _skinny_mainloop(x_ptr, w_ptr, w_ptr, M, kb0, kb1, stride_xm, stride_wn, offs_n, offs_m,
                           C_HD, BLOCK_M, BLOCK_K, False, EVICT)
    tile = pid_m * C_NHT + head
    base = ws_ptr + tile * (split * C_HD * BLOCK_M)
    idx = offs_d[:, None] * BLOCK_M + offs_ml[None, :]
    tl.store(base + pid_k * (C_HD * BLOCK_M) + idx, acc)
    tl.debug_barrier()
    count = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel", scope="gpu")
    if count == split - 1:
        pidx = (offs_d ^ 1)[:, None] * BLOCK_M + offs_ml[None, :]
        tot = tl.zeros((C_HD, BLOCK_M), dtype=tl.float32)
        totp = tl.zeros((C_HD, BLOCK_M), dtype=tl.float32)
        for s in range(split):
            tot += tl.load(base + s * (C_HD * BLOCK_M) + idx, cache_modifier=".cg")
            if ROPE:
                totp += tl.load(base + s * (C_HD * BLOCK_M) + pidx, cache_modifier=".cg")
        x = tot.to(tl.bfloat16).to(tl.float32)
        xp = totp.to(tl.bfloat16).to(tl.float32)
        _qkv_head_epilogue(x, xp, head, offs_d, offs_m, M, q8_ptr, gate_ptr, stride_g, kc_ptr, vc_ptr, loc_ptr,
                           pos_ptr, invf_ptr, ksc_ptr, vsc_ptr, eps, ROPE, SCALED, True)
        tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")


@triton.jit
def _qkv_post_kernel(qkv_ptr, stride_q, q8_ptr, kc_ptr, vc_ptr, loc_ptr, pos_ptr, invf_ptr, ksc_ptr, vsc_ptr,
                     M, eps, BLOCK_M: tl.constexpr, ROPE: tl.constexpr, SCALED: tl.constexpr,
                     USE_PDL: tl.constexpr):
    """The same epilogue over a bf16 qkv tensor (cuBLAS path). Grid (20 q/k/v heads, m tiles)."""
    _pdl(USE_PDL)
    head = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_d = tl.arange(0, C_HD)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = (offs_m < M)[None, :]
    src = qkv_ptr + offs_m[None, :] * stride_q + head * C_HD
    x = tl.load(src + offs_d[:, None], mask=m_mask, other=0.0).to(tl.float32)
    xp = x
    if ROPE:
        xp = tl.load(src + (offs_d ^ 1)[:, None], mask=m_mask, other=0.0).to(tl.float32)
    _qkv_head_epilogue(x, xp, head, offs_d, offs_m, M, q8_ptr, q8_ptr, 0, kc_ptr, vc_ptr, loc_ptr,
                       pos_ptr, invf_ptr, ksc_ptr, vsc_ptr, eps, ROPE, SCALED, False)


@triton.jit
def _o_kernel(a_ptr, g_ptr, w_ptr, out_ptr, ws_ptr, cnt_ptr, M, N, nkb, split,
              stride_am, stride_gm, stride_wn, stride_om, eps,
              s_ptr, al_ptr, be_ptr, mom_ptr,
              BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, EVICT: tl.constexpr,
              USE_PDL: tl.constexpr, PF: tl.constexpr = 0, MOM: tl.constexpr = False, H: tl.constexpr = 8192):
    """o projection whose prologue applies rms_norm(attn, per 64-dim head) * sigmoid(gate) -> bf16."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    offs_nl = tl.arange(0, BLOCK_N)
    offs_ml = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + offs_nl
    offs_m = pid_m * BLOCK_M + offs_ml
    offs_k = tl.arange(0, BLOCK_K)
    kb0 = pid_k * nkb // split
    kb1 = (pid_k + 1) * nkb // split
    if PF > 0:
        if pid_m == 0:
            _l2_prefetch_rows(w_ptr, offs_n, stride_wn, kb0 * BLOCK_K, tl.minimum(PF, (kb1 - kb0) * BLOCK_K * 2))
    _pdl(USE_PDL)
    k0 = kb0 * BLOCK_K
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k)[None, :]
    a_ptrs = a_ptr + offs_m[None, :] * stride_am + (k0 + offs_k)[:, None]
    g_ptrs = g_ptr + offs_m[None, :] * stride_gm + (k0 + offs_k)[:, None]
    m_mask = offs_m[None, :] < M
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for _ in range(kb0, kb1):
        if EVICT:
            w = tl.load(w_ptrs, eviction_policy="evict_first")
        else:
            w = tl.load(w_ptrs)
        a = tl.load(a_ptrs, mask=m_mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptrs, mask=m_mask, other=0.0).to(tl.float32)
        a3 = tl.reshape(a, (BLOCK_K // C_HD, C_HD, BLOCK_M))
        r = 1.0 / tl.sqrt(tl.sum(a3 * a3, axis=1) / 64.0 + eps)
        a = tl.reshape(a3 * r[:, None, :], (BLOCK_K, BLOCK_M))
        xt = (a * tl.sigmoid(g)).to(tl.bfloat16)
        acc = tl.dot(w, xt, acc)
        w_ptrs += BLOCK_K
        a_ptrs += BLOCK_K
        g_ptrs += BLOCK_K
    tile = pid_m * tl.num_programs(0) + pid_n
    _splitk_finish(acc, out_ptr, ws_ptr, cnt_ptr, M, split, stride_om, offs_nl, offs_ml, offs_n, offs_m,
                   tile, pid_k, BLOCK_N, BLOCK_M, False, s_ptr, al_ptr, be_ptr, mom_ptr, MOM, H)


@triton.jit
def _norm_gate_kernel(a_ptr, g_ptr, out_ptr, R, stride_am, stride_gm, eps, BLOCK_R: tl.constexpr,
                      USE_PDL: tl.constexpr):
    """rows = (token, head) pairs: out = rms_norm(a) * sigmoid(g), bf16 (cuBLAS o path)."""
    _pdl(USE_PDL)
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    r_ok = rows < R
    tok = rows // C_HQ
    hd = rows % C_HQ
    cols = tl.arange(0, C_HD)
    mask = r_ok[:, None]
    a = tl.load(a_ptr + tok[:, None] * stride_am + hd[:, None] * C_HD + cols[None, :], mask=mask, other=0.0)
    a = a.to(tl.float32)
    g = tl.load(g_ptr + tok[:, None] * stride_gm + hd[:, None] * C_HD + cols[None, :], mask=mask, other=0.0)
    r = 1.0 / tl.sqrt(tl.sum(a * a, axis=1) / 64.0 + eps)
    y = a * r[:, None] * tl.sigmoid(g.to(tl.float32))
    tl.store(out_ptr + tok[:, None] * C_QS + hd[:, None] * C_HD + cols[None, :], y.to(tl.bfloat16), mask=mask)


@triton.jit
def _attn_boundary_kernel(a_ptr, s_ptr, s1_ptr, h_ptr, alpha_ptr, beta_ptr, wpre_ptr, post_eps, pre_eps,
                          H: tl.constexpr, USE_PDL: tl.constexpr):
    """s1 = alpha * s + beta * bf16(rms(a)); h = bf16(rms(s1) * (1 + w)). One program per token."""
    _pdl(USE_PDL)
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, H)
    a = tl.load(a_ptr + row * H + offs).to(tl.float32)
    r = tl.rsqrt(tl.sum(a * a, axis=0) / H + post_eps)
    nb = (a * r).to(tl.bfloat16).to(tl.float32)
    s = tl.load(s_ptr + row * H + offs)
    s1 = tl.load(alpha_ptr + offs) * s + tl.load(beta_ptr + offs) * nb
    tl.store(s1_ptr + row * H + offs, s1)
    r2 = tl.rsqrt(tl.sum(s1 * s1, axis=0) / H + pre_eps)
    h = s1 * r2 * tl.load(wpre_ptr + offs).to(tl.float32)
    tl.store(h_ptr + row * H + offs, h.to(tl.bfloat16))


@triton.jit
def _ffn_boundary_kernel(f_ptr, stride_f, s1_ptr, hid_ptr, s2_ptr, wpost_ptr, alpha_ptr, beta_ptr, wnext_ptr,
                         post_eps, pre_eps, mom_ptr, NCOLS: tl.constexpr, H: tl.constexpr, USE_PDL: tl.constexpr,
                         ZERO_MOM: tl.constexpr = False):
    """Post-FFN norm (input scale, bf16 rounding) + gated residual + next pre-attention norm. Columns
    at or past NCOLS of the FFN output are the all-gather's zeros."""
    _pdl(USE_PDL)
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, H)
    f = tl.load(f_ptr + row * stride_f + offs, mask=offs < NCOLS, other=0.0).to(tl.float32)
    pi = (f * tl.load(wpost_ptr + offs).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    r = tl.rsqrt(tl.sum(pi * pi, axis=0) / H + post_eps)
    nb = (pi * r).to(tl.bfloat16).to(tl.float32)
    s1 = tl.load(s1_ptr + row * H + offs)
    s2 = tl.load(alpha_ptr + offs) * s1 + tl.load(beta_ptr + offs) * nb
    tl.store(s2_ptr + row * H + offs, s2)
    r2 = tl.rsqrt(tl.sum(s2 * s2, axis=0) / H + pre_eps)
    hid = s2 * r2 * tl.load(wnext_ptr + offs).to(tl.float32)
    tl.store(hid_ptr + row * H + offs, hid.to(tl.bfloat16))
    if ZERO_MOM:
        # the moments scratch must be zero when the next call's o projection starts accumulating
        q4 = tl.arange(0, 4)
        tl.store(mom_ptr + row * 4 + q4, tl.zeros((4,), dtype=tl.float32))


@triton.jit
def _row_norm_kernel(x_ptr, w_ptr, out_ptr, eps, H: tl.constexpr, USE_PDL: tl.constexpr):
    """Pre-expert RMSNorm: out = bf16(rms(x) * (1 + w))."""
    _pdl(USE_PDL)
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, H)
    x = tl.load(x_ptr + row * H + offs).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
    y = x * r * tl.load(w_ptr + offs).to(tl.float32)
    tl.store(out_ptr + row * H + offs, y.to(tl.bfloat16))


@triton.jit
def _routing_kernel(logit_ptr, bias_ptr, ids_ptr, tw_ptr, lid_ptr, ls_ptr, M, mult, route_eps,
                    BT: tl.constexpr, NE: tl.constexpr, K: tl.constexpr, NLOCAL: tl.constexpr,
                    USE_PDL: tl.constexpr):
    """sigmoid(logits * mult) + bias -> top-8 (lowest index on ties) -> weights renormalized over the
    unbiased scores; global ids, and local ids (-1 for experts on other GPUs)."""
    _pdl(USE_PDL)
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    r_ok = rows < M
    cols = tl.arange(0, NE)
    lg = tl.load(logit_ptr + rows[:, None] * NE + cols[None, :], mask=r_ok[:, None], other=0.0)
    sc = tl.sigmoid(lg * mult)
    b = sc + tl.load(bias_ptr + cols)[None, :]
    kcols = tl.arange(0, K)
    picked = tl.zeros((BT, K), dtype=tl.float32)
    chosen = tl.zeros((BT, K), dtype=tl.int32)
    for k in tl.static_range(K):
        mx = tl.max(b, axis=1)
        idx = tl.min(tl.where(b == mx[:, None], cols[None, :], NE), axis=1)
        sel = cols[None, :] == idx[:, None]
        p = tl.sum(tl.where(sel, sc, 0.0), axis=1)
        picked = tl.where(kcols[None, :] == k, p[:, None], picked)
        chosen = tl.where(kcols[None, :] == k, idx[:, None], chosen)
        b = tl.where(sel, float("-inf"), b)
    tw = picked / (tl.sum(picked, axis=1)[:, None] + route_eps)
    ls = tl.load(ls_ptr)
    d = chosen - ls
    d = tl.where(d < 0, d + NE, d)
    lid = tl.where(d < NLOCAL, d, -1)
    out = rows[:, None] * K + kcols[None, :]
    tl.store(ids_ptr + out, chosen, mask=r_ok[:, None])
    tl.store(tw_ptr + out, tw, mask=r_ok[:, None])
    tl.store(lid_ptr + out, lid, mask=r_ok[:, None])


@triton.jit
def _routing_align_kernel(logit_ptr, bias_ptr, ids_ptr, tw_ptr, lid_ptr, ls_ptr, sorted_ptr, eid_ptr, npost_ptr,
                          M, mult, route_eps, block_size,
                          BT: tl.constexpr, NE: tl.constexpr, K: tl.constexpr, NLOCAL: tl.constexpr,
                          NB: tl.constexpr):
    """Routing for all M <= BT tokens in one program, then moe_align_block_size on the local ids with
    SGLang's conventions: bucket 0 holds the pairs routed to other GPUs (blocks get expert id -1),
    buckets 1..32 the local experts, each padded to block_size, in bucket order; pad slots hold
    M * K; within a bucket, pairs are in index order."""
    rows = tl.arange(0, BT)
    r_ok = rows < M
    cols = tl.arange(0, NE)
    lg = tl.load(logit_ptr + rows[:, None] * NE + cols[None, :], mask=r_ok[:, None], other=0.0)
    sc = tl.sigmoid(lg * mult)
    b = sc + tl.load(bias_ptr + cols)[None, :]
    kcols = tl.arange(0, K)
    picked = tl.zeros((BT, K), dtype=tl.float32)
    chosen = tl.zeros((BT, K), dtype=tl.int32)
    for k in tl.static_range(K):
        mx = tl.max(b, axis=1)
        idx = tl.min(tl.where(b == mx[:, None], cols[None, :], NE), axis=1)
        sel = cols[None, :] == idx[:, None]
        p = tl.sum(tl.where(sel, sc, 0.0), axis=1)
        picked = tl.where(kcols[None, :] == k, p[:, None], picked)
        chosen = tl.where(kcols[None, :] == k, idx[:, None], chosen)
        b = tl.where(sel, float("-inf"), b)
    tw = picked / (tl.sum(picked, axis=1)[:, None] + route_eps)
    ls = tl.load(ls_ptr)
    d = chosen - ls
    d = tl.where(d < 0, d + NE, d)
    lid = tl.where(d < NLOCAL, d, -1)
    out = rows[:, None] * K + kcols[None, :]
    valid = r_ok[:, None] & (kcols[None, :] >= 0)
    tl.store(ids_ptr + out, chosen, mask=valid)
    tl.store(tw_ptr + out, tw, mask=valid)
    tl.store(lid_ptr + out, lid, mask=valid)

    NP: tl.constexpr = BT * K
    bcols = tl.arange(0, 64)
    bucket = tl.reshape(tl.where(valid, lid + 1, 63), (NP,))
    pair = tl.reshape(out, (NP,))
    pvalid = tl.reshape(valid, (NP,))
    onehot = (bucket[:, None] == bcols[None, :]) & (bcols[None, :] <= NLOCAL)
    oh = onehot.to(tl.int32)
    cnt = tl.sum(oh, axis=0)
    pc = (cnt + block_size - 1) // block_size * block_size
    incl = tl.cumsum(pc, axis=0)
    excl = incl - pc
    total = tl.sum(pc, axis=0)
    rank = tl.sum(tl.where(onehot, tl.cumsum(oh, axis=0), 0), axis=1) - 1
    pos = tl.sum(tl.where(onehot, excl[None, :], 0), axis=1) + rank
    tl.store(npost_ptr, total)
    offs_b = tl.arange(0, NB)
    bstart = offs_b * block_size
    inr = (bstart[:, None] >= excl[None, :]) & (bstart[:, None] < incl[None, :]) & (pc[None, :] > 0)
    eid = tl.sum(tl.where(inr, bcols[None, :] - 1, 0), axis=1)
    tl.store(eid_ptr + offs_b, eid, mask=bstart < total)
    numel = M * K
    offs_p = tl.arange(0, NP)
    for it in range(0, tl.cdiv(total, NP)):
        f = it * NP + offs_p
        tl.store(sorted_ptr + f, tl.zeros((NP,), dtype=tl.int32) + numel, mask=f < total)
    tl.debug_barrier()
    tl.store(sorted_ptr + pos, pair, mask=pvalid)


@triton.jit
def _post_expert_kernel(y_ptr, w_ptr, tw_ptr, lid_ptr, out_ptr, eps, H: tl.constexpr, K: tl.constexpr,
                        USE_PDL: tl.constexpr):
    """sum over this GPU's slots of topk_w * rms(y * (1 + w)) (eps 1e-8), bf16. Slots routed to other
    GPUs' experts (local id -1) hold no data and are skipped."""
    _pdl(USE_PDL)
    tok = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, H)
    w = tl.load(w_ptr + offs).to(tl.float32)
    acc = tl.zeros((H,), dtype=tl.float32)
    for k in tl.static_range(K):
        if tl.load(lid_ptr + tok * K + k) >= 0:
            y = tl.load(y_ptr + (tok * K + k) * H + offs).to(tl.float32) * w
            y = y * tl.rsqrt(tl.sum(y * y, axis=0) / H + eps)
            acc += y * tl.load(tw_ptr + tok * K + k)
    tl.store(out_ptr + tok * H + offs, acc.to(tl.bfloat16))



# ============================================================================ fused attention (K1)
# Copied from the attention track (problems/attention_decode/cand_fused_v1.py, verified on the judge in
# check cbdc008da7f841b5): one kernel per call does the q/k RMSNorm + RoPE + FP8, the k/v cache store,
# split-KV FP8 attention over every key, a two-level merge and the norm-gate epilogue.
LOG2E = 1.4426950408889634
AD_COUNTERS = 1 << 20
NUM_SMS_AD = 132


def _next_p2(x):
    return 1 << max(0, int(x - 1).bit_length())


@triton.jit
def _ad_new_tile(q8, m_i, l_i, acc, qkv_ptr, kc_ptr, vc_ptr, loc_ptr, invf_ptr, b, g, seq, stride_tok,
              ksc, vsc, sm_log2k, eps,
              HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr, ROPE: tl.constexpr, HPC: tl.constexpr,
              HG: tl.constexpr, M: tl.constexpr, DH: tl.constexpr, NEW_PAD: tl.constexpr):
    """The block's own keys/values: norm (+RoPE) k, quantize k and v, store them, attend them."""
    jn = tl.arange(0, NEW_PAD)[:, None, None]
    kh = tl.arange(0, HPC)[None, :, None]
    dd = tl.arange(0, 64)[None, None, :]
    nmask = (jn < L) & (kh < HPC) & (dd < 64)
    tok = b * L + jn
    kbase = tok * stride_tok + HQ * 64 + (g * HPC + kh) * 64
    xk = tl.load(qkv_ptr + kbase + dd, mask=nmask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(xk * xk, axis=2) / 64 + eps)
    xk = xk * rstd[:, :, None]
    if ROPE:
        xp = tl.load(qkv_ptr + kbase + (dd ^ 1), mask=nmask, other=0.0).to(tl.float32) * rstd[:, :, None]
        ang = (seq + jn).to(tl.float32) * tl.load(invf_ptr + dd // 2)
        cs = libdevice.cos(ang)
        sn = libdevice.sin(ang)
        xk = tl.where((dd % 2) == 0, xk * cs - xp * sn, xp * sn + xk * cs)
    k8 = (xk / ksc).to(tl.float8e4nv)
    xv = tl.load(qkv_ptr + kbase + HKV * 64 + dd, mask=nmask, other=0.0).to(tl.float32)
    v8 = (xv / vsc).to(tl.float8e4nv)
    loc = tl.load(loc_ptr + tok, mask=jn < L, other=0)
    coff = loc * (HKV * 64) + (g * HPC + kh) * 64 + dd
    tl.store(kc_ptr + coff, k8, mask=nmask)
    tl.store(vc_ptr + coff, v8, mask=nmask)
    k2 = tl.reshape(k8, (NEW_PAD, DH))
    v2 = tl.reshape(v8, (NEW_PAD, DH))
    s = tl.dot(q8, tl.trans(k2)) * sm_log2k
    jrow = tl.arange(0, M) // HG
    jcol = tl.arange(0, NEW_PAD)
    vis = (jcol[None, :] <= jrow[:, None]) & (jcol[None, :] < L)
    s = tl.where(vis, s, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, 1))
    m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp2(m_i - m_use)
    p = tl.exp2(s - m_use[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = tl.dot(p.to(tl.float16), v2.to(tl.float16), acc * alpha[:, None])
    return m_new, l_i, acc


@triton.jit
def _ad_epilogue(o, b, g, qkv_ptr, out_ptr, stride_tok, vsc, eps,
              HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr, HG: tl.constexpr, M: tl.constexpr):
    rr = tl.arange(0, M)
    d = tl.arange(0, 64)
    j = rr // HG
    qh = g * HG + rr % HG
    tok = b * L + j
    rmask = (j < L)[:, None] & (d < 64)[None, :]
    o = o * vsc
    rstd = tl.rsqrt(tl.sum(o * o, 1) / 64 + eps)
    gate = tl.load(qkv_ptr + tok[:, None] * stride_tok + (HQ + 2 * HKV) * 64 + qh[:, None] * 64 + d[None, :],
                   mask=rmask, other=0.0).to(tl.float32)
    y = o * rstd[:, None] / (1.0 + tl.exp(-gate))
    tl.store(out_ptr + tok[:, None] * (HQ * 64) + qh[:, None] * 64 + d[None, :], y.to(tl.bfloat16), mask=rmask)


@triton.jit
def _ad_load_tile(pt_row, kc_ptr, vc_ptr, start, s_hi, offs_n, kvcol, PAGE: tl.constexpr, HKV: tl.constexpr):
    kpos = start + offs_n
    valid = kpos < s_hi
    if PAGE == 1:
        row = tl.load(pt_row + kpos, mask=valid, other=0).to(tl.int64)
    else:
        row = tl.load(pt_row + kpos // PAGE, mask=valid, other=0).to(tl.int64) * PAGE + kpos % PAGE
    koff = row[:, None] * (HKV * 64) + kvcol[None, :]
    kt = tl.load(kc_ptr + koff, mask=valid[:, None], other=0.0)
    vt = tl.load(vc_ptr + koff, mask=valid[:, None], other=0.0)
    return kt, vt, kpos, valid


@triton.jit
def _ad_tile(q8, m_i, l_i, acc, kt, vt, kpos, valid, wstart, sm_log2k, WMASK: tl.constexpr, PV_FP8: tl.constexpr):
    s = tl.dot(q8, tl.trans(kt)) * sm_log2k
    if WMASK:
        s = tl.where(valid[None, :] & (kpos[None, :] >= wstart[:, None]), s, float("-inf"))
    else:
        s = tl.where(valid[None, :], s, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, 1))
    m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp2(m_i - m_use)
    p = tl.exp2(s - m_use[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    if PV_FP8:
        acc = tl.dot(p.to(tl.float8e4nv), vt, acc * alpha[:, None])
    else:
        acc = tl.dot(p.to(tl.float16), vt.to(tl.float16), acc * alpha[:, None])
    return m_new, l_i, acc


@triton.jit(do_not_specialize=["nsplit", "chunk_fixed", "MAXG"])
def _ad_k1(qkv_ptr, kc_ptr, vc_ptr, pt_ptr, seq_ptr, loc_ptr, ksc_ptr, vsc_ptr, invf_ptr,
        out_ptr, wso_ptr, wsl_ptr, ws2o_ptr, ws2l_ptr, cnt_ptr,
        stride_tok, stride_pt, nsplit, chunk_fixed, MAXG, sm_log2, eps,
        HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr, PAGE: tl.constexpr, WINDOW: tl.constexpr,
        ROPE: tl.constexpr, HPC: tl.constexpr, BLOCK_N: tl.constexpr, L_PAD: tl.constexpr,
        NEW_PAD: tl.constexpr, CHUNK_MODE: tl.constexpr, STAGES: tl.constexpr,
        PV_FP8: tl.constexpr, NEW_FIRST: tl.constexpr, COMB_CH: tl.constexpr, PEEL: tl.constexpr,
        GATE_PF: tl.constexpr, GS: tl.constexpr):
    G: tl.constexpr = HQ // HKV
    HG: tl.constexpr = HPC * G
    DH: tl.constexpr = HPC * 64
    M: tl.constexpr = L_PAD * HG
    NG: tl.constexpr = HKV // HPC
    WMASK: tl.constexpr = WINDOW > 0 and L > 1
    s_id = tl.program_id(0)
    bg = tl.program_id(1)
    b = bg // NG
    g = bg % NG

    # ---- issue everything that does not depend on seq first: q rows, scales, gate L2 prefetch
    j3 = tl.arange(0, L_PAD)[:, None, None]
    lh3 = tl.arange(0, HG)[None, :, None]
    c3 = tl.arange(0, DH)[None, None, :]
    dd3 = c3 % 64
    qmask = (j3 < L) & ((c3 // 64) == (lh3 // G))
    qbase = (b * L + j3) * stride_tok + (g * HG + lh3) * 64
    xq = tl.load(qkv_ptr + qbase + dd3, mask=qmask, other=0.0).to(tl.float32)
    if ROPE:
        xp = tl.load(qkv_ptr + qbase + (dd3 ^ 1), mask=qmask, other=0.0).to(tl.float32)
    ksc = tl.load(ksc_ptr)
    vsc = tl.load(vsc_ptr)
    seq = tl.load(seq_ptr + b)
    if GATE_PF:
        if s_id == 0:
            rr0 = tl.arange(0, M)
            jg = tl.minimum(rr0 // HG, L - 1)
            gp = qkv_ptr + (b * L + jg) * stride_tok + (HQ + 2 * HKV) * 64 + (g * HG + rr0 % HG) * 64
            tl.inline_asm_elementwise("prefetch.global.L2 [$1];", "=r,l", [gp], dtype=tl.int32, is_pure=False,
                                      pack=1)

    if WINDOW > 0:
        lo = tl.maximum(seq - (WINDOW - 1), 0)
    else:
        lo = seq * 0
    n = seq - lo
    if CHUNK_MODE:
        chunk = chunk_fixed
        nsp = tl.maximum(tl.cdiv(n, chunk), 1)
    else:
        nsp = nsplit
        chunk = tl.cdiv(tl.cdiv(n, nsplit), BLOCK_N) * BLOCK_N
    if s_id >= nsp:
        return
    s_lo = lo + s_id * chunk
    s_hi = tl.minimum(s_lo + chunk, seq)
    sm_log2k = sm_log2 * ksc

    offs_n = tl.arange(0, BLOCK_N)
    kvcol = g * DH + tl.arange(0, DH)
    pt_row = pt_ptr + b.to(tl.int64) * stride_pt
    if PEEL:
        # first tile's page-table and K/V loads go out before the query math
        kt0, vt0, kpos0, valid0 = _ad_load_tile(pt_row, kc_ptr, vc_ptr, s_lo, s_hi, offs_n, kvcol, PAGE, HKV)

    # ---- queries: [L_PAD, HG, DH] block-diagonal over the CTA's kv heads -> [M, DH] FP8
    rstd = tl.rsqrt(tl.sum(xq * xq, axis=2) / 64 + eps)
    xq = xq * rstd[:, :, None]
    if ROPE:
        xp = xp * rstd[:, :, None]
        ang = (seq + j3).to(tl.float32) * tl.load(invf_ptr + dd3 // 2)
        cs = libdevice.cos(ang)
        sn = libdevice.sin(ang)
        xq = tl.where((dd3 % 2) == 0, xq * cs - xp * sn, xp * sn + xq * cs)
    q8 = tl.reshape(xq, (M, DH)).to(tl.float8e4nv)

    m_i = tl.full([M], float("-inf"), tl.float32)
    l_i = tl.zeros([M], tl.float32)
    acc = tl.zeros([M, DH], tl.float32)
    if WMASK:
        wstart = seq + tl.arange(0, M) // HG - (WINDOW - 1)
    else:
        wstart = tl.zeros([M], tl.int32)
    is_new = s_id == nsp - 1
    if NEW_FIRST:
        if is_new:
            m_i, l_i, acc = _ad_new_tile(q8, m_i, l_i, acc, qkv_ptr, kc_ptr, vc_ptr, loc_ptr, invf_ptr, b, g, seq,
                                      stride_tok, ksc, vsc, sm_log2k, eps, HQ, HKV, L, ROPE, HPC, HG, M, DH,
                                      NEW_PAD)
    loop_lo = s_lo
    if PEEL:
        m_i, l_i, acc = _ad_tile(q8, m_i, l_i, acc, kt0, vt0, kpos0, valid0, wstart, sm_log2k, WMASK, PV_FP8)
        loop_lo = s_lo + BLOCK_N
    for start in tl.range(loop_lo, s_hi, BLOCK_N, num_stages=STAGES):
        kt, vt, kpos, valid = _ad_load_tile(pt_row, kc_ptr, vc_ptr, start, s_hi, offs_n, kvcol, PAGE, HKV)
        m_i, l_i, acc = _ad_tile(q8, m_i, l_i, acc, kt, vt, kpos, valid, wstart, sm_log2k, WMASK, PV_FP8)

    if not NEW_FIRST:
        if is_new:
            m_i, l_i, acc = _ad_new_tile(q8, m_i, l_i, acc, qkv_ptr, kc_ptr, vc_ptr, loc_ptr, invf_ptr, b, g, seq,
                                      stride_tok, ksc, vsc, sm_log2k, eps, HQ, HKV, L, ROPE, HPC, HG, M, DH,
                                      NEW_PAD)

    # ---- the diagonal blocks of acc: [M, 64]
    if HPC == 1:
        o = acc
    else:
        acc3 = tl.reshape(acc, (M, HPC, 64))
        khr = (tl.arange(0, M) % HG) // G
        sel = tl.arange(0, HPC)[None, :, None] == khr[:, None, None]
        o = tl.sum(tl.where(sel, acc3, 0.0), axis=1)

    if nsp == 1:
        _ad_epilogue(o / l_i[:, None], b, g, qkv_ptr, out_ptr, stride_tok, vsc, eps, HQ, HKV, L, HG, M)
    else:
        rr = tl.arange(0, M)
        d64 = tl.arange(0, 64)
        good = l_i > 0
        lse = tl.where(good, m_i + tl.log2(tl.where(good, l_i, 1.0)), float("-inf"))
        o_n = o / tl.where(good, l_i, 1.0)[:, None]
        slot = bg * nsplit + s_id
        tl.store(wso_ptr + (slot * M + rr[:, None]) * 64 + d64[None, :], o_n)
        tl.store(wsl_ptr + slot * M + rr, lse)
        tl.debug_barrier()
        # two-level tree: the last of each group of GS splits merges the group; the last group-merger
        # merges the groups and finishes. Counters reset themselves.
        grp = s_id // GS
        ngrp = tl.cdiv(nsp, GS)
        gsize = tl.minimum(GS, nsp - grp * GS)
        cbase = cnt_ptr + bg * (MAXG + 1)
        c1 = tl.atomic_add(cbase + 1 + grp, 1, sem="acq_rel", scope="gpu")
        if c1 == gsize - 1:
            og, lg = _ad_merge(wso_ptr, wsl_ptr, bg * nsplit + grp * GS, gsize, M, COMB_CH)
            tl.atomic_xchg(cbase + 1 + grp, 0, sem="relaxed", scope="gpu")
            if ngrp == 1:
                _ad_epilogue(og, b, g, qkv_ptr, out_ptr, stride_tok, vsc, eps, HQ, HKV, L, HG, M)
            else:
                slot2 = bg * MAXG + grp
                tl.store(ws2o_ptr + (slot2 * M + rr[:, None]) * 64 + d64[None, :], og)
                tl.store(ws2l_ptr + slot2 * M + rr, lg)
                tl.debug_barrier()
                c2 = tl.atomic_add(cbase, 1, sem="acq_rel", scope="gpu")
                if c2 == ngrp - 1:
                    of, _ = _ad_merge(ws2o_ptr, ws2l_ptr, bg * MAXG, ngrp, M, COMB_CH)
                    _ad_epilogue(of, b, g, qkv_ptr, out_ptr, stride_tok, vsc, eps, HQ, HKV, L, HG, M)
                    tl.atomic_xchg(cbase, 0, sem="relaxed", scope="gpu")


@triton.jit
def _ad_merge(wo_ptr, wl_ptr, slot0, count, M: tl.constexpr, CH: tl.constexpr):
    """Online merge of `count` partials (normalized o [M, 64], lse [M]) at slots slot0.., in fixed order."""
    rr = tl.arange(0, M)
    d64 = tl.arange(0, 64)
    mx = tl.full([M], float("-inf"), tl.float32)
    den = tl.zeros([M], tl.float32)
    tot = tl.zeros([M, 64], tl.float32)
    for c0 in range(0, count, CH):
        cs_ = c0 + tl.arange(0, CH)
        cm = cs_ < count
        wl = tl.load(wl_ptr + (slot0 + cs_[:, None]) * M + rr[None, :], mask=cm[:, None], other=float("-inf"),
                     cache_modifier=".cg")
        ot = tl.load(wo_ptr + ((slot0 + cs_[:, None, None]) * M + rr[None, :, None]) * 64 + d64[None, None, :],
                     mask=cm[:, None, None], other=0.0, cache_modifier=".cg")
        mn = tl.maximum(mx, tl.max(wl, 0))
        mu = tl.where(mn == float("-inf"), 0.0, mn)
        a = tl.exp2(mx - mu)
        w = tl.exp2(wl - mu[None, :])
        den = den * a + tl.sum(w, 0)
        tot = tot * a[:, None] + tl.sum(ot * w[:, :, None], 0)
        mx = mn
    good = den > 0
    o = tot / tl.where(good, den, 1.0)[:, None]
    lse = tl.where(good, mx + tl.log2(tl.where(good, den, 1.0)), float("-inf"))
    return o, lse



MAX_SPLITS = 256  # per (request, kv group); longer spans get longer chunks


# K1 config: (HPC, BLOCK_N, chunk|nsplit, CHUNK_MODE, num_warps, STAGES, PV_FP8, NEW_FIRST, PEEL)
def _ad_run_k1(data, qkv3, kc, state):
    cfg = data["config"]
    hpc, bn, ns, chunk_mode, nw, stages, pv8, new_first, peel, gs = kc
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"]
    if hkv % hpc:
        hpc = 1
    window = cfg["window"]
    qkv = qkv3
    dev = qkv.device
    invf = state["inv_freq"] if cfg["rope_theta"] else state["zero_freq"]
    pt = data["page_table"]
    max_tok = pt.shape[1] * page
    span = min(max_tok, window) if window else max_tok
    if chunk_mode:
        chunk = max(ns, -(-span // MAX_SPLITS))
        chunk = -(-chunk // bn) * bn
        grid0 = max(1, -(-span // chunk))
    else:
        chunk = 0
        grid0 = max(1, min(ns, MAX_SPLITS))
    hg = hpc * (hq // hkv)
    l_pad = max(_next_p2(length), max(1, 16 // hg))
    m = l_pad * hg
    ng = hkv // hpc
    out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=dev)
    nslots = batch * ng * grid0
    wso = torch.empty((nslots * m * 64,), dtype=torch.float32, device=dev)
    wsl = torch.empty((nslots * m,), dtype=torch.float32, device=dev)
    comb = max(1, (8192 if nw == 4 else 16384) // (m * 64))
    if gs <= 0:
        gs = min(16, max(4, 2 * comb))
    gs = _next_p2(gs)
    maxg = -(-grid0 // gs)
    if maxg > 1:
        ws2o = torch.empty((batch * ng * maxg * m * 64,), dtype=torch.float32, device=dev)
        ws2l = torch.empty((batch * ng * maxg * m,), dtype=torch.float32, device=dev)
    else:
        ws2o, ws2l = wso, wsl
    assert batch * ng * (maxg + 1) <= AD_COUNTERS
    _ad_k1[(grid0, batch * ng)](
        qkv, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], data["k_scale"],
        data["v_scale"], invf, out, wso, wsl, ws2o, ws2l, state["ad_cnt"],
        qkv.stride(1), pt.stride(0), grid0, chunk, maxg,
        cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS,
        HQ=hq, HKV=hkv, L=length, PAGE=page, WINDOW=window, ROPE=bool(cfg["rope_theta"]), HPC=hpc,
        BLOCK_N=bn, L_PAD=l_pad, NEW_PAD=max(16, _next_p2(length)),
        CHUNK_MODE=bool(chunk_mode), STAGES=stages, PV_FP8=bool(pv8), NEW_FIRST=bool(new_first),
        COMB_CH=comb, PEEL=bool(peel), GATE_PF=True, GS=gs, num_warps=nw,
    )
    return out



def _ad_heuristic(cfg, pt_shape):
    """K1 config for shapes outside the tuned table."""
    batch, length = cfg["batch"], cfg["q_len"]
    hkv, page, window = cfg["num_kv_heads"], cfg["page_size"], cfg["window"]
    max_tok = pt_shape[1] * page
    span = min(max_tok, window) if window else max_tok
    hpc = 2 if (hkv % 2 == 0 and length == 1) else 1
    ng = hkv // hpc
    bn = 64
    per_req = max(1, (2 * NUM_SMS_AD) // max(1, batch * ng))  # ~2 waves
    chunk = max(bn * 2, -(-span // per_req))
    chunk = -(-chunk // bn) * bn
    return (hpc, bn, chunk, 1, 4, 2 if window else 3, 0, 1, 1 if window else 0, 0)



# The attention track's H200 sweep winners (check cbdc008da7f841b5) for the scored decode shapes:
# key (sliding, batch, q_len, page) -> K1 config (HPC, BLOCK_N, chunk, CHUNK_MODE, warps, stages, PV_FP8,
# NEW_FIRST, PEEL, GS). Verify blocks stay on FA3 (it won those there).
AD_TABLE = {
    (True, 1, 1, 1): (1, 32, 32, 1, 8, 2, 0, 1, 1, 0),
    (True, 16, 1, 1): (1, 64, 128, 1, 4, 2, 0, 1, 0, 0),
    (True, 32, 1, 1): (1, 64, 256, 1, 4, 2, 0, 1, 0, 0),
    (False, 1, 1, 1): (2, 64, 320, 1, 4, 3, 0, 1, 0, 0),
    (False, 16, 1, 1): (2, 64, 5120, 1, 4, 3, 0, 1, 0, 0),
    (False, 32, 1, 1): (2, 64, 10240, 1, 4, 3, 0, 1, 0, 0),
}


def _attn_choice(state, cfg, pt_shape, plan):
    """("k1", config) or ("fa3",) for this shape. Plan mode per layer kind: "fa3", "k1" (always the fused
    kernel), or "auto" (the tuned table, else K1 on decode steps and FA3 on verify blocks)."""
    mode = plan["attn_sliding"] if cfg["window"] else plan["attn_full"]
    if mode == "fa3":
        return ("fa3",)
    kc = state["ad_table"].get((cfg["window"] > 0, cfg["batch"], cfg["q_len"], cfg["page_size"]))
    if kc is not None:
        return ("k1", kc)
    if mode == "k1" or cfg["q_len"] == 1:
        return ("k1", _ad_heuristic(cfg, pt_shape))
    return ("fa3",)


# ============================================================================ launchers


def _block_m(m):
    for b in (16, 32, 64, 128):
        if m <= b:
            return b
    return 128


# skinny cfg = (BLOCK_N, BLOCK_M, BLOCK_K, split, num_warps, num_stages, evict_first, atomic)
def _skinny_ok(m, n, k, cfg):
    bn, bm, bk, split, nw, ns, ev, at = cfg
    if n % bn or k % bk or split > k // bk:
        return False
    m_pad = -(-m // bm) * bm
    if split > 1 and not at and n * m_pad * split > WS_FLOATS:
        return False
    return (n // bn) * (m_pad // bm) <= N_COUNTERS


def _skinny(x, w, w2, cfg, ws, cnt, out_dtype, pdl, out=None, pf=0, bnd=None, mom=None):
    """bnd = (a, s, alpha, beta, w_pre, mom, s1 or None): x tiles are the boundary built on the fly (x is
    then a); mom = (s, alpha, beta, mom): accumulate the boundary moments of the output in the epilogue."""
    m, k = x.shape
    n = w.shape[0]
    bn, bm, bk, split, nw, ns, ev, at = cfg
    if out is None:
        out = torch.empty((m, n), dtype=torch.float32 if at else out_dtype, device=x.device)
    if bnd is not None:
        _, sp, alp, bep, wpp, momp, s1p = bnd
        s1p = out if s1p is None else s1p
    elif mom is not None:
        sp, alp, bep, momp = mom
        wpp = s1p = out
    else:
        sp = alp = bep = wpp = momp = s1p = out
    _skinny_kernel[(n // bn, split, triton.cdiv(m, bm))](
        x, w, w if w2 is None else w2, out, ws, cnt, m, n, k // bk, split, x.stride(0), w.stride(0), out.stride(0),
        sp, alp, bep, wpp, momp, s1p,
        BLOCK_N=bn, BLOCK_M=bm, BLOCK_K=bk, HILO=w2 is not None, EVICT=bool(ev), ATOMIC=bool(at), USE_PDL=pdl,
        PF=pf, BND=bnd is not None, S1=bnd is not None and bnd[6] is not None, MOM=mom is not None,
        num_warps=nw, num_stages=ns, launch_pdl=pdl)
    return out


def _gemm(x, w, choice, state, pdl, pf=0, bnd=None, mom=None):
    if choice[0] == "skinny" and _skinny_ok(x.shape[0], w.shape[0], x.shape[1], choice[1]):
        return _skinny(x, w, None, choice[1], state["ws"], state["cnt"], torch.bfloat16, pdl, pf=pf if pdl else 0,
                       bnd=bnd, mom=mom)
    assert bnd is None and mom is None
    return F.linear(x, w)


def _launch_qkv(x, state, cfg, q8, gate, data, head0, nheads, pdl):
    bn, bm, bk, split, nw, ns, ev, _ = cfg
    T = x.shape[0]
    c = data["config"]
    _qkv_kernel[(nheads, split, triton.cdiv(T, bm))](
        x, state["qkv_gate"], state["ws"], state["cnt"], q8, gate, gate.stride(0), data["k_cache"], data["v_cache"],
        data["cache_loc"], data["positions"], state["inv_freq"], data["k_scale"], data["v_scale"],
        T, HIDDEN // bk, split, x.stride(0), state["qkv_gate"].stride(0), RMS_EPS, head0,
        BLOCK_M=bm, BLOCK_K=bk, ROPE=bool(c["rope_theta"]), SCALED=c["kv_scale"] != 1.0, EVICT=bool(ev),
        USE_PDL=pdl, num_warps=nw, num_stages=ns, launch_pdl=pdl)


def _qkv_stage(data, state, plan, q8, pdl, gate_side):
    """qkv projection + per-head epilogue. Returns the gate (bf16 [T, 1024], maybe a strided view). With
    gate_side, the gate rows run on the side stream after q/k/v (overlapping attention); the caller
    joins the side stream before the o projection."""
    cfg = data["config"]
    x = data["attn_input"]
    T = x.shape[0]
    choice = plan["qkv"]
    main, side = torch.cuda.current_stream(), state["side"]
    if choice[0] == "skinny":
        gate = torch.empty((T, Q_SIZE), dtype=torch.bfloat16, device=x.device)
        if not gate_side:
            _launch_qkv(x, state, choice[1], q8, gate, data, 0, N_HEAD_TILES, pdl)
            return gate
        _launch_qkv(x, state, choice[1], q8, gate, data, 0, HQ + 2 * HKV, pdl)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            _launch_qkv(x, state, choice[1], q8, gate, data, HQ + 2 * HKV, HQ, False)
        return gate
    w = state["qkv_gate"]
    if gate_side:
        qkv = _gemm(x, w[: Q_SIZE + 2 * HKV * HD], choice, state, pdl)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            gate = F.linear(x, w[Q_SIZE + 2 * HKV * HD:])
        if not torch.cuda.is_current_stream_capturing():
            gate.record_stream(main)
    else:
        qkv = _gemm(x, w, choice, state, pdl)
        gate = qkv[:, Q_SIZE + 2 * HKV * HD:]
    bm = 16 if T <= 16 else 32
    _qkv_post_kernel[(HQ + 2 * HKV, triton.cdiv(T, bm))](
        qkv, qkv.stride(0), q8, data["k_cache"], data["v_cache"], data["cache_loc"], data["positions"],
        state["inv_freq"], data["k_scale"], data["v_scale"], T, RMS_EPS, BLOCK_M=bm,
        ROPE=bool(cfg["rope_theta"]), SCALED=cfg["kv_scale"] != 1.0, USE_PDL=pdl, num_warps=4, launch_pdl=pdl)
    return gate


def _o_stage(attn, gate, state, plan, pdl, mom=None):
    T = attn.shape[0]
    choice = plan["o"]
    if choice[0] == "skinny_fused":
        bn, bm, bk, split, nw, ns, ev, _ = choice[1]
        out = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=attn.device)
        sp, alp, bep, momp = mom if mom is not None else (out, out, out, out)
        _o_kernel[(HIDDEN // bn, split, triton.cdiv(T, bm))](
            attn, gate, state["o"], out, state["ws"], state["cnt"], T, HIDDEN, Q_SIZE // bk, split,
            attn.stride(0), gate.stride(0), state["o"].stride(0), out.stride(0), RMS_EPS, sp, alp, bep, momp,
            BLOCK_N=bn, BLOCK_M=bm, BLOCK_K=bk, EVICT=bool(ev), USE_PDL=pdl, PF=plan["pf"] if pdl else 0,
            MOM=mom is not None, num_warps=nw, num_stages=ns, launch_pdl=pdl)
        return out
    o_in = torch.empty((T, Q_SIZE), dtype=torch.bfloat16, device=attn.device)
    R = T * HQ
    _norm_gate_kernel[(triton.cdiv(R, 16),)](attn, gate, o_in, R, attn.stride(0), gate.stride(0), RMS_EPS,
                                             BLOCK_R=16, USE_PDL=pdl, num_warps=4, launch_pdl=pdl)
    return _gemm(o_in, state["o"], choice, state, pdl, plan["pf"], mom=mom)


def _attention(data, q8, state):
    cfg = data["config"]
    T = cfg["tokens"]
    window = cfg["window"]
    if _HAS_FA3 and not state.get("force_fallback"):
        scaled = cfg["kv_scale"] != 1.0
        descale = {}
        if scaled:
            b = cfg["batch"]
            descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(b, HKV),
                           v_descale=data["v_scale"].reshape(1, 1).expand(b, HKV))
        out = flash_attn_with_kvcache(
            q=q8, k_cache=data["k_cache"], v_cache=data["v_cache"], page_table=data["page_table"],
            cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=cfg["q_len"],
            softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
            window_size=(window - 1, 0) if window else (-1, -1),
            scheduler_metadata=data["scheduler_metadata"], **descale)
        if isinstance(out, tuple):
            out = out[0]
        out = out.reshape(T, Q_SIZE)
        return out if out.dtype == torch.bfloat16 else out.to(torch.bfloat16)
    return _attention_fallback(data, q8)


def _attention_fallback(data, q8):
    """Local stand-in for FA3 (no sgl_kernel): dense masked attention over every slot the page table can
    hold, with the FP8 queries FA3 sees. Graph-safe (no value-dependent shapes)."""
    cfg = data["config"]
    batch, length, page = cfg["batch"], cfg["q_len"], cfg["page_size"]
    table = data["page_table"].long()
    kf = data["k_cache"].view(-1, HKV, HD)
    vf = data["v_cache"].view(-1, HKV, HD)
    ks, vs = data["k_scale"], data["v_scale"]
    t = torch.arange(table.shape[1] * page, device=q8.device)
    pos = data["positions"].view(batch, length)
    q = q8.float().view(batch, length, HKV, HQ // HKV, HD)
    out = torch.empty((batch, length, HQ, HD), device=q8.device)
    scale = cfg["sm_scale"] * cfg["qk_scale_factor"]
    for b in range(batch):
        rows = table[b].clamp(min=0)[t // page] * page + t % page
        keys = kf[rows].float() * ks
        vals = vf[rows].float() * vs
        visible = t[None, :] <= pos[b][:, None]
        if cfg["window"]:
            visible &= t[None, :] > pos[b][:, None] - cfg["window"]
        att = torch.einsum("lkgd,skd->lkgs", q[b], keys) * scale
        att = att.masked_fill(~visible[:, None, None, :], float("-inf")).softmax(-1)
        out[b] = torch.einsum("lkgs,skd->lkgd", att, vals).reshape(length, HQ, HD)
    return out.reshape(-1, Q_SIZE).to(torch.bfloat16)


def _block_size_m(num_tokens):
    for block_size_m in BLOCK_SIZE_M_CANDIDATES:
        if num_tokens * TOP_K / LOCAL_EXPERTS / block_size_m < 0.9:
            break
    return block_size_m


def _align_buffers(num_tokens, block_size, dev):
    """The buffers moe_align_block_size allocates (same sizes, so Marlin sees the same shapes)."""
    numel = num_tokens * TOP_K
    if numel < N_EXPERTS + 1:
        max_padded = numel * block_size
    else:
        max_padded = numel + (N_EXPERTS + 1) * (block_size - 1)
    max_padded = (max_padded + 3) // 4 * 4
    sorted_ids = torch.empty((max_padded,), dtype=torch.int32, device=dev)
    expert_ids = torch.empty((triton.cdiv(max_padded, block_size),), dtype=torch.int32, device=dev)
    n_post = torch.empty((1,), dtype=torch.int32, device=dev)
    return sorted_ids, expert_ids, n_post


def _experts_marlin(x, topk_w, lids, state, aligned=None):
    """MuseSpark1xFp4Experts._marlin_expert_outputs as SGLang runs it; local ids are already 0-31 / -1.
    Returns the per-slot expert outputs [T, 8, 4096] bf16 (rows of other GPUs' slots are not written)."""
    bank = state["bank"]
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    block_size_m = _block_size_m(num_tokens)
    if aligned is None:
        sorted_ids, block_experts, n_padded = moe_align_block_size(lids, block_size_m, N_EXPERTS)
    else:
        sorted_ids, block_experts, n_padded = aligned
    cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                  use_fp32_reduce=True, is_zp_float=False)
    ws = bank["workspace"]
    cache1 = moe_wna16_marlin_gemm(
        x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_w, top_k=TOP_K,
        size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=lids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(
        cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_w, top_k=1,
        size_m=num_tokens * TOP_K, size_n=size_k, size_k=size_n, **common)
    return y.view(num_tokens, TOP_K, size_k)


def _experts_fallback(x, lids, state):
    """Local stand-in for Marlin (no sglang): every local expert on every slot, dequantized per call
    (graph-safe); slots routed elsewhere are left as NaN to prove the post-norm kernel skips them."""
    from nvfp4 import dequantize

    w = state["raw"]
    T = x.shape[0]
    xr = x.repeat_interleave(TOP_K, 0)
    flat = lids.view(-1)
    y = torch.full((T * TOP_K, D_EXPERT), float("nan"), dtype=torch.bfloat16, device=x.device)
    for e in range(LOCAL_EXPERTS):
        w13 = dequantize(w["w13"][e], w["w13_sf"][e], w["w13_gs"][e]).to(torch.bfloat16)
        hh = xr @ w13.T
        del w13
        inter = (F.silu(hh[:, :D_EXPERT].float()) * hh[:, D_EXPERT:].float()).to(torch.bfloat16)
        w2 = dequantize(w["w2"][e], w["w2_sf"][e], w["w2_gs"][e]).to(torch.bfloat16)
        ye = inter @ w2.T
        y = torch.where((flat == e)[:, None], ye, y)
    return y.view(T, TOP_K, D_EXPERT)


def _layer(data, state, plan):
    cfg = data["config"]
    T = cfg["tokens"]
    dev = data["attn_input"].device
    pdl = plan["pdl"]

    # --- attention
    main, side = torch.cuda.current_stream(), state["side"]
    # The post-attention boundary folded into the o epilogue (moments) and the pooler/router prologues.
    fb = (plan["fuse_boundary"] and T <= MOM_MAX_T and plan["o"][0] != "cublas" and plan["pooler"][0] == "skinny"
          and _skinny_ok(T, D_EXPERT, HIDDEN, plan["pooler"][1]) and _skinny_ok(T, HIDDEN, Q_SIZE, plan["o"][1]))
    mom_args = (data["stream"], state["alpha1"], state["beta1"], state["mom"]) if fb else None
    attn_c = _attn_choice(state, cfg, data["page_table"].shape, plan)
    if attn_c[0] == "k1":
        # plain qkv GEMM -> fused attention kernel (norm, RoPE, cache store, attention, norm-gate) -> plain o
        qkv = _gemm(data["attn_input"], state["qkv_gate"], plan["qkv"], state, pdl)
        attn = _ad_run_k1(data, qkv.view(cfg["batch"], cfg["q_len"], QKV_N), attn_c[1], state).view(T, Q_SIZE)
        oc = plan["o"]
        a = _gemm(attn, state["o"], ("skinny", oc[1]) if oc[0] == "skinny_fused" else oc, state, pdl, plan["pf"],
                  mom=mom_args)
        q8 = gate = None
    else:
        q8 = torch.empty((T, HQ, HD), dtype=FP8, device=dev)
        gate_side = plan["gate_side_sliding"] if cfg["window"] else plan["gate_side_full"]
        gate = _qkv_stage(data, state, plan, q8, pdl, gate_side)
        attn = _attention(data, q8, state)
        if gate_side:
            main.wait_stream(side)
        a = _o_stage(attn, gate, state, plan, pdl, mom=mom_args)

    # --- post-attention boundary
    s1 = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
    if fb:
        h = None
        bnd = (a, data["stream"], state["alpha1"], state["beta1"], state["w_pre_ffn"], state["mom"])
    else:
        h = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
        _attn_boundary_kernel[(T,)](a, data["stream"], s1, h, state["alpha1"], state["beta1"], state["w_pre_ffn"],
                                    POST_NORM_EPS, RMS_EPS, H=HIDDEN, USE_PDL=pdl, num_warps=16, launch_pdl=pdl)

    # --- router + routing on the side stream, overlapping the pooler
    logits = torch.empty((T, N_EXPERTS), dtype=torch.float32, device=dev)
    ids = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
    tw = torch.empty((T, TOP_K), dtype=torch.float32, device=dev)
    lids = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
    fuse_align = plan["align"] == "fused" and T <= ALIGN_MAX_T and _HAS_MARLIN and not state.get("force_fallback")
    if fuse_align:
        bsm = _block_size_m(T)
        sorted_ids, block_experts, n_padded = _align_buffers(T, bsm, dev)
    side.wait_stream(main)
    with torch.cuda.stream(side):
        rc = plan["router"][1]
        logits.zero_()
        _skinny(a if fb else h, state["router_hi"], state["router_lo"], rc, state["ws_side"], state["cnt_side"],
                torch.float32, False, out=logits, bnd=bnd + (None,) if fb else None)
        if fuse_align:
            numel = T * TOP_K
            nb = min(numel, -(-(numel + (LOCAL_EXPERTS + 1) * (bsm - 1)) // bsm), block_experts.numel())
            _routing_align_kernel[(1,)](
                logits, state["router_bias"], ids, tw, lids, data["local_start"], sorted_ids, block_experts,
                n_padded, T, ROUTER_MULT, ROUTE_EPS, bsm, BT=max(2, triton.next_power_of_2(T)), NE=N_EXPERTS,
                K=TOP_K, NLOCAL=LOCAL_EXPERTS, NB=max(2, triton.next_power_of_2(nb)), num_warps=8)
        else:
            # check 1: 16-32 tokens per 4-warp program spilled registers (12-57 us); 4 tokens do not
            bt = ROUTE_BT
            _routing_kernel[(triton.cdiv(T, bt),)](
                logits, state["router_bias"], ids, tw, lids, data["local_start"], T, ROUTER_MULT, ROUTE_EPS,
                BT=bt, NE=N_EXPERTS, K=TOP_K, NLOCAL=LOCAL_EXPERTS, USE_PDL=False, num_warps=4)
    p = _gemm(a if fb else h, state["pooler"], plan["pooler"], state, pdl, plan["pf"], bnd=bnd + (s1,) if fb else None)
    xm = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
    _row_norm_kernel[(T,)](p, state["w_pre_expert"], xm, RMS_EPS, H=D_EXPERT, USE_PDL=pdl, num_warps=8,
                           launch_pdl=pdl)
    main.wait_stream(side)

    # --- experts
    if _HAS_MARLIN and not state.get("force_fallback"):
        y = _experts_marlin(xm, tw, lids, state, (sorted_ids, block_experts, n_padded) if fuse_align else None)
    else:
        y = _experts_fallback(xm, lids, state)
    mo = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
    _post_expert_kernel[(T,)](y, state["w_post_expert"], tw, lids, mo, POST_NORM_EPS, H=D_EXPERT, K=TOP_K,
                              USE_PDL=pdl, num_warps=8, launch_pdl=pdl)

    # --- unpooler + FFN boundary
    sliced = T <= SLICED_MAX_TOKENS
    unp = state["unpooler_slice"] if sliced else state["unpooler"]
    f = _gemm(mo, unp, plan["unpooler"], state, pdl, plan["pf"])
    hidden = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    s2 = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
    dbg = state.get("dbg")
    if dbg is not None:
        if h is None:  # the boundary ran inside the pooler: rebuild h for the checks
            torch.cuda.current_stream().synchronize()
            hh = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
            tmp = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
            _attn_boundary_kernel[(T,)](a, data["stream"], tmp, hh, state["alpha1"], state["beta1"],
                                        state["w_pre_ffn"], POST_NORM_EPS, RMS_EPS, H=HIDDEN, USE_PDL=False)
            h = hh
        dbg.update(q8=q8, gate=gate, attn=attn, a=a, s1=s1, h=h, logits=logits, ids=ids, tw=tw, lids=lids, p=p,
                   xm=xm, y=y, mo=mo, f=f)
    _ffn_boundary_kernel[(T,)](f, f.stride(0), s1, hidden, s2, state["w_post_ffn"], state["alpha2"],
                               state["beta2"], state["w_next"], POST_NORM_EPS, RMS_EPS, state["mom"],
                               NCOLS=UNPOOL_SLICE if sliced else HIDDEN, H=HIDDEN, USE_PDL=pdl, ZERO_MOM=fb,
                               num_warps=16, launch_pdl=pdl)
    return hidden, s2, ids


# ============================================================================ plans

S = "skinny"
_EXTRA = dict(align="fused", gate_side_sliding=False, gate_side_full=False, pf=0, attn_sliding="auto",
              attn_full="auto", fuse_boundary=False)
# Starting points: the bf16_proj H200 winners (dev/cand_v2_fixed.py TUNED).
DEFAULT_PLANS: dict = {
    # T <= 8: check 9f2f462007f945f7's in-prepare sweep winners
    1: dict(qkv=(S, (64, 16, 128, 4, 4, 4, 0, 0)), o=(S, (64, 16, 256, 1, 4, 4, 1, 0)),
            pooler=(S, (64, 16, 256, 2, 4, 4, 1, 0)), unpooler=(S, (64, 16, 256, 4, 4, 4, 0, 0)),
            router=(S, (32, 16, 128, 16, 4, 4, 0, 1)), pdl=True, **_EXTRA),
    8: dict(qkv=(S, (64, 16, 256, 2, 4, 4, 0, 0)), o=("skinny_fused", (64, 16, 256, 1, 4, 4, 1, 0)),
            pooler=(S, (64, 16, 256, 2, 4, 4, 0, 0)), unpooler=(S, (64, 16, 256, 8, 4, 4, 0, 0)),
            router=(S, (32, 16, 128, 33, 4, 4, 0, 1)), pdl=True, **dict(_EXTRA, gate_side_full=True)),
    16: dict(qkv=(S, (64, 16, 256, 2, 4, 4, 0, 0)), o=("skinny_fused", (64, 16, 256, 1, 4, 4, 0, 0)),
             pooler=(S, (64, 16, 128, 4, 4, 3, 0, 0)), unpooler=(S, (64, 16, 256, 1, 4, 4, 0, 0)),
             router=(S, (32, 16, 128, 32, 4, 4, 1, 1)), pdl=True, **_EXTRA),
    32: dict(qkv=(S, (64, 32, 256, 2, 4, 4, 1, 0)), o=("skinny_fused", (64, 32, 128, 1, 4, 4, 0, 0)),
             pooler=(S, (64, 32, 256, 2, 4, 4, 1, 0)), unpooler=(S, (64, 32, 256, 1, 4, 4, 0, 0)),
             router=(S, (32, 32, 128, 16, 4, 4, 1, 1)), pdl=True, **_EXTRA),
    64: dict(qkv=("cublas",), o=("skinny_fused", (64, 64, 128, 1, 4, 4, 0, 0)),
             pooler=(S, (64, 64, 128, 2, 4, 4, 1, 0)), unpooler=("cublas",),
             router=(S, (64, 64, 64, 32, 4, 4, 1, 1)), pdl=True, **_EXTRA),
    128: dict(qkv=("cublas",), o=("cublas",), pooler=("cublas",), unpooler=("cublas",),
              router=(S, (64, 128, 64, 33, 4, 4, 1, 1)), pdl=True, **_EXTRA),
    256: dict(qkv=("cublas",), o=("cublas",), pooler=("cublas",), unpooler=("cublas",),
              router=(S, (64, 128, 64, 16, 4, 3, 1, 1)), pdl=True, **_EXTRA),
}
SAFE_PLAN = dict(qkv=("cublas",), o=("cublas",), pooler=("cublas",), unpooler=("cublas",),
                 router=(S, (64, 128, 64, 16, 4, 3, 1, 1)), pdl=False, align="sglang", gate_side_sliding=False,
                 gate_side_full=False, pf=0, attn_sliding="fa3", attn_full="fa3", fuse_boundary=False)


def _shrink_stages(plan, ns_max=2):
    out = dict(plan)
    for key in ("qkv", "o", "pooler", "unpooler", "router"):
        c = out[key]
        if c[0] != "cublas":
            cfg = c[1]
            out[key] = (c[0], cfg[:5] + (min(cfg[5], ns_max),) + cfg[6:])
    return out


def _bucket(T):
    for b in BUCKETS:
        if T <= b:
            return b
    return None


def _plan_for(state, T):
    b = _bucket(T)
    plan = state["plans"].get(b) if b is not None else None
    return plan if plan is not None else state["plans"][256]


def _fmt_choice(c):
    if c[0] == "cublas":
        return "cublas"
    bn, bm, bk, split, nw, ns, ev, at = c[1]
    tag = "F" if c[0] == "skinny_fused" else ""
    return f"{tag}{bn}/{bm}/{bk}/s{split}/w{nw}/st{ns}{'/ef' if ev else ''}{'/at' if at else ''}"


def _fmt_plan(p):
    return (f"qkv={_fmt_choice(p['qkv'])} o={_fmt_choice(p['o'])} pool={_fmt_choice(p['pooler'])} "
            f"unp={_fmt_choice(p['unpooler'])} rt={_fmt_choice(p['router'])} pdl={int(p['pdl'])} "
            f"al={p['align'][0]} gs={int(p['gate_side_sliding'])}{int(p['gate_side_full'])} pf={p['pf']} "
            f"at={p['attn_sliding'][0]}{p['attn_full'][0]} fb={int(p['fuse_boundary'])}")


# ============================================================================ tuning (prepare only)


def _synthetic_input(batch, q_len, ctx, layer, dev, seed=0, kv_scale=1.0):
    """Judge-shaped inputs (page 1, agentic spread for batch > 1) from random data."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    T = batch * q_len
    page = 1
    if batch > 1:
        u = torch.rand((batch,), generator=gen, device=dev)
        seq = (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1, math.ceil(ctx * 1.075))
        longest = math.ceil(ctx * 1.075)
    else:
        seq = torch.full((batch,), ctx, dtype=torch.int64, device=dev)
        longest = ctx
    max_pages = longest + q_len
    total = batch * max_pages
    perm = torch.randperm(total, generator=gen, device=dev).to(torch.int32)
    page_table = perm.view(batch, max_pages).clone()
    pages_per = seq + q_len
    page_table[torch.arange(max_pages, device=dev)[None, :] >= pages_per[:, None]] = -1
    positions = (seq[:, None] + torch.arange(q_len, device=dev)).reshape(-1)
    cache_loc = torch.gather(page_table.long(), 1, positions.view(batch, q_len)).reshape(-1)
    base = torch.randn((1 << 16, HKV * HD), generator=gen, device=dev).to(FP8)
    reps = -(-total // base.shape[0])
    k_cache = base.repeat(reps, 1)[:total].view(total, page, HKV, HD).contiguous()
    v_cache = k_cache.flip(0).contiguous()
    stream = torch.randn((T, HIDDEN), generator=gen, device=dev)
    stream = stream + 0.7 * torch.randn((1, HIDDEN), generator=gen, device=dev)
    attn_input = (stream * torch.rsqrt(stream.pow(2).mean(-1, keepdim=True) + RMS_EPS)).to(torch.bfloat16)
    cache_seqlens = (seq + q_len).to(torch.int32)
    cu = torch.arange(0, T + 1, q_len, dtype=torch.int32, device=dev)
    sched = None
    if layer == "full" and q_len == 1 and _HAS_FA3:
        try:
            from sgl_kernel.flash_attn import get_scheduler_metadata

            sched = get_scheduler_metadata(
                batch_size=batch, max_seqlen_q=1, max_seqlen_k=int(cache_seqlens.max()), num_heads=HQ,
                num_heads_k=HKV, headdim=HD, cache_seqlens=cache_seqlens, qkv_dtype=FP8, cu_seqlens_q=cu,
                page_size=page, causal=True, num_splits=0)
        except Exception:
            sched = None
    one = torch.tensor(kv_scale, dtype=torch.float32, device=dev)
    return {
        "stream": stream, "attn_input": attn_input, "positions": positions, "cache_loc": cache_loc,
        "cache_seqlens": cache_seqlens, "cu_seqlens_q": cu, "scheduler_metadata": sched,
        "k_cache": k_cache, "v_cache": v_cache, "k_scale": one, "v_scale": one.clone(),
        "page_table": page_table, "seq_lens": seq.to(torch.int32),
        "local_start": torch.zeros((1,), dtype=torch.int32, device=dev),
        "config": {"batch": batch, "q_len": q_len, "tokens": T, "hidden": HIDDEN, "num_q_heads": HQ,
                   "num_kv_heads": HKV, "head_dim": HD, "page_size": page,
                   "window": 2048 if layer == "sliding" else 0,
                   "rope_theta": ROPE_THETA if layer == "sliding" else 0.0,
                   "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125, "kv_scale": kv_scale,
                   "n_experts": N_EXPERTS, "top_k": TOP_K, "local_experts": LOCAL_EXPERTS},
    }


def _graph_time(fn, flush, reps=TUNE_REPS):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for a, b in ev:
        flush.sum()
        a.record()
        g.replay()
        b.record()
    torch.cuda.synchronize()
    del g
    ts = sorted(a.elapsed_time(b) * 1e3 for a, b in ev)
    return ts[len(ts) // 2]


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12))


def _snapshot(data, state, plan):
    """Run one layer and keep what a variant must agree on: outputs, the router input h, new cache rows."""
    state["dbg"] = {}
    out = _layer(data, state, plan)
    torch.cuda.synchronize()
    dbg = state.pop("dbg")
    loc = data["cache_loc"]
    kc = data["k_cache"].view(-1, HKV * HD)[loc].float()
    vc = data["v_cache"].view(-1, HKV * HD)[loc].float()
    return [t.detach().clone() for t in out] + [kc, vc, dbg["h"].clone()]


def _agree(snap, ref):
    """h and the cache rows must match; outputs are compared on tokens whose experts match (near-tie
    routing may legitimately differ). Returns (ok, conclusive, msg)."""
    e_k, e_v, e_x = _rel(snap[3], ref[3]), _rel(snap[4], ref[4]), _rel(snap[5], ref[5])
    same = (snap[2].sort(-1).values == ref[2].sort(-1).values).all(-1)
    frac = float(same.float().mean())
    msg = f"k{e_k:.0e} v{e_v:.0e} h{e_x:.0e} ids{frac:.2f}"
    # Legitimate differences: FP8 rounding flips (cuBLAS reduces split-K partials in bf16 by default),
    # and the attention's sensitivity to them. A broken kernel gives O(1) errors.
    if not (e_k < 6e-2 and e_v < 6e-2 and e_x < 6e-2):
        return False, True, msg
    if frac < 0.5:
        return True, False, msg
    e_h = _rel(snap[0][same], ref[0][same])
    e_s = _rel(snap[1][same], ref[1][same])
    msg += f" out{e_h:.0e} st{e_s:.0e}"
    return e_h < 6e-2 and e_s < 6e-2, True, msg


def _run_checked(data, state, plan, ref):
    """(plan that ran, ok, msg): retries with fewer pipeline stages when shared memory runs out."""
    for ns_max in (None, 3, 2, 1):
        cand = plan if ns_max is None else _shrink_stages(plan, ns_max)
        try:
            snap = _snapshot(data, state, cand)
        except triton.runtime.errors.OutOfResources:
            continue
        except Exception as e:  # noqa: BLE001
            return cand, False, f"ERR {type(e).__name__}: {str(e)[:80]}"
        if ref is None:
            return cand, True, "ref"
        ok, conclusive, msg = _agree(snap, ref)
        return cand, ok, msg + ("" if conclusive else " (inconclusive)")
    return plan, False, "OutOfResources"


def _fallback_chain(plan):
    """The plan, then the same plan with SGLang's align, then with cuBLAS qkv/o, then SAFE_PLAN."""
    a = dict(plan, align="sglang")
    b = dict(a, qkv=("cublas",), o=("cublas",), gate_side_sliding=False, gate_side_full=False)
    return [plan, a, b, dict(SAFE_PLAN)]


def _warm_plans(state):
    """Compile every bucket's plan on small synthetic inputs (both layer kinds and a non-unit kv scale),
    shrinking pipeline depth on OutOfResources; with FA3 and Marlin present, also check each plan
    against SAFE_PLAN and fall back to it on a mismatch."""
    dev = state["qkv_gate"].device
    lines = []
    for b in BUCKETS:
        batch, q_len = (b, 1) if b <= 64 else (b // 8, 8)
        plan = state["plans"][b]
        for layer, kv in (("sliding", 1.0), ("full", 1.0), ("sliding", 0.5)):
            data = _synthetic_input(batch, q_len, 600, layer, dev, seed=7 * b + len(layer), kv_scale=kv)
            ref = None
            if (_HAS_FA3 and _HAS_MARLIN) or SELF_CHECK_LOCAL:
                ref = _snapshot(data, state, dict(SAFE_PLAN))
            for i, cand in enumerate(_fallback_chain(plan)):
                ran, ok, msg = _run_checked(data, state, cand, ref)
                if ok:
                    break
                lines.append(f"[warm] T{b} {layer} kv{kv}: {msg} -> fallback {i + 1}")
            plan = ran if ok else dict(SAFE_PLAN)
            if ok and ref is not None:
                lines.append(f"[warm] T{b} {layer} kv{kv}: ok {msg}")
        state["plans"][b] = plan
    torch.cuda.synchronize()
    if lines:
        print("\n".join(lines), flush=True)


def _alternatives(b):
    """Per-bucket coordinate moves (partial plans), most valuable first (the sweep has a time budget)."""
    alts = [("moe", "marlin"), ("attn_sliding", "fa3")]
    if b <= 32:
        alts += [("fuse_boundary", True)]
    if b <= ALIGN_MAX_T:
        alts += [("align", "sglang")]
    alts += [("pdl", False), ("gate_side_sliding", True)]
    if b <= 32:
        bm = 16 if b <= 16 else 32
        alts += [("qkv", (S, (64, bm, 128, 4, 4, 4, 0, 0))), ("qkv", (S, (64, bm, 256, 2, 4, 4, 1, 0))),
                 ("qkv", ("cublas",)),
                 ("o", (S, (64, bm, 256, 1, 4, 4, 1, 0))), ("o", ("skinny_fused", (64, bm, 128, 1, 4, 4, 0, 0))),
                 ("o", ("cublas",)),
                 ("pooler", (S, (64, bm, 128, 4, 4, 3, 0, 0))), ("pooler", (S, (64, bm, 256, 2, 4, 4, 1, 0))),
                 ("pooler", ("cublas",))]
        if b <= 8:
            alts += [("unpooler", (S, (64, 16, 256, 4, 4, 4, 0, 0))), ("unpooler", (S, (64, 16, 256, 8, 4, 4, 0, 0)))]
        else:
            alts += [("unpooler", ("cublas",))]
    elif b == 64:
        alts += [("qkv", (S, (64, 64, 128, 2, 4, 4, 1, 0))), ("o", ("cublas",)), ("pooler", ("cublas",))]
    return alts


SWEEP_SHAPES = {  # bucket -> (batch, q_len) of its scored sliding shape
    1: (1, 1), 8: (1, 8), 16: (16, 1), 32: (32, 1), 128: (16, 8), 256: (32, 8)}


def _tune(state):
    t0 = time.time()
    dev = state["qkv_gate"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    lines, notes = [], []
    tiny = torch.zeros(1, device=dev)
    lines.append(f"[cal] empty graph {_graph_time(lambda: tiny.add_(1), flush):.2f} us")
    for b, (batch, q_len) in SWEEP_SHAPES.items():
        if time.time() - t0 > TUNE_BUDGET_S:
            notes.append(f"budget hit before bucket {b}")
            break
        T = batch * q_len
        data = _synthetic_input(batch, q_len, 80000, "sliding", dev, seed=b)
        ref = _snapshot(data, state, dict(SAFE_PLAN))

        def measure(plan, d=data, r=ref):
            ran, ok, msg = _run_checked(d, state, plan, r)
            if not ok:
                return None, ran, "BAD " + msg
            state["plans"][b] = ran
            return _graph_time(lambda: _layer(d, state, ran), flush), ran, msg

        safe_t, _, _ = measure(dict(SAFE_PLAN))
        row = [f"T{T} safe=" + (f"{safe_t:.1f}" if safe_t is not None else "ERR")]
        best_t, best = None, dict(SAFE_PLAN)
        for i, cand in enumerate(_fallback_chain(dict(DEFAULT_PLANS[b]))):
            best_t, best, msg = measure(cand)
            row.append(f"default{i}=" + (f"{best_t:.1f}" if best_t is not None else msg))
            if best_t is not None:
                break
        if best_t is None:
            best, best_t = dict(SAFE_PLAN), safe_t
        for key, val in _alternatives(b):
            if time.time() - t0 > TUNE_BUDGET_S:
                row.append("budget")
                break
            cand = dict(best)
            cand[key] = val
            t, ran, msg = measure(cand)
            label = _fmt_choice(val) if isinstance(val, tuple) else val
            row.append(f"{key}:{label}=" + (f"{t:.1f}" if t is not None else msg))
            if t is not None and t < best_t - 0.3:
                best, best_t = ran, t
        del data, ref
        # full-attention layer at the same T: the gate side stream competes with attention there
        if b <= 32 and time.time() - t0 < TUNE_BUDGET_S:
            dfull = _synthetic_input(batch, q_len, 80000, "full", dev, seed=b + 1)
            rfull = _snapshot(dfull, state, dict(SAFE_PLAN))
            tf, _, _ = measure(dict(best), dfull, rfull)
            row.append(f"full={tf if tf is None else round(tf, 1)}")
            for key, val in (("attn_full", "fa3"), ("gate_side_full", True)):
                cand = dict(best)
                cand[key] = val
                tg, ran, msg = measure(cand, dfull, rfull)
                row.append(f"full+{key}:{val}=" + (f"{tg:.1f}" if tg else msg))
                if tg is not None and (tf is None or tg < tf - 0.3):
                    best, tf = dict(best, **{key: val}), tg
            del dfull, rfull
        state["plans"][b] = best
        lines.append(" | ".join(row))
        lines.append(f"  -> T{T} best {best_t:.1f} us: {_fmt_plan(best)}")
        torch.cuda.empty_cache()
    del flush
    print(f"[tune] {time.time() - t0:.1f}s torch {torch.__version__} triton {triton.__version__} "
          f"fa3={_HAS_FA3} marlin={_HAS_MARLIN} {torch.cuda.get_device_name()}")
    print("\n".join(lines + notes), flush=True)


# ============================================================================ API


def _marlin_bank(weights):
    device = weights["w13"].device
    import types

    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"].contiguous(),
        w2_weight=weights["w2"].contiguous(),
        w13_weight_scale=weights["w13_sf"].contiguous(),
        w2_weight_scale=weights["w2_sf"].contiguous(),
        w13_weight_scale_2=weights["w13_gs"].contiguous(),
        w2_weight_scale_2=weights["w2_gs"].contiguous(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    return {
        "w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
        "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
        "size_n": layer.intermediate_size_per_partition,
        "workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
    }


def _residual_coefficients(gate):
    w = gate.view(1, -1).float() / 0.3
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3))
    return alpha.reshape(-1).contiguous(), beta.reshape(-1).contiguous()


def prepare(weights):
    dev = weights["qkv_gate"].device
    state: dict[str, Any] = {}
    for name in ("qkv_gate", "o", "pooler", "unpooler"):
        state[name] = weights[name].contiguous()
    state["unpooler_slice"] = state["unpooler"][:UNPOOL_SLICE]
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    state["router_hi"] = hi.contiguous()
    state["router_lo"] = (router - hi.float()).to(torch.bfloat16).contiguous()
    state["router_bias"] = weights["router_bias"].float().contiguous()
    state["inv_freq"] = (1.0 / (ROPE_THETA ** (torch.arange(0, HD, 2, device=dev).float() / HD))).contiguous()
    state["alpha1"], state["beta1"] = _residual_coefficients(weights["attn_residual_gate"])
    state["alpha2"], state["beta2"] = _residual_coefficients(weights["ffn_residual_gate"])
    # SGLang's effective (1 + w) weights, rounded to bf16 as its modules store them.
    for key, name in (("w_pre_ffn", "pre_ffn_norm"), ("w_pre_expert", "pre_expert_norm"),
                      ("w_post_expert", "post_expert_norm"), ("w_post_ffn", "post_ffn_norm"),
                      ("w_next", "next_pre_attn_norm")):
        state[key] = (weights[name] + 1.0).to(torch.bfloat16).contiguous()
    state["ws"] = torch.empty(WS_FLOATS, dtype=torch.float32, device=dev)
    state["cnt"] = torch.zeros(N_COUNTERS, dtype=torch.int32, device=dev)
    state["ws_side"] = torch.empty(WS_FLOATS // 4, dtype=torch.float32, device=dev)
    state["cnt_side"] = torch.zeros(N_COUNTERS, dtype=torch.int32, device=dev)
    state["side"] = torch.cuda.Stream(dev)
    state["ad_cnt"] = torch.zeros(AD_COUNTERS, dtype=torch.int32, device=dev)
    state["zero_freq"] = torch.zeros(HD // 2, dtype=torch.float32, device=dev)
    state["ad_table"] = dict(AD_TABLE)
    state["mom"] = torch.zeros((MOM_MAX_T, 4), dtype=torch.float32, device=dev)  # zero between calls
    if _HAS_MARLIN:
        state["bank"] = _marlin_bank(weights)
    else:
        state["raw"] = {k: weights[k] for k in ("w13", "w13_sf", "w13_gs", "w2", "w2_sf", "w2_gs")}
    state["plans"] = {b: dict(p) for b, p in DEFAULT_PLANS.items()}
    if torch.cuda.get_device_properties(dev).shared_memory_per_block_optin < 200 * 1024:
        state["plans"] = {b: _shrink_stages(p) for b, p in state["plans"].items()}  # small-smem GPUs (local)
    if TUNE and torch.cuda.get_device_capability(dev)[0] == 9:
        try:
            _tune(state)
        except Exception as e:  # noqa: BLE001
            print(f"[tune] failed: {type(e).__name__}: {e}", flush=True)
            state["plans"] = {b: dict(p) for b, p in DEFAULT_PLANS.items()}
    _warm_plans(state)
    torch.cuda.synchronize()
    print("[plans] " + "; ".join(f"{b}: {_fmt_plan(p)}" for b, p in sorted(state["plans"].items())), flush=True)
    return state


def kernel_fn(data, state):
    T = data["config"]["tokens"]
    return _layer(data, state, _plan_for(state, T))
