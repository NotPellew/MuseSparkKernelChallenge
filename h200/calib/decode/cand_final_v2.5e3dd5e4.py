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

Frozen: TUNE = False uses the plans of check 992e125e98454438's in-prepare sweep (DEFAULT_PLANS below).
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

TUNE = False
SELF_CHECK_LOCAL = False
MS_ENABLE = True  # build the MoE track fused expert kernels (A/B against Marlin per bucket)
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


# Attended span (page-table capacity, capped at the window) AD_TABLE was tuned at: the scored contexts are 80000
# (80001 rows at batch 1, 86001 with the agentic spread). Other contexts take the heuristic, as the attention
# track's frozen file does: a fixed chunk tuned at 80K would leave a short-context full layer with very few CTAs.
_AD_TUNED_SPAN = {True: 2048, False: 83000}


def _ad_table_choice(state, cfg, pt_shape):
    kc = state["ad_table"].get((cfg["window"] > 0, cfg["batch"], cfg["q_len"], cfg["page_size"]))
    if kc is None:
        return None
    window = cfg["window"]
    max_tok = pt_shape[1] * cfg["page_size"]
    span = min(max_tok, window) if window else max_tok
    return kc if 0.8 <= span / _AD_TUNED_SPAN[window > 0] <= 1.25 else None


def _attn_choice(state, cfg, pt_shape, plan):
    """("k1", config) or ("fa3",) for this shape. Plan mode per layer kind: "fa3", "k1" (always the fused
    kernel), or "auto" (the tuned table, else K1 on decode steps and FA3 on verify blocks)."""
    mode = plan["attn_sliding"] if cfg["window"] else plan["attn_full"]
    if mode == "fa3":
        return ("fa3",)
    kc = _ad_table_choice(state, cfg, pt_shape)
    if kc is not None:
        return ("k1", kc)
    if mode == "k1" or cfg["q_len"] == 1:
        return ("k1", _ad_heuristic(cfg, pt_shape))
    return ("fa3",)




# ============================================================================ fused MoE experts (MS)
# Snapshot of the MoE track's kernels (problems/moe_w4a16/cand_fused.py; its check 71d70249eb764712
# verified 1.229x on the judge): K1 = per-CTA routing + W13 NVFP4 GEMM (mma.sync, lossless repacked
# weights) + SwiGLU, K2 = W2 GEMM, K3 = post-expert norm + weighted sum. Names prefixed _ms_; built with
# load_inline (nvcc) only for the variants the tuned table uses. Chosen per T bucket against Marlin.
import hashlib as _ms_hashlib  # noqa: E402
import os as _ms_os  # noqa: E402

_ms_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define DEV __device__ __forceinline__

namespace moe {

constexpr int HD = 4096;    // K of both GEMMs, width of inter and out
constexpr int NSTEP = 64;   // k64 steps per row
constexpr int NSUP = 16;    // k256 super-steps per row

struct GemmArgs {
  const int* ids;            // [bs*8] global expert ids
  const uint4* wq;           // codes
  const uint4* wsf;          // scales
  const float* gsc;          // [32] global scale * 256
  const __nv_bfloat16* x;    // K1: hidden [bs, HD]; K2: inter [bs*8, HD]
  void* out;                 // K1: inter bf16 [bs*8, HD]; K2: y fp32 [bs*8, HD]
  const __nv_bfloat16* zrow; // HD zeros: x source for padded token slots (keeps every x load unconditional)
  int bs, lstart, lcount, nrb, pdl;
};

DEV void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" :::); }

DEV uint4 ldg_w(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
DEV uint4 ldg_x(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

DEV void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

DEV uint32_t hmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}

// Layout L11: a0 = q&M, a1 = (q<<3)&M, a2 = mag(q<<6)|sign(q<<1), a3 = mag(q>>3)|sign(q<<2)
DEV void dequant(uint32_t q, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t M = 0x81C081C0u, MM = 0x01C001C0u, MS = 0x80008000u;
  a0 = q & M;
  a1 = (q << 3) & M;
  a2 = ((q << 6) & MM) | ((q << 1) & MS);
  a3 = ((q >> 3) & MM) | ((q << 2) & MS);
}

DEV int warp_sum(int v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
DEV int warp_incl_scan(int v) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    int t = __shfl_up_sync(0xffffffffu, v, o);
    if (lane >= o) v += t;
  }
  return v;
}

// s_int layout
constexpr int SI_CNT = 0, SI_TOKB = 32, SI_ACTE = 65, SI_ACTTB = 97, SI_NACT = 130, SI_T = 131, SI_ACTW = 132, SI_N = 164;

// Deterministic routing: per local expert the sorted list of pairs p = t*8+s. Same result in every CTA.
template <int NW>
DEV void build_routing(const int* __restrict__ ids, int bs, int lstart, int lcount, int NTMAX, bool adapt, int NRBG,
                       uint32_t* s_mask, uint8_t* s_ids8, uint16_t* s_tok, int* s_int) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int MW = (bs + 31) >> 5;
  const int np = bs * 8;
  for (int i = tid; i < 32 * MW; i += NW * 32) s_mask[i] = 0u;
  __syncthreads();
  for (int p = tid; p < np; p += NW * 32) {
    const int e = __ldg(ids + p) - lstart;
    const bool loc = (unsigned)e < (unsigned)lcount;
    s_ids8[p] = loc ? (uint8_t)e : (uint8_t)0xFF;
    if (loc) {
      const int t = p >> 3;
      atomicOr(&s_mask[e * MW + (t >> 5)], 1u << (t & 31));
    }
  }
  __syncthreads();
  for (int e = warp; e < 32; e += NW) {
    int c = 0;
    for (int w = lane; w < MW; w += 32) c += __popc(s_mask[e * MW + w]);
    c = warp_sum(c);
    if (lane == 0) s_int[SI_CNT + e] = c;
  }
  __syncthreads();
  if (warp == 0) {
    const int c = s_int[SI_CNT + lane];
    const int incl = warp_incl_scan(c);
    s_int[SI_TOKB + lane] = incl - c;
    if (lane == 31) s_int[SI_TOKB + 32] = incl;
    int w = NTMAX;
    if (adapt) w = min(NTMAX, c <= 8 ? 1 : (c <= 16 ? 2 : 4));
    const int nt = (c + 8 * w - 1) / (8 * w);
    const unsigned act = __ballot_sync(0xffffffffu, c > 0);
    const int idx = __popc(act & ((1u << lane) - 1u));
    const int tincl = warp_incl_scan(nt);
    if (c > 0) {
      s_int[SI_ACTE + idx] = lane;
      s_int[SI_ACTTB + idx] = tincl - nt;
      s_int[SI_ACTW + idx] = w;
    }
    if (lane == 31) {
      const int na = __popc(act);
      s_int[SI_NACT] = na;
      s_int[SI_ACTTB + na] = tincl;
      s_int[SI_T] = tincl * NRBG;
    }
  }
  __syncthreads();
  for (int e = warp; e < 32; e += NW) {
    if (s_int[SI_CNT + e] == 0) continue;
    int pos = s_int[SI_TOKB + e];
    const uint32_t ee = 0x01010101u * (uint32_t)e;
    for (int w0 = 0; w0 < MW; w0 += 32) {
      const int w = w0 + lane;
      uint32_t m = (w < MW) ? s_mask[e * MW + w] : 0u;
      const int pc = __popc(m);
      const int incl = warp_incl_scan(pc);
      int q = pos + incl - pc;
      while (m) {
        const int b = __ffs(m) - 1;
        m &= m - 1u;
        const int t = w * 32 + b;
        const uint2 v = *reinterpret_cast<const uint2*>(s_ids8 + t * 8);
        const uint32_t mx = __vcmpeq4(v.x, ee), my = __vcmpeq4(v.y, ee);
        const int s = mx ? ((__ffs(mx) - 1) >> 3) : (4 + ((__ffs(my) - 1) >> 3));
        s_tok[q++] = (uint16_t)(t * 8 + s);
      }
      pos += __shfl_sync(0xffffffffu, incl, 31);
    }
  }
  __syncthreads();
}

struct TaskInfo { int e, rbg, tt, tb, cnt, w; };

DEV TaskInfo decode_task(const int* s_int, int t, int NRBG) {
  const int na = s_int[SI_NACT];
  int lo = 0, hi = na - 1;   // find largest i with acttb[i]*NRBG <= t
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (s_int[SI_ACTTB + mid] * NRBG <= t) lo = mid; else hi = mid - 1;
  }
  TaskInfo ti;
  const int nt = s_int[SI_ACTTB + lo + 1] - s_int[SI_ACTTB + lo];
  const int local = t - s_int[SI_ACTTB + lo] * NRBG;
  ti.rbg = local / nt;
  ti.tt = local - ti.rbg * nt;
  ti.e = s_int[SI_ACTE + lo];
  ti.w = s_int[SI_ACTW + lo];
  ti.tb = s_int[SI_TOKB + ti.e];
  ti.cnt = s_int[SI_CNT + ti.e];
  return ti;
}

DEV uint32_t sel_word(const uint4& v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w)); }

// SFGEN: scales through a 256-entry LUT of bf16x2 {sf*2^118, sf*2^118} (any E4M3 byte); else PRMT+IMAD fast path.
template <bool SFGEN>
DEV uint32_t scale2(uint32_t sw, int byte, const uint32_t* lut) {
  if (SFGEN) {
    return lut[(sw >> (8 * byte)) & 0xFFu];
  } else {
    const uint32_t sel = 0x4040u | ((uint32_t)byte << 8) | (uint32_t)byte;
    return __byte_perm(sw, 0u, sel) * 16u + 0x77007700u;
  }
}

template <bool SFGEN>
DEV void scale2x(uint32_t sw, int cp, const uint32_t* lut, uint32_t& Sg, uint32_t& Sg8) {
  if (SFGEN) {
    Sg = lut[(sw >> (16 * cp)) & 0xFFu];
    Sg8 = lut[(sw >> (16 * cp + 8)) & 0xFFu];
  } else {
    // {b_g, 0, b_g8, 0} -> {S_g, S_g8} with one IMAD, then half-broadcasts (folded into HMUL2 operand selects)
    const uint32_t x = __byte_perm(sw, 0u, cp ? 0x4342u : 0x4140u);
    const uint32_t t = x * 16u + 0x77007700u;
    __nv_bfloat162 tt = *reinterpret_cast<const __nv_bfloat162*>(&t);
    __nv_bfloat162 lo = __low2bfloat162(tt), hi = __high2bfloat162(tt);
    Sg = *reinterpret_cast<uint32_t*>(&lo);
    Sg8 = *reinterpret_cast<uint32_t*>(&hi);
  }
}

// Load pipeline state: ring of DSS k256 super-steps (RB row blocks each), cursor runs DSS super-steps ahead.
template <int KS, int RB, int DSS>
struct LoadRing {
  static constexpr int NSS = NSUP / KS;
  uint4 rc[DSS][RB][4];
  uint4 rs[DSS][RB];
  const uint4* wp;
  const uint4* sp;
  int tl, ss;
  DEV void set_task(const GemmArgs& a, const int* s_int, int tl_, int G, int NRBG, int RBG, int r, int ks, int lane) {
    const TaskInfo ti = decode_task(s_int, (int)blockIdx.x + tl_ * G, NRBG);
    const size_t blk = (size_t)ti.e * a.nrb + (size_t)((ti.rbg * RBG + r) * RB);
    const int g = lane >> 2, tig = lane & 3;
    wp = a.wq + (blk * NSTEP + (size_t)ks * (NSTEP / KS)) * 32 + lane;
    sp = a.wsf + (blk * NSUP + (size_t)ks * NSS) * 16 + (g * 2 + (tig >> 1));
  }
  DEV void issue_dyn(int slot, const GemmArgs& a, const int* s_int, int my_nt, int G, int NRBG, int RBG, int r, int ks, int lane) {
    if (slot == 0) issue<0>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
    else if (DSS > 1 && slot == 1) issue<(DSS > 1 ? 1 : 0)>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
    else if (DSS > 2 && slot == 2) issue<(DSS > 2 ? 2 : 0)>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
    else if (DSS > 3 && slot == 3) issue<(DSS > 3 ? 3 : 0)>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
  }
  template <int SLOT>
  DEV void issue(const GemmArgs& a, const int* s_int, int my_nt, int G, int NRBG, int RBG, int r, int ks, int lane) {
    constexpr size_t WS = (size_t)NSTEP * 32, SS = (size_t)NSUP * 16;
#pragma unroll
    for (int b = 0; b < RB; b++) {
      rc[SLOT][b][0] = ldg_w(wp + b * WS);
      rc[SLOT][b][1] = ldg_w(wp + b * WS + 32);
      rc[SLOT][b][2] = ldg_w(wp + b * WS + 64);
      rc[SLOT][b][3] = ldg_w(wp + b * WS + 96);
      rs[SLOT][b] = ldg_w(sp + b * SS);
    }
    wp += 128;
    sp += 16;
    if (++ss == NSS) {
      ss = 0;
      if (++tl < my_nt) set_task(a, s_int, tl, G, NRBG, RBG, r, ks, lane);
    }
  }
};

// x row pointers (lane's 8-element column offset included) for a task's NTS tile slots; padded -> zero row.
template <int NTS, bool GATED>
DEV void setup_xp(const GemmArgs& a, const uint16_t* s_tok, const TaskInfo& ti, int lane, const __nv_bfloat16* (&xp)[NTS]) {
  const int g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int n = 0; n < NTS; n++) {
    const int idx = ti.tt * 8 * ti.w + n * 8 + g;
    const __nv_bfloat16* ptr = a.zrow + tig * 8;
    if (n < ti.w && idx < ti.cnt) {
      const int p = s_tok[ti.tb + idx];
      ptr = a.x + (size_t)(GATED ? (p >> 3) : p) * HD + tig * 8;
    }
    xp[n] = ptr;
  }
}

template <int W, int NTS, int NW, int KS, int RB, int DSS, bool GATED, bool SFGEN>
DEV void task_body(const GemmArgs& a, const int* s_int, const uint16_t* s_tok, float* s_red, const uint32_t* s_lut,
                   LoadRing<KS, RB, DSS>& ring, const TaskInfo& ti, int tl, int my_nt, int G, int NRBG,
                   int r, int ks, int lane, const __nv_bfloat16* const (&xp)[NTS],
                   const __nv_bfloat16* const (&xpn)[NTS], uint4 (&xc)[NTS]) {
  constexpr int RBG = NW / KS;
  constexpr int NSS = NSUP / KS;
  constexpr int TT = W * 8;
  const int g = lane >> 2, tig = lane & 3;
  const int total = my_nt * NSS;
  const int rb0 = (ti.rbg * RBG + r) * RB;
  float acc[RB][W][4];
#pragma unroll
  for (int b = 0; b < RB; b++)
#pragma unroll
    for (int n = 0; n < W; n++) acc[b][n][0] = acc[b][n][1] = acc[b][n][2] = acc[b][n][3] = 0.f;
  const int c_begin = ks * NSS * 8;
  int cabs = c_begin;
  for (int ss0 = 0; ss0 < NSS; ss0 += DSS) {
#pragma unroll
    for (int i = 0; i < DSS; i++) {
      uint4 wv4[RB][4], sc[RB];
#pragma unroll
      for (int b = 0; b < RB; b++) {
        wv4[b][0] = ring.rc[i][b][0]; wv4[b][1] = ring.rc[i][b][1];
        wv4[b][2] = ring.rc[i][b][2]; wv4[b][3] = ring.rc[i][b][3];
        sc[b] = ring.rs[i][b];
      }
      if (tl * NSS + ss0 + i + DSS < total) ring.issue_dyn(i, a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
      const __nv_bfloat16* xs[W];
#pragma unroll
      for (int n = 0; n < W; n++) xs[n] = xp[n] + cabs * 32;
      const bool last_ss = (ss0 + i == NSS - 1);   // then chunk 7 prefetches the next task's chunk 0
#pragma unroll
      for (int cc = 0; cc < 8; cc++) {
        uint4 xv[W];
#pragma unroll
        for (int n = 0; n < W; n++) xv[n] = xc[n];
        if (cc < 7) {
#pragma unroll
          for (int n = 0; n < W; n++) xc[n] = ldg_x(xs[n] + (cc + 1) * 32);
        } else if (!last_ss) {
#pragma unroll
          for (int n = 0; n < W; n++) xc[n] = ldg_x(xs[n] + 8 * 32);
        } else {
#pragma unroll
          for (int n = 0; n < NTS; n++) xc[n] = ldg_x(xpn[n] + c_begin * 32);
        }
#pragma unroll
        for (int b = 0; b < RB; b++) {
          const uint32_t sw = sel_word(sc[b], cc >> 1);
          uint32_t Sg, Sg8;
          scale2x<SFGEN>(sw, cc & 1, s_lut, Sg, Sg8);
          const uint4 wv = wv4[b][cc >> 1];
#pragma unroll
          for (int j = 0; j < 2; j++) {
            const uint32_t q = sel_word(wv, (cc & 1) * 2 + j);
            uint32_t a0, a1, a2, a3;
            dequant(q, a0, a1, a2, a3);
            a0 = hmul2(a0, Sg);
            a2 = hmul2(a2, Sg);
            a1 = hmul2(a1, Sg8);
            a3 = hmul2(a3, Sg8);
#pragma unroll
            for (int n = 0; n < W; n++)
              mma16816(acc[b][n], a0, a1, a2, a3, j ? xv[n].z : xv[n].x, j ? xv[n].w : xv[n].y);
          }
        }
      }
      cabs += 8;
    }
  }
  // ---- reduction over k-slices (buffer sized for the widest tile; parity double-buffered)
  if (KS > 1) {
    constexpr int RED_PER = (KS - 1) * RBG * RB * NTS * 4 * 32;   // sized for the widest tile (NTS)
    float* red = s_red + (tl & 1) * RED_PER;
    if (ks > 0) {
#pragma unroll
      for (int b = 0; b < RB; b++)
#pragma unroll
        for (int n = 0; n < W; n++)
#pragma unroll
          for (int v = 0; v < 4; v++)
            red[(((((ks - 1) * RBG + r) * RB + b) * NTS + n) * 4 + v) * 32 + lane] = acc[b][n][v];
    }
    __syncthreads();
    if (ks == 0) {
#pragma unroll
      for (int k2 = 1; k2 < KS; k2++)
#pragma unroll
        for (int b = 0; b < RB; b++)
#pragma unroll
          for (int n = 0; n < W; n++)
#pragma unroll
            for (int v = 0; v < 4; v++)
              acc[b][n][v] += red[(((((k2 - 1) * RBG + r) * RB + b) * NTS + n) * 4 + v) * 32 + lane];
    }
  }
  if (ks == 0) {
    const float gs = a.gsc[ti.e];
#pragma unroll
    for (int n = 0; n < W; n++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int idx = ti.tt * TT + n * 8 + 2 * tig + h;
        if (idx < ti.cnt) {
          const int p = s_tok[ti.tb + idx];
#pragma unroll
          for (int b = 0; b < RB; b++) {
            const int rb = rb0 + b;
            if (GATED) {
              const float gt = acc[b][n][h] * gs, up = acc[b][n][2 + h] * gs;
              const float v = gt / (1.f + __expf(-gt)) * up;
              reinterpret_cast<__nv_bfloat16*>(a.out)[(size_t)p * HD + rb * 8 + g] = __float2bfloat16_rn(v);
            } else {
              float* y = reinterpret_cast<float*>(a.out) + (size_t)p * HD + rb * 16 + g;
              y[0] = acc[b][n][h] * gs;
              y[8] = acc[b][n][2 + h] * gs;
            }
          }
        }
      }
    }
  }
}

// NT8: tile width in 8-token units; ADAPT: per expert width min(NT8, {1,2,4} by its token count).
template <int NW, int KS, int RB, int NT8, int DSS, bool GATED, int MINB, bool SFGEN, bool ADAPT>
__global__ void __launch_bounds__(NW * 32, MINB) moe_gemm(GemmArgs a) {
  constexpr int RBG = NW / KS;
  constexpr int NSS = NSUP / KS;
  static_assert(NSS % DSS == 0, "DSS must divide NSS");
  extern __shared__ __align__(16) unsigned char smem[];
  griddep_launch();
  const int bs = a.bs;
  const int MW = (bs + 31) >> 5;
  int* s_int = reinterpret_cast<int*>(smem);
  uint32_t* s_lut = reinterpret_cast<uint32_t*>(smem + SI_N * 4);
  float* s_red = reinterpret_cast<float*>(smem + SI_N * 4 + (SFGEN ? 1024 : 0));
  constexpr int RED_PER = (KS > 1) ? (KS - 1) * RBG * RB * NT8 * 4 * 32 : 0;
  uint32_t* s_mask = reinterpret_cast<uint32_t*>(s_red + 2 * RED_PER);
  uint16_t* s_tok = reinterpret_cast<uint16_t*>(s_mask + 32 * MW);
  uint8_t* s_ids8 = reinterpret_cast<uint8_t*>(s_tok + ((bs * 8 + 7) & ~7));
  const int NRBG = a.nrb / (RBG * RB);

  if (SFGEN) {
    for (int b = threadIdx.x; b < 256; b += NW * 32) {
      const __nv_fp8_e4m3 f = *reinterpret_cast<const __nv_fp8_e4m3*>(&b);
      const float v = float(f) * __int_as_float((118 + 127) << 23);  // exact 2^118
      const __nv_bfloat16 h = __float2bfloat16_rn(v);
      const uint32_t u = *reinterpret_cast<const unsigned short*>(&h);
      s_lut[b] = u | (u << 16);
    }
  }
  build_routing<NW>(a.ids, bs, a.lstart, a.lcount, NT8, ADAPT, NRBG, s_mask, s_ids8, s_tok, s_int);

  const int T = s_int[SI_T];
  const int G = gridDim.x;
  const int my_nt = (T > (int)blockIdx.x) ? (T - (int)blockIdx.x + G - 1) / G : 0;
  if (my_nt == 0) return;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int r = warp % RBG, ks = warp / RBG;

  LoadRing<KS, RB, DSS> ring;
  ring.tl = 0;
  ring.ss = 0;
  ring.set_task(a, s_int, 0, G, NRBG, RBG, r, ks, lane);
  const int total = my_nt * NSS;
  if (0 < total) ring.template issue<0>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
  if (DSS > 1 && 1 < total) ring.template issue<(DSS > 1 ? 1 : 0)>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
  if (DSS > 2 && 2 < total) ring.template issue<(DSS > 2 ? 2 : 0)>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
  if (DSS > 3 && 3 < total) ring.template issue<(DSS > 3 ? 3 : 0)>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
  if (a.pdl) griddep_wait();

  const __nv_bfloat16* xp[NT8];
  {
    const TaskInfo t0 = decode_task(s_int, (int)blockIdx.x, NRBG);
    setup_xp<NT8, GATED>(a, s_tok, t0, lane, xp);
  }
  uint4 xc[NT8];
  {
    const int c_begin = ks * NSS * 8;
#pragma unroll
    for (int n = 0; n < NT8; n++) xc[n] = ldg_x(xp[n] + c_begin * 32);
  }
  for (int tl = 0; tl < my_nt; tl++) {
    const TaskInfo ti = decode_task(s_int, (int)blockIdx.x + tl * G, NRBG);
    const __nv_bfloat16* xpn[NT8];
    if (tl + 1 < my_nt) {
      const TaskInfo tn = decode_task(s_int, (int)blockIdx.x + (tl + 1) * G, NRBG);
      setup_xp<NT8, GATED>(a, s_tok, tn, lane, xpn);
    } else {
#pragma unroll
      for (int n = 0; n < NT8; n++) xpn[n] = a.zrow + (lane & 3) * 8;
    }
    if (!ADAPT || NT8 == 1) {
      task_body<NT8, NT8, NW, KS, RB, DSS, GATED, SFGEN>(a, s_int, s_tok, s_red, s_lut, ring, ti, tl, my_nt, G, NRBG, r, ks, lane, xp, xpn, xc);
    } else if (ti.w == 1) {
      task_body<1, NT8, NW, KS, RB, DSS, GATED, SFGEN>(a, s_int, s_tok, s_red, s_lut, ring, ti, tl, my_nt, G, NRBG, r, ks, lane, xp, xpn, xc);
    } else if (NT8 >= 4 && ti.w == 4) {
      task_body<(NT8 >= 4 ? 4 : 1), NT8, NW, KS, RB, DSS, GATED, SFGEN>(a, s_int, s_tok, s_red, s_lut, ring, ti, tl, my_nt, G, NRBG, r, ks, lane, xp, xpn, xc);
    } else {
      task_body<(NT8 >= 2 ? 2 : 1), NT8, NW, KS, RB, DSS, GATED, SFGEN>(a, s_int, s_tok, s_red, s_lut, ring, ti, tl, my_nt, G, NRBG, r, ks, lane, xp, xpn, xc);
    }
#pragma unroll
    for (int n = 0; n < NT8; n++) xp[n] = xpn[n];
  }
}

// K3: one CTA per token, 512 threads x 8 elements.
template <bool PDLWAIT>
__global__ void __launch_bounds__(512) moe_combine(const int* __restrict__ ids, const float* __restrict__ topw,
                                                   const float* __restrict__ y, const __nv_bfloat16* __restrict__ nw,
                                                   __nv_bfloat16* __restrict__ out, int lstart, int lcount) {
  __shared__ float s_red[16][8];
  __shared__ float s_fin[8];
  const int t = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int lid[8];
  float gw[8];
#pragma unroll
  for (int s = 0; s < 8; s++) {
    const int e = __ldg(ids + t * 8 + s) - lstart;
    lid[s] = ((unsigned)e < (unsigned)lcount) ? 1 : 0;
    gw[s] = __ldg(topw + t * 8 + s);
  }
  // nw is the BF16 post_expert_norm as given (BF16 weights stay BF16); 1 + w is formed here in FP32,
  // bit-identical to the former prepare-time fp32 (w.float() + 1.0).
  const uint4 nraw = __ldg(reinterpret_cast<const uint4*>(nw) + tid);
  const __nv_bfloat162* nh = reinterpret_cast<const __nv_bfloat162*>(&nraw);
  const float2 f0 = __bfloat1622float2(nh[0]), f1 = __bfloat1622float2(nh[1]);
  const float2 f2 = __bfloat1622float2(nh[2]), f3 = __bfloat1622float2(nh[3]);
  const float4 n0 = make_float4(1.f + f0.x, 1.f + f0.y, 1.f + f1.x, 1.f + f1.y);
  const float4 n1 = make_float4(1.f + f2.x, 1.f + f2.y, 1.f + f3.x, 1.f + f3.y);
  if (PDLWAIT) griddep_wait();
  float z[8][8];
  float ss[8];
#pragma unroll
  for (int s = 0; s < 8; s++) {
    ss[s] = 0.f;
    if (lid[s]) {
      const float4* yp = reinterpret_cast<const float4*>(y + ((size_t)t * 8 + s) * HD) + tid * 2;
      const float4 v0 = yp[0], v1 = yp[1];
      z[s][0] = v0.x * n0.x; z[s][1] = v0.y * n0.y; z[s][2] = v0.z * n0.z; z[s][3] = v0.w * n0.w;
      z[s][4] = v1.x * n1.x; z[s][5] = v1.y * n1.y; z[s][6] = v1.z * n1.z; z[s][7] = v1.w * n1.w;
#pragma unroll
      for (int i = 0; i < 8; i++) ss[s] += z[s][i] * z[s][i];
    } else {
#pragma unroll
      for (int i = 0; i < 8; i++) z[s][i] = 0.f;
    }
  }
#pragma unroll
  for (int s = 0; s < 8; s++) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss[s] += __shfl_xor_sync(0xffffffffu, ss[s], o);
  }
  if (lane == 0) {
#pragma unroll
    for (int s = 0; s < 8; s++) s_red[warp][s] = ss[s];
  }
  __syncthreads();
  if (warp == 0) {
    const int s = lane & 7;
    float v = 0.f;
    for (int w = lane >> 3; w < 16; w += 4) v += s_red[w][s];
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    if (lane < 8) s_fin[s] = rsqrtf(v * (1.f / HD) + 1e-8f);
  }
  __syncthreads();
  float o[8];
#pragma unroll
  for (int i = 0; i < 8; i++) o[i] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; s++) {
    if (lid[s]) {
      const float f = gw[s] * s_fin[s];
#pragma unroll
      for (int i = 0; i < 8; i++) o[i] += f * z[s][i];
    }
  }
  uint4 pk;
  __nv_bfloat162 b0 = __floats2bfloat162_rn(o[0], o[1]), b1 = __floats2bfloat162_rn(o[2], o[3]);
  __nv_bfloat162 b2 = __floats2bfloat162_rn(o[4], o[5]), b3 = __floats2bfloat162_rn(o[6], o[7]);
  pk.x = *reinterpret_cast<uint32_t*>(&b0); pk.y = *reinterpret_cast<uint32_t*>(&b1);
  pk.z = *reinterpret_cast<uint32_t*>(&b2); pk.w = *reinterpret_cast<uint32_t*>(&b3);
  reinterpret_cast<uint4*>(out + (size_t)t * HD)[tid] = pk;
}

}  // namespace moe
"""

# Host side: variant tables generated from Python lists so the sweep and the instantiations agree.
_ms_HOST_TMPL = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>

namespace moe {
typedef void (*GemmFn)(GemmArgs);
struct Variant { GemmFn fn; int nw, ks, rb, nt8, dss, gated, minb, sfgen, adapt; };
static const Variant VARIANTS[] = {
%(variants)s
};
static const int NVAR = sizeof(VARIANTS) / sizeof(VARIANTS[0]);

static size_t smem_bytes(const Variant& v, int bs) {
  const int rbg = v.nw / v.ks;
  const size_t red = v.ks > 1 ? (size_t)(v.ks - 1) * rbg * v.rb * v.nt8 * 4 * 32 * 4 : 0;
  const int mw = (bs + 31) / 32;
  size_t b = SI_N * 4 + (v.sfgen ? 1024 : 0) + 2 * red + 32 * (size_t)mw * 4 + (size_t)((bs * 8 + 7) & ~7) * 2 + (size_t)bs * 8;
  return (b + 15) & ~(size_t)15;
}

static void launch(const void* fn, int grid, int block, size_t smem, bool pdl, cudaStream_t st, void** args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(block);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelExC(&cfg, fn, args));
}
}  // namespace moe

int num_variants() { return moe::NVAR; }

std::vector<int64_t> variant_info(int i) {
  const moe::Variant& v = moe::VARIANTS[i];
  cudaFuncAttributes at;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&at, (const void*)v.fn));
  return {v.nw, v.ks, v.rb, v.nt8, v.dss, v.gated, v.minb, v.sfgen, v.adapt, at.numRegs, (int64_t)at.localSizeBytes, at.maxThreadsPerBlock};
}

int64_t variant_smem(int i, int bs) { return (int64_t)moe::smem_bytes(moe::VARIANTS[i], bs); }

void set_max_smem(int i, int64_t bytes) {
  C10_CUDA_CHECK(cudaFuncSetAttribute((const void*)moe::VARIANTS[i].fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
}

int max_blocks_per_sm(int i, int bs) {
  const moe::Variant& v = moe::VARIANTS[i];
  int nb = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)v.fn, v.nw * 32, moe::smem_bytes(v, bs)));
  return nb;
}

void gemm(int64_t vi, int64_t grid, torch::Tensor ids, torch::Tensor wq, torch::Tensor wsf, torch::Tensor gsc,
          torch::Tensor x, torch::Tensor out, torch::Tensor zrow, int64_t lstart, int64_t lcount, int64_t nrb, bool pdl) {
  const moe::Variant& v = moe::VARIANTS[vi];
  moe::GemmArgs a;
  a.ids = ids.data_ptr<int>();
  a.wq = reinterpret_cast<const uint4*>(wq.data_ptr());
  a.wsf = reinterpret_cast<const uint4*>(wsf.data_ptr());
  a.gsc = gsc.data_ptr<float>();
  a.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  a.out = out.data_ptr();
  a.zrow = reinterpret_cast<const __nv_bfloat16*>(zrow.data_ptr());
  a.bs = (int)ids.size(0);
  a.lstart = (int)lstart;
  a.lcount = (int)lcount;
  a.nrb = (int)nrb;
  a.pdl = pdl ? 1 : 0;
  void* args[] = {&a};
  moe::launch((const void*)v.fn, (int)grid, v.nw * 32, moe::smem_bytes(v, a.bs), pdl,
              at::cuda::getCurrentCUDAStream(), args);
}

void combine(torch::Tensor ids, torch::Tensor topw, torch::Tensor y, torch::Tensor nw, torch::Tensor out,
             int64_t lstart, int64_t lcount, bool pdl) {
  const int* ip = ids.data_ptr<int>();
  const float* tp = topw.data_ptr<float>();
  const float* yp = y.data_ptr<float>();
  TORCH_CHECK(nw.scalar_type() == at::kBFloat16, "combine: post_expert_norm must be bf16");
  const __nv_bfloat16* np_ = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr());
  __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  int ls = (int)lstart, lc = (int)lcount;
  void* args[] = {(void*)&ip, (void*)&tp, (void*)&yp, (void*)&np_, (void*)&op, &ls, &lc};
  const void* fn = pdl ? (const void*)moe::moe_combine<true> : (const void*)moe::moe_combine<false>;
  moe::launch(fn, (int)ids.size(0), 512, 0, pdl, at::cuda::getCurrentCUDAStream(), args);
}
"""

_ms_PYBIND = r"""
m.def("num_variants", &num_variants);
m.def("variant_info", &variant_info);
m.def("variant_smem", &variant_smem);
m.def("set_max_smem", &set_max_smem);
m.def("max_blocks_per_sm", &max_blocks_per_sm);
m.def("gemm", &gemm);
m.def("combine", &combine);
"""


def _ms_build_source(variants):
    """variants: list of (nw, ks, rb, nt8, dss, gated, minb, sfgen, adapt)."""
    lines = []
    for nw, ks, rb, nt8, dss, gated, minb, sfgen, adapt in variants:
        tf = lambda v: "true" if v else "false"
        fn = f"moe_gemm<{nw},{ks},{rb},{nt8},{dss},{tf(gated)},{minb},{tf(sfgen)},{tf(adapt)}>"
        lines.append(f"  {{(GemmFn){fn}, {nw}, {ks}, {rb}, {nt8}, {dss}, {int(gated)}, {minb}, {int(sfgen)}, {int(adapt)}}},")
    return _ms_CUDA_SRC + _ms_HOST_TMPL % {"variants": "\n".join(lines)}



_ms_HD = 4096
LOCAL0, NLOCAL = 0, 32          # the bank prepared (ep8 rank 0 after the busiest rotation), as in baseline.py
_ms_BS_CHUNK = 1024                 # larger batches run as independent 1024-token chunks
_ms_TUNE = False
_ms_TUNE_BUDGET_S = 170.0
_ms_VERBOSE = True

# (nw, ks, rb, nt8, dss, gated, minb, sfgen, adapt); minb sets the register cap (64K / (32 nw minb))
_ms_SHAPES = (  # (nw, ks, rb, nt8, dss, minb, adapt)
    (8, 4, 1, 1, 1, 3, 0), (8, 4, 1, 1, 2, 2, 0), (8, 8, 1, 1, 1, 3, 0), (8, 8, 1, 1, 2, 2, 0),
    (8, 2, 1, 1, 1, 3, 0), (8, 2, 1, 1, 2, 2, 0), (8, 1, 1, 1, 1, 3, 0),
    (8, 1, 1, 1, 2, 2, 0), (8, 4, 1, 2, 1, 3, 0), (8, 2, 1, 2, 1, 3, 0), (8, 1, 1, 2, 1, 3, 0), (8, 2, 1, 2, 2, 2, 0),
    (8, 1, 1, 2, 2, 2, 0), (8, 1, 2, 2, 1, 2, 0), (8, 2, 2, 2, 1, 2, 0), (8, 1, 1, 4, 1, 2, 0), (8, 1, 2, 4, 1, 1, 0),
    (8, 1, 1, 2, 1, 3, 1), (8, 2, 1, 2, 1, 3, 1), (8, 1, 1, 4, 1, 2, 1), (8, 2, 1, 4, 1, 2, 1), (8, 1, 2, 4, 1, 1, 1),
    (8, 1, 1, 2, 2, 2, 1), (8, 1, 2, 2, 1, 2, 1),
    (4, 4, 1, 1, 1, 6, 0), (4, 4, 1, 1, 2, 4, 0), (4, 2, 1, 1, 1, 6, 0), (4, 2, 1, 1, 2, 4, 0), (4, 1, 1, 2, 1, 6, 0),
    (4, 2, 1, 2, 1, 6, 1),
)
_ms_VARIANTS = []
for _ms_gated in (1, 0):
    for _ms_nw, _ms_ks, _ms_rb, _ms_nt8, _ms_dss, _ms_minb, _ms_ad in _ms_SHAPES:
        _ms_VARIANTS.append((_ms_nw, _ms_ks, _ms_rb, _ms_nt8, _ms_dss, _ms_gated, _ms_minb, 0, _ms_ad))
    _ms_VARIANTS.append((8, 2, 1, 2, 2, _ms_gated, 2, 1, 0))   # generic-scale fallback variant


def _ms_vid(nw, ks, rb, nt8, dss, gated, sfgen=0, adapt=0, minb=None):
    for i, v in enumerate(_ms_VARIANTS):
        if v[:6] == (nw, ks, rb, nt8, dss, gated) and v[7] == sfgen and v[8] == adapt and (minb is None or v[6] == minb):
            return i
    raise KeyError((nw, ks, rb, nt8, dss, gated, sfgen, adapt, minb))


# defaults per bs bucket: (k1 (nw,ks,rb,nt8,dss,adapt,minb), k1 ctas/sm, k2 (...), k2 ctas/sm, pdl)  [C1 winners]
_ms_DEFAULTS = {  # the MoE track's H200 sweep winners, check 8a9a84f4e8104117 (verified 1.571x there)
    1: ((8, 4, 1, 1, 2, 0, 2), 2, (8, 8, 1, 1, 2, 0, 2), 2, 1),
    8: ((8, 4, 1, 1, 1, 0, 3), 3, (8, 4, 1, 1, 1, 0, 3), 3, 1),
    16: ((8, 2, 1, 1, 2, 0, 2), 2, (8, 1, 1, 1, 2, 0, 2), 2, 1),
    32: ((8, 2, 1, 1, 1, 0, 3), 3, (8, 1, 1, 1, 2, 0, 2), 2, 1),
    128: ((8, 2, 1, 4, 1, 1, 2), 2, (8, 2, 1, 4, 1, 1, 2), 2, 1),
    256: ((8, 2, 2, 2, 1, 0, 2), 2, (8, 2, 2, 2, 1, 0, 2), 2, 1),
}
_ms_BUCKETS = tuple(sorted(_ms_DEFAULTS))

_ms_EXT = None


def _ms_log(*a):
    if _ms_VERBOSE:
        print(*a, flush=True)


def _ms_build_ext():
    global _ms_EXT
    if _ms_EXT is not None:
        return _ms_EXT
    from torch.utils.cpp_extension import load_inline

    if _ms_os.environ.get("MOE_ARCH"):  # compile-only checks without touching the GPU
        major, minor = (int(c) for c in _ms_os.environ["MOE_ARCH"].split("."))
    else:
        major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}"
    src = _ms_build_source(_ms_VARIANTS)
    h = _ms_hashlib.sha1((src + arch).encode()).hexdigest()[:12]
    saved_arch = _ms_os.environ.get("TORCH_CUDA_ARCH_LIST")
    _ms_os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    import tempfile
    bdir = _ms_os.path.join(tempfile.gettempdir(), f"moe_w4a16_{h}")
    _ms_os.makedirs(bdir, exist_ok=True)
    t0 = time.time()
    _ms_EXT = load_inline(
        name=f"moe_w4a16_{h}",
        build_directory=bdir,
        cpp_sources="",
        cuda_sources=src + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n" + _ms_PYBIND + "\n}\n",
        extra_cuda_cflags=["-O3", "-std=c++20", f"-gencode=arch=compute_{arch},code=sm_{arch}",
                           "--expt-relaxed-constexpr", "-lineinfo"],
        extra_cflags=["-O3"],
        verbose=False,
    )
    if saved_arch is None:
        _ms_os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
    else:
        _ms_os.environ["TORCH_CUDA_ARCH_LIST"] = saved_arch
    _ms_log(f"[build] {time.time() - t0:.1f}s arch=sm_{arch} variants={len(_ms_VARIANTS)}")
    return _ms_EXT


# --------------------------------------------------------------------------------------------- repacking
# Layout L11: output o (0..3: a0,a1,a2,a3), half (lo/hi bf16), code bit b (0 m, 1 e0, 2 e1, 3 sign) -> word bit.
_ms_TGT = (6, 7, 8, 15)
_ms_POS = [[[0] * 4 for _ in range(2)] for _ in range(4)]
for _ms_h in range(2):
    for _ms_b in range(4):
        t = _ms_TGT[_ms_b] + 16 * _ms_h
        _ms_POS[0][_ms_h][_ms_b] = t
        _ms_POS[1][_ms_h][_ms_b] = t - 3
        _ms_POS[2][_ms_h][_ms_b] = (t - 6) if _ms_b < 3 else (t - 1)
        _ms_POS[3][_ms_h][_ms_b] = (t + 3) if _ms_b < 3 else (t - 2)
assert sorted(p for o in _ms_POS for h in o for p in h) == list(range(32))


def _ms_row_order(rows, gated, device):
    if not gated:
        return torch.arange(rows, device=device)
    i = rows // 2
    rb = torch.arange(rows // 16, device=device).view(-1, 1)
    m = torch.arange(16, device=device).view(1, -1)
    return torch.where(m < 8, rb * 8 + m, i + rb * 8 + (m - 8)).reshape(-1)


def _ms_repack_one(w, sf, gated):
    """w uint8 [R, K/2] (two E2M1 per byte, low nibble first), sf e4m3 [R, K/16] -> (codes int32 [nrb,64,32,4],
    scales uint8 [nrb,16,16,16]). Lossless; codes of groups whose scale is 0 are zeroed (their values are 0)."""
    R, K2 = w.shape
    K = K2 * 2
    assert K == _ms_HD
    dev = w.device
    order = _ms_row_order(R, gated, dev)
    w = w[order]
    sfb = sf.view(torch.uint8)[order]
    codes = torch.stack((w & 0xF, w >> 4), dim=-1).reshape(R, K)
    codes = codes * (sfb != 0).repeat_interleave(16, dim=1).to(torch.uint8)
    nrb = R // 16
    c = codes.view(nrb, 2, 8, 64, 2, 4, 2, 4)            # rb, h', g, q, c', tig, j, i
    c = c.permute(0, 3, 2, 5, 4, 6, 1, 7).reshape(nrb, 64, 32, 4, 8).to(torch.int64)  # (..., (h', i))
    word = torch.zeros((nrb, 64, 32, 4), dtype=torch.int64, device=dev)
    for hp in range(2):
        for i in range(4):
            o = 2 * (i >> 1) + hp
            half = i & 1
            code = c[..., hp * 4 + i]
            for b in range(4):
                word |= ((code >> b) & 1) << _ms_POS[o][half][b]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32).contiguous()
    s = sfb.view(nrb, 2, 8, 16, 8, 2).permute(0, 3, 2, 5, 4, 1).contiguous()   # rb, qq, g, t2, c'', h'
    return word, s


def _ms_repack(weights, start, count):
    out = {}
    for name, gated in (("w13", True), ("w2", False)):
        q_l, s_l = [], []
        for e in range(start, start + count):
            q, s = _ms_repack_one(weights[name][e], weights[name + "_sf"][e], gated)
            q_l.append(q)
            s_l.append(s)
        out[name + "_q"] = torch.stack(q_l).contiguous()
        out[name + "_s"] = torch.stack(s_l).contiguous()
        out[name + "_nrb"] = q_l[0].shape[0]
        out[name + "_gs"] = (weights[name + "_gs"][start:start + count].float() * 256.0).contiguous()
        del q_l, s_l
    sfu = torch.cat([weights[n + "_sf"][start:start + count].view(torch.uint8).flatten() for n in ("w13", "w2")])
    # fast scale path: every scale byte is 0 or a positive normal E4M3 (exponent field 1..15, not NaN)
    exp = (sfu >> 3) & 0xF
    ok = ((sfu == 0) | ((sfu < 0x80) & (exp > 0) & (sfu != 0x7F))).all()
    out["sf_fast"] = bool(ok)
    return out


# --------------------------------------------------------------------------------------------- launching
_ms_NSM = None
_ms_OCC = {}


def _ms_num_sms():
    global _ms_NSM
    if _ms_NSM is None:
        _ms_NSM = torch.cuda.get_device_properties(0).multi_processor_count
    return _ms_NSM


def _ms_init_occupancy():
    """Per variant: CTAs/SM at the largest chunk's shared memory (host queries only here, never in kernel_fn)."""
    ext = _ms_EXT
    for i in range(len(_ms_VARIANTS)):
        sm = ext.variant_smem(i, _ms_BS_CHUNK)
        if sm > 48 * 1024:
            ext.set_max_smem(i, min(sm, 227 * 1024))
        _ms_OCC[i] = max(1, ext.max_blocks_per_sm(i, _ms_BS_CHUNK))


def _ms_grid(vi, bs, cps):
    return _ms_num_sms() * max(1, min(cps, _ms_OCC[vi]))


def _ms_pick(state, bs):
    table = state["table"]
    b = min(_ms_BUCKETS, key=lambda c: (abs(math.log(c) - math.log(max(bs, 1))), c))
    return table[b]


def _ms_fused(x, ids, topw, state, choice, lstart, lcount):
    ext = _ms_EXT
    bs = x.shape[0]
    v1, c1, v2, c2, pdl = choice
    if not state["sf_fast"]:
        v1, v2 = state["sfgen_ids"]
    inter = torch.empty((bs * 8, _ms_HD), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((bs * 8, _ms_HD), dtype=torch.float32, device=x.device)
    out = torch.empty((bs, _ms_HD), dtype=torch.bfloat16, device=x.device)
    ext.gemm(v1, _ms_grid(v1, bs, c1), ids, state["w13_q"], state["w13_s"], state["w13_gs"], x, inter, state["zrow"],
             lstart, lcount, state["w13_nrb"], False)
    ext.gemm(v2, _ms_grid(v2, bs, c2), ids, state["w2_q"], state["w2_s"], state["w2_gs"], inter, y, state["zrow"],
             lstart, lcount, state["w2_nrb"], bool(pdl))
    ext.combine(ids, topw, y, state["norm_w"], out, lstart, lcount, bool(pdl))
    return out



def _ms_setup(weights):
    """Build the MS kernels for the tuned-table variants, repack this GPU's 32 experts. Returns its
    state, or None (prints why) if anything fails; the layer then keeps Marlin."""
    dev = weights["w13"].device
    t0 = time.time()
    try:
        need = set()
        for k1, c1, k2, c2, pdl in _ms_DEFAULTS.values():
            for k, g in ((k1, 1), (k2, 0)):
                need.add((k[0], k[1], k[2], k[3], k[4], g, k[6], 0, k[5]))
        for g in (1, 0):
            need.add((8, 2, 1, 2, 2, g, 2, 1, 0))
        keep = [v for v in _ms_VARIANTS if v in need]
        _ms_VARIANTS[:] = keep
        _ms_build_ext()
        _ms_num_sms()
        _ms_init_occupancy()
        wd = {k: weights[k] for k in ("w13", "w13_sf", "w13_gs", "w2", "w2_sf", "w2_gs")}
        st = {"norm_w": weights["post_expert_norm"].to(torch.bfloat16).contiguous(),  # BF16 as given; combine adds 1 in FP32
              "zrow": torch.zeros(D_EXPERT, dtype=torch.bfloat16, device=dev)}
        st.update(_ms_repack(wd, 0, LOCAL_EXPERTS))
        st["sfgen_ids"] = (_ms_vid(8, 2, 1, 2, 2, 1, 1, 0), _ms_vid(8, 2, 1, 2, 2, 0, 1, 0))
        st["table"] = {b: (_ms_vid(*k1[:5], 1, 0, *k1[5:]), c1, _ms_vid(*k2[:5], 0, 0, *k2[5:]), c2, pdl)
                       for b, (k1, c1, k2, c2, pdl) in _ms_DEFAULTS.items()}
        torch.cuda.synchronize()
        print(f"[ms] ready in {time.time() - t0:.1f}s, {len(keep)} variants, sf_fast={st['sf_fast']}", flush=True)
        return st
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        i = msg.find("error")
        print(f"[ms] unavailable ({type(e).__name__}): {msg[:300]} ... {msg[max(0, i - 200):i + 600]}", flush=True)
        return None


def _ms_moe(xm, lids, tw, st):
    """bf16 [T, 4096]: this GPU's experts' post-normed, weighted sum (local ids 0-31, -1 skipped)."""
    return _ms_fused(xm, lids, tw, st, _ms_pick(st, xm.shape[0]), 0, LOCAL_EXPERTS)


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
    use_ms = plan["moe"] == "ms" and state.get("ms") is not None and T <= 1024
    fuse_align = (plan["align"] == "fused" and T <= ALIGN_MAX_T and _HAS_MARLIN and not use_ms
                  and not state.get("force_fallback"))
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
    if use_ms:
        y = None
        mo = _ms_moe(xm, lids, tw, state["ms"])
    else:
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
              attn_full="auto", fuse_boundary=False, moe="ms")
# Starting points: the bf16_proj H200 winners (dev/cand_v2_fixed.py TUNED).
DEFAULT_PLANS: dict = {  # frozen from cand_int2.992e125e98454438.log (attention picks measured on
    # q_len-8 shapes, where FA3 is used regardless, reset to auto in buckets 8 and 256)
    1: {'qkv': ('skinny', (64, 16, 128, 4, 4, 4, 0, 0)), 'o': ('skinny', (64, 16, 256, 1, 4, 4, 1, 0)), 'pooler': ('skinny', (64, 16, 256, 2, 4, 4, 1, 0)), 'unpooler': ('skinny', (64, 16, 256, 4, 4, 4, 0, 0)), 'router': ('skinny', (32, 16, 128, 16, 4, 4, 0, 1)), 'pdl': True, 'align': 'sglang', 'gate_side_sliding': False, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms'},
    8: {'qkv': ('skinny', (64, 16, 256, 2, 4, 4, 0, 0)), 'o': ('skinny_fused', (64, 16, 256, 1, 4, 4, 1, 0)), 'pooler': ('skinny', (64, 16, 256, 2, 4, 4, 0, 0)), 'unpooler': ('skinny', (64, 16, 256, 8, 4, 4, 0, 0)), 'router': ('skinny', (32, 16, 128, 33, 4, 4, 0, 1)), 'pdl': True, 'align': 'fused', 'gate_side_sliding': True, 'gate_side_full': True, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms'},
    16: {'qkv': ('skinny', (64, 16, 128, 4, 4, 4, 0, 0)), 'o': ('skinny_fused', (64, 16, 256, 1, 4, 4, 0, 0)), 'pooler': ('skinny', (64, 16, 128, 4, 4, 3, 0, 0)), 'unpooler': ('skinny', (64, 16, 256, 1, 4, 4, 0, 0)), 'router': ('skinny', (32, 16, 128, 32, 4, 4, 1, 1)), 'pdl': True, 'align': 'fused', 'gate_side_sliding': False, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms'},
    32: {'qkv': ('skinny', (64, 32, 256, 2, 4, 4, 1, 0)), 'o': ('skinny_fused', (64, 32, 128, 1, 4, 4, 0, 0)), 'pooler': ('skinny', (64, 32, 128, 4, 4, 3, 0, 0)), 'unpooler': ('skinny', (64, 32, 256, 1, 4, 4, 0, 0)), 'router': ('skinny', (32, 32, 128, 16, 4, 4, 1, 1)), 'pdl': True, 'align': 'fused', 'gate_side_sliding': True, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms'},
    64: {'qkv': ('cublas',), 'o': ('skinny_fused', (64, 64, 128, 1, 4, 4, 0, 0)), 'pooler': ('skinny', (64, 64, 128, 2, 4, 4, 1, 0)), 'unpooler': ('cublas',), 'router': ('skinny', (64, 64, 64, 32, 4, 4, 1, 1)), 'pdl': True, 'align': 'fused', 'gate_side_sliding': False, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms'},
    128: {'qkv': ('cublas',), 'o': ('cublas',), 'pooler': ('cublas',), 'unpooler': ('cublas',), 'router': ('skinny', (64, 128, 64, 33, 4, 4, 1, 1)), 'pdl': True, 'align': 'fused', 'gate_side_sliding': True, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms'},
    256: {'qkv': ('cublas',), 'o': ('cublas',), 'pooler': ('cublas',), 'unpooler': ('cublas',), 'router': ('skinny', (64, 128, 64, 16, 4, 3, 1, 1)), 'pdl': False, 'align': 'fused', 'gate_side_sliding': False, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms'},
}
SAFE_PLAN = dict(qkv=("cublas",), o=("cublas",), pooler=("cublas",), unpooler=("cublas",),
                 router=(S, (64, 128, 64, 16, 4, 3, 1, 1)), pdl=False, align="sglang", gate_side_sliding=False,
                 gate_side_full=False, pf=0, attn_sliding="fa3", attn_full="fa3", fuse_boundary=False,
                 moe="marlin")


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
            f"at={p['attn_sliding'][0]}{p['attn_full'][0]} fb={int(p['fuse_boundary'])} moe={p['moe']}")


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
    try:
        out = _layer(data, state, plan)
        torch.cuda.synchronize()
    finally:
        dbg = state.pop("dbg", None)  # never leave the debug hook set for kernel_fn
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
    a = dict(plan, align="sglang", moe="marlin")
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
    state["ms"] = _ms_setup(weights) if MS_ENABLE else None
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
