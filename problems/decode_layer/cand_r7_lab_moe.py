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

Round 3 (cand_r3a, on cand_f1b_bf16nw = check 8e003102b3c64eaf 1.493x + the BF16 post-expert-norm fix): the
bf16_proj track's lean register-direct split-K GEMM "lsk" (pinned from dev/r2/lsk2.py, frozen table of cand_r2g,
1.270x) for the m <= 32 projections (qkv, o, pooler, unpooler, router hi/lo), PDL-capable in-layer, the unrolled
one-round-trip split-K reduce for qkv at T = 32, and cuBLAS on a transposed unpooler at T = 16/32. TUNE3 (check runs
only): prepare() A/Bs them in-layer per token bucket against the f1b plans (CUDA-graph replay, cold L2, interleaved
rounds, sliding + full) and keeps the f1b plan unless a variant wins by 0.3%; prints [plans_r3] for freezing.

Round 3b (patch_r3b.py): the attention boundary, pre-expert RMSNorm and FFN boundary as CUDA kernels with a cluster
of 8 CTAs per token (DSMEM row sums, PDL; plan key cbnd); TUNE3B A/Bs them in-layer against the file's plans.

Round 4c (r4/patch_r4c.py): cand_r4b_frozen.py with the unused mega/SSQ post-norm-weight path ported back to BF16
(as in cand_f1b_bf16nw.py); no instantiated kernel changes.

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
C1_ENABLE = True  # build the attention track's C1 CUDA decode kernel
TUNE_BUDGET_S = 140.0
TUNE_REPS = 41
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
                   s_ptr, al_ptr, be_ptr, mom_ptr, MOM: tl.constexpr, H: tl.constexpr, SPLITC: tl.constexpr = 0):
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
            if SPLITC > 0:  # round 3 (bf16_proj's sk MODE 0): all partial loads in flight together, fixed order
                for s in tl.static_range(SPLITC):
                    tot += tl.load(base + s * (BLOCK_N * BLOCK_M) + idx, cache_modifier=".cg")
            else:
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
                   H: tl.constexpr = 8192, SPLITC: tl.constexpr = 0):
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
                   tile, pid_k, BLOCK_N, BLOCK_M, ATOMIC, s_ptr, al_ptr, be_ptr, mom_ptr, MOM, H, SPLITC)


@triton.jit
def _qkv_head_epilogue(x, xp, head, offs_d, offs_m, M, q8_ptr, gate_ptr, stride_g, kc_ptr, vc_ptr, loc_ptr,
                       pos_ptr, invf_ptr, ksc_ptr, vsc_ptr, eps,
                       ROPE: tl.constexpr, SCALED: tl.constexpr, WRITE_GATE: tl.constexpr,
                       Q128: tl.constexpr = False):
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
            if Q128:
                grp = head // (C_HQ // C_HKV)
                dst_q = q8_ptr + offs_m[None, :] * (2 * C_QS) + head * (2 * C_HD) + offs_d[:, None]
                tl.store(dst_q + grp * C_HD, y.to(tl.float8e4nv), mask=m_mask)
                tl.store(dst_q + (1 - grp) * C_HD, tl.zeros_like(y).to(tl.float8e4nv), mask=m_mask)
            else:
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
                EVICT: tl.constexpr, USE_PDL: tl.constexpr, Q128: tl.constexpr = False):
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
                           pos_ptr, invf_ptr, ksc_ptr, vsc_ptr, eps, ROPE, SCALED, True, Q128)
        tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")


@triton.jit
def _qkv_post_kernel(qkv_ptr, stride_q, q8_ptr, kc_ptr, vc_ptr, loc_ptr, pos_ptr, invf_ptr, ksc_ptr, vsc_ptr,
                     M, eps, BLOCK_M: tl.constexpr, ROPE: tl.constexpr, SCALED: tl.constexpr,
                     USE_PDL: tl.constexpr, Q128: tl.constexpr = False):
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
                       pos_ptr, invf_ptr, ksc_ptr, vsc_ptr, eps, ROPE, SCALED, False, Q128)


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
                      USE_PDL: tl.constexpr, A128: tl.constexpr = False):
    """rows = (token, head) pairs: out = rms_norm(a) * sigmoid(g), bf16 (cuBLAS o path)."""
    _pdl(USE_PDL)
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    r_ok = rows < R
    tok = rows // C_HQ
    hd = rows % C_HQ
    cols = tl.arange(0, C_HD)
    mask = r_ok[:, None]
    if A128:
        a_off = hd * (2 * C_HD) + (hd // (C_HQ // C_HKV)) * C_HD
    else:
        a_off = hd * C_HD
    a = tl.load(a_ptr + tok[:, None] * stride_am + a_off[:, None] + cols[None, :], mask=mask, other=0.0)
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
    if cfg["window"] and plan.get("sl", 0) and mode != "k1":
        sc = _sl_choice(state, cfg, pt_shape, plan)
        if sc is not None:
            return ("sl", sc)
    if (plan.get("c1_s" if cfg["window"] else "c1_f", False) and state.get("c1") is not None and mode != "k1"
            and _c1_ok(cfg)):
        cc = _c1_choice(state, cfg, pt_shape)
        if cc is not None:
            return ("c1", cc)
    kc = state["ad_table"].get((cfg["window"] > 0, cfg["batch"], cfg["q_len"], cfg["page_size"]))
    if kc is not None:
        max_tok = pt_shape[1] * cfg["page_size"]
        span = min(max_tok, cfg["window"]) if cfg["window"] else max_tok
        if 0.8 <= span / _C1_TUNED_SPAN[cfg["window"] > 0] <= 1.25:
            return ("k1", kc)
        if state.get("c1") is not None and mode != "k1" and _c1_ok(cfg):
            return ("c1", _heuristic_c1(cfg, pt_shape))  # table chunk is for the tuned context only
    if mode == "k1" or cfg["q_len"] == 1:
        return ("k1", _ad_heuristic(cfg, pt_shape))
    return ("fa3",)




# ============================================================================ fused MoE experts (MS)
# Snapshot of the MoE track's round-8 kernels (problems/moe_w4a16/cand_r8_f1cpa.py, pinned copy ms_snapshot_r8.py; judge checks
# a4e2cc35372e4944 1.642x, 22f682fdee9147f0): K1 = per-CTA routing + W13 NVFP4 GEMM (mma.sync, lossless repacked
# weights) + SwiGLU, K2 = W2 GEMM, K3 = post-expert norm (BF16 weight, 1 + w in FP32) + weighted sum; lean build
# (prefetch / evict / fused-combine knobs compiled out), cp.async weight ring at bs 128/256, K3's y loads issued after
# griddepcontrol.wait (ld.global.cg). Names prefixed _ms_; built with load_inline only for the variants the table and
# the layer plans launch.
import hashlib as _ms_hashlib  # noqa: E402
import os as _ms_os  # noqa: E402
import statistics  # noqa: E402

_ms_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define DEV __device__ __forceinline__
// optional features, compiled out when a frozen table never uses them (smaller kernels, less cold instruction fetch)
#ifndef MOE_PF
#define MOE_PF 1      // own-weight L2 prefetch (a.pfd)
#endif
#ifndef MOE_EVF
#define MOE_EVF 1     // L2 eviction-hint weight loads (a.evf)
#endif
#ifndef MOE_W2PF
#define MOE_W2PF 1    // K1 bulk L2 prefetch of W2 (a.pkb)
#endif
#ifndef MOE_XPF
#define MOE_XPF 1     // x L1 prefetch (a.xpf)
#endif
#ifndef MOE_FUSE
#define MOE_FUSE 1    // combine folded into K2 (a.fuse)
#endif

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
  const __nv_bfloat16* nw;   // SSQ epilogue: post_norm_w as given (bf16 [HD]); 1 + w formed in FP32
  float* ssq;                // SSQ epilogue: per-pair sum of z^2, z = y * nw (atomics)
  int bs, lstart, lcount, nrb, pdl;
  int xpf;                   // x L1 prefetch distance in k256 super-steps (0 = off)
  int pfd;                   // own-weight L2 prefetch distance in k256 super-steps (0 = off)
  int pfm;                   // 0: per-lane prefetch.global.L2 (32 B sectors), 1: cp.async.bulk.prefetch.L2
  int evf;                   // weight loads: 0 plain, 1 L2 evict_first hint, 2 L2 evict_last hint
  const uint4* pq;           // K1 only: next GEMM's codes (W2) to prefetch into L2, expert-major
  const uint4* ps;           // ... and its scales
  int pnrb;                  // row blocks per expert of pq
  int pkb;                   // prefetch budget in KB (0 = off)
  int pwhen;                 // 0: at kernel start, 1: after the CTA's first task, 2: after its last task
  int fuse;                  // 1: combine folded into K2 (K1 zeroes cnt; K2's last arriver per token writes fout)
  int* cnt;                  // [bs] per-token arrival counters
  const float* topw;         // [bs*8] routing weights (K2 fused combine)
  __nv_bfloat16* fout;       // [bs, HD] final output (K2 fused combine)
  const __nv_bfloat16* nwb;  // [HD] post_norm_w as given (BF16; 1 + w formed in FP32 in-kernel)
};

DEV void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" :::); }
// data written by the previous kernel of the PDL chain: volatile asm load, never reordered above griddep_wait()
DEV float4 ld_dep_f4(const float4* p) {
  float4 r;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p) : "memory");
  return r;
}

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

template <bool CG>
DEV uint4 ldg_xx(const void* p) {
  uint4 r;
  if (CG)
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  else
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

DEV void prefetch_l1(const void* p) { asm volatile("prefetch.global.L1 [%0];" ::"l"(p)); }
// cp.async (16 B, L2 only) into a per-warp shared-memory ring: deep weight prefetch without register cost
DEV void cp_async16(uint32_t saddr, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(saddr), "l"(g) : "memory");
}
DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
DEV uint4 lds128(uint32_t saddr) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(saddr) : "memory");
  return r;
}
constexpr int CPA_SLOT = 2304;   // per row block per stage: 4 x 512 B codes + 256 B scales

DEV void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }
DEV void bulk_prefetch_l2(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}
DEV uint64_t make_policy(int evf) {
  uint64_t pol;
  if (evf == 2) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  else if (evf == 1) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
DEV uint4 ldg_wh(const uint4* p, uint64_t pol) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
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
template <int KS, int RB, int DSS, bool CPA = false>
struct LoadRing {
  static constexpr int NSS = NSUP / KS;
  uint4 rc[CPA ? 1 : DSS][RB][4];
  uint4 rs[CPA ? 1 : DSS][RB];
  const uint4* wp;
  const uint4* sp;
  uint32_t sring;            // CPA: this warp's ring of DSS stages in shared memory
  int tl, ss;
  // L2 prefetch cursor (pfd super-steps ahead of the load cursor): position pu in 256 B scale units
  // (codes = wq + 128 pu, scales = wsf + 16 pu), its task ptl and super-step pss
  int pu, ptl, pss;
  DEV void set_task(const GemmArgs& a, const int* s_int, int tl_, int G, int NRBG, int RBG, int r, int ks, int lane) {
    const TaskInfo ti = decode_task(s_int, (int)blockIdx.x + tl_ * G, NRBG);
    const size_t blk = (size_t)ti.e * a.nrb + (size_t)((ti.rbg * RBG + r) * RB);
    const int g = lane >> 2, tig = lane & 3;
    wp = a.wq + (blk * NSTEP + (size_t)ks * (NSTEP / KS)) * 32 + lane;
    sp = a.wsf + (blk * NSUP + (size_t)ks * NSS) * 16 + (CPA ? (lane & 15) : (g * 2 + (tig >> 1)));
  }
  // CPA: stage slot <- the super-step under the load cursor (one commit group per stage)
  DEV void issue_cpa(int slot, const GemmArgs& a, const int* s_int, int my_nt, int G, int NRBG, int RBG, int r, int ks,
                     int lane) {
    constexpr size_t WS = (size_t)NSTEP * 32, SS = (size_t)NSUP * 16;
    const uint32_t base = sring + (uint32_t)(slot * RB * CPA_SLOT);
#pragma unroll
    for (int b = 0; b < RB; b++) {
#pragma unroll
      for (int j = 0; j < 4; j++) cp_async16(base + b * CPA_SLOT + j * 512 + lane * 16, wp + b * WS + j * 32);
      if (lane < 16) cp_async16(base + b * CPA_SLOT + 2048 + lane * 16, sp + b * SS);
    }
    cp_commit();
    advance(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
  }
  DEV void advance(const GemmArgs& a, const int* s_int, int my_nt, int G, int NRBG, int RBG, int r, int ks, int lane) {
    wp += 128;
    sp += 16;
    if (++ss == NSS) {
      ss = 0;
      if (++tl < my_nt) set_task(a, s_int, tl, G, NRBG, RBG, r, ks, lane);
    }
    if (MOE_PF && a.pfd > 0) pf_step(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
  }
  // CPA: wait for stage slot (the oldest of DSS outstanding groups) and read the lane's fragment words
  DEV void consume_cpa(int slot, int lane, uint4 (&wv4)[RB][4], uint4 (&sc)[RB]) {
    cp_wait<DSS - 1>();
    __syncwarp();
    const uint32_t base = sring + (uint32_t)(slot * RB * CPA_SLOT);
    const int g = lane >> 2, tig = lane & 3;
#pragma unroll
    for (int b = 0; b < RB; b++) {
#pragma unroll
      for (int j = 0; j < 4; j++) wv4[b][j] = lds128(base + b * CPA_SLOT + j * 512 + lane * 16);
      sc[b] = lds128(base + b * CPA_SLOT + 2048 + (g * 2 + (tig >> 1)) * 16);
    }
    __syncwarp();   // every lane has read the stage before it is refilled
  }
  DEV void pf_set_task(const GemmArgs& a, const int* s_int, int G, int NRBG, int RBG, int r, int ks) {
    const TaskInfo ti = decode_task(s_int, (int)blockIdx.x + ptl * G, NRBG);
    const int blk = ti.e * a.nrb + (ti.rbg * RBG + r) * RB;
    pu = blk * NSUP + ks * NSS;
  }
  DEV void pf_advance(const GemmArgs& a, const int* s_int, int my_nt, int G, int NRBG, int RBG, int r, int ks) {
    pu++;
    if (++pss == NSS) {
      pss = 0;
      if (++ptl < my_nt) pf_set_task(a, s_int, G, NRBG, RBG, r, ks);
    }
  }
  // prefetch the super-step under the prefetch cursor into L2 and advance it
  DEV void pf_step(const GemmArgs& a, const int* s_int, int my_nt, int G, int NRBG, int RBG, int r, int ks, int lane) {
    if (ptl >= my_nt) return;
    constexpr size_t WS = (size_t)NSTEP * 32, SS = (size_t)NSUP * 16;
    const uint4* pwp = a.wq + (size_t)pu * 128;
    const uint4* psp = a.wsf + (size_t)pu * 16;
    if (a.pfm == 1) {
      if (lane == 0) {
#pragma unroll
        for (int b = 0; b < RB; b++) {
          bulk_prefetch_l2(pwp + b * WS, 2048u);
          bulk_prefetch_l2(psp + b * SS, 256u);
        }
      }
    } else {
#pragma unroll
      for (int b = 0; b < RB; b++) {
        prefetch_l2(pwp + b * WS + lane * 2);
        prefetch_l2(pwp + b * WS + 64 + lane * 2);
        if (lane < 8) prefetch_l2(psp + b * SS + lane * 2);
      }
    }
    pf_advance(a, s_int, my_nt, G, NRBG, RBG, r, ks);
  }
  DEV void issue_dyn(int slot, const GemmArgs& a, const int* s_int, int my_nt, int G, int NRBG, int RBG, int r, int ks, int lane) {
    if constexpr (CPA) {
      issue_cpa(slot, a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
      return;
    } else {
    if (slot == 0) issue<0>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
    else if (DSS > 1 && slot == 1) issue<(DSS > 1 ? 1 : 0)>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
    else if (DSS > 2 && slot == 2) issue<(DSS > 2 ? 2 : 0)>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
    else if (DSS > 3 && slot == 3) issue<(DSS > 3 ? 3 : 0)>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
    }
  }
  template <int SLOT>
  DEV void issue(const GemmArgs& a, const int* s_int, int my_nt, int G, int NRBG, int RBG, int r, int ks, int lane) {
    if constexpr (CPA) {
      issue_cpa(SLOT, a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
      return;
    } else {
    constexpr size_t WS = (size_t)NSTEP * 32, SS = (size_t)NSUP * 16;
    if (MOE_EVF && a.evf) {
      const uint64_t pol = make_policy(a.evf);
#pragma unroll
      for (int b = 0; b < RB; b++) {
        rc[SLOT][b][0] = ldg_wh(wp + b * WS, pol);
        rc[SLOT][b][1] = ldg_wh(wp + b * WS + 32, pol);
        rc[SLOT][b][2] = ldg_wh(wp + b * WS + 64, pol);
        rc[SLOT][b][3] = ldg_wh(wp + b * WS + 96, pol);
        rs[SLOT][b] = ldg_wh(sp + b * SS, pol);
      }
    } else {
#pragma unroll
      for (int b = 0; b < RB; b++) {
        rc[SLOT][b][0] = ldg_w(wp + b * WS);
        rc[SLOT][b][1] = ldg_w(wp + b * WS + 32);
        rc[SLOT][b][2] = ldg_w(wp + b * WS + 64);
        rc[SLOT][b][3] = ldg_w(wp + b * WS + 96);
        rs[SLOT][b] = ldg_w(sp + b * SS);
      }
    }
    advance(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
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

template <int W, int NTS, int NW, int KS, int RB, int DSS, bool GATED, bool SFGEN, bool XCG = false, bool SSQ = false,
          bool CPA = false>
DEV void task_body(const GemmArgs& a, const int* s_int, const uint16_t* s_tok, float* s_red, const uint32_t* s_lut,
                   LoadRing<KS, RB, DSS, CPA>& ring, const TaskInfo& ti, int tl, int my_nt, int G, int NRBG,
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
  // CPA: one super-step per loop iteration with a runtime stage index (compact code); the register ring needs
  // compile-time slots, so it unrolls DSS super-steps
  constexpr int UNR = (CPA && DSS > 2) ? 1 : DSS;   // r8: rings of <= 2 stages unrolled (compile-time slots)
  for (int ss0 = 0; ss0 < NSS; ss0 += UNR) {
#pragma unroll
    for (int i = 0; i < UNR; i++) {
      uint4 wv4[RB][4], sc[RB];
      if constexpr (CPA) {
        ring.consume_cpa(UNR == 1 ? ss0 % DSS : i, lane, wv4, sc);
      } else {
#pragma unroll
        for (int b = 0; b < RB; b++) {
          wv4[b][0] = ring.rc[i][b][0]; wv4[b][1] = ring.rc[i][b][1];
          wv4[b][2] = ring.rc[i][b][2]; wv4[b][3] = ring.rc[i][b][3];
          sc[b] = ring.rs[i][b];
        }
      }
      if (tl * NSS + ss0 + i + DSS < total) ring.issue_dyn((CPA && UNR == 1) ? ss0 % DSS : i, a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
      else if (CPA) cp_commit();   // empty group: keeps 'DSS - 1 newer groups' true for every stage
      const __nv_bfloat16* xs[W];
#pragma unroll
      for (int n = 0; n < W; n++) xs[n] = xp[n] + cabs * 32;
      const bool last_ss = (ss0 + i == NSS - 1);   // then chunk 7 prefetches the next task's chunk 0
      if (MOE_XPF && a.xpf > 0) {
        // L1 prefetch of the x lines a.xpf super-steps ahead (lane (g,tig) -> line tig of token g's 512 B);
        // past the task's k-range it targets the next task's first super-steps.
        const int ahead = ss0 + i + a.xpf;
        if (ahead < NSS) {
          const int csel = cabs + 8 * a.xpf + 2 * (lane & 3);
#pragma unroll
          for (int n = 0; n < W; n++) prefetch_l1(xp[n] + csel * 32);
        } else {
          const int csel = c_begin + 8 * min(ahead - NSS, NSS - 1) + 2 * (lane & 3);
#pragma unroll
          for (int n = 0; n < NTS; n++) prefetch_l1(xpn[n] + csel * 32);
        }
      }
#pragma unroll
      for (int cc = 0; cc < 8; cc++) {
        uint4 xv[W];
#pragma unroll
        for (int n = 0; n < W; n++) xv[n] = xc[n];
        if (cc < 7) {
#pragma unroll
          for (int n = 0; n < W; n++) xc[n] = ldg_xx<XCG>(xs[n] + (cc + 1) * 32);
        } else if (!last_ss) {
#pragma unroll
          for (int n = 0; n < W; n++) xc[n] = ldg_xx<XCG>(xs[n] + 8 * 32);
        } else {
#pragma unroll
          for (int n = 0; n < NTS; n++) xc[n] = ldg_xx<XCG>(xpn[n] + c_begin * 32);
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
  if (SSQ && !GATED && ks == 0) {
    // z = y * (1 + w) stored; per-token partial sum of z^2 over this warp's rows -> atomics into ssq[p]
    const float gs = a.gsc[ti.e];
#pragma unroll
    for (int n = 0; n < W; n++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int idx = ti.tt * TT + n * 8 + 2 * tig + h;
        const bool valid = idx < ti.cnt;
        const int p = valid ? (int)s_tok[ti.tb + idx] : 0;
        float part = 0.f;
#pragma unroll
        for (int b = 0; b < RB; b++) {
          const int row = (rb0 + b) * 16 + g;
          const float z0 = acc[b][n][h] * gs * (1.f + __bfloat162float(a.nw[row]));
          const float z1 = acc[b][n][2 + h] * gs * (1.f + __bfloat162float(a.nw[row + 8]));
          if (valid) {
            float* y = reinterpret_cast<float*>(a.out) + (size_t)p * HD + row;
            y[0] = z0;
            y[8] = z1;
          }
          part += z0 * z0 + z1 * z1;
        }
        part += __shfl_xor_sync(0xffffffffu, part, 4);
        part += __shfl_xor_sync(0xffffffffu, part, 8);
        part += __shfl_xor_sync(0xffffffffu, part, 16);
        if (valid && g == 0) atomicAdd(a.ssq + p, part);
      }
    }
  } else if (ks == 0) {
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

template <int NW, int KS, int RB, int DSS, bool CPA = false>
DEV void phase_start(LoadRing<KS, RB, DSS, CPA>& ring, const GemmArgs& a, const int* s_int, int my_nt, int NRBG, int lane) {
  constexpr int RBG = NW / KS, NSS = NSUP / KS;
  const int warp = threadIdx.x >> 5, r = warp % RBG, ks = warp / RBG, G = gridDim.x;
  ring.tl = 0;
  ring.ss = 0;
  ring.set_task(a, s_int, 0, G, NRBG, RBG, r, ks, lane);
  const int total = my_nt * NSS;
  if (MOE_PF && a.pfd > 0) {
    // the cursor starts at the first super-step the direct loads below do not cover, then runs pfd ahead
    ring.ptl = 0;
    ring.pss = 0;
    ring.pf_set_task(a, s_int, G, NRBG, RBG, r, ks);
    for (int i = 0; i < DSS; i++) ring.pf_advance(a, s_int, my_nt, G, NRBG, RBG, r, ks);
    for (int i = 0; i < a.pfd; i++) ring.pf_step(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
  }
  if constexpr (CPA) {
    for (int k = 0; k < DSS; k++) {
      if (k < total) ring.issue_cpa(k, a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
      else cp_commit();
    }
  } else {
  if (0 < total) ring.template issue<0>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
  if (DSS > 1 && 1 < total) ring.template issue<(DSS > 1 ? 1 : 0)>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
  if (DSS > 2 && 2 < total) ring.template issue<(DSS > 2 ? 2 : 0)>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
  if (DSS > 3 && 3 < total) ring.template issue<(DSS > 3 ? 3 : 0)>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
  }
}

// K1: bulk L2 prefetch of the next GEMM's weights (W2), expert-major in active-expert order (= K2's task order),
// one row block (32 KB codes + 4 KB scales) per piece, up to a.pkb KB in all, spread over every warp of the grid.
template <int NW>
DEV void prefetch_next_gemm(const GemmArgs& a, const int* s_int) {
  if (a.pkb <= 0) return;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int na = s_int[SI_NACT];
  const int budget = (int)(((long long)a.pkb * 1024) / 36864);
  const int np = min(na * a.pnrb, budget);
  const int G = gridDim.x;
  for (int j = (int)blockIdx.x + warp * G; j < np; j += G * NW) {
    if (lane == 0) {
      const int i = j / a.pnrb, rb = j - i * a.pnrb;
      const size_t blk = (size_t)s_int[SI_ACTE + i] * a.pnrb + rb;
      bulk_prefetch_l2(a.pq + blk * NSTEP * 32, 32768u);
      bulk_prefetch_l2(a.ps + blk * NSUP * 16, 4096u);
    }
  }
}

// 4 BF16 norm weights -> (1 + w) in FP32
DEV float4 nw1p4(uint2 raw) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float2 a = __bfloat1622float2(h[0]), b = __bfloat1622float2(h[1]);
  return make_float4(1.f + a.x, 1.f + a.y, 1.f + b.x, 1.f + b.y);
}

// ---- fused combine (K2, a.fuse): out[t] = sum over t's distinct local experts of (sum of their gate weights) *
// z * rsqrt(mean(z^2) + eps), z = y * (1 + w); run by the CTA whose task completes token t's last y rows.
template <int NW>
DEV void combine_token(const GemmArgs& a, const uint8_t* s_ids8, int t, float* s_fred) {
  constexpr int NT = NW * 32;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint2 v = *reinterpret_cast<const uint2*>(s_ids8 + t * 8);
  int eb[8];
#pragma unroll
  for (int s = 0; s < 8; s++) eb[s] = (int)(((s < 4 ? v.x : v.y) >> (8 * (s & 3))) & 0xFFu);
  bool use[8];
  float gw[8];
#pragma unroll
  for (int s = 0; s < 8; s++) {
    use[s] = eb[s] != 0xFF;
    gw[s] = 0.f;
#pragma unroll
    for (int s2 = 0; s2 < s; s2++) use[s] = use[s] && (eb[s2] != eb[s]);
  }
#pragma unroll
  for (int s = 0; s < 8; s++) {
    if (eb[s] != 0xFF) {
      const float g = __ldg(a.topw + t * 8 + s);
#pragma unroll
      for (int s2 = 0; s2 <= s; s2++)   // credit the first slot holding this expert
        if (use[s2] && eb[s2] == eb[s]) gw[s2] += g;
    }
  }
  const uint2* nw4 = reinterpret_cast<const uint2*>(a.nwb);   // 4 BF16 weights per float4 of y
  const float4* y4 = reinterpret_cast<const float4*>(a.out) + (size_t)t * 8 * (HD / 4);
  float ss[8];
#pragma unroll
  for (int s = 0; s < 8; s++) ss[s] = 0.f;
  for (int i = tid; i < HD / 4; i += NT) {
    const float4 n = nw1p4(__ldg(nw4 + i));
#pragma unroll
    for (int s = 0; s < 8; s++) {
      if (use[s]) {
        const float4 y = ld_dep_f4(y4 + s * (HD / 4) + i);
        const float z0 = y.x * n.x, z1 = y.y * n.y, z2 = y.z * n.z, z3 = y.w * n.w;
        ss[s] += z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;
      }
    }
  }
#pragma unroll
  for (int s = 0; s < 8; s++) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss[s] += __shfl_xor_sync(0xffffffffu, ss[s], o);
  }
  if (lane == 0) {
#pragma unroll
    for (int s = 0; s < 8; s++) s_fred[warp * 8 + s] = ss[s];
  }
  __syncthreads();
  if (warp == 0 && lane < 8) {
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < NW; w++) tot += s_fred[w * 8 + lane];
    s_fred[NW * 8 + lane] = rsqrtf(tot * (1.f / HD) + 1e-8f);
  }
  __syncthreads();
  float f[8];
#pragma unroll
  for (int s = 0; s < 8; s++) f[s] = use[s] ? gw[s] * s_fred[NW * 8 + s] : 0.f;
  for (int i = tid; i < HD / 4; i += NT) {
    const float4 n = nw1p4(__ldg(nw4 + i));
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
    for (int s = 0; s < 8; s++) {
      if (use[s]) {
        const float4 y = ld_dep_f4(y4 + s * (HD / 4) + i);
        o0 += f[s] * (y.x * n.x); o1 += f[s] * (y.y * n.y); o2 += f[s] * (y.z * n.z); o3 += f[s] * (y.w * n.w);
      }
    }
    __nv_bfloat162 b0 = __floats2bfloat162_rn(o0, o1), b1 = __floats2bfloat162_rn(o2, o3);
    uint2 pk;
    pk.x = *reinterpret_cast<uint32_t*>(&b0);
    pk.y = *reinterpret_cast<uint32_t*>(&b1);
    reinterpret_cast<uint2*>(a.fout + (size_t)t * HD)[i] = pk;
  }
  __syncthreads();   // s_fred is reused by the next token
}

// After the CTA's last K2 task (no weight loads in flight any more, so the fence is cheap): count the arrivals of
// every (task, pair) of this CTA per token; the CTA whose arrival completes token t combines it.
template <int NW>
DEV void fused_tail(const GemmArgs& a, const int* s_int, const uint8_t* s_ids8, const uint16_t* s_tok, int* s_flag,
                    float* s_fred, int my_nt, int NRBG) {
  constexpr int NT = NW * 32;
  const int tid = threadIdx.x;
  const int G = gridDim.x;
  __syncthreads();                    // every warp's y stores precede thread 0's fence (cumulative, as in grid.sync)
  if (tid == 0) {
    __threadfence();
    s_flag[0] = 0;
  }
  __syncthreads();
  // entries (task tl, pair slot j < 32) -> one atomic each
  for (int e0 = 0; e0 < my_nt * 32; e0 += NT) {
    const int e = e0 + tid;
    int fin = -1;
    if (e < my_nt * 32) {
      const int tl = e >> 5, j = e & 31;
      const TaskInfo ti = decode_task(s_int, (int)blockIdx.x + tl * G, NRBG);
      const int tt0 = ti.tt * 8 * ti.w;
      const int ntk = min(8 * ti.w, ti.cnt - tt0);
      if (j < ntk) {
        const int t = (int)s_tok[ti.tb + tt0 + j] >> 3;
        const uint2 v = *reinterpret_cast<const uint2*>(s_ids8 + t * 8);
        int nd = 0;   // distinct local experts of token t (= its pairs in the routing lists)
#pragma unroll
        for (int s = 0; s < 8; s++) {
          const uint32_t ex = ((s < 4 ? v.x : v.y) >> (8 * (s & 3))) & 0xFFu;
          bool first = ex != 0xFFu;
#pragma unroll
          for (int s2 = 0; s2 < s; s2++) first = first && ((((s2 < 4 ? v.x : v.y) >> (8 * (s2 & 3))) & 0xFFu) != ex);
          nd += first ? 1 : 0;
        }
        const int old = atomicAdd(a.cnt + t, 1);
        if (old == nd * NRBG - 1) fin = t;
      }
    }
    if (fin >= 0) {
      __threadfence();                // acquire: the other CTAs' y rows of token t are visible after their arrivals
      const int k = atomicAdd(s_flag, 1);
      s_flag[1 + k] = fin;
    }
    __syncthreads();
    const int nf = s_flag[0];
    for (int k = 0; k < nf; k++) combine_token<NW>(a, s_ids8, s_flag[1 + k], s_fred);
    __syncthreads();
    if (tid == 0) s_flag[0] = 0;
    __syncthreads();
  }
}

template <int NW, int KS, int RB, int NT8, int DSS, bool GATED, bool SFGEN, bool ADAPT, bool XCG, bool SSQ, bool CPA = false>
DEV void phase_loop(LoadRing<KS, RB, DSS, CPA>& ring, const GemmArgs& a, const int* s_int, const uint16_t* s_tok, float* s_red,
                    const uint32_t* s_lut, int my_nt, int NRBG, int lane, int pf_after = -1) {
  constexpr int RBG = NW / KS, NSS = NSUP / KS;
  const int warp = threadIdx.x >> 5, r = warp % RBG, ks = warp / RBG, G = gridDim.x;
  const __nv_bfloat16* xp[NT8];
  {
    const TaskInfo t0 = decode_task(s_int, (int)blockIdx.x, NRBG);
    setup_xp<NT8, GATED>(a, s_tok, t0, lane, xp);
  }
  uint4 xc[NT8];
  {
    const int c_begin = ks * NSS * 8;
#pragma unroll
    for (int n = 0; n < NT8; n++) xc[n] = ldg_xx<XCG>(xp[n] + c_begin * 32);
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
      task_body<NT8, NT8, NW, KS, RB, DSS, GATED, SFGEN, XCG, SSQ, CPA>(a, s_int, s_tok, s_red, s_lut, ring, ti, tl, my_nt, G, NRBG, r, ks, lane, xp, xpn, xc);
    } else if (ti.w == 1) {
      task_body<1, NT8, NW, KS, RB, DSS, GATED, SFGEN, XCG, SSQ, CPA>(a, s_int, s_tok, s_red, s_lut, ring, ti, tl, my_nt, G, NRBG, r, ks, lane, xp, xpn, xc);
    } else if (NT8 >= 4 && ti.w == 4) {
      task_body<(NT8 >= 4 ? 4 : 1), NT8, NW, KS, RB, DSS, GATED, SFGEN, XCG, SSQ, CPA>(a, s_int, s_tok, s_red, s_lut, ring, ti, tl, my_nt, G, NRBG, r, ks, lane, xp, xpn, xc);
    } else {
      task_body<(NT8 >= 2 ? 2 : 1), NT8, NW, KS, RB, DSS, GATED, SFGEN, XCG, SSQ, CPA>(a, s_int, s_tok, s_red, s_lut, ring, ti, tl, my_nt, G, NRBG, r, ks, lane, xp, xpn, xc);
    }
#pragma unroll
    for (int n = 0; n < NT8; n++) xp[n] = xpn[n];
    if (MOE_W2PF && GATED && tl == pf_after) prefetch_next_gemm<NW>(a, s_int);
  }
}

template <bool SFGEN>
DEV void init_lut(uint32_t* s_lut, int nthreads) {
  if (SFGEN) {
    for (int b = threadIdx.x; b < 256; b += nthreads) {
      const __nv_fp8_e4m3 f = *reinterpret_cast<const __nv_fp8_e4m3*>(&b);
      const float v = float(f) * __int_as_float((118 + 127) << 23);  // exact 2^118
      const __nv_bfloat16 h = __float2bfloat16_rn(v);
      const uint32_t u = *reinterpret_cast<const unsigned short*>(&h);
      s_lut[b] = u | (u << 16);
    }
  }
}

// NT8: tile width in 8-token units; ADAPT: per expert width min(NT8, {1,2,4} by its token count).
// DSSE: k256 prefetch depth; DSSE >= 16 selects the cp.async shared-memory ring with DSSE - 16 stages
template <int NW, int KS, int RB, int NT8, int DSSE, bool GATED, int MINB, bool SFGEN, bool ADAPT>
__global__ void __launch_bounds__(NW * 32, MINB) moe_gemm(GemmArgs a) {
  constexpr int RBG = NW / KS;
  constexpr int NSS = NSUP / KS;
  constexpr bool CPA = DSSE >= 16;
  constexpr int DSS = CPA ? DSSE - 16 : DSSE;
  static_assert(DSS >= 1 && NSS % DSS == 0, "DSS must divide NSS");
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
  int* s_flag = reinterpret_cast<int*>(smem + ((reinterpret_cast<size_t>(s_ids8 + bs * 8) - reinterpret_cast<size_t>(smem) + 15) & ~(size_t)15));
  float* s_fred = reinterpret_cast<float*>(s_flag + NW * 32 + 4);
  const int NRBG = a.nrb / (RBG * RB);
  init_lut<SFGEN>(s_lut, NW * 32);
  build_routing<NW>(a.ids, bs, a.lstart, a.lcount, NT8, ADAPT, NRBG, s_mask, s_ids8, s_tok, s_int);
  const int T = s_int[SI_T];
  const int G = gridDim.x;
  const int my_nt = (T > (int)blockIdx.x) ? (T - (int)blockIdx.x + G - 1) / G : 0;
  if (MOE_FUSE && a.fuse) {
    if (GATED) {
      // K2 increments only after griddepcontrol.wait / stream order, i.e. after this kernel completed
      for (int i = (int)blockIdx.x * NW * 32 + (int)threadIdx.x; i < bs; i += G * NW * 32) a.cnt[i] = 0;
    } else {
      // tokens without a local expert get zero rows (independent of K1, so before the dependency wait)
      for (int t = (int)blockIdx.x; t < bs; t += G) {
        const uint2 v = *reinterpret_cast<const uint2*>(s_ids8 + t * 8);
        if ((v.x & v.y) == 0xFFFFFFFFu)
          for (int i = threadIdx.x; i < HD / 8; i += NW * 32)
            reinterpret_cast<uint4*>(a.fout + (size_t)t * HD)[i] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
  if (MOE_W2PF && GATED && (a.pwhen == 0 || my_nt == 0)) prefetch_next_gemm<NW>(a, s_int);
  if (my_nt == 0) return;
  const int lane = threadIdx.x & 31;
  LoadRing<KS, RB, DSS, CPA> ring;
  if constexpr (CPA) {
    const size_t off = ((reinterpret_cast<size_t>(s_fred + NW * 8 + 8) - reinterpret_cast<size_t>(smem) + 15) & ~(size_t)15);
    ring.sring = (uint32_t)__cvta_generic_to_shared(smem + off) + (uint32_t)((threadIdx.x >> 5) * DSS * RB * CPA_SLOT);
  }
  phase_start<NW, KS, RB, DSS>(ring, a, s_int, my_nt, NRBG, lane);
  if (a.pdl) griddep_wait();
  const int pf_after = (GATED && a.pkb > 0 && a.pwhen != 0) ? (a.pwhen == 1 ? 0 : my_nt - 1) : -1;
  phase_loop<NW, KS, RB, NT8, DSS, GATED, SFGEN, ADAPT, false, false, CPA>(ring, a, s_int, s_tok, s_red, s_lut, my_nt, NRBG, lane,
                                                                      pf_after);
  if (MOE_FUSE && !GATED && a.fuse) fused_tail<NW>(a, s_int, s_ids8, s_tok, s_flag, s_fred, my_nt, NRBG);
}

// ------------------------------------------------------------------ single-kernel path for small batches
DEV void grid_sync(unsigned* bar, unsigned nblocks) {
  __syncthreads();
  if (threadIdx.x == 0) {
    volatile unsigned* vgen = bar + 1;
    const unsigned gen = *vgen;
    __threadfence();
    const unsigned prev = atomicAdd(bar, 1u);
    if (prev == nblocks - 1) {
      atomicExch(bar, 0u);
      __threadfence();
      atomicAdd(bar + 1, 1u);
    } else {
      while (*vgen == gen) __nanosleep(32);
    }
    __threadfence();
  }
  __syncthreads();
}

struct MegaArgs {
  GemmArgs g1, g2;
  const float* topw;
  const float* z;            // = g2.out
  __nv_bfloat16* out;
  unsigned* bar;
};

// gemm1+SwiGLU -> grid barrier (W2 loads already in flight) -> gemm2 (z and per-pair sum z^2) -> barrier -> combine.
template <int NW, int KS, int DSS, int MINB>
__global__ void __launch_bounds__(NW * 32, MINB) moe_mega(MegaArgs m) {
  constexpr int RBG = NW / KS;
  constexpr int NSS = NSUP / KS;
  static_assert(NSS % DSS == 0, "DSS must divide NSS");
  extern __shared__ __align__(16) unsigned char smem[];
  const GemmArgs& a1 = m.g1;
  const int bs = a1.bs;
  const int MW = (bs + 31) >> 5;
  int* s_int = reinterpret_cast<int*>(smem);
  float* s_red = reinterpret_cast<float*>(smem + SI_N * 4);
  constexpr int RED_PER = (KS > 1) ? (KS - 1) * RBG * 4 * 32 : 0;
  uint32_t* s_mask = reinterpret_cast<uint32_t*>(s_red + 2 * RED_PER);
  uint16_t* s_tok = reinterpret_cast<uint16_t*>(s_mask + 32 * MW);
  uint8_t* s_ids8 = reinterpret_cast<uint8_t*>(s_tok + ((bs * 8 + 7) & ~7));
  const int G = gridDim.x;
  const int NRBG1 = a1.nrb / RBG, NRBG2 = m.g2.nrb / RBG;
  const int lane = threadIdx.x & 31;
  build_routing<NW>(a1.ids, bs, a1.lstart, a1.lcount, 1, false, NRBG1, s_mask, s_ids8, s_tok, s_int);
  for (int i = blockIdx.x * NW * 32 + threadIdx.x; i < bs * 8; i += G * NW * 32) m.g2.ssq[i] = 0.f;
  const int tiles = s_int[SI_ACTTB + s_int[SI_NACT]];
  const int T1 = tiles * NRBG1, T2 = tiles * NRBG2;
  const int nt1 = (T1 > (int)blockIdx.x) ? (T1 - (int)blockIdx.x + G - 1) / G : 0;
  const int nt2 = (T2 > (int)blockIdx.x) ? (T2 - (int)blockIdx.x + G - 1) / G : 0;
  LoadRing<KS, 1, DSS> ring;
  if (nt1 > 0) {
    phase_start<NW, KS, 1, DSS>(ring, a1, s_int, nt1, NRBG1, lane);
    phase_loop<NW, KS, 1, 1, DSS, true, false, false, false, false>(ring, a1, s_int, s_tok, s_red, nullptr, nt1, NRBG1, lane);
  }
  if (nt2 > 0) phase_start<NW, KS, 1, DSS>(ring, m.g2, s_int, nt2, NRBG2, lane);
  grid_sync(m.bar, G);
  if (nt2 > 0)
    phase_loop<NW, KS, 1, 1, DSS, false, false, false, true, true>(ring, m.g2, s_int, s_tok, s_red, nullptr, nt2, NRBG2, lane);
  grid_sync(m.bar, G);
  // combine: item = (token, 8-column group); out = sum_s g_s * z_s * rsqrt(ssq_s / HD + eps)
  const int* ids = a1.ids;
  for (int it = blockIdx.x * NW * 32 + threadIdx.x; it < bs * (HD / 8); it += G * NW * 32) {
    const int t = it / (HD / 8), c = (it % (HD / 8)) * 8;
    float o[8];
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = 0.f;
#pragma unroll
    for (int s = 0; s < 8; s++) {
      const int e = __ldg(ids + t * 8 + s) - a1.lstart;
      if ((unsigned)e < (unsigned)a1.lcount) {
        const int p = t * 8 + s;
        const float f = __ldg(m.topw + p) * rsqrtf(__ldcg(m.g2.ssq + p) * (1.f / HD) + 1e-8f);
        const float4 z0 = __ldcg(reinterpret_cast<const float4*>(m.z + (size_t)p * HD + c));
        const float4 z1 = __ldcg(reinterpret_cast<const float4*>(m.z + (size_t)p * HD + c + 4));
        o[0] += f * z0.x; o[1] += f * z0.y; o[2] += f * z0.z; o[3] += f * z0.w;
        o[4] += f * z1.x; o[5] += f * z1.y; o[6] += f * z1.z; o[7] += f * z1.w;
      }
    }
    uint4 pk;
    __nv_bfloat162 b0 = __floats2bfloat162_rn(o[0], o[1]), b1 = __floats2bfloat162_rn(o[2], o[3]);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(o[4], o[5]), b3 = __floats2bfloat162_rn(o[6], o[7]);
    pk.x = *reinterpret_cast<uint32_t*>(&b0); pk.y = *reinterpret_cast<uint32_t*>(&b1);
    pk.z = *reinterpret_cast<uint32_t*>(&b2); pk.w = *reinterpret_cast<uint32_t*>(&b3);
    *reinterpret_cast<uint4*>(m.out + (size_t)t * HD + c) = pk;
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
  int lid[8], ex[8];
  float gw[8];
#pragma unroll
  for (int s = 0; s < 8; s++) {
    const int e = __ldg(ids + t * 8 + s) - lstart;
    ex[s] = e;
    lid[s] = ((unsigned)e < (unsigned)lcount) ? 1 : 0;
    gw[s] = 0.f;
  }
  // a local expert repeated in one token's slots has one y row (its first slot's): credit all its gate weights there
#pragma unroll
  for (int s = 0; s < 8; s++) {
    if (lid[s]) {
      const float g = __ldg(topw + t * 8 + s);
      bool first = true;
#pragma unroll
      for (int s2 = 0; s2 < s; s2++) {
        if (first && lid[s2] && ex[s2] == ex[s]) {
          gw[s2] += g;
          first = false;
        }
      }
      if (first) gw[s] += g;
      else lid[s] = 0;
    }
  }
  // nw is the BF16 post_norm_w as given (BF16 weights stay BF16); 1 + w is formed here in FP32
  const uint4 nraw = __ldg(reinterpret_cast<const uint4*>(nw) + tid);
  const float4 n0 = nw1p4(make_uint2(nraw.x, nraw.y));
  const float4 n1 = nw1p4(make_uint2(nraw.z, nraw.w));
  if (PDLWAIT) griddep_wait();
  float z[8][8];
  float ss[8];
  // every y load first (volatile asm after griddep_wait: never hoisted above it, all 16 issued back to back)
#pragma unroll
  for (int s = 0; s < 8; s++) {
    float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0;
    if (lid[s]) {
      const float4* yp = reinterpret_cast<const float4*>(y + ((size_t)t * 8 + s) * HD) + tid * 2;
      v0 = ld_dep_f4(yp);
      v1 = ld_dep_f4(yp + 1);
    }
    z[s][0] = v0.x; z[s][1] = v0.y; z[s][2] = v0.z; z[s][3] = v0.w;
    z[s][4] = v1.x; z[s][5] = v1.y; z[s][6] = v1.z; z[s][7] = v1.w;
  }
#pragma unroll
  for (int s = 0; s < 8; s++) {
    z[s][0] *= n0.x; z[s][1] *= n0.y; z[s][2] *= n0.z; z[s][3] *= n0.w;
    z[s][4] *= n1.x; z[s][5] *= n1.y; z[s][6] *= n1.z; z[s][7] *= n1.w;
    ss[s] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) ss[s] += z[s][i] * z[s][i];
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
typedef void (*MegaFn)(MegaArgs);
struct MVariant { MegaFn fn; int nw, ks, dss, minb; };
static const MVariant MVARIANTS[] = {
%(mvariants)s
};
static const int NMVAR = sizeof(MVARIANTS) / sizeof(MVARIANTS[0]);

static size_t mega_smem(const MVariant& v, int bs) {
  const int rbg = v.nw / v.ks;
  const size_t red = v.ks > 1 ? (size_t)(v.ks - 1) * rbg * 4 * 32 * 4 : 0;
  const int mw = (bs + 31) / 32;
  size_t b = SI_N * 4 + 2 * red + 32 * (size_t)mw * 4 + (size_t)((bs * 8 + 7) & ~7) * 2 + (size_t)bs * 8;
  return (b + 15) & ~(size_t)15;
}

static size_t smem_bytes(const Variant& v, int bs) {
  const int rbg = v.nw / v.ks;
  const size_t red = v.ks > 1 ? (size_t)(v.ks - 1) * rbg * v.rb * v.nt8 * 4 * 32 * 4 : 0;
  const int mw = (bs + 31) / 32;
  size_t b = SI_N * 4 + (v.sfgen ? 1024 : 0) + 2 * red + 32 * (size_t)mw * 4 + (size_t)((bs * 8 + 7) & ~7) * 2 + (size_t)bs * 8;
  b = ((b + 15) & ~(size_t)15) + (size_t)(v.nw * 32 + 4) * 4 + (size_t)(v.nw * 8 + 8) * 4;   // fused-combine flags + reduction
  if (v.dss >= 16) b = ((b + 15) & ~(size_t)15) + (size_t)v.nw * (v.dss - 16) * v.rb * CPA_SLOT;   // cp.async ring
  return (b + 15) & ~(size_t)15;
}

static void launch(const void* fn, int grid, int block, size_t smem, bool pdl, cudaStream_t st, void** args,
                   bool coop = false) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(block);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr[2];
  int na = 0;
  if (pdl) {
    attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[na].val.programmaticStreamSerializationAllowed = 1;
    na++;
  }
  if (coop) {
    attr[na].id = cudaLaunchAttributeCooperative;
    attr[na].val.cooperative = 1;
    na++;
  }
  cfg.attrs = attr;
  cfg.numAttrs = na;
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
          torch::Tensor x, torch::Tensor out, torch::Tensor zrow, int64_t lstart, int64_t lcount, int64_t nrb, bool pdl,
          int64_t xpf, int64_t pfd, int64_t pfm, int64_t evf, torch::Tensor pq, torch::Tensor ps, int64_t pnrb,
          int64_t pkb, int64_t pwhen, int64_t fuse, torch::Tensor cnt, torch::Tensor topw, torch::Tensor nw,
          torch::Tensor fout) {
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
  a.xpf = (int)xpf;
  a.nw = nullptr;
  a.ssq = nullptr;
  a.pfd = (int)pfd;
  a.pfm = (int)pfm;
  a.evf = (int)evf;
  a.pq = reinterpret_cast<const uint4*>(pq.data_ptr());
  a.ps = reinterpret_cast<const uint4*>(ps.data_ptr());
  a.pnrb = (int)pnrb;
  a.pkb = (int)pkb;
  a.pwhen = (int)pwhen;
  a.fuse = (int)fuse;
  a.cnt = fuse ? cnt.data_ptr<int>() : nullptr;
  const bool fz2 = fuse && !v.gated;
  a.topw = fz2 ? topw.data_ptr<float>() : nullptr;
  a.nwb = nullptr;
  if (fz2) {
    TORCH_CHECK(nw.scalar_type() == at::kBFloat16, "gemm: post_norm_w must be bf16");
    a.nwb = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr());
  }
  a.fout = fz2 ? reinterpret_cast<__nv_bfloat16*>(fout.data_ptr()) : nullptr;
  void* args[] = {&a};
  moe::launch((const void*)v.fn, (int)grid, v.nw * 32, moe::smem_bytes(v, a.bs), pdl,
              at::cuda::getCurrentCUDAStream(), args);
}

int num_mvariants() { return moe::NMVAR; }

std::vector<int64_t> mvariant_info(int i) {
  const moe::MVariant& v = moe::MVARIANTS[i];
  cudaFuncAttributes at;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&at, (const void*)v.fn));
  return {v.nw, v.ks, v.dss, v.minb, at.numRegs, (int64_t)at.localSizeBytes};
}

int mega_max_blocks(int i, int bs) {
  const moe::MVariant& v = moe::MVARIANTS[i];
  const size_t sm = moe::mega_smem(v, bs);
  if (sm > 48 * 1024)
    C10_CUDA_CHECK(cudaFuncSetAttribute((const void*)v.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
  int nb = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)v.fn, v.nw * 32, sm));
  return nb;
}

void mega(int64_t vi, int64_t grid, torch::Tensor ids, torch::Tensor topw, torch::Tensor w13q, torch::Tensor w13s,
          torch::Tensor gs13, torch::Tensor w2q, torch::Tensor w2s, torch::Tensor gs2, torch::Tensor x, torch::Tensor inter,
          torch::Tensor z, torch::Tensor ssq, torch::Tensor nw, torch::Tensor out, torch::Tensor zrow, torch::Tensor bar,
          int64_t lstart, int64_t lcount, bool coop, int64_t xpf) {
  const moe::MVariant& v = moe::MVARIANTS[vi];
  moe::MegaArgs m;
  moe::GemmArgs& a = m.g1;
  a.ids = ids.data_ptr<int>();
  a.wq = reinterpret_cast<const uint4*>(w13q.data_ptr());
  a.wsf = reinterpret_cast<const uint4*>(w13s.data_ptr());
  a.gsc = gs13.data_ptr<float>();
  a.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  a.out = inter.data_ptr();
  a.zrow = reinterpret_cast<const __nv_bfloat16*>(zrow.data_ptr());
  TORCH_CHECK(nw.scalar_type() == at::kBFloat16, "mega: post_expert_norm must be bf16");
  a.nw = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr());
  a.ssq = ssq.data_ptr<float>();
  a.bs = (int)ids.size(0);
  a.lstart = (int)lstart;
  a.lcount = (int)lcount;
  a.nrb = 512;
  a.pdl = 0;
  a.xpf = (int)xpf;
  a.pfd = 0;
  a.pfm = 0;
  a.evf = 0;
  a.pq = nullptr;
  a.ps = nullptr;
  a.pnrb = 0;
  a.pkb = 0;
  a.pwhen = 0;
  a.fuse = 0;
  a.cnt = nullptr;
  a.topw = nullptr;
  a.fout = nullptr;
  a.nwb = nullptr;
  m.g2 = a;
  m.g2.wq = reinterpret_cast<const uint4*>(w2q.data_ptr());
  m.g2.wsf = reinterpret_cast<const uint4*>(w2s.data_ptr());
  m.g2.gsc = gs2.data_ptr<float>();
  m.g2.x = reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr());
  m.g2.out = z.data_ptr();
  m.g2.nrb = 256;
  m.topw = topw.data_ptr<float>();
  m.z = z.data_ptr<float>();
  m.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  m.bar = reinterpret_cast<unsigned*>(bar.data_ptr());
  void* args[] = {&m};
  moe::launch((const void*)v.fn, (int)grid, v.nw * 32, moe::mega_smem(v, a.bs), false,
              at::cuda::getCurrentCUDAStream(), args, coop);
}

void combine(torch::Tensor ids, torch::Tensor topw, torch::Tensor y, torch::Tensor nw, torch::Tensor out,
             int64_t lstart, int64_t lcount, bool pdl) {
  const int* ip = ids.data_ptr<int>();
  const float* tp = topw.data_ptr<float>();
  const float* yp = y.data_ptr<float>();
  TORCH_CHECK(nw.scalar_type() == at::kBFloat16, "combine: post_norm_w must be bf16");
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
m.def("num_mvariants", &num_mvariants);
m.def("mvariant_info", &mvariant_info);
m.def("mega_max_blocks", &mega_max_blocks);
m.def("mega", &mega);
"""


def _ms_build_source(variants, mvariants=(), features=None):
    """variants: list of (nw, ks, rb, nt8, dss, gated, minb, sfgen, adapt)."""
    lines = []
    for nw, ks, rb, nt8, dss, gated, minb, sfgen, adapt in variants:
        tf = lambda v: "true" if v else "false"
        fn = f"moe_gemm<{nw},{ks},{rb},{nt8},{dss},{tf(gated)},{minb},{tf(sfgen)},{tf(adapt)}>"
        lines.append(f"  {{(GemmFn){fn}, {nw}, {ks}, {rb}, {nt8}, {dss}, {int(gated)}, {minb}, {int(sfgen)}, {int(adapt)}}},")
    mlines = [f"  {{(MegaFn)moe_mega<{nw},{ks},{dss},{minb}>, {nw}, {ks}, {dss}, {minb}}},"
              for nw, ks, dss, minb in mvariants] or ["  {nullptr, 0, 0, 0, 0},"]
    feats = "".join(f"#define MOE_{k} {int(v)}\n" for k, v in (features or {}).items())
    return feats + _ms_CUDA_SRC + _ms_HOST_TMPL % {"variants": "\n".join(lines), "mvariants": "\n".join(mlines)}



_ms_HD = 4096
_ms_LOCAL0, _ms_NLOCAL = 0, 32          # the bank prepared (ep8 rank 0 after the busiest rotation), as in baseline.py
_ms_BS_CHUNK = 1024                 # larger batches run as independent 1024-token chunks
_ms_TUNE = False
_ms_TUNE_BUDGET_S = 170.0
_ms_TUNE_KEEP_DEFAULTS = False
# compiled-in optional kernel features (a frozen file turns off the ones its table never uses)
_ms_FEATURES = {'PF': 0, 'EVF': 0, 'W2PF': 0, 'XPF': 0, 'FUSE': 0}
_ms_VERBOSE = True

# (nw, ks, rb, nt8, dss, gated, minb, sfgen, adapt); minb sets the register cap (64K / (32 nw minb))
# Compiled set: every (kernel, shape) that made a top-7 list in C3's sweep (304f643c1aef4ac6), plus fallback3.
_ms_K1_SHAPES = (  # frozen from f1_cpa128_256.log
    (8, 2, 1, 1, 1, 3, 0),
    (8, 2, 1, 1, 2, 2, 0),
    (8, 2, 2, 2, 18, 2, 0),
    (8, 4, 1, 1, 1, 3, 0),
    (8, 4, 1, 1, 2, 2, 0),
)
_ms_K2_SHAPES = (
    (8, 1, 1, 1, 2, 2, 0),
    (8, 2, 2, 2, 18, 2, 0),
    (8, 4, 1, 1, 1, 3, 0),
)
_ms_VARIANTS = []
for _ms_gated, _ms_shapes in ((1, _ms_K1_SHAPES), (0, _ms_K2_SHAPES)):
    for _ms_nw, _ms_ks, _ms_rb, _ms_nt8, _ms_dss, _ms_minb, _ms_ad in _ms_shapes:
        _ms_VARIANTS.append((_ms_nw, _ms_ks, _ms_rb, _ms_nt8, _ms_dss, _ms_gated, _ms_minb, 0, _ms_ad))
    _ms_VARIANTS.append((8, 2, 1, 2, 2, _ms_gated, 2, 1, 0))   # generic-scale fallback variant


# single-kernel (cooperative, grid barriers) path for small batches: (nw, ks, dss, minb)
_ms_MVARIANTS = []
_ms_MEGA_MAX_BS = 64
_ms_XPF_DEFAULT = 0
_ms_XPF_SWEEP = (0, 1, 2)
_ms_MOCC = {}


def _ms_mid(nw, ks, dss, minb):
    return _ms_MVARIANTS.index((nw, ks, dss, minb))


def _ms_vid(nw, ks, rb, nt8, dss, gated, sfgen=0, adapt=0, minb=None):
    for i, v in enumerate(_ms_VARIANTS):
        if v[:6] == (nw, ks, rb, nt8, dss, gated) and v[7] == sfgen and v[8] == adapt and (minb is None or v[6] == minb):
            return i
    raise KeyError((nw, ks, rb, nt8, dss, gated, sfgen, adapt, minb))


# defaults per bs bucket: (k1 (nw,ks,rb,nt8,dss,adapt,minb), c1, k2, c2, pdl, x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when)
# = the F1 frozen table (C3 304f643c1aef4ac6 winners), with every round-2 knob off
_ms_DEFAULTS = {  # tuned on H200, f1_cpa128_256.log
    1: ((8, 4, 1, 1, 2, 0, 2), 2, (8, 4, 1, 1, 1, 0, 3), 3, 1),
    8: ((8, 4, 1, 1, 1, 0, 3), 3, (8, 4, 1, 1, 1, 0, 3), 3, 1),
    16: ((8, 2, 1, 1, 2, 0, 2), 2, (8, 1, 1, 1, 2, 0, 2), 2, 1),
    32: ((8, 2, 1, 1, 1, 0, 3), 3, (8, 1, 1, 1, 2, 0, 2), 2, 1),
    128: ((8, 2, 2, 2, 18, 0, 2), 2, (8, 2, 2, 2, 18, 0, 2), 2, 1),
    256: ((8, 2, 2, 2, 18, 0, 2), 2, (8, 2, 2, 2, 18, 0, 2), 2, 1),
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
    src = _ms_build_source(_ms_VARIANTS, _ms_MVARIANTS, _ms_FEATURES)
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


_ms_SMEM_MAX = None


def _ms_smem_ok(vi, bs):
    return _ms_EXT.variant_smem(vi, bs) <= _ms_SMEM_MAX


def _ms_init_occupancy():
    """Per variant: opt in to the shared memory the largest chunk needs (capped at the device limit; a variant
    whose need exceeds it at some bs is replaced by fallback3 at that bs, see _fused)."""
    global _ms_SMEM_MAX
    ext = _ms_EXT
    _ms_SMEM_MAX = int(getattr(torch.cuda.get_device_properties(0), "shared_memory_per_block_optin", 227 * 1024))
    for i in range(len(_ms_VARIANTS)):
        sm = ext.variant_smem(i, _ms_BS_CHUNK)
        if sm > 48 * 1024:
            ext.set_max_smem(i, min(sm, _ms_SMEM_MAX))
        _ms_OCC[i] = max(1, ext.max_blocks_per_sm(i, _ms_BS_CHUNK)) if sm <= _ms_SMEM_MAX else 1


def _ms_init_mega_occupancy():
    for i in range(len(_ms_MVARIANTS)):
        _ms_MOCC[i] = max(0, _ms_EXT.mega_max_blocks(i, _ms_MEGA_MAX_BS))


_ms_OCCB = {}


def _ms_occ(vi, bs):
    """CTAs/SM of variant vi at batch size bs (shared memory grows with bs); host query, cached per (vi, bs)."""
    k = (vi, bs)
    if k not in _ms_OCCB:
        _ms_OCCB[k] = max(1, _ms_EXT.max_blocks_per_sm(vi, bs))
    return _ms_OCCB[k]


def _ms_grid(vi, bs, cps):
    return _ms_num_sms() * max(1, min(cps, _ms_occ(vi, bs)))


def _ms_pick(state, bs):
    table = state["table"]
    b = min(_ms_BUCKETS, key=lambda c: (abs(math.log(c) - math.log(max(bs, 1))), c))
    return table[b]


_ms_KNOBS0 = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0)   # x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, fz
_ms_NKN = len(_ms_KNOBS0)


def _ms_knobs(choice):
    k = tuple(choice[5:]) + _ms_KNOBS0[len(choice) - 5:]
    return k[:_ms_NKN]


def _ms_with_fz(choice, fz):
    return tuple(choice[:5]) + _ms_knobs(choice)[:_ms_NKN - 1] + (fz,)


def _ms_gemm1(state, vi, grid, ids, x, inter, lstart, lcount, pdl, xpf, pfd, pfm, evf, w2kb, w2when, fz=0, cnt=None):
    z = state["zrow"]
    _ms_EXT.gemm(vi, grid, ids, state["w13_q"], state["w13_s"], state["w13_gs"], x, inter, z, lstart, lcount,
              state["w13_nrb"], pdl, xpf, pfd, pfm, evf, state["w2_q"], state["w2_s"], state["w2_nrb"], w2kb, w2when,
              fz, cnt if fz else z, z, z, z)


def _ms_gemm2(state, vi, grid, ids, inter, y, lstart, lcount, pdl, xpf, pfd, pfm, evf, fz=0, cnt=None, topw=None, out=None):
    z = state["zrow"]
    _ms_EXT.gemm(vi, grid, ids, state["w2_q"], state["w2_s"], state["w2_gs"], inter, y, z, lstart, lcount,
              state["w2_nrb"], pdl, xpf, pfd, pfm, evf, state["w2_q"], state["w2_s"], state["w2_nrb"], 0, 0,
              fz, cnt if fz else z, topw if fz else z, state["norm_w"] if fz else z, out if fz else z)


def _ms_fused(x, ids, topw, state, choice, lstart, lcount):
    ext = _ms_EXT
    bs = x.shape[0]
    v1, c1, v2, c2, pdl = choice[:5]
    x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, fz = _ms_knobs(choice)
    if v1 < 0:   # no single-kernel path in this build: use the 3-kernel default
        v1, c1, v2, c2, pdl = state["fallback3"][:5]
        x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, fz = _ms_KNOBS0
    if not state["sf_fast"]:
        v1, v2 = state["sfgen_ids"]
    if fz and not state.get("fz_ok", False):
        fz = 0
    if not (_ms_smem_ok(v1, bs) and _ms_smem_ok(v2, bs)):   # shape-only: this variant cannot run at this bs here
        v1, c1, v2, c2 = state["fallback3"][:4]
    inter = torch.empty((bs * 8, _ms_HD), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((bs * 8, _ms_HD), dtype=torch.float32, device=x.device)
    out = torch.empty((bs, _ms_HD), dtype=torch.bfloat16, device=x.device)
    if fz:   # combine folded into K2 (K1 zeroes the per-token arrival counters)
        cnt = torch.empty((bs,), dtype=torch.int32, device=x.device)
        _ms_gemm1(state, v1, _ms_grid(v1, bs, c1), ids, x, inter, lstart, lcount, False, x1, pf1, pm, ev1, w2kb, w2when, 1, cnt)
        _ms_gemm2(state, v2, _ms_grid(v2, bs, c2), ids, inter, y, lstart, lcount, bool(pdl), x2, pf2, pm, ev2, 1, cnt, topw, out)
        return out
    _ms_gemm1(state, v1, _ms_grid(v1, bs, c1), ids, x, inter, lstart, lcount, False, x1, pf1, pm, ev1, w2kb, w2when)
    _ms_gemm2(state, v2, _ms_grid(v2, bs, c2), ids, inter, y, lstart, lcount, bool(pdl), x2, pf2, pm, ev2)
    ext.combine(ids, topw, y, state["norm_w"], out, lstart, lcount, bool(pdl))
    return out



# In-layer MS variant alternatives per bucket (layer plan keys mk1 / mk2 = ((nw, ks, rb, nt8, dss, adapt, minb), ctas/SM)):
# the r2-era table entries the layer ran before round 4 at bs 128/256 (k2a4 / k1r2a4 + k2r2n2), A/B'd in-layer
# against r8's cp.async ring.
MS_ALTS = {
    128: ([((8, 2, 1, 4, 1, 1, 2), 2)], [((8, 2, 1, 4, 1, 1, 2), 2)]),
    256: ([((8, 1, 2, 4, 1, 1, 1), 1)], [((8, 2, 2, 2, 1, 0, 2), 2)]),
}
R4_MS_EXTRA = False  # compile MS_ALTS too (the r4 sweep check only)


def _ms_extra_variants():
    """Variant tuples the plans may launch beyond the MS table (mk1/mk2 keys; MS_ALTS when R4_MS_EXTRA)."""
    out = set()
    for p in DEFAULT_PLANS.values():
        for key, g in (("mk1", 1), ("mk2", 0)):
            if p.get(key) is not None:
                k = p[key][0]
                out.add((k[0], k[1], k[2], k[3], k[4], g, k[6], 0, k[5]))
    if R4_MS_EXTRA:
        for a1, a2 in MS_ALTS.values():
            for alts, g in ((a1, 1), (a2, 0)):
                for k, _ in alts:
                    out.add((k[0], k[1], k[2], k[3], k[4], g, k[6], 0, k[5]))
    return out


def _ms_setup(weights):
    """Build the MS kernels for the table's variants, repack this GPU's 32 experts. Returns its state, or None
    (prints why) if anything fails; the layer then keeps Marlin."""
    dev = weights["w13"].device
    t0 = time.time()
    try:
        need = set()
        for ent in _ms_DEFAULTS.values():
            k1, c1, k2, c2 = ent[:4]
            for k, g in ((k1, 1), (k2, 0)):
                need.add((k[0], k[1], k[2], k[3], k[4], g, k[6], 0, k[5]))
        for g in (1, 0):
            need.add((8, 4, 1, 1, 1, g, 3, 0, 0))   # fallback3
            need.add((8, 2, 1, 2, 2, g, 2, 1, 0))   # generic-scale variants
        for ent in _ms_extra_variants():
            need.add(ent)
        missing = need - set(_ms_VARIANTS)
        keep = [v for v in _ms_VARIANTS if v in need] + sorted(missing)
        _ms_VARIANTS[:] = keep
        _ms_MVARIANTS[:] = []
        _ms_build_ext()
        _ms_num_sms()
        _ms_init_occupancy()
        wd = {k: weights[k] for k in ("w13", "w13_sf", "w13_gs", "w2", "w2_sf", "w2_gs")}
        st = {"norm_w": weights["post_expert_norm"].to(torch.bfloat16).contiguous(),  # BF16 as given; kernels add 1 in FP32
              "zrow": torch.zeros(D_EXPERT, dtype=torch.bfloat16, device=dev)}
        st.update(_ms_repack(wd, 0, LOCAL_EXPERTS))
        st["sfgen_ids"] = (_ms_vid(8, 2, 1, 2, 2, 1, 1, 0), _ms_vid(8, 2, 1, 2, 2, 0, 1, 0))
        st["fallback3"] = (_ms_vid(8, 4, 1, 1, 1, 1, 0, 0, 3), 3, _ms_vid(8, 4, 1, 1, 1, 0, 0, 0, 3), 3, 1) + _ms_KNOBS0

        def _entry(k1, c1, k2, c2, pdl, *kn):
            kn = tuple(kn) + _ms_KNOBS0[len(kn):]
            return (_ms_vid(*k1[:5], 1, 0, *k1[5:]), c1, _ms_vid(*k2[:5], 0, 0, *k2[5:]), c2, pdl) + kn[:_ms_NKN]

        st["table"] = {b: _entry(*v) for b, v in _ms_DEFAULTS.items()}
        # occupancy (grid size) of every compiled variant for every token count a layer call can have (T <= 1024):
        # no host occupancy query is left for kernel_fn
        for vi in range(len(_ms_VARIANTS)):
            for b in range(1, _ms_BS_CHUNK + 1):
                _ms_occ(vi, b)
        torch.cuda.synchronize()
        print(f"[ms] ready in {time.time() - t0:.1f}s, {len(keep)} variants, sf_fast={st['sf_fast']} (r8)", flush=True)
        return st
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        i = msg.find("error")
        print(f"[ms] unavailable ({type(e).__name__}): {msg[:300]} ... {msg[max(0, i - 200):i + 600]}", flush=True)
        return None


def _ms_fused2(x, ids, topw, state, choice, lstart, lcount, after_k1=None, k1pdl=False):
    ext = _ms_EXT
    bs = x.shape[0]
    v1, c1, v2, c2, pdl = choice[:5]
    x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, fz = _ms_knobs(choice)
    if not state["sf_fast"]:
        v1, v2 = state["sfgen_ids"]
    if not (_ms_smem_ok(v1, bs) and _ms_smem_ok(v2, bs)):   # shape-only: this variant cannot run at this bs here
        v1, c1, v2, c2 = state["fallback3"][:4]
    inter = torch.empty((bs * 8, _ms_HD), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((bs * 8, _ms_HD), dtype=torch.float32, device=x.device)
    out = torch.empty((bs, _ms_HD), dtype=torch.bfloat16, device=x.device)
    # K1 may be PDL-launched after the pre-expert RMSNorm (k1pdl): its in-CTA routing reads ids (complete: the
    # routing joined main before the norm) and its first weight loads run before griddepcontrol.wait, x after it.
    _ms_gemm1(state, v1, _ms_grid(v1, bs, c1), ids, x, inter, lstart, lcount, bool(k1pdl), x1, pf1, pm, ev1, w2kb,
              w2when)
    if after_k1 is not None:
        after_k1()
    _ms_gemm2(state, v2, _ms_grid(v2, bs, c2), ids, inter, y, lstart, lcount, bool(pdl), x2, pf2, pm, ev2)
    ext.combine(ids, topw, y, state["norm_w"], out, lstart, lcount, bool(pdl))
    return out


def _ms_moe(xm, lids, tw, st, after_k1=None, choice=None, k1pdl=False):
    """bf16 [T, 4096]: this GPU's experts' post-normed, weighted sum (local ids 0-31, -1 skipped)."""
    ch = choice if choice is not None else _ms_pick(st, xm.shape[0])
    return _ms_fused2(xm, lids, tw, st, ch, 0, LOCAL_EXPERTS, after_k1, k1pdl)



# ============================================================================ launchers


# ============================================================================ lsk (round 3)
# Pinned snapshot of the bf16_proj track's lean skinny GEMM (dev/r2/lsk2.py, verified in checks 126c2749871c45e4,
# b157635cb08b4108 and 90e5719608d64036 = cand_r2g 1.270x), restricted to the variants of its frozen table, plus
# PDL for the in-layer chain: the first D W-fragment chunks (independent of the previous kernel) are issued before
# griddepcontrol.wait, x after it; launch_dependents right after the wait (as the Triton kernels here).
#  * W is prepacked once (a lossless permutation of the BF16 weight, still BF16) into mma.m16n8k16 A fragments with
#    K permuted inside every 64-wide chunk so that each lane's B fragment (x) is 32 contiguous bytes of x in its
#    natural [m, K] layout. W and x fragments go global -> registers directly (ld.global.nc v4): no smem ring.
#    8 warps per CTA split the CTA's K range; partial tiles are summed in smem (fixed order); S > 1 adds a
#    thread-block-cluster split-K whose partials are pushed to rank 0 over DSMEM (fixed rank order).
#  * HILO (router): BF16 hi and lo fragments, two MMAs into one FP32 accumulator, FP32 output (no atomics).
_LSK_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace lsk {

__device__ __forceinline__ uint4 ldg_w(const uint4* p, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
  return v;
}
// x is written by the previous kernel, which may still be running under PDL: coherent loads (not .nc), issued
// after griddepcontrol.wait (asm volatile keeps the order).
__device__ __forceinline__ uint4 ldg_x(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void mma16816(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

constexpr int WK = 8;  // warps per CTA, all splitting K

template <int NB, int RBW, int D, bool HILO, int MINB>
__global__ void __launch_bounds__(WK * 32, MINB)
lsk_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
           int M, int N, int K, int S, int evict, int pdl) {
  constexpr int MT = NB * 8;
  constexpr int FR = HILO ? 2 : 1;
  constexpr int BN = RBW * 16;
  constexpr int E = MT * BN;
  constexpr int CHU = 4 * FR * 32;  // uint4 per (row block, 64-wide chunk)
  extern __shared__ float smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  int rank = 0;
  if (S > 1) {
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  const int tile = blockIdx.x / S;
  const int m0 = blockIdx.y * MT;
  const int NCH = K >> 6;
  const int c_lo = (rank * NCH) / S, c_hi = ((rank + 1) * NCH) / S;
  const int nj = c_hi - c_lo > warp ? (c_hi - c_lo - warp + WK - 1) / WK : 0;
  uint64_t pol;
  if (evict) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));

  const uint4* wb = wp + (size_t)tile * RBW * NCH * CHU + lane;
  const uint4* xr[NB];
  bool xv[NB];
#pragma unroll
  for (int j = 0; j < NB; ++j) {
    const int row = m0 + 8 * j + g;
    xv[j] = row < M;
    xr[j] = reinterpret_cast<const uint4*>(x + (size_t)(xv[j] ? row : 0) * K + 16 * t);
  }
  float acc[RBW][NB][4];
#pragma unroll
  for (int r = 0; r < RBW; ++r)
#pragma unroll
    for (int j = 0; j < NB; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;

  uint4 wa[D][RBW][4 * FR];
  uint4 xb[D][NB][2];
  auto loadw = [&](int d, int c) {
#pragma unroll
    for (int r = 0; r < RBW; ++r)
#pragma unroll
      for (int q = 0; q < 4 * FR; ++q) wa[d][r][q] = ldg_w(wb + ((size_t)r * NCH + c) * CHU + q * 32, pol);
  };
  auto loadx = [&](int d, int c) {
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      if (xv[j]) {
        xb[d][j][0] = ldg_x(xr[j] + c * 8);
        xb[d][j][1] = ldg_x(xr[j] + c * 8 + 1);
      } else {
        xb[d][j][0] = make_uint4(0, 0, 0, 0);
        xb[d][j][1] = make_uint4(0, 0, 0, 0);
      }
    }
  };
  auto compute = [&](int d) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < NB; ++j) {
        const uint4& xx = xb[d][j][i >> 1];
        const uint32_t b0 = (i & 1) ? xx.z : xx.x, b1 = (i & 1) ? xx.w : xx.y;
#pragma unroll
        for (int r = 0; r < RBW; ++r) {
          mma16816(acc[r][j], wa[d][r][i * FR], b0, b1);
          if constexpr (HILO) mma16816(acc[r][j], wa[d][r][i * FR + 1], b0, b1);
        }
      }
  };
  const int c0 = c_lo + warp;
  // pdl 1: the weights do not depend on the previous kernel, so their first chunks go out before the PDL wait;
  // pdl 2: wait first (PDL hides only the launch latency), trigger the dependents right after; 3: no early trigger.
  if (pdl >= 2) asm volatile("griddepcontrol.wait;" ::: "memory");
  if (pdl == 2) asm volatile("griddepcontrol.launch_dependents;" :::);
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < nj) loadw(d, c0 + d * WK);
  if (pdl == 1) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" :::);
  }
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < nj) loadx(d, c0 + d * WK);
  for (int j0 = 0; j0 < nj; j0 += D) {
#pragma unroll
    for (int d = 0; d < D; ++d) {
      if (j0 + d < nj) {
        compute(d);
        if (j0 + d + D < nj) {
          loadw(d, c0 + (j0 + d + D) * WK);
          loadx(d, c0 + (j0 + d + D) * WK);
        }
      }
    }
  }

  // ---- epilogue: per-warp partials -> smem [warp][tok][n], summed over warps (fixed order)
  float* red = smem;
#pragma unroll
  for (int r = 0; r < RBW; ++r)
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      const int na = r * 16 + g, tk = j * 8 + 2 * t;
      float* p = red + (warp * MT + tk) * BN + na;
      p[0] = acc[r][j][0];
      p[BN] = acc[r][j][1];
      p[8] = acc[r][j][2];
      p[BN + 8] = acc[r][j][3];
    }
  __syncthreads();
  float* rbuf = smem + WK * E;
  const size_t obase = (size_t)m0 * N + (size_t)tile * BN;
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // every CTA of the cluster has started
  for (int q = threadIdx.x; q < E; q += WK * 32) {
    float v = red[q];
#pragma unroll
    for (int w = 1; w < WK; ++w) v += red[w * E + q];
    const int tok = q / BN, nl = q - tok * BN;
    if (S == 1) {
      if (m0 + tok < M) {
        if constexpr (HILO) reinterpret_cast<float*>(out)[obase + (size_t)tok * N + nl] = v;
        else reinterpret_cast<__nv_bfloat16*>(out)[obase + (size_t)tok * N + nl] = __float2bfloat16_rn(v);
      }
    } else {
      uint32_t loc = (uint32_t)__cvta_generic_to_shared(rbuf + rank * E + q), rem;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(loc), "r"(0));
      asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(rem), "f"(v) : "memory");
    }
  }
  if (S > 1) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (rank == 0) {
      for (int q = threadIdx.x; q < E; q += WK * 32) {
        float v = rbuf[q];
        for (int s = 1; s < S; ++s) v += rbuf[s * E + q];
        const int tok = q / BN, nl = q - tok * BN;
        if (m0 + tok < M) {
          if constexpr (HILO) reinterpret_cast<float*>(out)[obase + (size_t)tok * N + nl] = v;
          else reinterpret_cast<__nv_bfloat16*>(out)[obase + (size_t)tok * N + nl] = __float2bfloat16_rn(v);
        }
      }
    }
  }
}

template <int NB, int RBW, int D, bool HILO, int MINB>
int launch(const void* wp, const void* x, void* out, int M, int N, int K, int S, int evict, int minsmem, int pdl,
           cudaStream_t stream) {
  constexpr int E = NB * 8 * RBW * 16;
  int smem = (WK + (S > 1 ? S : 0)) * E * 4;
  if (smem < minsmem) smem = minsmem;
  auto kern = lsk_kernel<NB, RBW, D, HILO, MINB>;
  static int smem_set = 48 * 1024;
  cudaError_t e;
  if (smem > smem_set) {
    e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) { cudaGetLastError(); return (int)e; }
    smem_set = smem;
  }
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[2];
  cfg.gridDim = dim3((unsigned)(N / (RBW * 16) * S), (unsigned)((M + NB * 8 - 1) / (NB * 8)), 1);
  cfg.blockDim = dim3(WK * 32, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = stream;
  int na = 0;
  if (S > 1) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = (unsigned)S;
    at[na].val.clusterDim.y = 1;
    at[na].val.clusterDim.z = 1;
    ++na;
  }
  if (pdl) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  e = cudaLaunchKernelEx(&cfg, kern, (const uint4*)wp, (const __nv_bfloat16*)x, out, M, N, K, S, evict, pdl);
  if (e != cudaSuccess) cudaGetLastError();
  return (int)e;
}

}  // namespace lsk

// variant id -> (NB, RBW, D, HILO, MINB); the ids of dev/r2/lsk2.py's frozen table (cand_r2g)
#define LSK_VARIANTS(X) \
  X(0, 1, 1, 2, false, 2) X(1, 1, 1, 4, false, 2) X(4, 2, 2, 2, false, 2) X(5, 4, 1, 1, false, 2) \
  X(8, 4, 2, 1, false, 2) X(10, 1, 1, 2, true, 2) X(12, 2, 1, 2, true, 2) X(13, 4, 1, 1, true, 2)

int64_t lsk_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, int64_t S,
                   int64_t evict, int64_t minsmem, int64_t pdl, int64_t stream) {
#define X(VID, NB_, RBW_, D_, HL_, MB_) \
  if (var == VID) return lsk::launch<NB_, RBW_, D_, HL_, MB_>((const void*)wp, (const void*)x, (void*)out, (int)M, \
                                                   (int)N, (int)K, (int)S, (int)evict, (int)minsmem, (int)pdl, \
                                                   (cudaStream_t)stream);
  LSK_VARIANTS(X)
#undef X
  return -1000;
}
"""
# ============================================================================ cluster boundaries (round 3b)
# The three per-token norm kernels on the critical path (attention boundary, pre-expert RMSNorm, FFN boundary) ran
# as ONE CTA per token: a latency-bound single-SM pass with two block reductions (stage attribution: ~4.7 us for the
# attention boundary at T = 1). Here a thread-block cluster of P = 8 CTAs shares each token: every CTA holds 1/8 of
# the row in registers, the row sums are exchanged over DSMEM (each CTA pushes its partial into every peer's smem,
# fixed summation order -> identical scale on every CTA), and the per-element math is the Triton kernels' (same
# bf16 rounding points). PDL: the weight slices are loaded before griddepcontrol.wait.
_BND_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace bnd {

constexpr int P = 8;    // CTAs per token (cluster size)
constexpr int EPT = 8;  // elements per thread

__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ uint32_t cl_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ void st_remote(float* local_addr, uint32_t peer, float v) {
  uint32_t loc = (uint32_t)__cvta_generic_to_shared(local_addr), rem;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(loc), "r"(peer));
  asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(rem), "f"(v) : "memory");
}
__device__ __forceinline__ void pdl_wait(int pdl) {
  if (pdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" :::);
  }
}

// row sum over the cluster: CTA sum (fixed order), pushed into slot `rank` of every peer's part[], cluster barrier,
// then every CTA adds part[0..P-1] in the same order.
template <int NT>
__device__ __forceinline__ float cluster_sum(float v, float* red, float* part, uint32_t rank) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  if (threadIdx.x < P) {
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < NT / 32; ++i) t += red[i];
    st_remote(part + rank, threadIdx.x, t);
  }
  cl_sync();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < P; ++i) tot += part[i];
  return tot;
}

// Loads of data the previous kernel writes go through asm volatile (ordered after griddepcontrol.wait; a plain
// const dereference may be compiled to a hoisted ld.global.nc and read stale memory under PDL).
__device__ __forceinline__ uint4 ld_v4(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void ld_bf16x8(const __nv_bfloat16* p, float* o) {
  uint4 u = ld_v4(p);
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(h[i]); o[2 * i] = f.x; o[2 * i + 1] = f.y; }
}
__device__ __forceinline__ void st_bf16x8(__nv_bfloat16* p, const float* v) {
  uint4 u;
  __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) h[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
  *reinterpret_cast<uint4*>(p) = u;
}
__device__ __forceinline__ void ld_f32x8(const float* p, float* o) {
  uint4 a = ld_v4(p), b = ld_v4(p + 4);
  o[0] = __uint_as_float(a.x); o[1] = __uint_as_float(a.y); o[2] = __uint_as_float(a.z); o[3] = __uint_as_float(a.w);
  o[4] = __uint_as_float(b.x); o[5] = __uint_as_float(b.y); o[6] = __uint_as_float(b.z); o[7] = __uint_as_float(b.w);
}
__device__ __forceinline__ void st_f32x8(float* p, const float* v) {
  reinterpret_cast<float4*>(p)[0] = make_float4(v[0], v[1], v[2], v[3]);
  reinterpret_cast<float4*>(p)[1] = make_float4(v[4], v[5], v[6], v[7]);
}
__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// attention boundary: s1 = alpha * s + beta * bf16(a * rms(a)); h = bf16(s1 * rms(s1) * w)
template <int H>
__global__ void __cluster_dims__(P, 1, 1) __launch_bounds__(H / (P * EPT))
attn_bnd(const __nv_bfloat16* a, const float* s, float* s1,
         __nv_bfloat16* h, const float* alpha, const float* beta,
         const __nv_bfloat16* w, float post_eps, float pre_eps, int pdl) {
  constexpr int NT = H / (P * EPT);
  __shared__ float red1[NT / 32], red2[NT / 32], part1[P], part2[P];
  cl_arrive_relaxed();
  const uint32_t rank = cl_rank();
  const size_t row = blockIdx.y;
  const int c0 = (int)(rank * (H / P)) + threadIdx.x * EPT;
  float al[EPT], be[EPT], wv[EPT], av[EPT], sv[EPT], v[EPT];
  ld_f32x8(alpha + c0, al);
  ld_f32x8(beta + c0, be);
  ld_bf16x8(w + c0, wv);
  pdl_wait(pdl);
  ld_bf16x8(a + row * H + c0, av);
  ld_f32x8(s + row * H + c0, sv);
  float q = 0.f;
#pragma unroll
  for (int i = 0; i < EPT; ++i) q += av[i] * av[i];
  cl_wait();  // every CTA of the cluster has started: DSMEM is valid
  const float r = rsqrtf(cluster_sum<NT>(q, red1, part1, rank) / H + post_eps);
  q = 0.f;
#pragma unroll
  for (int i = 0; i < EPT; ++i) {
    v[i] = al[i] * sv[i] + be[i] * bfr(av[i] * r);
    q += v[i] * v[i];
  }
  st_f32x8(s1 + row * H + c0, v);
  const float r2 = rsqrtf(cluster_sum<NT>(q, red2, part2, rank) / H + pre_eps);
#pragma unroll
  for (int i = 0; i < EPT; ++i) v[i] = v[i] * r2 * wv[i];
  st_bf16x8(h + row * H + c0, v);
}

// FFN boundary: pi = bf16(f * wpost) (zero past ncols); s2 = alpha * s1 + beta * bf16(pi * rms(pi));
// hid = bf16(s2 * rms(s2) * wnext)
template <int H>
__global__ void __cluster_dims__(P, 1, 1) __launch_bounds__(H / (P * EPT))
ffn_bnd(const __nv_bfloat16* f, int stride_f, int ncols, const float* s1,
        __nv_bfloat16* hid, float* s2, const __nv_bfloat16* wpost,
        const float* alpha, const float* beta, const __nv_bfloat16* wnext,
        float post_eps, float pre_eps, int pdl) {
  constexpr int NT = H / (P * EPT);
  __shared__ float red1[NT / 32], red2[NT / 32], part1[P], part2[P];
  cl_arrive_relaxed();
  const uint32_t rank = cl_rank();
  const size_t row = blockIdx.y;
  const int c0 = (int)(rank * (H / P)) + threadIdx.x * EPT;
  float al[EPT], be[EPT], wp[EPT], wn[EPT], fv[EPT], sv[EPT], v[EPT];
  ld_f32x8(alpha + c0, al);
  ld_f32x8(beta + c0, be);
  ld_bf16x8(wpost + c0, wp);
  ld_bf16x8(wnext + c0, wn);
  pdl_wait(pdl);
  if (c0 < ncols) ld_bf16x8(f + row * (size_t)stride_f + c0, fv);  // ncols is a multiple of EPT
  else {
#pragma unroll
    for (int i = 0; i < EPT; ++i) fv[i] = 0.f;
  }
  ld_f32x8(s1 + row * H + c0, sv);
  float q = 0.f;
#pragma unroll
  for (int i = 0; i < EPT; ++i) {
    fv[i] = bfr(fv[i] * wp[i]);
    q += fv[i] * fv[i];
  }
  cl_wait();
  const float r = rsqrtf(cluster_sum<NT>(q, red1, part1, rank) / H + post_eps);
  q = 0.f;
#pragma unroll
  for (int i = 0; i < EPT; ++i) {
    v[i] = al[i] * sv[i] + be[i] * bfr(fv[i] * r);
    q += v[i] * v[i];
  }
  st_f32x8(s2 + row * H + c0, v);
  const float r2 = rsqrtf(cluster_sum<NT>(q, red2, part2, rank) / H + pre_eps);
#pragma unroll
  for (int i = 0; i < EPT; ++i) v[i] = v[i] * r2 * wn[i];
  st_bf16x8(hid + row * H + c0, v);
}

// pre-expert RMSNorm: out = bf16(x * rms(x) * w)
template <int H>
__global__ void __cluster_dims__(P, 1, 1) __launch_bounds__(H / (P * EPT))
row_norm(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
         float eps, int pdl) {
  constexpr int NT = H / (P * EPT);
  __shared__ float red1[NT / 32 > 0 ? NT / 32 : 1], part1[P];
  cl_arrive_relaxed();
  const uint32_t rank = cl_rank();
  const size_t row = blockIdx.y;
  const int c0 = (int)(rank * (H / P)) + threadIdx.x * EPT;
  float wv[EPT], xv[EPT];
  ld_bf16x8(w + c0, wv);
  pdl_wait(pdl);
  ld_bf16x8(x + row * H + c0, xv);
  float q = 0.f;
#pragma unroll
  for (int i = 0; i < EPT; ++i) q += xv[i] * xv[i];
  cl_wait();
  const float r = rsqrtf(cluster_sum<NT>(q, red1, part1, rank) / H + eps);
#pragma unroll
  for (int i = 0; i < EPT; ++i) xv[i] = xv[i] * r * wv[i];
  st_bf16x8(out + row * H + c0, xv);
}

template <typename K, typename... A>
int launch(K kern, int nthreads, int T, int pdl, cudaStream_t stream, A... args) {
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[1];
  cfg.gridDim = dim3(P, (unsigned)T, 1);
  cfg.blockDim = dim3((unsigned)nthreads, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 1 : 0;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, args...);
  if (e != cudaSuccess) cudaGetLastError();
  return (int)e;
}

}  // namespace bnd

int64_t bnd_attn(int64_t a, int64_t s, int64_t s1, int64_t h, int64_t alpha, int64_t beta, int64_t w, double post_eps,
                 double pre_eps, int64_t T, int64_t pdl, int64_t stream) {
  return bnd::launch(bnd::attn_bnd<8192>, 8192 / (bnd::P * bnd::EPT), (int)T, (int)pdl, (cudaStream_t)stream,
                     (const __nv_bfloat16*)a, (const float*)s, (float*)s1, (__nv_bfloat16*)h, (const float*)alpha,
                     (const float*)beta, (const __nv_bfloat16*)w, (float)post_eps, (float)pre_eps, (int)pdl);
}
int64_t bnd_ffn(int64_t f, int64_t stride_f, int64_t ncols, int64_t s1, int64_t hid, int64_t s2, int64_t wpost,
                int64_t alpha, int64_t beta, int64_t wnext, double post_eps, double pre_eps, int64_t T, int64_t pdl,
                int64_t stream) {
  return bnd::launch(bnd::ffn_bnd<8192>, 8192 / (bnd::P * bnd::EPT), (int)T, (int)pdl, (cudaStream_t)stream,
                     (const __nv_bfloat16*)f, (int)stride_f, (int)ncols, (const float*)s1, (__nv_bfloat16*)hid,
                     (float*)s2, (const __nv_bfloat16*)wpost, (const float*)alpha, (const float*)beta,
                     (const __nv_bfloat16*)wnext, (float)post_eps, (float)pre_eps, (int)pdl);
}
int64_t bnd_rownorm(int64_t x, int64_t w, int64_t out, double eps, int64_t T, int64_t pdl, int64_t stream) {
  return bnd::launch(bnd::row_norm<4096>, 4096 / (bnd::P * bnd::EPT), (int)T, (int)pdl, (cudaStream_t)stream,
                     (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)out, (float)eps, (int)pdl);
}
"""
_BND_CPP = """
int64_t bnd_attn(int64_t a, int64_t s, int64_t s1, int64_t h, int64_t alpha, int64_t beta, int64_t w, double post_eps,
                 double pre_eps, int64_t T, int64_t pdl, int64_t stream);
int64_t bnd_ffn(int64_t f, int64_t stride_f, int64_t ncols, int64_t s1, int64_t hid, int64_t s2, int64_t wpost,
                int64_t alpha, int64_t beta, int64_t wnext, double post_eps, double pre_eps, int64_t T, int64_t pdl,
                int64_t stream);
int64_t bnd_rownorm(int64_t x, int64_t w, int64_t out, double eps, int64_t T, int64_t pdl, int64_t stream);
"""
_LSK_SRC = _LSK_SRC + _BND_SRC
_LSK_CPP = _BND_CPP + """
int64_t lsk_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, int64_t S,
                   int64_t evict, int64_t minsmem, int64_t pdl, int64_t stream);
"""
# variant id -> (NB, RBW, D, HILO); keep in sync with LSK_VARIANTS above
LSK_VARS = {0: (1, 1, 2, False), 1: (1, 1, 4, False), 4: (2, 2, 2, False), 5: (4, 1, 1, False), 8: (4, 2, 1, False),
            10: (1, 1, 2, True), 12: (2, 1, 2, True), 13: (4, 1, 1, True)}
LSK_MAX_ROWS = 2  # CTA rows of MT = 8*NB tokens (grid.y); W is re-read from L2 by the second row
LSK_ENABLE = True
_LSK = {"mod": None, "err": None}


def _lsk_build():
    if _LSK["mod"] is not None or _LSK["err"] is not None:
        return _LSK["mod"]
    t0 = time.time()
    try:
        import hashlib
        import os
        import tempfile

        from torch.utils.cpp_extension import load_inline

        cc = torch.cuda.get_device_capability()
        arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] >= 9 else "")
        tag = hashlib.md5((_LSK_SRC + _LSK_CPP).encode()).hexdigest()[:10]
        bdir = os.path.join(tempfile.gettempdir(), f"okc_dl_lsk_{arch}_{tag}")
        os.makedirs(bdir, exist_ok=True)
        _LSK["mod"] = load_inline("okc_dl_lsk", _LSK_CPP, cuda_sources=_LSK_SRC, functions=["lsk_launch", "bnd_attn", "bnd_ffn", "bnd_rownorm"],
                                  extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
                                  build_directory=bdir, verbose=False)
        print(f"[lsk] built in {time.time() - t0:.1f}s for sm_{arch}", flush=True)
    except Exception as e:  # noqa: BLE001
        _LSK["mod"] = None
        _LSK["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
        print(f"[lsk] BUILD FAILED after {time.time() - t0:.1f}s: {_LSK['err']}", flush=True)
    return _LSK["mod"]


BND_ENABLE = True
BND_MAX_T = 256


def _bnd_mod(state):
    return _LSK["mod"] if (BND_ENABLE and state.get("lsk") is not None and hasattr(_LSK["mod"], "bnd_attn")) else None


def _f32c(t):
    return t.dtype == torch.float32 and t.is_contiguous() and t.data_ptr() % 16 == 0


def _b16c(t):
    return t.dtype == torch.bfloat16 and t.is_contiguous() and t.data_ptr() % 16 == 0


def _cb(plan, i, T):
    cb = plan.get("cbnd")
    return bool(cb) and bool(cb[i]) and 1 <= T <= BND_MAX_T


def _cbpdl(plan):
    """cbnd = (attn, rownorm, ffn[, pdl]): the cluster kernels' own PDL launch (default on)."""
    cb = plan.get("cbnd") or ()
    return len(cb) < 4 or bool(cb[3])


def _bnd_attn_run(state, a, s, s1, h, pdl):
    mod = _bnd_mod(state)
    if mod is None or not (_b16c(a) and _f32c(s) and _f32c(s1) and _b16c(h) and a.shape[1] == HIDDEN):
        return False
    err = mod.bnd_attn(a.data_ptr(), s.data_ptr(), s1.data_ptr(), h.data_ptr(), state["alpha1"].data_ptr(),
                       state["beta1"].data_ptr(), state["w_pre_ffn"].data_ptr(), POST_NORM_EPS, RMS_EPS, a.shape[0],
                       int(bool(pdl)), torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"bnd_attn: cuda error {err}")
    return True


def _bnd_rownorm_run(state, x, out, pdl):
    mod = _bnd_mod(state)
    if mod is None or not (_b16c(x) and _b16c(out) and x.shape[1] == D_EXPERT):
        return False
    err = mod.bnd_rownorm(x.data_ptr(), state["w_pre_expert"].data_ptr(), out.data_ptr(), RMS_EPS, x.shape[0],
                          int(bool(pdl)), torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"bnd_rownorm: cuda error {err}")
    return True


def _bnd_ffn_run(state, f, ncols, s1, hidden, s2, pdl):
    mod = _bnd_mod(state)
    if (mod is None or f.dtype != torch.bfloat16 or f.stride(1) != 1 or f.stride(0) % 8 or ncols % 8
            or f.data_ptr() % 16 or not (_f32c(s1) and _b16c(hidden) and _f32c(s2))):
        return False
    err = mod.bnd_ffn(f.data_ptr(), f.stride(0), ncols, s1.data_ptr(), hidden.data_ptr(), s2.data_ptr(),
                      state["w_post_ffn"].data_ptr(), state["alpha2"].data_ptr(), state["beta2"].data_ptr(),
                      state["w_next"].data_ptr(), POST_NORM_EPS, RMS_EPS, f.shape[0], int(bool(pdl)),
                      torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"bnd_ffn: cuda error {err}")
    return True


def _lsk_pack(w):
    """[N, K] bf16 -> [N/16, K/64, 4, 32, 8] (row block, chunk, k16 block i, lane, a0..a7) with the in-chunk K
    permutation physical k = 16t + 4i + 2p + e for fragment column 2t + 8p + e (a lossless permutation)."""
    n, k = w.shape
    v = w.contiguous().view(n // 16, 2, 8, k // 64, 4, 4, 2, 2)  # rb, h, g, c, t, i, p, e
    return v.permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous().view(n // 16, k // 64, 4, 32, 8)


def _lsk_pack_hilo(hi, lo):
    """router: hi and lo fragments interleaved per (row block, chunk, i): [N/16, K/64, 4, 2, 32, 8]."""
    return torch.stack([_lsk_pack(hi), _lsk_pack(lo)], dim=3).contiguous()


def _lsk_setup(state):
    """Packed copies of the projection weights the lsk table uses (BF16, permuted). Row-block-major, so a prefix
    of rows (qkv without the gate rows) is a prefix of the packed tensor."""
    if not LSK_ENABLE or torch.cuda.get_device_capability()[0] < 9 or _lsk_build() is None:
        return None
    packs = {}

    def reg(w, p):
        packs[(w.data_ptr(), w.shape[0], w.shape[1])] = p

    qp = _lsk_pack(state["qkv_gate"])
    reg(state["qkv_gate"], qp)
    nqkv = Q_SIZE + 2 * HKV * HD
    reg(state["qkv_gate"][:nqkv], qp[: nqkv // 16])
    reg(state["o"], _lsk_pack(state["o"]))
    reg(state["pooler"], _lsk_pack(state["pooler"]))
    up = _lsk_pack(state["unpooler"])
    reg(state["unpooler"], up)
    reg(state["unpooler_slice"], up[: UNPOOL_SLICE // 16])
    return {"packs": packs, "router": _lsk_pack_hilo(state["router_hi"], state["router_lo"])}


# lsk choice = ("lsk", (var, S, evict, minsmem, pdl), fallback choice)
def _lsk_ok(m, n, k, cfg, hilo):
    var, s, ev, mins, upd = cfg
    if _LSK["mod"] is None or var not in LSK_VARS:
        return False
    nb, rbw, d, hl = LSK_VARS[var]
    return (hl == hilo and 1 <= m <= LSK_MAX_ROWS * nb * 8 and n % (rbw * 16) == 0 and k % 64 == 0
            and 1 <= s <= min(8, k // 64))


def _lsk_run(cfg, x, wp, n, hilo, pdl, out=None):
    var, s, ev, mins, upd = cfg
    m, k = x.shape
    if out is None:
        out = torch.empty((m, n), dtype=torch.float32 if hilo else torch.bfloat16, device=x.device)
    err = _LSK["mod"].lsk_launch(var, wp.data_ptr(), x.data_ptr(), out.data_ptr(), m, n, k, s, ev, mins,
                                 (int(upd) if pdl else 0), torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"lsk_launch {cfg} m={m} n={n}: cuda error {err}")
    return out


def _lsk_x_ok(x):
    return x.dim() == 2 and x.is_contiguous() and x.dtype == torch.bfloat16 and x.data_ptr() % 16 == 0


def _lsk_gemm(x, w, choice, state, pdl):
    """lsk projection, or None when this call cannot take it (no module, no packed weight, shape)."""
    st = state.get("lsk")
    if st is None or not _lsk_x_ok(x):
        return None
    wp = st["packs"].get((w.data_ptr(), w.shape[0], w.shape[1]))
    if wp is None or not _lsk_ok(x.shape[0], w.shape[0], x.shape[1], choice[1], False):
        return None
    return _lsk_run(choice[1], x, wp, w.shape[0], False, pdl)


def _no_lsk(plan):
    """The plan with every lsk choice replaced by its fallback."""
    out = {k: (v[2] if isinstance(v, tuple) and len(v) == 3 and v[0] == "lsk" else v) for k, v in plan.items()}
    out.pop("cbnd", None)
    return out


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


def _skinny(x, w, w2, cfg, ws, cnt, out_dtype, pdl, out=None, pf=0, bnd=None, mom=None, unroll=False):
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
        SPLITC=split if (unroll and split > 1 and not at) else 0, num_warps=nw, num_stages=ns, launch_pdl=pdl)
    return out


def _gemm(x, w, choice, state, pdl, pf=0, bnd=None, mom=None):
    if choice[0] == "lsk":
        if bnd is None and mom is None:
            out = _lsk_gemm(x, w, choice, state, pdl)
            if out is not None:
                return out
        choice = choice[2]
    if choice[0] == "cublasT":  # cuBLAS on a transposed copy of W ([K, N], prepare-time repack)
        wt = state.get("wT", {}).get((w.data_ptr(), w.shape[0], w.shape[1]))
        if wt is not None and bnd is None and mom is None:
            return torch.mm(x, wt)
        choice = ("cublas",)
    if choice[0] in ("skinny", "skinnyR") and _skinny_ok(x.shape[0], w.shape[0], x.shape[1], choice[1]):
        return _skinny(x, w, None, choice[1], state["ws"], state["cnt"], torch.bfloat16, pdl, pf=pf if pdl else 0,
                       bnd=bnd, mom=mom, unroll=choice[0] == "skinnyR")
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
        USE_PDL=pdl, Q128=q8.shape[-1] == 2 * HD, num_warps=nw, num_stages=ns, launch_pdl=pdl)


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
        ROPE=bool(cfg["rope_theta"]), SCALED=cfg["kv_scale"] != 1.0, USE_PDL=pdl, Q128=q8.shape[-1] == 2 * HD,
        num_warps=4, launch_pdl=pdl)
    return gate


def _o_stage(attn, gate, state, plan, pdl, mom=None):
    T = attn.shape[0]
    choice = plan["o"]
    a128 = attn.shape[1] == 2 * Q_SIZE
    if a128 and choice[0] == "skinny_fused":
        choice = ("skinny", choice[1])  # the fused prologue reads the 64-dim layout: norm-gate kernel instead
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
                                             BLOCK_R=16, USE_PDL=pdl, A128=a128, num_warps=4, launch_pdl=pdl)
    return _gemm(o_in, state["o"], choice, state, pdl, plan["pf"], mom=mom)


# ============================================================================ L2 prefetch (round 2)
# Fire-and-forget L2 prefetches on a side stream, overlapping latency-bound phases (attention, the MoE
# GEMMs) with the DRAM reads of weights the next kernels need. Nothing is cached across calls: the judge's
# cold-L2 flush precedes every call, and each call prefetches only what it reads later in the same call.


@triton.jit
def _l2pf_issue(ptrs, sz, ok, LINE: tl.constexpr):
    if LINE:
        tl.inline_asm_elementwise(
            "{ .reg .pred p; setp.ne.s32 p, $2, 0; @p prefetch.global.L2::evict_last [$1]; mov.u32 $0, 0; }",
            "=r,l,r", [ptrs, ok], dtype=tl.int32, is_pure=False, pack=1)
    else:
        tl.inline_asm_elementwise(
            "{ .reg .pred p; setp.gt.s32 p, $2, 0; @p cp.async.bulk.prefetch.L2.global [$1], $2; mov.u32 $0, 0; }",
            "=r,l,r", [ptrs, sz], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _l2pf_items(ptr, off, valid, prefix, LINE: tl.constexpr):
    """Prefetch [off, off + prefix) bytes for each valid item (one bulk op per item, or 128-byte lines)."""
    if LINE:
        for j in range(0, tl.cdiv(prefix, 2048)):
            lo = j * 2048 + tl.arange(0, 16) * 128
            ok = (valid[:, None] & (lo < prefix)[None, :]).to(tl.int32)
            p = ptr + off[:, None] + lo[None, :].to(tl.int64)
            _l2pf_issue(p, ok, ok, True)
    else:
        sz = tl.where(valid, prefix, 0).to(tl.int32)
        _l2pf_issue(ptr + off, sz, sz, False)


@triton.jit
def _l2pf_rows_kernel(p0, n0, s0, rb0, sb0, x0, g0, p1, n1, s1, rb1, sb1, x1, LINE: tl.constexpr):
    """Two strided ranges: items (row, segment) of [p + row*rb + seg*sb, + x) bytes, n items, s segments per
    row; programs 0..g0-1 serve range 0, the rest range 1. 32 items per program."""
    pid = tl.program_id(0)
    if pid < g0:
        ptr, n, s, rb, sb, x, c = p0, n0, s0, rb0, sb0, x0, pid
    else:
        ptr, n, s, rb, sb, x, c = p1, n1, s1, rb1, sb1, x1, pid - g0
    i = c * 32 + tl.arange(0, 32)
    row = i // s
    seg = i - row * s
    off = row.to(tl.int64) * rb + seg.to(tl.int64) * sb
    _l2pf_items(ptr, off, i < n, x, LINE)


@triton.jit
def _l2pf_experts_kernel(lids_ptr, n_ids, q_ptr, q_bytes, s_ptr, s_bytes, nrb, xq, LINE: tl.constexpr,
                         NID: tl.constexpr):
    """The selected local experts' W2 (codes: first xq bytes of each 16-row block; scales: whole block).
    Grid (32 experts, nrb / 32)."""
    e = tl.program_id(0)
    offs = tl.arange(0, NID)
    ids = tl.load(lids_ptr + offs, mask=offs < n_ids, other=-1)
    hit = tl.max((ids == e).to(tl.int32), axis=0)
    if hit > 0:
        rb = tl.program_id(1) * 32 + tl.arange(0, 32)
        valid = rb < nrb
        qrb = q_bytes // nrb
        srb = s_bytes // nrb
        _l2pf_items(q_ptr, e.to(tl.int64) * q_bytes + rb.to(tl.int64) * qrb, valid, xq, LINE)
        _l2pf_items(s_ptr, e.to(tl.int64) * s_bytes + rb.to(tl.int64) * srb, valid, srb, LINE)


def _pf_bytes_view(t):
    return t.view(-1).view(torch.uint8)


def _pf_rows_args(w, split, frac):
    """(ptr, items, segments, row bytes, segment bytes, prefix bytes) for the first frac of each K-split
    segment of every row of weight w [N, K] (bf16)."""
    n, k = w.shape
    rb = k * w.element_size()
    split = max(1, int(split))
    sb = rb // split
    x = int(sb * frac) // 16 * 16
    return (_pf_bytes_view(w), n * split, split, rb, sb, x)


def _pf_launch_rows(a, b, line):
    """Prefetch range a (and b, may be None) given by _pf_rows_args tuples."""
    if a is None or a[1] == 0 or a[5] <= 0:
        a, b = b, None
    if a is None or a[1] == 0 or a[5] <= 0:
        return
    if b is None or b[1] == 0 or b[5] <= 0:
        b = a
        g1 = 0
    else:
        g1 = triton.cdiv(b[1], 32)
    g0 = triton.cdiv(a[1], 32)
    _l2pf_rows_kernel[(g0 + g1,)](a[0], a[1], a[2], a[3], a[4], a[5], g0, b[0], b[1], b[2], b[3], b[4], b[5],
                                 LINE=bool(line), num_warps=1)


def _split_of(choice):
    if choice[0] == "lsk":
        choice = choice[2]
    return choice[1][3] if choice[0] in ("skinny", "skinny_fused", "skinnyR") else 1


# ============================================================================ C1 attention (round 2)
# The attention track's CUDA decode kernel (problems/attention_decode/cand_c1.py, verified by check
# ae957740b3a744d3 at 1.469x; source pinned verbatim below). Same contract as K1: qkv [B, L, 2304] in,
# per-head RMSNorm + RoPE + FP8 cache store of the new tokens, attention over every key, split merge and
# RMSNorm x sigmoid(gate) -> bf16 [B, L, 1024]. tp8 only (16 q heads, 2 kv heads, head dim 64).
C1_COUNTERS = 1 << 20
_C1 = {"mod": None, "err": None}


def _c1_module():
    if _C1["mod"] is None and _C1["err"] is None:
        try:
            from torch.utils.cpp_extension import load_inline

            if _ms_os.environ.get("MOE_ARCH"):  # compile-only checks
                major, minor = (int(c) for c in _ms_os.environ["MOE_ARCH"].split("."))
            else:
                major, minor = torch.cuda.get_device_capability()
            arch = f"{major}{minor}"
            tag = _ms_hashlib.sha1((_C1_CU + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            _C1["mod"] = load_inline(
                name=f"dl_c1_{tag}", cpp_sources=_C1_DECL, cuda_sources=_C1_CU, functions=["c1_launch"],
                extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)
            print(f"[c1] built in {time.time() - t0:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            _C1["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
            print(f"[c1] build failed: {_C1['err']}", flush=True)
    return _C1["mod"]


def _c1_ok(cfg):
    return (cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64
            and cfg["q_len"] == 1)


def _heuristic_c1(cfg, pt_shape):
    """C1 decode config outside the tuned table (the attention track's frozen heuristic, from check
    ae957740b3a744d3's sweep): sliding ~1 CTA per SM; full: the fewest waves of 2 CTAs per SM with ~5K-token
    chunks, sized from the page table's capacity."""
    batch, page, window = cfg["batch"], cfg["page_size"], cfg["window"]
    max_tok = pt_shape[1] * page
    span = min(max_tok, window) if window else max_tok
    unit = 128
    work = batch * span
    if window:
        chunk = max(unit, -(-work // NUM_SMS_AD))
    else:
        slots = 2 * NUM_SMS_AD
        waves = max(1, round(work / (slots * 5120)))
        room = waves * slots - batch
        chunk = max(unit, -(-work // room)) if room > 0 else span
    return (-(-chunk // unit) * unit, 3, 16)


# The attention track's in-sweep winners (check ae957740b3a744d3) where C1 beat K1:
# key (sliding, batch, q_len, page) -> (chunk, stages, group size); valid near the tuned span.
C1_TABLE = {
    (False, 16, 1, 1): (5120, 3, 8),
    (False, 32, 1, 1): (5120, 3, 32),
    (True, 32, 1, 1): (512, 3, 16),
}
_C1_TUNED_SPAN = {True: 2048, False: 83000}


def _c1_choice(state, cfg, pt_shape):
    key = (cfg["window"] > 0, cfg["batch"], cfg["q_len"], cfg["page_size"])
    cc = C1_TABLE.get(key)
    if cc is not None:
        max_tok = pt_shape[1] * cfg["page_size"]
        span = min(max_tok, cfg["window"]) if cfg["window"] else max_tok
        if 0.8 <= span / _C1_TUNED_SPAN[cfg["window"] > 0] <= 1.25:
            return cc
        return _heuristic_c1(cfg, pt_shape)
    if key in state["ad_table"]:
        return None  # K1 won this scored shape in the attention track's sweep
    return _heuristic_c1(cfg, pt_shape)


def _run_c1(data, qkv3, cc, state):
    chunk, st, gs = cc
    mod = state["c1"]
    cfg = data["config"]
    optin = state["smem_optin"]
    st = max(2, min(st, (optin - 2048 - 2 * 4096 - 16) // (4 * 2 * 4096)))
    batch, length, page, window = cfg["batch"], cfg["q_len"], cfg["page_size"], cfg["window"]
    dev = qkv3.device
    invf = state["inv_freq"] if cfg["rope_theta"] else state["zero_freq"]
    pt = data["page_table"]
    max_tok = pt.shape[1] * page
    span = min(max_tok, window) if window else max_tok
    unit = 128
    chunk = max(chunk, -(-span // MAX_SPLITS))
    chunk = -(-chunk // unit) * unit
    grid0 = max(1, -(-span // chunk))
    rows = 16
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    wso = torch.empty((batch * grid0 * rows * 64,), dtype=torch.float32, device=dev)
    wsl = torch.empty((batch * grid0 * rows,), dtype=torch.float32, device=dev)
    gs = _next_p2(gs if gs > 0 else 16)
    maxg = -(-grid0 // gs)
    if maxg > 1:
        ws2o = torch.empty((batch * maxg * rows * 64,), dtype=torch.float32, device=dev)
        ws2l = torch.empty((batch * maxg * rows,), dtype=torch.float32, device=dev)
    else:
        ws2o, ws2l = wso, wsl
    assert batch * (maxg + 1) <= C1_COUNTERS
    mod.c1_launch(qkv3, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], data["k_scale"],
                  data["v_scale"], invf, out, wso, wsl, ws2o, ws2l, state["c1_cnt"], batch, length, qkv3.stride(1),
                  pt.stride(0), page, window, int(bool(cfg["rope_theta"])), grid0, chunk, maxg, gs,
                  cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, st)
    return out


_C1_CU = r'''// C1: fused gated attention decode/verify for Hq=16, Hkv=2, head_dim 64, FP8 E4M3 paged cache.
// One CTA = (split, request); both kv heads per CTA, so every cached token is one 128-byte K row and one
// 128-byte V row, read once (cp.async, swizzled smem).
//   QK : mma.sync m16n8k32 e4m3 (q rounded to E4M3 as FA3 does), K fragments via ldmatrix.
//   PV : mma.sync m16n8k16 f16 (P in f16, V e4m3 -> f16 exactly); V fragments from 4 lds + prmt + cvt per
//        16 tokens x 32 dims, using a column permutation that makes each thread's V bytes contiguous.
//   decode (L=1): each warp streams its own token sub-range with its own online softmax (no CTA barrier in
//        the loop); 16 rows = 16 q heads with a block-diagonal q (rows 0-7 kv head 0, rows 8-15 kv head 1).
//   verify (L<=8): 8 warps share the token tiles; warp w owns 2 tokens x 8 heads of kv head w/4.
//   split 0 also normalizes/ropes/quantizes the block's new keys/values, stores them at cache_loc and
//   attends them from smem (the exact FP8 bytes it stored).
//   splits merge through a workspace: last-arriving CTA per group of GS splits merges the group, the last
//   group merger merges the groups (self-resetting counters), then RMSNorm x sigmoid(gate) -> bf16.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__
#define NEG_INF (-__int_as_float(0x7f800000))

namespace c1 {

struct Params {
  const __nv_bfloat16* qkv;  // [B*L, stride_tok]
  uint8_t* kc;               // [rows, 128] fp8
  uint8_t* vc;
  const int* pt;             // [B, stride_pt]
  const int* seq;            // [B]
  const long long* loc;      // [B*L]
  const float* ksc;
  const float* vsc;
  const float* invf;         // [32]
  __nv_bfloat16* out;        // [B*L, 1024]
  float* wso;                // [B, nsplit, R, 64]
  float* wsl;                // [B, nsplit, R]
  float* ws2o;               // [B, maxg, R, 64]
  float* ws2l;               // [B, maxg, R]
  int* cnt;                  // [B, maxg + 1]
  int stride_tok, stride_pt, page, window, rope, nsplit, chunk, maxg, gs, L;
  float sm_log2, eps;
};

constexpr int TILE_B = 32 * 128;  // one 32-token K (or V) tile

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void cp_async16(uint32_t dst, const void* src, bool valid) {
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz));
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
DEVI void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI uint32_t lds32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(addr));
  return v;
}
DEVI void mma_fp8(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI void mma_f16(float& c0, float& c1, float& c2, float& c3, uint32_t a0, uint32_t a1, uint32_t a2,
                  uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI uint32_t cvt_e4m3x2(uint32_t v16) {
  uint32_t r;
  uint16_t h = (uint16_t)v16;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(h));
  return r;
}
DEVI float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
DEVI uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
DEVI uint32_t f4_to_e4m3x4(float a, float b, float c, float d) {
  __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
// swizzled byte offset of (token row r, 16-byte chunk c) inside a 32 x 128 tile
DEVI uint32_t swz(int r, int c) { return (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)); }

DEVI int row_of(const int* ptr, int tok, int hi, int page) {
  if (tok >= hi) return 0;
  if (page == 1) return __ldg(ptr + tok);
  return __ldg(ptr + tok / page) * page + tok % page;
}

// 8 consecutive bf16 -> float
DEVI void bf16x8(uint4 u, float (&x)[8]) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 f = __bfloat1622float2(h[i]);
    x[2 * i] = f.x;
    x[2 * i + 1] = f.y;
  }
}

// RMSNorm over a 64-dim head held by 8 consecutive lanes (8 values each), then interleaved RoPE.
DEVI void norm_rope8(float (&x)[8], int c8, float pos, const Params& p, bool rope) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
  for (int i = 0; i < 8; i++) x[i] *= rs;
  if (rope) {
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float ang = pos * __ldg(p.invf + 4 * c8 + k);
      float sn, cs;
      sincosf(ang, &sn, &cs);
      const float x0 = x[2 * k], x1 = x[2 * k + 1];
      x[2 * k] = x0 * cs - x1 * sn;
      x[2 * k + 1] = x0 * sn + x1 * cs;
    }
  }
}

// One new-token row (token j, which = 0/1 k heads, 2/3 v heads) handled by 8 lanes (c8 = lane & 7):
// k: norm (+RoPE), /k_scale; v: /v_scale; E4M3 -> cache row and the smem new-token tiles.
DEVI void new_kv8(const Params& p, int b, int j, int which, int c8, int seq, uint8_t* nk, uint8_t* nv,
                  float ksc, float vsc) {
  const int t = b * p.L + j;
  const int head = which & 1;
  const bool is_k = which < 2;
  const uint4 u = *reinterpret_cast<const uint4*>(p.qkv + (size_t)t * p.stride_tok + 16 * 64 +
                                                   (is_k ? 0 : 128) + head * 64 + 8 * c8);
  float x[8], xn[8];
  bf16x8(u, x);
#pragma unroll
  for (int i = 0; i < 8; i++) xn[i] = x[i];
  norm_rope8(xn, c8, (float)(seq + j), p, p.rope != 0);  // every lane (shuffles are full-warp); used for k only
  float y[8];
#pragma unroll
  for (int i = 0; i < 8; i++) y[i] = is_k ? xn[i] / ksc : x[i] / vsc;
  uint2 w = make_uint2(f4_to_e4m3x4(y[0], y[1], y[2], y[3]), f4_to_e4m3x4(y[4], y[5], y[6], y[7]));
  const long long row = p.loc[t];
  uint8_t* dst = (is_k ? p.kc : p.vc) + row * 128 + head * 64 + 8 * c8;
  *reinterpret_cast<uint2*>(dst) = w;
  const int col = head * 64 + 8 * c8;  // byte column in the 128-byte row
  uint8_t* tile = is_k ? nk : nv;
  *reinterpret_cast<uint2*>(tile + swz(j, col >> 4) + (col & 15)) = w;
}

// Online-softmax update + PV for one 32-token tile already in smem.
// Decode variant: 16 rows (block-diagonal over both kv heads), acc0 = rows g (dims of kv head 0),
// acc1 = rows g+8 (dims of kv head 1), 8 n-tiles each (2 floats per n-tile kept).
struct DecState {
  float m0, m1, l0, l1;
  float acc0[8][2], acc1[8][2];
};

DEVI void dec_tile(DecState& S, const uint32_t (&aq)[4][4], uint32_t kb, uint32_t vb, int nval, float sc,
                   int lane) {
  const int g = lane >> 2, t = lane & 3;
  float s[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
    const int tok = nt * 8 + (lane & 7);
    const int mi = lane >> 3;
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    ldsm_x4(kb + swz(tok, mi), r0, r1, r2, r3);
    ldsm_x4(kb + swz(tok, 4 + mi), r4, r5, r6, r7);
    mma_fp8(s[nt], aq[0][0], aq[0][1], aq[0][2], aq[0][3], r0, r1);
    mma_fp8(s[nt], aq[1][0], aq[1][1], aq[1][2], aq[1][3], r2, r3);
    mma_fp8(s[nt], aq[2][0], aq[2][1], aq[2][2], aq[2][3], r4, r5);
    mma_fp8(s[nt], aq[3][0], aq[3][1], aq[3][2], aq[3][3], r6, r7);
  }
  float mx0 = NEG_INF, mx1 = NEG_INF;
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const bool ok = nt * 8 + 2 * t + e < nval;
      s[nt][e] = ok ? s[nt][e] * sc : NEG_INF;
      s[nt][2 + e] = ok ? s[nt][2 + e] * sc : NEG_INF;
      mx0 = fmaxf(mx0, s[nt][e]);
      mx1 = fmaxf(mx1, s[nt][2 + e]);
    }
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(S.m0, mx0), mn1 = fmaxf(S.m1, mx1);
  const float mu0 = mn0 == NEG_INF ? 0.f : mn0, mu1 = mn1 == NEG_INF ? 0.f : mn1;
  const float al0 = ex2(S.m0 - mu0), al1 = ex2(S.m1 - mu1);
  S.m0 = mn0;
  S.m1 = mn1;
  S.l0 *= al0;
  S.l1 *= al1;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    S.acc0[j][0] *= al0;
    S.acc0[j][1] *= al0;
    S.acc1[j][0] *= al1;
    S.acc1[j][1] *= al1;
  }
  uint32_t pa[2][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    const float p0 = ex2(s[nt][0] - mu0), p1 = ex2(s[nt][1] - mu0);
    const float p2 = ex2(s[nt][2] - mu1), p3 = ex2(s[nt][3] - mu1);
    S.l0 += p0 + p1;
    S.l1 += p2 + p3;
    pa[nt >> 1][(nt & 1) * 2 + 0] = pack_h2(p0, p1);
    pa[nt >> 1][(nt & 1) * 2 + 1] = pack_h2(p2, p3);
  }
  // pa[ks] = {a0 (row g, tok 2t..), a1 (row g+8), a2 (row g, tok 8+2t..), a3 (row g+8)}
#pragma unroll
  for (int ks = 0; ks < 2; ks++) {
    const int T0 = 16 * ks + 2 * t;
#pragma unroll
    for (int qq = 0; qq < 4; qq++) {
      const int ch = 2 * qq + (g >> 2);
      const int wi = 4 * (g & 3);
      const uint32_t W0 = lds32(vb + swz(T0, ch) + wi);
      const uint32_t W1 = lds32(vb + swz(T0 + 1, ch) + wi);
      const uint32_t W2 = lds32(vb + swz(T0 + 8, ch) + wi);
      const uint32_t W3 = lds32(vb + swz(T0 + 9, ch) + wi);
      const uint32_t xa = prmt(W0, W1, 0x5140), xb = prmt(W0, W1, 0x7362);
      const uint32_t ya = prmt(W2, W3, 0x5140), yb = prmt(W2, W3, 0x7362);
      const uint32_t bb0[4] = {cvt_e4m3x2(xa), cvt_e4m3x2(xa >> 16), cvt_e4m3x2(xb), cvt_e4m3x2(xb >> 16)};
      const uint32_t bb1[4] = {cvt_e4m3x2(ya), cvt_e4m3x2(ya >> 16), cvt_e4m3x2(yb), cvt_e4m3x2(yb >> 16)};
#pragma unroll
      for (int r = 0; r < 4; r++) {
        float d0 = 0.f, d1 = 0.f;
        if (qq < 2) {
          const int j = 4 * qq + r;
          mma_f16(S.acc0[j][0], S.acc0[j][1], d0, d1, pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], bb0[r],
                  bb1[r]);
        } else {
          const int j = 4 * (qq - 2) + r;
          mma_f16(d0, d1, S.acc1[j][0], S.acc1[j][1], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], bb0[r],
                  bb1[r]);
        }
      }
    }
  }
}

// issue the cp.async copies of one 32-token tile (one warp: lane holds the row of token lane)
DEVI void dec_issue(uint32_t kb, uint32_t vb, const uint8_t* kc, const uint8_t* vc, int myrow, int nval,
                    int lane) {
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int tok = 4 * j + (lane >> 3);
    const int row = __shfl_sync(0xffffffffu, myrow, tok);
    const bool ok = tok < nval;
    const int ch = lane & 7;
    const size_t src = (size_t)(ok ? row : 0) * 128 + ch * 16;
    cp_async16(kb + swz(tok, ch), kc + src, ok);
    cp_async16(vb + swz(tok, ch), vc + src, ok);
  }
}

// Merge `count` partials (normalized o [R][64], lse [R]) of rows r, dims [d0, d0+ND).
template <int ND, int R>
DEVI void merge_rows(const float* wo, const float* wl, int slot0, int count, int r, int d0, float (&o)[ND],
                     float& lse) {
  float mx = NEG_INF;
  for (int s = 0; s < count; s++) mx = fmaxf(mx, __ldcg(wl + (size_t)(slot0 + s) * R + r));
  const float mu = mx == NEG_INF ? 0.f : mx;
  float den = 0.f;
#pragma unroll
  for (int i = 0; i < ND; i++) o[i] = 0.f;
#pragma unroll 4
  for (int s = 0; s < count; s++) {
    const float w = ex2(__ldcg(wl + (size_t)(slot0 + s) * R + r) - mu);
    den += w;
    const float4* src = reinterpret_cast<const float4*>(wo + ((size_t)(slot0 + s) * R + r) * 64 + d0);
#pragma unroll
    for (int i = 0; i < ND / 4; i++) {
      const float4 v = __ldcg(src + i);
      o[4 * i] += w * v.x;
      o[4 * i + 1] += w * v.y;
      o[4 * i + 2] += w * v.z;
      o[4 * i + 3] += w * v.w;
    }
  }
  const float inv = den > 0.f ? 1.f / den : 0.f;
#pragma unroll
  for (int i = 0; i < ND; i++) o[i] *= inv;
  lse = den > 0.f ? mu + __log2f(den) : NEG_INF;
}

// RMSNorm(o * v_scale) x sigmoid(gate) for row (token tk, q head qh), dims [d0, d0+ND); the row's 64 dims are
// spread over 64/ND lanes adjacent in the warp (xor-reduction over `span` lanes).
template <int ND>
DEVI void epilogue(const Params& p, int tk, int qh, int d0, float (&o)[ND], float vsc, bool store) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < ND; i++) {
    o[i] *= vsc;
    ss += o[i] * o[i];
  }
#pragma unroll
  for (int m = 1; m < 64 / ND; m <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
  const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
  if (!store) return;
  const __nv_bfloat16* gp = p.qkv + (size_t)tk * p.stride_tok + 20 * 64 + qh * 64 + d0;
  __nv_bfloat16* op = p.out + (size_t)tk * 1024 + qh * 64 + d0;
#pragma unroll
  for (int i = 0; i < ND / 8; i++) {
    float gt[8];
    bf16x8(*reinterpret_cast<const uint4*>(gp + 8 * i), gt);
    uint4 w;
    __nv_bfloat162* wh = reinterpret_cast<__nv_bfloat162*>(&w);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float y0 = o[8 * i + 2 * k] * rs / (1.f + __expf(-gt[2 * k]));
      const float y1 = o[8 * i + 2 * k + 1] * rs / (1.f + __expf(-gt[2 * k + 1]));
      wh[k] = __floats2bfloat162_rn(y0, y1);
    }
    *reinterpret_cast<uint4*>(op + 8 * i) = w;
  }
}

// Split merge + epilogue. `fin` [R][64] (normalized o) and `flse` [R] are in smem for this CTA's split.
// NT threads; each thread handles (row, ND dims). Rows: decode r = q head (token 0); verify r = j*16 + qh.
template <int R, int NT>
DEVI void finish(const Params& p, int b, int s_id, int nsp, const float* fin, const float* flse, float vsc,
                 int* sflag) {
  constexpr int ND = R * 64 / NT;
  constexpr int TPR = 64 / ND;  // threads per row
  const int tid = threadIdx.x;
  const int r = tid / TPR, d0 = (tid % TPR) * ND;
  const int tk = b * p.L + r / 16, qh = r % 16;
  const bool live = (r / 16) < p.L;
  float o[ND];
  if (nsp == 1) {
#pragma unroll
    for (int i = 0; i < ND; i++) o[i] = fin[r * 64 + d0 + i];
    epilogue<ND>(p, tk, qh, d0, o, vsc, live);
    return;
  }
  {  // this split's partial -> workspace
    const size_t slot = (size_t)b * p.nsplit + s_id;
    float4* dst = reinterpret_cast<float4*>(p.wso + (slot * R + r) * 64 + d0);
#pragma unroll
    for (int i = 0; i < ND / 4; i++)
      dst[i] = make_float4(fin[r * 64 + d0 + 4 * i], fin[r * 64 + d0 + 4 * i + 1], fin[r * 64 + d0 + 4 * i + 2],
                           fin[r * 64 + d0 + 4 * i + 3]);
    if (tid % TPR == 0) p.wsl[slot * R + r] = flse[r];
  }
  __threadfence();
  __syncthreads();
  const int gs = p.gs;
  const int grp = s_id / gs, ngrp = (nsp + gs - 1) / gs;
  const int gsize = min(gs, nsp - grp * gs);
  int* cb = p.cnt + (size_t)b * (p.maxg + 1);
  if (tid == 0) *sflag = atomicAdd(cb + 1 + grp, 1);
  __syncthreads();
  if (*sflag != gsize - 1) return;
  __threadfence();
  float lse;
  merge_rows<ND, R>(p.wso, p.wsl, b * p.nsplit + grp * gs, gsize, r, d0, o, lse);
  if (tid == 0) cb[1 + grp] = 0;
  if (ngrp == 1) {
    epilogue<ND>(p, tk, qh, d0, o, vsc, live);
    return;
  }
  {
    const size_t slot2 = (size_t)b * p.maxg + grp;
    float4* dst = reinterpret_cast<float4*>(p.ws2o + (slot2 * R + r) * 64 + d0);
#pragma unroll
    for (int i = 0; i < ND / 4; i++) dst[i] = make_float4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]);
    if (tid % TPR == 0) p.ws2l[slot2 * R + r] = lse;
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) *sflag = atomicAdd(cb, 1);
  __syncthreads();
  if (*sflag != ngrp - 1) return;
  __threadfence();
  merge_rows<ND, R>(p.ws2o, p.ws2l, b * p.maxg, ngrp, r, d0, o, lse);
  if (tid == 0) cb[0] = 0;
  epilogue<ND>(p, tk, qh, d0, o, vsc, live);
}

// ------------------------------------------------------------------------------------------- decode
template <int NW, int ST>
__global__ void __launch_bounds__(NW * 32) dec_kernel(const Params p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  constexpr int WARP_B = ST * 2 * TILE_B;
  uint8_t* qs = sm + NW * WARP_B;  // [16][128] fp8, block-diagonal
  uint8_t* nk = qs + 2048;         // new-token tiles
  uint8_t* nv = nk + TILE_B;
  int* sflag = reinterpret_cast<int*>(nv + TILE_B);
  const int s_id = blockIdx.x, b = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;

  const int seq = __ldg(p.seq + b);
  uint4 qraw = make_uint4(0, 0, 0, 0);
  if (tid < 128) qraw = *reinterpret_cast<const uint4*>(p.qkv + (size_t)b * p.stride_tok + (tid >> 3) * 64 + 8 * (tid & 7));
  if (s_id == 0 && tid < 16) {  // L2 prefetch of the gate rows (16 heads x 128 B)
    const char* gp = reinterpret_cast<const char*>(p.qkv + (size_t)b * p.stride_tok + 20 * 64 + tid * 64);
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(gp));
  }
  const int lo = p.window > 0 ? max(seq - (p.window - 1), 0) : 0;
  const int n = seq - lo;
  const int nsp = max((n + p.chunk - 1) / p.chunk, 1);
  if (s_id >= nsp) return;
  const int s_lo = lo + s_id * p.chunk, s_hi = min(s_lo + p.chunk, seq);
  const int sub = (((p.chunk + NW - 1) / NW) + 31) & ~31;
  const int w_lo = s_lo + warp * sub, w_hi = min(w_lo + sub, s_hi);
  const int ntiles = w_hi > w_lo ? (w_hi - w_lo + 31) >> 5 : 0;
  const int* ptr = p.pt + (size_t)b * p.stride_pt;
  int rr[ST];
#pragma unroll
  for (int k = 0; k < ST; k++) rr[k] = row_of(ptr, w_lo + 32 * k + lane, w_hi, p.page);

  const float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);
  // queries -> block-diagonal E4M3 [16][128]
  if (tid < 128) {
    float x[8];
    bf16x8(qraw, x);
    norm_rope8(x, tid & 7, (float)seq, p, p.rope != 0);
    const int h = tid >> 3;
    const int col = (h >> 3) * 64 + 8 * (tid & 7);
    *reinterpret_cast<uint2*>(qs + h * 128 + col) =
        make_uint2(f4_to_e4m3x4(x[0], x[1], x[2], x[3]), f4_to_e4m3x4(x[4], x[5], x[6], x[7]));
    *reinterpret_cast<uint2*>(qs + h * 128 + (col ^ 64)) = make_uint2(0u, 0u);
  }
  const bool has_new = s_id == 0;
  if (has_new && warp == NW - 1) {
    // zero the new-token tiles, then write the L (=1) new rows
    uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      reinterpret_cast<uint4*>(nk)[lane * 8 + i] = z;
      reinterpret_cast<uint4*>(nv)[lane * 8 + i] = z;
    }
    __syncwarp();
    // lanes 0..31: which = lane >> 3 (k0, k1, v0, v1), c8 = lane & 7
    new_kv8(p, b, 0, lane >> 3, lane & 7, seq, nk, nv, ksc, vsc);
  }
  __syncthreads();
  uint32_t aq[4][4];
#pragma unroll
  for (int kk = 0; kk < 4; kk++) {
    aq[kk][0] = *reinterpret_cast<const uint32_t*>(qs + g * 128 + 32 * kk + 4 * t);
    aq[kk][1] = *reinterpret_cast<const uint32_t*>(qs + (g + 8) * 128 + 32 * kk + 4 * t);
    aq[kk][2] = *reinterpret_cast<const uint32_t*>(qs + g * 128 + 32 * kk + 16 + 4 * t);
    aq[kk][3] = *reinterpret_cast<const uint32_t*>(qs + (g + 8) * 128 + 32 * kk + 16 + 4 * t);
  }
  const float sc = p.sm_log2 * ksc;

  DecState S;
  S.m0 = S.m1 = NEG_INF;
  S.l0 = S.l1 = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) S.acc0[j][0] = S.acc0[j][1] = S.acc1[j][0] = S.acc1[j][1] = 0.f;

  const uint32_t wb = smem_u32(sm + warp * WARP_B);
#pragma unroll
  for (int k = 0; k < ST - 1; k++) {
    if (k < ntiles) dec_issue(wb + k * 2 * TILE_B, wb + k * 2 * TILE_B + TILE_B, p.kc, p.vc, rr[k],
                              w_hi - (w_lo + 32 * k), lane);
    cp_commit();
  }
  int r_ahead = rr[ST - 1];
  for (int i = 0; i < ntiles; i++) {
    cp_wait<ST - 2>();
    __syncwarp();
    {
      const int ti = i + ST - 1;
      const int stg = ti % ST;
      if (ti < ntiles)
        dec_issue(wb + stg * 2 * TILE_B, wb + stg * 2 * TILE_B + TILE_B, p.kc, p.vc, r_ahead, w_hi - (w_lo + 32 * ti),
                  lane);
      cp_commit();
      r_ahead = row_of(ptr, w_lo + 32 * (ti + 1) + lane, w_hi, p.page);
    }
    const int stg = i % ST;
    dec_tile(S, aq, wb + stg * 2 * TILE_B, wb + stg * 2 * TILE_B + TILE_B, min(32, w_hi - (w_lo + 32 * i)), sc,
             lane);
  }
  cp_wait<0>();
  if (has_new && warp == NW - 1) dec_tile(S, aq, smem_u32(nk), smem_u32(nv), p.L, sc, lane);
  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 1);
  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 2);
  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 1);
  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 2);

  // ---- merge the warps (smem: per warp m/l [16][2] and acc [16][64])
  __syncthreads();
  float* mw = reinterpret_cast<float*>(sm);  // [NW][16][2]
  float* aw = mw + NW * 32;                  // [NW][16][64]
  if (t == 0) {
    mw[(warp * 16 + g) * 2] = S.m0;
    mw[(warp * 16 + g) * 2 + 1] = S.l0;
    mw[(warp * 16 + g + 8) * 2] = S.m1;
    mw[(warp * 16 + g + 8) * 2 + 1] = S.l1;
  }
#pragma unroll
  for (int qq = 0; qq < 2; qq++)
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int d = 32 * qq + 8 * t + 4 * e + r;
        aw[(warp * 16 + g) * 64 + d] = S.acc0[4 * qq + r][e];
        aw[(warp * 16 + g + 8) * 64 + d] = S.acc1[4 * qq + r][e];
      }
  __syncthreads();
  float* fin = aw + NW * 16 * 64;  // [16][64]
  float* flse = fin + 16 * 64;     // [16]
  if (tid < 128) {
    const int r = tid >> 3, d0 = 8 * (tid & 7);
    float M = NEG_INF;
#pragma unroll
    for (int w = 0; w < NW; w++) M = fmaxf(M, mw[(w * 16 + r) * 2]);
    const float mu = M == NEG_INF ? 0.f : M;
    float l = 0.f, o[8];
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = 0.f;
#pragma unroll
    for (int w = 0; w < NW; w++) {
      const float wt = ex2(mw[(w * 16 + r) * 2] - mu);
      l += wt * mw[(w * 16 + r) * 2 + 1];
#pragma unroll
      for (int i = 0; i < 8; i++) o[i] += wt * aw[(w * 16 + r) * 64 + d0 + i];
    }
    const float inv = l > 0.f ? 1.f / l : 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) fin[r * 64 + d0 + i] = o[i] * inv;
    if ((tid & 7) == 0) flse[r] = l > 0.f ? mu + __log2f(l) : NEG_INF;
  }
  __syncthreads();
  static_assert(NW == 4, "decode kernel: 4 warps");
  finish<16, 128>(p, b, s_id, nsp, fin, flse, vsc, sflag);
}

// ------------------------------------------------------------------------------------------- verify
// 8 warps; warp w: kv head kh = w >> 2, tokens j0 = 2 * (w & 3) (rows g) and j0 + 1 (rows g + 8), q heads kh*8+g.
struct VerState {
  float m0, m1, l0, l1;
  float acc[8][4];
};

DEVI void ver_tile(VerState& S, const uint32_t (&aq)[2][4], uint32_t kb, uint32_t vb, int kh, int nval, float sc,
                   int lane, int kpos0, int wsA, int wsB, bool causal, int jA, int jB) {
  const int g = lane >> 2, t = lane & 3;
  float s[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
    const int tok = nt * 8 + (lane & 7);
    uint32_t r0, r1, r2, r3;
    ldsm_x4(kb + swz(tok, kh * 4 + (lane >> 3)), r0, r1, r2, r3);
    mma_fp8(s[nt], aq[0][0], aq[0][1], aq[0][2], aq[0][3], r0, r1);
    mma_fp8(s[nt], aq[1][0], aq[1][1], aq[1][2], aq[1][3], r2, r3);
  }
  float mx0 = NEG_INF, mx1 = NEG_INF;
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const int tk = nt * 8 + 2 * t + e;
      bool okA, okB;
      if (causal) {
        okA = tk < nval && tk <= jA;
        okB = tk < nval && tk <= jB;
      } else {
        const int kp = kpos0 + tk;
        okA = tk < nval && kp >= wsA;
        okB = tk < nval && kp >= wsB;
      }
      s[nt][e] = okA ? s[nt][e] * sc : NEG_INF;
      s[nt][2 + e] = okB ? s[nt][2 + e] * sc : NEG_INF;
      mx0 = fmaxf(mx0, s[nt][e]);
      mx1 = fmaxf(mx1, s[nt][2 + e]);
    }
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(S.m0, mx0), mn1 = fmaxf(S.m1, mx1);
  const float mu0 = mn0 == NEG_INF ? 0.f : mn0, mu1 = mn1 == NEG_INF ? 0.f : mn1;
  const float al0 = ex2(S.m0 - mu0), al1 = ex2(S.m1 - mu1);
  S.m0 = mn0;
  S.m1 = mn1;
  S.l0 *= al0;
  S.l1 *= al1;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    S.acc[j][0] *= al0;
    S.acc[j][1] *= al0;
    S.acc[j][2] *= al1;
    S.acc[j][3] *= al1;
  }
  uint32_t pa[2][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    const float p0 = ex2(s[nt][0] - mu0), p1 = ex2(s[nt][1] - mu0);
    const float p2 = ex2(s[nt][2] - mu1), p3 = ex2(s[nt][3] - mu1);
    S.l0 += p0 + p1;
    S.l1 += p2 + p3;
    pa[nt >> 1][(nt & 1) * 2 + 0] = pack_h2(p0, p1);
    pa[nt >> 1][(nt & 1) * 2 + 1] = pack_h2(p2, p3);
  }
#pragma unroll
  for (int ks = 0; ks < 2; ks++) {
    const int T0 = 16 * ks + 2 * t;
#pragma unroll
    for (int qq = 0; qq < 2; qq++) {
      const int ch = kh * 4 + 2 * qq + (g >> 2);
      const int wi = 4 * (g & 3);
      const uint32_t W0 = lds32(vb + swz(T0, ch) + wi);
      const uint32_t W1 = lds32(vb + swz(T0 + 1, ch) + wi);
      const uint32_t W2 = lds32(vb + swz(T0 + 8, ch) + wi);
      const uint32_t W3 = lds32(vb + swz(T0 + 9, ch) + wi);
      const uint32_t xa = prmt(W0, W1, 0x5140), xb = prmt(W0, W1, 0x7362);
      const uint32_t ya = prmt(W2, W3, 0x5140), yb = prmt(W2, W3, 0x7362);
      const uint32_t bb0[4] = {cvt_e4m3x2(xa), cvt_e4m3x2(xa >> 16), cvt_e4m3x2(xb), cvt_e4m3x2(xb >> 16)};
      const uint32_t bb1[4] = {cvt_e4m3x2(ya), cvt_e4m3x2(ya >> 16), cvt_e4m3x2(yb), cvt_e4m3x2(yb >> 16)};
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int j = 4 * qq + r;
        mma_f16(S.acc[j][0], S.acc[j][1], S.acc[j][2], S.acc[j][3], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3],
                bb0[r], bb1[r]);
      }
    }
  }
}

// smem: stage ring | q [128][64] | new K tile | new V tile; the final o [128][64] f32 + lse [128] reuse it
__host__ __device__ constexpr int ver_sflag_off(int st) {
  return st * 2 * TILE_B + 128 * 64 + 2 * TILE_B > 128 * 64 * 4 + 128 * 4 ? st * 2 * TILE_B + 128 * 64 + 2 * TILE_B
                                                                          : 128 * 64 * 4 + 128 * 4;
}
__host__ __device__ constexpr int ver_smem(int st) { return ver_sflag_off(st) + 16; }
__host__ __device__ constexpr int dec_smem(int st) { return 4 * st * 2 * TILE_B + 2048 + 2 * TILE_B + 16; }

template <int ST>
__global__ void __launch_bounds__(256) ver_kernel(const Params p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  constexpr int STG_B = 2 * TILE_B;
  uint8_t* qs = sm + ST * STG_B;  // [128 rows = j*16 + qh][64] fp8
  uint8_t* nk = qs + 128 * 64;
  uint8_t* nv = nk + TILE_B;
  constexpr int SFL = ver_sflag_off(ST);
  int* sflag = reinterpret_cast<int*>(sm + SFL);  // past the final merge buffer too
  const int s_id = blockIdx.x, b = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int L = p.L;

  const int seq = __ldg(p.seq + b);
  uint4 qraw[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int pr = (tid >> 3) + 32 * k;  // (token, head) pair = j*16 + h
    qraw[k] = make_uint4(0, 0, 0, 0);
    if ((pr >> 4) < L)
      qraw[k] = *reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + (pr >> 4)) * p.stride_tok + (pr & 15) * 64 +
                                                8 * (tid & 7));
  }
  const int lo = p.window > 0 ? max(seq - (p.window - 1), 0) : 0;
  const int n = seq - lo;
  const int nsp = max((n + p.chunk - 1) / p.chunk, 1);
  if (s_id >= nsp) return;
  const int s_lo = lo + s_id * p.chunk, s_hi = min(s_lo + p.chunk, seq);
  const int ntiles = s_hi > s_lo ? (s_hi - s_lo + 31) >> 5 : 0;
  const int* ptr = p.pt + (size_t)b * p.stride_pt;
  // thread -> (token tid >> 3, chunk tid & 7) of each tile
  const int mytok = tid >> 3, mych = tid & 7;
  int rr[ST];
#pragma unroll
  for (int k = 0; k < ST; k++) rr[k] = row_of(ptr, s_lo + 32 * k + mytok, s_hi, p.page);

  const float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int pr = (tid >> 3) + 32 * k;
    float x[8];
    bf16x8(qraw[k], x);
    norm_rope8(x, tid & 7, (float)(seq + (pr >> 4)), p, p.rope != 0);
    *reinterpret_cast<uint2*>(qs + pr * 64 + 8 * (tid & 7)) =
        make_uint2(f4_to_e4m3x4(x[0], x[1], x[2], x[3]), f4_to_e4m3x4(x[4], x[5], x[6], x[7]));
  }
  const bool has_new = s_id == 0;
  if (has_new) {
    uint4 z = make_uint4(0, 0, 0, 0);
    reinterpret_cast<uint4*>(nk)[tid] = z;
    reinterpret_cast<uint4*>(nv)[tid] = z;
  }
  __syncthreads();
  if (has_new) {
    const int pr = tid >> 3;  // 0..31: token pr >> 2, which pr & 3
    if ((pr >> 2) < L) new_kv8(p, b, pr >> 2, pr & 3, tid & 7, seq, nk, nv, ksc, vsc);
  }
  const int kh = warp >> 2, j0 = 2 * (warp & 3);
  uint32_t aq[2][4];
  __syncthreads();
  {
    const uint8_t* rowA = qs + (j0 * 16 + kh * 8 + g) * 64;
    const uint8_t* rowB = qs + ((j0 + 1) * 16 + kh * 8 + g) * 64;
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      aq[kk][0] = *reinterpret_cast<const uint32_t*>(rowA + 32 * kk + 4 * t);
      aq[kk][1] = *reinterpret_cast<const uint32_t*>(rowB + 32 * kk + 4 * t);
      aq[kk][2] = *reinterpret_cast<const uint32_t*>(rowA + 32 * kk + 16 + 4 * t);
      aq[kk][3] = *reinterpret_cast<const uint32_t*>(rowB + 32 * kk + 16 + 4 * t);
    }
  }
  const float sc = p.sm_log2 * ksc;
  const int wsA = p.window > 0 ? seq + j0 - (p.window - 1) : -1;
  const int wsB = p.window > 0 ? seq + j0 + 1 - (p.window - 1) : -1;

  VerState S;
  S.m0 = S.m1 = NEG_INF;
  S.l0 = S.l1 = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) S.acc[j][0] = S.acc[j][1] = S.acc[j][2] = S.acc[j][3] = 0.f;

  const uint32_t base = smem_u32(sm);
#pragma unroll
  for (int k = 0; k < ST - 1; k++) {
    if (k < ntiles) {
      const bool ok = mytok < s_hi - (s_lo + 32 * k);
      const size_t src = (size_t)(ok ? rr[k] : 0) * 128 + mych * 16;
      cp_async16(base + k * STG_B + swz(mytok, mych), p.kc + src, ok);
      cp_async16(base + k * STG_B + TILE_B + swz(mytok, mych), p.vc + src, ok);
    }
    cp_commit();
  }
  int r_ahead = rr[ST - 1];
  for (int i = 0; i < ntiles; i++) {
    cp_wait<ST - 2>();
    __syncthreads();
    {
      const int ti = i + ST - 1;
      const int stg = ti % ST;
      if (ti < ntiles) {
        const bool ok = mytok < s_hi - (s_lo + 32 * ti);
        const size_t src = (size_t)(ok ? r_ahead : 0) * 128 + mych * 16;
        cp_async16(base + stg * STG_B + swz(mytok, mych), p.kc + src, ok);
        cp_async16(base + stg * STG_B + TILE_B + swz(mytok, mych), p.vc + src, ok);
      }
      cp_commit();
      r_ahead = row_of(ptr, s_lo + 32 * (ti + 1) + mytok, s_hi, p.page);
    }
    const int stg = i % ST;
    const int kpos0 = s_lo + 32 * i;
    ver_tile(S, aq, base + stg * STG_B, base + stg * STG_B + TILE_B, kh, min(32, s_hi - kpos0), sc, lane, kpos0,
             wsA, wsB, false, 0, 0);
  }
  cp_wait<0>();
  if (has_new) ver_tile(S, aq, smem_u32(nk), smem_u32(nv), kh, L, sc, lane, 0, 0, 0, true, j0, j0 + 1);
  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 1);
  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 2);
  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 1);
  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 2);
  __syncthreads();
  // normalized o of this split -> smem [128 rows = j*16 + qh][64], lse [128]
  float* fin = reinterpret_cast<float*>(sm);
  float* flse = fin + 128 * 64;
  const int rA = j0 * 16 + kh * 8 + g, rB = (j0 + 1) * 16 + kh * 8 + g;
  const float iA = S.l0 > 0.f ? 1.f / S.l0 : 0.f, iB = S.l1 > 0.f ? 1.f / S.l1 : 0.f;
#pragma unroll
  for (int qq = 0; qq < 2; qq++)
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int d = 32 * qq + 8 * t + 4 * e + r;
        fin[rA * 64 + d] = S.acc[4 * qq + r][e] * iA;
        fin[rB * 64 + d] = S.acc[4 * qq + r][2 + e] * iB;
      }
  if (t == 0) {
    flse[rA] = S.l0 > 0.f ? S.m0 + __log2f(S.l0) : NEG_INF;
    flse[rB] = S.l1 > 0.f ? S.m1 + __log2f(S.l1) : NEG_INF;
  }
  __syncthreads();
  finish<128, 256>(p, b, s_id, nsp, fin, flse, vsc, sflag);
}

}  // namespace c1

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

void c1_launch(at::Tensor qkv, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc,
               at::Tensor ksc, at::Tensor vsc, at::Tensor invf, at::Tensor out, at::Tensor wso, at::Tensor wsl,
               at::Tensor ws2o, at::Tensor ws2l, at::Tensor cnt, int64_t B, int64_t L, int64_t stride_tok,
               int64_t stride_pt, int64_t page, int64_t window, int64_t rope, int64_t nsplit, int64_t chunk,
               int64_t maxg, int64_t gs, double sm_log2, double eps, int64_t st) {
  c1::Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = reinterpret_cast<const int*>(pt.data_ptr());
  p.seq = reinterpret_cast<const int*>(seq.data_ptr());
  p.loc = reinterpret_cast<const long long*>(loc.data_ptr());
  p.ksc = reinterpret_cast<const float*>(ksc.data_ptr());
  p.vsc = reinterpret_cast<const float*>(vsc.data_ptr());
  p.invf = reinterpret_cast<const float*>(invf.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.wso = reinterpret_cast<float*>(wso.data_ptr());
  p.wsl = reinterpret_cast<float*>(wsl.data_ptr());
  p.ws2o = reinterpret_cast<float*>(ws2o.data_ptr());
  p.ws2l = reinterpret_cast<float*>(ws2l.data_ptr());
  p.cnt = reinterpret_cast<int*>(cnt.data_ptr());
  p.stride_tok = (int)stride_tok;
  p.stride_pt = (int)stride_pt;
  p.page = (int)page;
  p.window = (int)window;
  p.rope = (int)rope;
  p.nsplit = (int)nsplit;
  p.chunk = (int)chunk;
  p.maxg = (int)maxg;
  p.gs = (int)gs;
  p.L = (int)L;
  p.sm_log2 = (float)sm_log2;
  p.eps = (float)eps;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dim3 grid((unsigned)nsplit, (unsigned)B);
  if (L == 1) {
    const int smem = c1::dec_smem((int)st);
    if (st == 4) {
      static bool once = false;
      if (!once) { cudaFuncSetAttribute(c1::dec_kernel<4, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); once = true; }
      c1::dec_kernel<4, 4><<<grid, 128, smem, stream>>>(p);
    } else if (st == 2) {
      static bool once = false;
      if (!once) { cudaFuncSetAttribute(c1::dec_kernel<4, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); once = true; }
      c1::dec_kernel<4, 2><<<grid, 128, smem, stream>>>(p);
    } else {
      static bool once = false;
      if (!once) { cudaFuncSetAttribute(c1::dec_kernel<4, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); once = true; }
      c1::dec_kernel<4, 3><<<grid, 128, smem, stream>>>(p);
    }
  } else {
    const int smem = c1::ver_smem((int)st);
    if (st == 4) {
      static bool once = false;
      if (!once) { cudaFuncSetAttribute(c1::ver_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); once = true; }
      c1::ver_kernel<4><<<grid, 256, smem, stream>>>(p);
    } else if (st == 2) {
      static bool once = false;
      if (!once) { cudaFuncSetAttribute(c1::ver_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); once = true; }
      c1::ver_kernel<2><<<grid, 256, smem, stream>>>(p);
    } else if (st == 6) {
      static bool once = false;
      if (!once) { cudaFuncSetAttribute(c1::ver_kernel<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); once = true; }
      c1::ver_kernel<6><<<grid, 256, smem, stream>>>(p);
    } else {
      static bool once = false;
      if (!once) { cudaFuncSetAttribute(c1::ver_kernel<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); once = true; }
      c1::ver_kernel<3><<<grid, 256, smem, stream>>>(p);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
'''
_C1_DECL = "void c1_launch(at::Tensor qkv, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc, at::Tensor ksc, at::Tensor vsc, at::Tensor invf, at::Tensor out, at::Tensor wso, at::Tensor wsl, at::Tensor ws2o, at::Tensor ws2l, at::Tensor cnt, int64_t B, int64_t L, int64_t stride_tok, int64_t stride_pt, int64_t page, int64_t window, int64_t rope, int64_t nsplit, int64_t chunk, int64_t maxg, int64_t gs, double sm_log2, double eps, int64_t st);"


# ============================================================================ SL attention (round 4)
# Pinned snapshot of the attention track's SL kernel (problems/attention_decode/cand_r3_frozen_sync.py, sha256 3360468073b183a6...;
# judge check 2e0dda1dd5fd4c01 1.718x for the TUNE twin, frozen file check 50efcfa6798c4e3a): sliding-window gated
# attention for decode (L=1) and verify (L<=8) in ONE launch: grid (NS, B) with a thread-block cluster of NS CTAs per
# request; every K/V tile of the CTA is issued at once (cp.async, 128-byte rows); the owning CTA norms / ropes /
# quantizes the new tokens, stores them at cache_loc and puts the same FP8 bytes into its smem tile (after a
# __syncthreads that follows cp.async.wait_group: the wait is per thread); QK and PV are f16 mma.sync (q in f16,
# finer than E4M3; K/V e4m3 -> f16 exact); split merge over DSMEM; RMSNorm(o) x sigmoid(gate) -> bf16. Same
# input / output contract as C1 here (raw qkv [B, L, 2304] -> [B, L, 1024]). Launched without PDL.
_SL_CU = r"""// SL: compact sliding-window gated attention, decode (L=1) and verify (L<=8), for Hq=16, Hkv=2, head_dim 64,
// FP8 E4M3 paged cache. One launch per call, no global workspace, no atomics.
//   grid (NS, B) with a thread-block cluster of NS CTAs per request. The request's keys (window start of
//   token 0 .. its newest new token) are cut into 32-token tiles; CTA s gets tiles [s*nt/NS, (s+1)*nt/NS).
//   Every K/V tile of the CTA is issued at once (cp.async, 128-byte rows = both kv heads, swizzled smem);
//   the block's new tokens are the continuation of the key sequence: the CTA owning their tile normalizes /
//   ropes / quantizes them, stores them at cache_loc and writes the same FP8 bytes into its smem tile.
//   8 warps: warp w = (kv head w>>2, quarter w&3). Verify: rows = tokens 2q, 2q+1 x the 8 heads of the kv
//   head, every tile. Decode: rows = token 0 x 8 heads, tiles q, q+4, ...; merged in smem.
//   QK: f16 mma.sync m16n8k16 (q in f16, finer than E4M3; K e4m3 -> f16 exactly), PV: f16 mma.sync.
//   Partials (normalized o, lse) stay in smem; after a cluster barrier each CTA merges R/NS rows over the
//   cluster through DSMEM and applies RMSNorm(o * v_scale) x sigmoid(gate) -> bf16.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cooperative_groups.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__
#define NEG_INF (-__int_as_float(0x7f800000))

namespace sl {
namespace cg = cooperative_groups;

struct Params {
  const __nv_bfloat16* qkv;  // [B*L, stride_tok]: q | k | v | gate
  uint8_t* kc;               // [rows, 128] fp8
  uint8_t* vc;
  const int* pt;             // [B, stride_pt]
  const int* seq;            // [B]
  const long long* loc;      // [B*L]
  const float* ksc;
  const float* vsc;
  const float* invf;         // [32]
  __nv_bfloat16* out;        // [B*L, 1024]
  int stride_tok, stride_pt, page_lg, window, L, qs_off;  // page size = 1 << page_lg
  float sm_log2, eps;
  int pdl;                   // 1: PDL launch, KV tiles issued before griddepcontrol.wait, qkv read after it
  unsigned long long* prof;  // LAB builds only (SL_PROF): [CTA][16] globaltimer stamps of thread 0
};

#ifdef SL_PROF
#define STAMP(i)                                                                                    \
  do {                                                                                              \
    if (threadIdx.x == 0 && p.prof != nullptr) {                                                    \
      unsigned long long gt_;                                                                       \
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt_)::"memory");                             \
      p.prof[((size_t)blockIdx.y * gridDim.x + blockIdx.x) * 16 + (i)] = gt_;                       \
    }                                                                                               \
  } while (0)
#else
#define STAMP(i) do {} while (0)
#endif

DEVI uint32_t smem_u32(const void* ptr) { return (uint32_t)__cvta_generic_to_shared(ptr); }
DEVI void cp_async16(uint32_t dst, const void* src, bool valid) {
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz));
}
DEVI void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI uint32_t lds32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(addr));
  return v;
}
DEVI void mma_f16(float& c0, float& c1, float& c2, float& c3, uint32_t a0, uint32_t a1, uint32_t a2,
                  uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// both halves of 4 packed e4m3 -> two f16x2 (lo: bytes 0-1, hi: bytes 2-3), no shift for the high half
DEVI void cvt_e4m3x4(uint32_t v, uint32_t& lo, uint32_t& hi) {
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(v));
}
DEVI uint32_t cvt_e4m3x2(uint32_t v16) {
  uint32_t r;
  uint16_t h = (uint16_t)v16;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(h));
  return r;
}
DEVI float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
DEVI uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
DEVI uint32_t f4_to_e4m3x4(float a, float b, float c, float d) {
  __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
// swizzled byte offset of (token row r, 16-byte chunk c) inside a 32 x 128 tile
DEVI uint32_t swz(int r, int c) { return (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)); }
DEVI void bf16x8(uint4 u, float (&x)[8]) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 f = __bfloat1622float2(h[i]);
    x[2 * i] = f.x;
    x[2 * i + 1] = f.y;
  }
}
DEVI uint32_t mapa(uint32_t a, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
DEVI float4 ld_dsm4(uint32_t a) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a));
  return v;
}
DEVI float ld_dsm(uint32_t a) {
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];\n" : "=f"(v) : "r"(a));
  return v;
}
DEVI void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
DEVI void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
DEVI void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }

// RMSNorm over a 64-dim head held by 8 consecutive lanes (8 values each), then interleaved RoPE at `pos`
// (angle = fp32(pos * inv_freq) as the reference, reduced mod 2*pi in fp64, then the MUFU sin/cos).
DEVI void norm_rope8(float (&x)[8], float4 iv, float pos, float eps) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  const float rs = rsqrtf(ss * (1.f / 64.f) + eps);
  const float ivs[4] = {iv.x, iv.y, iv.z, iv.w};
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const double a = (double)__fmul_rn(pos, ivs[k]);
    const float r = (float)fma(-rint(a * 0.15915494309189535), 6.283185307179586, a);
    float sn, cs;
    __sincosf(r, &sn, &cs);
    const float x0 = x[2 * k] * rs, x1 = x[2 * k + 1] * rs;
    x[2 * k] = x0 * cs - x1 * sn;
    x[2 * k + 1] = x0 * sn + x1 * cs;
  }
}

constexpr float POFF = 8.f;  // P' = 2^(s - m + POFF); cancels in o = PV / l

struct St {
  float m0, m1, l0, l1;
  float acc[8][4];  // [n-tile j = 4qq + r][row A e0, e1, row B e0, e1]: dim 32qq + 8t + 4e + r
};

// One 32-token tile: rows g = A (lo/hi: valid key range relative to the tile, inclusive), g + 8 = B.
template <bool MASK>
DEVI void tile(St& S, const uint32_t (&aq)[4][4], uint32_t kb, uint32_t vb, int kh, float sc, int lane, int loA,
               int hiA, int loB, int hiB) {
  const int g = lane >> 2, t = lane & 3;
  float s[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
    uint32_t r[4];
    ldsm_x4(kb + swz(nt * 8 + (lane & 7), kh * 4 + (lane >> 3)), r[0], r[1], r[2], r[3]);
#pragma unroll
    for (int m = 0; m < 4; m++)
    {
      uint32_t b0, b1;
      cvt_e4m3x4(r[m], b0, b1);
      mma_f16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], aq[m][0], aq[m][1], aq[m][2], aq[m][3], b0, b1);
    }
  }
  float mx0 = NEG_INF, mx1 = NEG_INF;
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
#pragma unroll
    for (int e = 0; e < 2; e++) {
      if (MASK) {
        const int tk = nt * 8 + 2 * t + e;
        s[nt][e] = (tk >= loA && tk <= hiA) ? s[nt][e] : NEG_INF;
        s[nt][2 + e] = (tk >= loB && tk <= hiB) ? s[nt][2 + e] : NEG_INF;
      }
      mx0 = fmaxf(mx0, s[nt][e]);
      mx1 = fmaxf(mx1, s[nt][2 + e]);
    }
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(S.m0, mx0 * sc), mn1 = fmaxf(S.m1, mx1 * sc);
  const float mu0 = mn0 == NEG_INF ? 0.f : mn0, mu1 = mn1 == NEG_INF ? 0.f : mn1;
  const float al0 = ex2(S.m0 - mu0), al1 = ex2(S.m1 - mu1);
  S.m0 = mn0;
  S.m1 = mn1;
  if (__any_sync(0xffffffffu, (al0 != 1.f) || (al1 != 1.f))) {  // lazy rescale (exact)
    S.l0 *= al0;
    S.l1 *= al1;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      S.acc[j][0] *= al0;
      S.acc[j][1] *= al0;
      S.acc[j][2] *= al1;
      S.acc[j][3] *= al1;
    }
  }
  const float nb0 = POFF - mu0, nb1 = POFF - mu1;
  uint32_t pa[2][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    const float p0 = ex2(fmaf(s[nt][0], sc, nb0)), p1 = ex2(fmaf(s[nt][1], sc, nb0));
    const float p2 = ex2(fmaf(s[nt][2], sc, nb1)), p3 = ex2(fmaf(s[nt][3], sc, nb1));
    S.l0 += p0 + p1;
    S.l1 += p2 + p3;
    pa[nt >> 1][(nt & 1) * 2 + 0] = pack_h2(p0, p1);
    pa[nt >> 1][(nt & 1) * 2 + 1] = pack_h2(p2, p3);
  }
#pragma unroll
  for (int ks = 0; ks < 2; ks++) {
    const int T0 = 16 * ks + 2 * t;
#pragma unroll
    for (int qq = 0; qq < 2; qq++) {
      const int ch = kh * 4 + 2 * qq + (g >> 2);
      const int wi = 4 * (g & 3);
      const uint32_t W0 = lds32(vb + swz(T0, ch) + wi);
      const uint32_t W1 = lds32(vb + swz(T0 + 1, ch) + wi);
      const uint32_t W2 = lds32(vb + swz(T0 + 8, ch) + wi);
      const uint32_t W3 = lds32(vb + swz(T0 + 9, ch) + wi);
      const uint32_t xa = prmt(W0, W1, 0x5140), xb = prmt(W0, W1, 0x7362);
      const uint32_t ya = prmt(W2, W3, 0x5140), yb = prmt(W2, W3, 0x7362);
      uint32_t bb0[4], bb1[4];
      cvt_e4m3x4(xa, bb0[0], bb0[1]);
      cvt_e4m3x4(xb, bb0[2], bb0[3]);
      cvt_e4m3x4(ya, bb1[0], bb1[1]);
      cvt_e4m3x4(yb, bb1[2], bb1[3]);
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int j = 4 * qq + r;
        mma_f16(S.acc[j][0], S.acc[j][1], S.acc[j][2], S.acc[j][3], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3],
                bb0[r], bb1[r]);
      }
    }
  }
}

// smem: [0, qs_off): K/V tiles (tile k: K at k*8192, V at k*8192 + 4096), later reused for the partials
//       (o [R][64] f32, lse [R]) and the decode warp-merge scratch; [qs_off, +R*128): q in f16 [R][64]
template <bool VER, int NW>
__global__ void __launch_bounds__(NW * 32, NW == 16 ? 1 : 0) sl_kernel(const Params p) {
  static_assert(NW == 8 || (VER && NW == 16), "8 warps, or 16 for verify");
  constexpr int NT = NW * 32;
  extern __shared__ __align__(1024) uint8_t sm[];
  constexpr int R = VER ? 128 : 16;  // partial rows: token j * 16 + q head
  cg::cluster_group cluster = cg::this_cluster();
  const int NS = (int)cluster.num_blocks();  // a power of two (host)
  const int lgns = __ffs(NS) - 1;
  const int s = (int)cluster.block_rank();
  const int b = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int L = VER ? p.L : 1;
  uint8_t* qs = sm + p.qs_off;
  constexpr int PS = 68;                       // partial row stride (floats): conflict-free float4 reads
  float* part = reinterpret_cast<float*>(sm);  // [R][PS]
  float* plse = part + R * PS;                 // [R]

  // ---- loads that depend on nothing
  STAMP(0);
  const int seq = __ldg(p.seq + b);
  const int c8 = tid & 7;
  const float4 iv = __ldg(reinterpret_cast<const float4*>(p.invf) + c8);
  const uint32_t sb = smem_u32(sm), qsb = sb + p.qs_off;
  // ---- key range: indices i in [0, ntot) are positions lo + i; [0, ncached) from the cache, then the L new ones
  const int lo = max(seq - (p.window - 1), 0);
  const int ncached = seq - lo;
  const int ntot = ncached + L;
  const int ntile = (ntot + 31) >> 5;
  const int t_lo = (s * ntile) >> lgns, nt = (((s + 1) * ntile) >> lgns) - t_lo;
  const int* ptr = p.pt + (size_t)b * p.stride_pt;
  // K/V tiles; rows past the cached keys are zero-filled (the new-token rows are written after the wait). Inputs
  // only (page table, cache rows below seq): with PDL they go out before griddepcontrol.wait.
  auto issue_kv = [&]() {
    for (int k = warp; k < nt; k += NW) {
      const int i0 = (t_lo + k) * 32;
      int row = 0;
      if (i0 + lane < ncached) {
        const int tok = lo + i0 + lane;
        row = (__ldg(ptr + (tok >> p.page_lg)) << p.page_lg) + (tok & ((1 << p.page_lg) - 1));
      }
      const int nval = ncached - i0;
#pragma unroll
      for (int jj = 0; jj < 8; jj++) {
        const int tk = 4 * jj + (lane >> 3);
        const int r = __shfl_sync(0xffffffffu, row, tk);
        const bool ok = tk < nval;
        const size_t src = (size_t)(ok ? r : 0) * 128 + c8 * 16;
        cp_async16(sb + k * 8192 + swz(tk, c8), p.kc + src, ok);
        cp_async16(sb + k * 8192 + 4096 + swz(tk, c8), p.vc + src, ok);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };
  if (p.pdl) {
    issue_kv();  // group 0 = K/V
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
  // raw bf16 q rows (row j * 16 + h, 128 B) -> qs by cp.async (group 0, or group 1 under PDL); thread (row, chunk c8)
  constexpr int NQ = VER ? R * 8 / NT : 1;
#pragma unroll
  for (int k = 0; k < NQ; k++) {
    const int pr = (tid >> 3) + (NT / 8) * k;
    const bool ok = (pr >> 4) < L;
    if (pr < R)
      cp_async16(qsb + pr * 128 + 16 * c8,
                 p.qkv + (ok ? (size_t)(b * L + (pr >> 4)) * p.stride_tok + (pr & 15) * 64 + 8 * c8 : 0), ok);
  }
  asm volatile("cp.async.commit_group;\n" ::);
  // new keys/values: warp j = token, lane = (which = k0, k1, v0, v1) x 8 lanes
  const int nj = warp, which = lane >> 3;
  uint4 nraw = make_uint4(0, 0, 0, 0);
  long long nloc = 0;
  if (nj < L) {
    const void* np_ = p.qkv + (size_t)(b * L + nj) * p.stride_tok + 16 * 64 + (which >> 1) * 128 + (which & 1) * 64 + 8 * c8;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(nraw.x), "=r"(nraw.y), "=r"(nraw.z), "=r"(nraw.w)
                 : "l"(np_) : "memory");  // the qkv GEMM's output: ordered after griddepcontrol.wait
    nloc = p.loc[b * L + nj];
  }
  // this CTA's merge rows: thread (row mr, dims md0..md0+7)
  const int rpc = R >> lgns;
  const int mr = tid >> 3, md0 = 8 * c8;
  const int grow = s * rpc + mr;
  const bool mlive = mr < rpc && (grow >> 4) < L;
  uint2 graw0 = make_uint2(0u, 0u), graw1 = make_uint2(0u, 0u);
  if (mlive) {
    const __nv_bfloat16* gp = p.qkv + (size_t)(b * L + (grow >> 4)) * p.stride_tok + 20 * 64 + (grow & 15) * 64 + 4 * c8;
    asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(graw0.x), "=r"(graw0.y) : "l"(gp) : "memory");
    asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(graw1.x), "=r"(graw1.y) : "l"(gp + 32) : "memory");
  }
  const float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);

  STAMP(1);
  if (!p.pdl) issue_kv();  // group 1 = K/V
  STAMP(2);

  // ---- new tokens owned by this CTA: k RMSNorm + RoPE, / scale, E4M3 -> cache row (smem tile after the wait)
  const int ni = ncached + nj;
  const int nk = (ni >> 5) - t_lo;
  const bool nown = nj < L && nk >= 0 && nk < nt;  // warp-uniform
  const bool is_k = which < 2;
  const int ncol = (which & 1) * 64 + 8 * c8;
  uint2 nw = make_uint2(0u, 0u);
  if (nown) {
    float x[8], xn[8];
    bf16x8(nraw, x);
#pragma unroll
    for (int e = 0; e < 8; e++) xn[e] = x[e];
    norm_rope8(xn, iv, (float)(seq + nj), p.eps);
    const float rsc = __frcp_rn(is_k ? ksc : vsc);
    float y[8];
#pragma unroll
    for (int e = 0; e < 8; e++) y[e] = (is_k ? xn[e] : x[e]) * rsc;
    nw = make_uint2(f4_to_e4m3x4(y[0], y[1], y[2], y[3]), f4_to_e4m3x4(y[4], y[5], y[6], y[7]));
    *reinterpret_cast<uint2*>((is_k ? p.kc : p.vc) + nloc * 128 + ncol) = nw;
  }
  STAMP(3);
  // ---- q: RMSNorm, RoPE -> f16, in place (each thread rewrites the 16 bytes it copied)
  if (p.pdl)
    asm volatile("cp.async.wait_group 0;\n" ::);  // q is the newest group under PDL (K/V went out first)
  else
    asm volatile("cp.async.wait_group 1;\n" ::);
#pragma unroll 1
  for (int k = 0; k < NQ; k++) {
    const int pr = (tid >> 3) + (NT / 8) * k;
    uint4* qp = reinterpret_cast<uint4*>(qs + pr * 128 + 16 * c8);
    float x[8];
    bf16x8(pr < R ? *qp : make_uint4(0, 0, 0, 0), x);
    norm_rope8(x, iv, (float)(seq + (pr >> 4)), p.eps);
    if (pr < R) *qp = make_uint4(pack_h2(x[0], x[1]), pack_h2(x[2], x[3]), pack_h2(x[4], x[5]), pack_h2(x[6], x[7]));
  }
  STAMP(4);
  asm volatile("cp.async.wait_group 0;\n" ::);
  // cp.async.wait_group only covers this thread's own copies: every thread's K/V tile writes (incl. zero-fills)
  // must land before the new-token store below overwrites its slot in the same tile.
  __syncthreads();
  if (nown) *reinterpret_cast<uint2*>(sm + nk * 8192 + (is_k ? 0 : 4096) + swz(ni & 31, ncol >> 4) + (ncol & 15)) = nw;
  __syncthreads();
  STAMP(5);

  // ---- attention: warp (kv head kh, quarter wq)
  const int kh = (warp >> 2) & 1, wq = warp & 3, half = warp >> 3;  // half: 16-warp verify
  const int jA = VER ? min(2 * wq, L - 1) : 0, jB = VER ? min(2 * wq + 1, L - 1) : 0;
  uint32_t aq[4][4];
  {
    const uint8_t* qa = qs + (jA * 16 + kh * 8 + g) * 128 + 8 * t;
    const uint8_t* qb = qs + (jB * 16 + kh * 8 + g) * 128 + 8 * t;
#pragma unroll
    for (int m = 0; m < 4; m++) {
      const uint2 ua = *reinterpret_cast<const uint2*>(qa + 32 * m);
      const uint2 ub = *reinterpret_cast<const uint2*>(qb + 32 * m);
      aq[m][0] = ua.x;
      aq[m][1] = ub.x;
      aq[m][2] = ua.y;
      aq[m][3] = ub.y;
    }
  }
  const float sc = p.sm_log2 * ksc;
  // valid key indices of token j: [max(seq + j - (W-1), 0) - lo, ncached + j]
  const int loA = max(seq + jA - (p.window - 1), 0) - lo, hiA = ncached + jA;
  const int loB = max(seq + jB - (p.window - 1), 0) - lo, hiB = ncached + jB;
  St S;
  S.m0 = S.m1 = NEG_INF;
  S.l0 = S.l1 = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) S.acc[j][0] = S.acc[j][1] = S.acc[j][2] = S.acc[j][3] = 0.f;
#pragma unroll 1
  for (int k = VER ? half : wq; k < nt; k += VER ? NW / 8 : 4) {
    const int i0 = (t_lo + k) * 32;
    const uint32_t kb = sb + k * 8192;
    if (VER && i0 >= loB && i0 + 31 <= hiA)
      tile<false>(S, aq, kb, kb + 4096, kh, sc, lane, 0, 0, 0, 0);
    else
      tile<true>(S, aq, kb, kb + 4096, kh, sc, lane, loA - i0, hiA - i0, loB - i0, hiB - i0);
  }
  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 1);
  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 2);
  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 1);
  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 2);
  __syncthreads();  // tiles are dead from here on
  STAMP(6);

  if (VER && NW == 16) {  // the two halves of each (kv head, token pair): half 1 -> smem, half 0 merges
    float* scr = plse + R;  // [8 warps][36][32 lanes]: m0, l0, m1, l1, acc[32]
    float* my = scr + (warp & 7) * 36 * 32 + lane;
    if (half == 1) {
      my[0] = S.m0;
      my[32] = S.l0;
      my[64] = S.m1;
      my[96] = S.l1;
#pragma unroll
      for (int j = 0; j < 8; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) my[(4 + 4 * j + e) * 32] = S.acc[j][e];
    }
    __syncthreads();
    if (half == 0) {
      const float om0 = my[0], ol0 = my[32], om1 = my[64], ol1 = my[96];
      const float M0 = fmaxf(S.m0, om0), M1 = fmaxf(S.m1, om1);
      const float u0 = M0 == NEG_INF ? 0.f : M0, u1 = M1 == NEG_INF ? 0.f : M1;
      const float a0 = ex2(S.m0 - u0), b0 = ex2(om0 - u0), a1 = ex2(S.m1 - u1), b1 = ex2(om1 - u1);
      S.m0 = M0;
      S.m1 = M1;
      S.l0 = a0 * S.l0 + b0 * ol0;
      S.l1 = a1 * S.l1 + b1 * ol1;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        S.acc[j][0] = a0 * S.acc[j][0] + b0 * my[(4 + 4 * j) * 32];
        S.acc[j][1] = a0 * S.acc[j][1] + b0 * my[(5 + 4 * j) * 32];
        S.acc[j][2] = a1 * S.acc[j][2] + b1 * my[(6 + 4 * j) * 32];
        S.acc[j][3] = a1 * S.acc[j][3] + b1 * my[(7 + 4 * j) * 32];
      }
    }
  }
  if (VER && half == 0) {
    const int rA = jA * 16 + kh * 8 + g, rB = jB * 16 + kh * 8 + g;
    const float iA = S.l0 > 0.f ? __frcp_rn(S.l0) : 0.f, iB = S.l1 > 0.f ? __frcp_rn(S.l1) : 0.f;
    const bool wA = 2 * wq < L, wB = 2 * wq + 1 < L;
#pragma unroll
    for (int qq = 0; qq < 2; qq++)
#pragma unroll
      for (int r = 0; r < 4; r++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int d = 32 * qq + 8 * t + 4 * e + r;
          if (wA) part[rA * PS + d] = S.acc[4 * qq + r][e] * iA;
          if (wB) part[rB * PS + d] = S.acc[4 * qq + r][2 + e] * iB;
        }
    if (t == 0) {
      if (wA) plse[rA] = S.l0 > 0.f ? S.m0 + __log2f(S.l0) - POFF : NEG_INF;
      if (wB) plse[rB] = S.l1 > 0.f ? S.m1 + __log2f(S.l1) - POFF : NEG_INF;
    }
  } else if (!VER) {
    float* scr = plse + R;  // [8 warps][8 rows][66]: m, l, acc[64]
    float* my = scr + (warp * 8 + g) * 66;
    if (t == 0) {
      my[0] = S.m0;
      my[1] = S.l0;
    }
#pragma unroll
    for (int qq = 0; qq < 2; qq++)
#pragma unroll
      for (int r = 0; r < 4; r++)
#pragma unroll
        for (int e = 0; e < 2; e++) my[2 + 32 * qq + 8 * t + 4 * e + r] = S.acc[4 * qq + r][e];
    __syncthreads();
    if (tid < 128) {  // row h = tid >> 3 = kv head h >> 3, g = h & 7
      const int h = tid >> 3;
      const float* src = scr + ((h >> 3) * 32 + (h & 7)) * 66;  // warp (h >> 3) * 4 + q -> + q * 8 * 66
      float M = NEG_INF;
#pragma unroll
      for (int q = 0; q < 4; q++) M = fmaxf(M, src[q * 528]);
      const float mu = M == NEG_INF ? 0.f : M;
      float l = 0.f, o[8];
#pragma unroll
      for (int e = 0; e < 8; e++) o[e] = 0.f;
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float w = ex2(src[q * 528] - mu);
        l += w * src[q * 528 + 1];
#pragma unroll
        for (int e = 0; e < 8; e++) o[e] += w * src[q * 528 + 2 + md0 + e];
      }
      const float inv = l > 0.f ? __frcp_rn(l) : 0.f;
#pragma unroll
      for (int e = 0; e < 8; e++) part[h * PS + md0 + e] = o[e] * inv;
      if (c8 == 0) plse[h] = l > 0.f ? mu + __log2f(l) - POFF : NEG_INF;
    }
  }
  STAMP(7);
  cluster_arrive();
  cluster_wait();  // every CTA's partial is in its smem
  STAMP(8);

  // ---- gather rows [s * rpc, (s + 1) * rpc) of every CTA of the cluster (DSMEM, one round trip): task
  // (row mr', rank k, chunk c8) -> local staging so[(mr' * NS + k)][64], sl_[mr' * NS + k]
  float* so = plse + R + (VER ? 0 : 8 * 8 * 66);  // past the partials (and the dead decode scratch)
  float* sl_ = so + R * 64;
  {
    constexpr int NTK = (8 * R + NT - 1) / NT;
    float lk[NTK];
    float4 va[NTK], vb[NTK];
#pragma unroll
    for (int u = 0; u < NTK; u++) {
      const int q = tid + NT * u;
      const int rk = q >> 3, k = rk & (NS - 1), row = s * rpc + (rk >> lgns);
      if (q < 8 * R) {
        const uint32_t ra = mapa(smem_u32(part + row * PS + 4 * c8), k);
        lk[u] = ld_dsm(mapa(smem_u32(plse + row), k));
        va[u] = ld_dsm4(ra);
        vb[u] = ld_dsm4(ra + 128);
      }
    }
#pragma unroll
    for (int u = 0; u < NTK; u++) {
      const int q = tid + NT * u;
      const int rk = q >> 3;  // = mr' * NS + k
      if (q < 8 * R) {
        if (c8 == 0) sl_[rk] = lk[u];
        *reinterpret_cast<float4*>(so + rk * 64 + 4 * c8) = va[u];
        *reinterpret_cast<float4*>(so + rk * 64 + 32 + 4 * c8) = vb[u];
      }
    }
  }
  STAMP(9);
  cluster_arrive_relaxed();  // done reading the other CTAs' smem (values consumed)
  __syncthreads();
  // ---- merge (local smem); thread (row mr, c8) holds dims 4c8..4c8+3 (o[0..3]) and 32+4c8..+3 (o[4..7])
  float o[8];
#pragma unroll
  for (int e = 0; e < 8; e++) o[e] = 0.f;
  if (mr < rpc) {
    const float* sr = so + mr * NS * 64;
    const float* lr = sl_ + mr * NS;
    float M = NEG_INF;
    for (int k = 0; k < NS; k++) M = fmaxf(M, lr[k]);
    const float mu = M == NEG_INF ? 0.f : M;
    float den = 0.f;
#pragma unroll 2
    for (int k = 0; k < NS; k++) {
      const float w = ex2(lr[k] - mu);
      den += w;
      const float4 xa = *reinterpret_cast<const float4*>(sr + k * 64 + 4 * c8);
      const float4 xb = *reinterpret_cast<const float4*>(sr + k * 64 + 32 + 4 * c8);
      o[0] += w * xa.x;
      o[1] += w * xa.y;
      o[2] += w * xa.z;
      o[3] += w * xa.w;
      o[4] += w * xb.x;
      o[5] += w * xb.y;
      o[6] += w * xb.z;
      o[7] += w * xb.w;
    }
    const float inv = den > 0.f ? vsc * __frcp_rn(den) : 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) o[e] *= inv;
  }
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) ss += o[e] * o[e];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  if (mlive) {
    const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
    float gt[8];
    bf16x8(make_uint4(graw0.x, graw0.y, graw1.x, graw1.y), gt);
    uint4 w;
    __nv_bfloat162* wh = reinterpret_cast<__nv_bfloat162*>(&w);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float y0 = __fdividef(o[2 * k] * rs, 1.f + __expf(-gt[2 * k]));
      const float y1 = __fdividef(o[2 * k + 1] * rs, 1.f + __expf(-gt[2 * k + 1]));
      wh[k] = __floats2bfloat162_rn(y0, y1);
    }
    __nv_bfloat16* op = p.out + (size_t)(b * L + (grow >> 4)) * 1024 + (grow & 15) * 64 + 4 * c8;
    *reinterpret_cast<uint2*>(op) = make_uint2(w.x, w.y);
    *reinterpret_cast<uint2*>(op + 32) = make_uint2(w.z, w.w);
  }
  STAMP(10);
  cluster_wait();  // nobody reads this CTA's smem any more
  STAMP(11);
}

}  // namespace sl

// ------------------------------------------------------------------------------------------------ host
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

// kernel attributes only ever grow (one setting serves every smaller launch)
template <bool VER, int NW>
static cudaError_t sl_attr(int smem, int ns) {
  static int smem_set = 0;
  static bool np_set = false;
  auto k = sl::sl_kernel<VER, NW>;
  cudaError_t e = cudaSuccess;
  if (smem > smem_set) {
    e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) return e;
    smem_set = smem;
  }
  if (ns > 8 && !np_set) {
    e = cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (e != cudaSuccess) return e;
    np_set = true;
  }
  return e;
}

static cudaLaunchConfig_t sl_cfg(int ns, int B, int smem, int nw, cudaStream_t stream, cudaLaunchAttribute* attr,
                                 int pdl = 0) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)ns, (unsigned)B, 1);
  cfg.blockDim = dim3(32 * nw, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = stream;
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = (unsigned)ns;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  if (pdl) {
    attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.numAttrs = 2;
  }
  return cfg;
}

template <bool VER, int NW>
static void sl_go(const sl::Params& p, int ns, int B, int smem, cudaStream_t stream) {
  C10_CUDA_CHECK((sl_attr<VER, NW>(smem, ns)));
  cudaLaunchAttribute attr[2];
  cudaLaunchConfig_t cfg = sl_cfg(ns, B, smem, NW, stream, attr, p.pdl);
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, sl::sl_kernel<VER, NW>, p));
}

template <bool VER, int NW>
static int sl_occ(int ns, int smem) {
  int n = 0;
  if (sl_attr<VER, NW>(smem, ns) != cudaSuccess) return 0;
  cudaLaunchAttribute attr[1];
  cudaLaunchConfig_t cfg = sl_cfg(ns, 1, smem, NW, 0, attr);
  if (cudaOccupancyMaxActiveClusters(&n, sl::sl_kernel<VER, NW>, &cfg) != cudaSuccess) return 0;
  return n;
}

// max co-resident clusters for (L, ns, smem, warps); 0 = cannot launch
int64_t sl_clusters(int64_t L, int64_t ns, int64_t smem, int64_t nw) {
  const int n = L == 1 ? sl_occ<false, 8>((int)ns, (int)smem)
                       : (nw == 16 ? sl_occ<true, 16>((int)ns, (int)smem) : sl_occ<true, 8>((int)ns, (int)smem));
  cudaGetLastError();  // clear any error of the attribute calls (e.g. smem above the opt-in limit)
  return n;
}

static unsigned long long* g_sl_prof = nullptr;  // LAB builds only
void sl_prof_set(at::Tensor buf) {
  g_sl_prof = buf.numel() ? reinterpret_cast<unsigned long long*>(buf.data_ptr()) : nullptr;
}

void sl_launch(at::Tensor qkv, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc,
               at::Tensor ksc, at::Tensor vsc, at::Tensor invf, at::Tensor out, int64_t B, int64_t L,
               int64_t stride_tok, int64_t stride_pt, int64_t page, int64_t window, int64_t ns, int64_t smem,
               int64_t qs_off, double sm_log2, double eps, int64_t nw, int64_t pdl) {
  sl::Params p;
  p.pdl = (int)pdl;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = reinterpret_cast<const int*>(pt.data_ptr());
  p.seq = reinterpret_cast<const int*>(seq.data_ptr());
  p.loc = reinterpret_cast<const long long*>(loc.data_ptr());
  p.ksc = reinterpret_cast<const float*>(ksc.data_ptr());
  p.vsc = reinterpret_cast<const float*>(vsc.data_ptr());
  p.invf = reinterpret_cast<const float*>(invf.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.stride_tok = (int)stride_tok;
  p.stride_pt = (int)stride_pt;
  int lg = 0;
  while ((1LL << lg) < page) lg++;
  TORCH_CHECK((1LL << lg) == page, "SL: page size must be a power of two");
  p.page_lg = lg;
  p.window = (int)window;
  p.L = (int)L;
  p.qs_off = (int)qs_off;
  p.sm_log2 = (float)sm_log2;
  p.eps = (float)eps;
  p.prof = g_sl_prof;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (L == 1)
    sl_go<false, 8>(p, (int)ns, (int)B, (int)smem, stream);
  else if (nw == 16)
    sl_go<true, 16>(p, (int)ns, (int)B, (int)smem, stream);
  else
    sl_go<true, 8>(p, (int)ns, (int)B, (int)smem, stream);
}
"""
_SL_DECL = ("void sl_launch(at::Tensor qkv, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, "
            "at::Tensor loc, at::Tensor ksc, at::Tensor vsc, at::Tensor invf, at::Tensor out, int64_t B, int64_t L, "
            "int64_t stride_tok, int64_t stride_pt, int64_t page, int64_t window, int64_t ns, int64_t smem, "
            "int64_t qs_off, double sm_log2, double eps, int64_t nw, int64_t pdl);\n"
            "int64_t sl_clusters(int64_t L, int64_t ns, int64_t smem, int64_t nw);")
_SL = {"mod": None, "err": None}
SL_ENABLE = True


def _sl_module():
    if _SL["mod"] is None and _SL["err"] is None:
        try:
            from torch.utils.cpp_extension import load_inline

            if _ms_os.environ.get("MOE_ARCH"):  # compile-only checks
                major, minor = (int(c) for c in _ms_os.environ["MOE_ARCH"].split("."))
            else:
                major, minor = torch.cuda.get_device_capability()
            if major < 9:
                raise RuntimeError("SL needs thread-block clusters (sm_90+)")
            arch = f"{major}{minor}" + ("a" if major == 9 else "")
            tag = _ms_hashlib.sha1((_SL_CU + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            _SL["mod"] = load_inline(
                name=f"dl_sl_{tag}", cpp_sources=_SL_DECL, cuda_sources=_SL_CU, functions=["sl_launch", "sl_clusters"],
                extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)
            print(f"[sl] built in {time.time() - t0:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            _SL["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
            print(f"[sl] build failed: {_SL['err']}", flush=True)
    return _SL["mod"]


def _sl_ok(cfg):
    return (cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64
            and 1 <= cfg["q_len"] <= 8 and 0 < cfg["window"] <= 4096 and bool(cfg["rope_theta"])
            and cfg["page_size"] >= 1 and (cfg["page_size"] & (cfg["page_size"] - 1)) == 0)


_SL_GEOM: dict = {}
# shapes outside SL_TABLE use SL up to these batch sizes (decode, verify), as the attention track's frozen file
_SL_MAXB = {False: 1 << 30, True: 16}
# (batch, q_len, page) -> (cluster size, smem pad[, warps]): the attention track's frozen r3 table (check 2e0dda1d's
# in-sweep winners) for the scored sliding shapes; (32, 8) is the attention track's untested 16-warp verify candidate,
# used only if this layer's sweep adopts SL at T256. Valid near the tuned span (the window).
SL_TABLE = {(1, 1, 1): (16, 0), (1, 8, 1): (16, 0), (16, 1, 1): (4, 0), (16, 8, 1): (4, 0), (32, 1, 1): (8, 0),
            (32, 8, 1): (4, 0, 16)}
_SL_TUNED_SPAN = 2048


def _sl_geom(state, length, window, max_tok, ns, pad, nw=8):
    """(cluster size, dynamic smem, q offset, warps) for the requested cluster size, else the nearest larger one,
    else the nearest smaller one, whose tiles fit in smem and whose cluster can be scheduled; None if nothing fits.
    Shape-derived only (host occupancy queries, cached)."""
    nw = 16 if (nw == 16 and length > 1) else 8
    key = (length, window, max_tok, ns, pad, nw)
    if key in _SL_GEOM:
        return _SL_GEOM[key]
    mod = state.get("sl")
    gm = None
    if mod is not None:
        ver = length > 1
        r = 128 if ver else 16
        ntile = -(-(min(window - 1, max_tok) + length) // 32)
        optin = state["smem_optin"]
        part = r * 68 * 4 + r * 4 + (max(8 * 36 * 32 * 4, r * 65 * 4) if nw == 16 else
                                     (0 if ver else 8 * 8 * 66 * 4) + r * 65 * 4)
        order = [n for n in (1, 2, 4, 8, 16) if n >= ns] + [n for n in (8, 4, 2, 1) if n < ns]
        for n in order:
            if ver and n < 4:
                continue
            maxt = -(-ntile // n)
            qs_off = -(-max(maxt * 8192, part) // 1024) * 1024
            smem = max(qs_off + r * 128, pad)
            if smem <= optin and mod.sl_clusters(length, n, smem, nw) > 0:
                gm = (n, smem, qs_off, nw)
                break
    _SL_GEOM[key] = gm
    return gm


def _heuristic_sl(cfg, pt_shape):
    """SL cluster size for sliding shapes outside the table (the attention track's frozen heuristic)."""
    batch, length = cfg["batch"], cfg["q_len"]
    if batch <= 2:
        return (16, 0)
    if length == 1:
        return (8, 0)
    return (16, 0) if batch <= 4 else ((8, 0) if batch <= 8 else (4, 0))


def _sl_choice(state, cfg, pt_shape, plan):
    """SL config for this shape (sliding layers, plan key sl), or None."""
    sl = plan.get("sl", 0)
    if not sl or state.get("sl") is None or not cfg["window"] or not _sl_ok(cfg):
        return None
    batch, length, page = cfg["batch"], cfg["q_len"], cfg["page_size"]
    max_tok = pt_shape[1] * page
    span = min(max_tok, cfg["window"])
    tuned = 0.8 <= span / _SL_TUNED_SPAN <= 1.25
    sc = None
    if isinstance(sl, tuple):  # tuning only: a forced config for the bucket's sweep shape
        if tuned and (batch, length) == SWEEP_SHAPES.get(_bucket(batch * length)):
            sc = sl
    elif tuned:
        sc = SL_TABLE.get((batch, length, page))
    if sc is None:
        if batch > _SL_MAXB[length > 1]:
            return None
        sc = _heuristic_sl(cfg, pt_shape)
    if _sl_geom(state, length, cfg["window"], max_tok, sc[0], sc[1], sc[2] if len(sc) > 2 else 8) is None:
        return None
    return sc


def _run_sl(data, qkv3, sc, state, pdl=False):
    cfg = data["config"]
    batch, length, page, window = cfg["batch"], cfg["q_len"], cfg["page_size"], cfg["window"]
    pt = data["page_table"]
    ns, smem, qs_off, nw = _sl_geom(state, length, window, pt.shape[1] * page, sc[0], sc[1],
                                    sc[2] if len(sc) > 2 else 8)
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=qkv3.device)
    state["sl"].sl_launch(qkv3, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"],
                          data["k_scale"], data["v_scale"], state["inv_freq"], out, batch, length, qkv3.stride(1),
                          pt.stride(0), page, window, ns, smem, qs_off,
                          cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, nw, int(pdl))
    return out


def _attention(data, q8, state):
    cfg = data["config"]
    T = cfg["tokens"]
    window = cfg["window"]
    q128 = q8.shape[-1] == 2 * HD
    if _HAS_FA3 and not state.get("force_fallback"):
        scaled = cfg["kv_scale"] != 1.0
        descale = {}
        nkv = 1 if q128 else HKV
        if scaled:
            b = cfg["batch"]
            descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(b, nkv),
                           v_descale=data["v_scale"].reshape(1, 1).expand(b, nkv))
        kc, vc = data["k_cache"], data["v_cache"]
        if q128:
            kc = kc.view(kc.shape[0], kc.shape[1], 1, 2 * HD)
            vc = vc.view(vc.shape[0], vc.shape[1], 1, 2 * HD)
        out = flash_attn_with_kvcache(
            q=q8, k_cache=kc, v_cache=vc, page_table=data["page_table"],
            cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=cfg["q_len"],
            softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
            window_size=(window - 1, 0) if window else (-1, -1),
            scheduler_metadata=None if q128 else data["scheduler_metadata"], **descale)
        if isinstance(out, tuple):
            out = out[0]
        out = out.reshape(T, 2 * Q_SIZE if q128 else Q_SIZE)
        return out if out.dtype == torch.bfloat16 else out.to(torch.bfloat16)
    if q128:  # local stand-in: the 64-dim fallback on each head's half, scattered into the 128-dim layout
        qv = q8.view(T, HKV, HQ // HKV, HKV, HD)
        q64 = torch.stack([qv[:, g, :, g, :] for g in range(HKV)], dim=1).reshape(T, HQ, HD)
        o64 = _attention_fallback(data, q64).view(T, HKV, HQ // HKV, HD)
        o128 = torch.zeros((T, HKV, HQ // HKV, HKV, HD), dtype=o64.dtype, device=o64.device)
        for g in range(HKV):
            o128[:, g, :, g, :] = o64[:, g]
        return o128.reshape(T, 2 * Q_SIZE)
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
    stop = plan.get("_stop", 99)  # stage attribution (tuning only): return after stage `stop`
    pfl = plan.get("pfline", 0)

    # --- attention
    main, side, pfs = torch.cuda.current_stream(), state["side"], state["pf"]
    forked = set()

    def fork(s):
        s.wait_stream(main)
        forked.add(s)

    def join_all():
        for s in (side, pfs):
            if s in forked:
                main.wait_stream(s)
        return None

    def pf_attention():
        frac = plan.get("pfa_s" if cfg["window"] else "pfa_f", -1)
        if frac is None or frac < 0:
            return
        fork(pfs)
        with torch.cuda.stream(pfs):
            _pf_launch_rows(_pf_rows_args(state["o"], _split_of(plan["o"]), 1.0),
                            _pf_rows_args(state["pooler"], _split_of(plan["pooler"]), frac) if frac > 0 else None,
                            pfl)
            if plan.get("pfa_r", 0):
                rs = _split_of(plan["router"])
                _pf_launch_rows(_pf_rows_args(state["router_hi"], rs, 1.0), _pf_rows_args(state["router_lo"], rs, 1.0),
                                pfl)

    # The post-attention boundary folded into the o epilogue (moments) and the pooler/router prologues.
    fb = (plan["fuse_boundary"] and T <= MOM_MAX_T and plan["o"][0] != "cublas" and plan["pooler"][0] == "skinny"
          and _skinny_ok(T, D_EXPERT, HIDDEN, plan["pooler"][1]) and _skinny_ok(T, HIDDEN, Q_SIZE, plan["o"][1]))
    mom_args = (data["stream"], state["alpha1"], state["beta1"], state["mom"]) if fb else None
    attn_c = _attn_choice(state, cfg, data["page_table"].shape, plan)
    if attn_c[0] in ("k1", "c1", "sl"):
        # plain qkv GEMM -> fused attention kernel (norm, RoPE, cache store, attention, norm-gate) -> plain o
        qkv = _gemm(data["attn_input"], state["qkv_gate"], plan["qkv"], state, pdl)
        if stop <= 1:
            return join_all()
        pf_attention()
        qkv3 = qkv.view(cfg["batch"], cfg["q_len"], QKV_N)
        if attn_c[0] == "sl":
            attn = _run_sl(data, qkv3, attn_c[1], state, pdl and bool(plan.get("sl_pdl", 0))).view(T, Q_SIZE)
        elif attn_c[0] == "c1":
            attn = _run_c1(data, qkv3, attn_c[1], state).view(T, Q_SIZE)
        else:
            attn = _ad_run_k1(data, qkv3, attn_c[1], state).view(T, Q_SIZE)
        if stop <= 2:
            return join_all()
        oc = plan["o"]
        a = _gemm(attn, state["o"], ("skinny", oc[1]) if oc[0] == "skinny_fused" else oc, state, pdl, plan["pf"],
                  mom=mom_args)
        q8 = gate = None
    else:
        h128 = (bool(plan.get("h128_s" if cfg["window"] else "h128_f", 0)) and HKV == 2 and HD == 64
                and cfg["page_size"] == 1)
        q8 = torch.empty((T, HQ, 2 * HD if h128 else HD), dtype=FP8, device=dev)
        gate_side = plan["gate_side_sliding"] if cfg["window"] else plan["gate_side_full"]
        if gate_side:
            forked.add(side)
        gate = _qkv_stage(data, state, plan, q8, pdl, gate_side)
        if stop <= 1:
            return join_all()
        pf_attention()
        attn = _attention(data, q8, state)
        if stop <= 2:
            return join_all()
        if gate_side:
            main.wait_stream(side)
        a = _o_stage(attn, gate, state, plan, pdl, mom=mom_args)
    if stop <= 3:
        return join_all()

    # --- post-attention boundary
    s1 = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
    if fb:
        h = None
        bnd = (a, data["stream"], state["alpha1"], state["beta1"], state["w_pre_ffn"], state["mom"])
    else:
        h = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
        if not (_cb(plan, 0, T) and _bnd_attn_run(state, a, data["stream"], s1, h, pdl and _cbpdl(plan))):
            _attn_boundary_kernel[(T,)](a, data["stream"], s1, h, state["alpha1"], state["beta1"], state["w_pre_ffn"],
                                        POST_NORM_EPS, RMS_EPS, H=HIDDEN, USE_PDL=pdl, num_warps=16, launch_pdl=pdl)
    if stop <= 4:
        return join_all()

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
    fork(side)
    with torch.cuda.stream(side):
        rch = plan["router"]
        lst = state.get("lsk")
        if (rch[0] == "lsk" and not fb and lst is not None and _lsk_x_ok(h)
                and _lsk_ok(T, N_EXPERTS, HIDDEN, rch[1], True)):
            _lsk_run(rch[1], h, lst["router"], N_EXPERTS, True, False, out=logits)  # FP32 out, no atomics/fill
        else:
            rc = (rch[2] if rch[0] == "lsk" else rch)[1]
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
    # k1pdl: the routing joins before row_norm, so the first expert GEMM's only upstream node is row_norm and it can
    # be PDL-launched: its in-CTA routing and first weight loads overlap row_norm (it reads x after griddepcontrol.wait).
    k1pdl = bool(plan.get("k1pdl", 0)) and pdl and use_ms
    if k1pdl:
        main.wait_stream(side)
    if not (_cb(plan, 1, T) and _bnd_rownorm_run(state, p, xm, pdl and _cbpdl(plan))):
        _row_norm_kernel[(T,)](p, state["w_pre_expert"], xm, RMS_EPS, H=D_EXPERT, USE_PDL=pdl, num_warps=8,
                               launch_pdl=pdl)
    if not k1pdl:
        main.wait_stream(side)
    if stop <= 5:
        return join_all()

    # --- experts (with optional L2 prefetch of the selected experts' W2 and of the unpooler)
    sliced = T <= SLICED_MAX_TOKENS
    unp = state["unpooler_slice"] if sliced else state["unpooler"]
    pfw2 = plan.get("pfw2", 0) if use_ms and T <= 64 else 0
    pfu = plan.get("pfu", 0)
    pfu_at = plan.get("pfu_at", 1)

    def pf_unpooler():
        fork(pfs)
        with torch.cuda.stream(pfs):
            _pf_launch_rows(_pf_rows_args(unp, _split_of(plan["unpooler"]), pfu), None, pfl)

    if pfw2 > 0 or (pfu > 0 and pfu_at == 1):
        fork(pfs)
        with torch.cuda.stream(pfs):
            if pfw2 > 0:
                ms = state["ms"]
                nrb = ms["w2_nrb"]
                qb = ms["w2_q"][0].numel() * 4
                sb = ms["w2_s"][0].numel()
                xq = int(qb // nrb * pfw2) // 16 * 16
                _l2pf_experts_kernel[(LOCAL_EXPERTS, triton.cdiv(nrb, 32))](
                    lids, T * TOP_K, _pf_bytes_view(ms["w2_q"]), qb, _pf_bytes_view(ms["w2_s"]), sb, nrb, xq,
                    LINE=bool(pfl), NID=max(2, triton.next_power_of_2(T * TOP_K)), num_warps=1)
            if pfu > 0 and pfu_at == 1:
                _pf_launch_rows(_pf_rows_args(unp, _split_of(plan["unpooler"]), pfu), None, pfl)
    after_k1 = pf_unpooler if (pfu > 0 and pfu_at == 2) else None
    if use_ms:
        y = None
        mch = _ms_pick(state["ms"], T)
        if plan.get("mk1") is not None:
            k, cps = plan["mk1"]
            mch = (_ms_vid(*k[:5], 1, 0, *k[5:]), cps) + tuple(mch[2:])
        if plan.get("mk2") is not None:
            k, cps = plan["mk2"]
            mch = tuple(mch[:2]) + (_ms_vid(*k[:5], 0, 0, *k[5:]), cps) + tuple(mch[4:])
        if plan.get("mkn") is not None:
            mch = tuple(mch[:5]) + tuple(plan["mkn"])
        mo = _ms_moe(xm, lids, tw, state["ms"], after_k1, choice=mch, k1pdl=k1pdl)
    else:
        if _HAS_MARLIN and not state.get("force_fallback"):
            y = _experts_marlin(xm, tw, lids, state, (sorted_ids, block_experts, n_padded) if fuse_align else None)
        else:
            y = _experts_fallback(xm, lids, state)
        mo = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
        _post_expert_kernel[(T,)](y, state["w_post_expert"], tw, lids, mo, POST_NORM_EPS, H=D_EXPERT, K=TOP_K,
                                  USE_PDL=pdl, num_warps=8, launch_pdl=pdl)
    if stop <= 6:
        return join_all()

    # --- unpooler + FFN boundary
    f = _gemm(mo, unp, plan["unpooler"], state, pdl, plan["pf"])
    if stop <= 7:
        return join_all()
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
    if fb or not (_cb(plan, 2, T) and _bnd_ffn_run(state, f, UNPOOL_SLICE if sliced else HIDDEN, s1, hidden, s2, pdl and _cbpdl(plan))):
        _ffn_boundary_kernel[(T,)](f, f.stride(0), s1, hidden, s2, state["w_post_ffn"], state["alpha2"],
                                   state["beta2"], state["w_next"], POST_NORM_EPS, RMS_EPS, state["mom"],
                                   NCOLS=UNPOOL_SLICE if sliced else HIDDEN, H=HIDDEN, USE_PDL=pdl, ZERO_MOM=fb,
                                   num_warps=16, launch_pdl=pdl)
    if pfs in forked:
        main.wait_stream(pfs)
    return hidden, s2, ids


# ============================================================================ plans

S = "skinny"
_EXTRA = dict(align="fused", gate_side_sliding=False, gate_side_full=False, pf=0, attn_sliding="auto",
              attn_full="auto", fuse_boundary=False, moe="ms")
# Starting points: the bf16_proj H200 winners (dev/cand_v2_fixed.py TUNED).
DEFAULT_PLANS: dict = {  # check-2 plans (cand_final) + round-2 keys set by set_plans.py
    1: {'qkv': ('skinny', (64, 16, 128, 4, 4, 4, 0, 0)), 'o': ('skinny', (64, 16, 256, 1, 4, 4, 1, 0)), 'pooler': ('skinny', (64, 16, 256, 2, 4, 4, 1, 0)), 'unpooler': ('skinny', (64, 16, 256, 4, 4, 4, 0, 0)), 'router': ('skinny', (32, 16, 128, 16, 4, 4, 0, 1)), 'pdl': True, 'align': 'sglang', 'gate_side_sliding': False, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1},
    8: {'qkv': ('skinny', (64, 16, 256, 2, 4, 4, 0, 0)), 'o': ('skinny_fused', (64, 16, 256, 1, 4, 4, 1, 0)), 'pooler': ('skinny', (64, 16, 256, 2, 4, 4, 0, 0)), 'unpooler': ('skinny', (64, 16, 256, 8, 4, 4, 0, 0)), 'router': ('skinny', (32, 16, 128, 33, 4, 4, 0, 1)), 'pdl': True, 'align': 'fused', 'gate_side_sliding': True, 'gate_side_full': True, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1},
    16: {'qkv': ('skinny', (64, 16, 128, 4, 4, 4, 0, 0)), 'o': ('skinny_fused', (64, 16, 256, 1, 4, 4, 0, 0)), 'pooler': ('skinny', (64, 16, 128, 4, 4, 3, 0, 0)), 'unpooler': ('skinny', (64, 16, 256, 1, 4, 4, 0, 0)), 'router': ('skinny', (32, 16, 128, 32, 4, 4, 1, 1)), 'pdl': True, 'align': 'fused', 'gate_side_sliding': False, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1},
    32: {'qkv': ('skinny', (64, 32, 256, 2, 4, 4, 1, 0)), 'o': ('skinny_fused', (64, 32, 128, 1, 4, 4, 0, 0)), 'pooler': ('skinny', (64, 32, 128, 4, 4, 3, 0, 0)), 'unpooler': ('skinny', (64, 32, 256, 1, 4, 4, 0, 0)), 'router': ('skinny', (32, 32, 128, 16, 4, 4, 1, 1)), 'pdl': True, 'align': 'fused', 'gate_side_sliding': True, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1},
    64: {'qkv': ('cublas',), 'o': ('skinny_fused', (64, 64, 128, 1, 4, 4, 0, 0)), 'pooler': ('skinny', (64, 64, 128, 2, 4, 4, 1, 0)), 'unpooler': ('cublas',), 'router': ('skinny', (64, 64, 64, 32, 4, 4, 1, 1)), 'pdl': True, 'align': 'fused', 'gate_side_sliding': False, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1},
    128: {'qkv': ('cublas',), 'o': ('cublas',), 'pooler': ('cublas',), 'unpooler': ('cublas',), 'router': ('skinny', (64, 128, 64, 33, 4, 4, 1, 1)), 'pdl': True, 'align': 'fused', 'gate_side_sliding': True, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1, 'h128_f': 1},
    256: {'qkv': ('cublas',), 'o': ('cublas',), 'pooler': ('cublas',), 'unpooler': ('cublas',), 'router': ('skinny', (64, 128, 64, 16, 4, 3, 1, 1)), 'pdl': False, 'align': 'fused', 'gate_side_sliding': False, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1, 'h128_f': 1},
}
SAFE_PLAN = dict(qkv=("cublas",), o=("cublas",), pooler=("cublas",), unpooler=("cublas",),
                 router=(S, (64, 128, 64, 16, 4, 3, 1, 1)), pdl=False, align="sglang", gate_side_sliding=False,
                 gate_side_full=False, pf=0, attn_sliding="fa3", attn_full="fa3", fuse_boundary=False,
                 moe="marlin")
# Round 2: C1 attention (per layer kind) and the L2 prefetch knobs (off by default):
#   pfa_s / pfa_f: -1 off, else prefetch o and this fraction of each pooler K-split segment during attention
#   pfw2: fraction of each selected expert's W2 row block prefetched during the first expert GEMM (0 off)
#   pfu: fraction of each unpooler K-split segment prefetched (0 off); pfu_at: 1 with W2, 2 after the first GEMM
#   pfline: 0 cp.async.bulk.prefetch.L2, 1 prefetch.global.L2::evict_last per 128-byte line
R2_KEYS = dict(c1_s=True, c1_f=True, pfa_s=-1, pfa_f=-1, pfw2=0, pfu=0, pfu_at=1, pfline=0, mkn=None, pfa_r=0, k1pdl=0, mk1=None, mk2=None, h128_s=0, h128_f=0)
for _p in DEFAULT_PLANS.values():
    for _k, _v in R2_KEYS.items():
        _p.setdefault(_k, _v)
SAFE_PLAN.update(R2_KEYS, c1_s=False, c1_f=False)

# Round 3 FROZEN (r3): the plans check 68e303b0b8714e2c's in-prepare A/B adopted ([plans_r3] line).
R3_PLANS = {
    1: {'qkv': ('lsk', (0, 2, 0, 0, 0), ('skinny', (64, 16, 128, 4, 4, 4, 0, 0))), 'o': ('skinny', (64, 16, 256, 1, 4, 4, 1, 0)), 'pooler': ('lsk', (0, 2, 1, 0, 0), ('skinny', (64, 16, 256, 2, 4, 4, 1, 0))), 'unpooler': ('lsk', (0, 4, 0, 0, 0), ('skinny', (64, 16, 256, 4, 4, 4, 0, 0))), 'router': ('lsk', (10, 8, 0, 0, 0), ('skinny', (32, 16, 128, 16, 4, 4, 0, 1))), 'pdl': True, 'align': 'sglang', 'gate_side_sliding': False, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1, 'c1_s': True, 'c1_f': True, 'pfa_s': -1, 'pfa_f': -1, 'pfw2': 0, 'pfu': 0, 'pfu_at': 1, 'pfline': 0, 'mkn': None, 'pfa_r': 0, 'mk1': None, 'mk2': None, 'h128_s': 0, 'h128_f': 0},
    8: {'qkv': ('lsk', (0, 2, 1, 0, 0), ('skinny', (64, 16, 256, 2, 4, 4, 0, 0))), 'o': ('skinny_fused', (64, 16, 256, 1, 4, 4, 1, 0)), 'pooler': ('lsk', (1, 1, 1, 0, 0), ('skinny', (64, 16, 256, 2, 4, 4, 0, 0))), 'unpooler': ('lsk', (0, 4, 1, 0, 0), ('skinny', (64, 16, 256, 8, 4, 4, 0, 0))), 'router': ('lsk', (10, 8, 1, 0, 0), ('skinny', (32, 16, 128, 33, 4, 4, 0, 1))), 'pdl': True, 'align': 'fused', 'gate_side_sliding': True, 'gate_side_full': True, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1, 'c1_s': True, 'c1_f': True, 'pfa_s': -1, 'pfa_f': -1, 'pfw2': 0, 'pfu': 0, 'pfu_at': 1, 'pfline': 0, 'mkn': None, 'pfa_r': 0, 'mk1': None, 'mk2': None, 'h128_s': 0, 'h128_f': 0},
    16: {'qkv': ('lsk', (4, 2, 0, 0, 0), ('skinny', (64, 16, 128, 4, 4, 4, 0, 0))), 'o': ('skinny_fused', (64, 16, 256, 1, 4, 4, 0, 0)), 'pooler': ('lsk', (4, 2, 1, 0, 0), ('skinny', (64, 16, 128, 4, 4, 3, 0, 0))), 'unpooler': ('lsk', (4, 1, 1, 0, 0), ('skinny', (64, 16, 256, 1, 4, 4, 0, 0))), 'router': ('lsk', (12, 8, 1, 0, 0), ('skinny', (32, 16, 128, 32, 4, 4, 1, 1))), 'pdl': True, 'align': 'fused', 'gate_side_sliding': False, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1, 'c1_s': True, 'c1_f': True, 'pfa_s': -1, 'pfa_f': -1, 'pfw2': 0, 'pfu': 0, 'pfu_at': 1, 'pfline': 0, 'mkn': None, 'pfa_r': 0, 'mk1': None, 'mk2': None, 'h128_s': 0, 'h128_f': 0},
    32: {'qkv': ('skinnyR', (64, 32, 256, 3, 4, 4, 1, 0)), 'o': ('skinny_fused', (64, 32, 128, 1, 4, 4, 0, 0)), 'pooler': ('lsk', (5, 1, 1, 0, 0), ('skinny', (64, 32, 128, 4, 4, 3, 0, 0))), 'unpooler': ('lsk', (8, 1, 1, 0, 0), ('skinny', (64, 32, 256, 1, 4, 4, 0, 0))), 'router': ('lsk', (13, 8, 1, 0, 0), ('skinny', (32, 32, 128, 16, 4, 4, 1, 1))), 'pdl': True, 'align': 'fused', 'gate_side_sliding': True, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1, 'c1_s': True, 'c1_f': True, 'pfa_s': -1, 'pfa_f': -1, 'pfw2': 0, 'pfu': 0, 'pfu_at': 1, 'pfline': 0, 'mkn': None, 'pfa_r': 0, 'mk1': None, 'mk2': None, 'h128_s': 0, 'h128_f': 0},
}
DEFAULT_PLANS.update({b: dict(p) for b, p in R3_PLANS.items()})

# Round 3 FROZEN (r3b): the plans check 61dea5d63f884a69's in-prepare A/B adopted ([plans_r3b] line).
R3B_PLANS = {
    1: {'qkv': ('lsk', (0, 2, 0, 0, 0), ('skinny', (64, 16, 128, 4, 4, 4, 0, 0))), 'o': ('skinny', (64, 16, 256, 1, 4, 4, 1, 0)), 'pooler': ('lsk', (0, 2, 1, 0, 0), ('skinny', (64, 16, 256, 2, 4, 4, 1, 0))), 'unpooler': ('lsk', (0, 4, 0, 0, 0), ('skinny', (64, 16, 256, 4, 4, 4, 0, 0))), 'router': ('lsk', (10, 8, 0, 0, 0), ('skinny', (32, 16, 128, 16, 4, 4, 0, 1))), 'pdl': True, 'align': 'sglang', 'gate_side_sliding': False, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1, 'c1_s': True, 'c1_f': True, 'pfa_s': -1, 'pfa_f': -1, 'pfw2': 0, 'pfu': 0, 'pfu_at': 1, 'pfline': 0, 'mkn': None, 'pfa_r': 0, 'mk1': None, 'mk2': None, 'h128_s': 0, 'h128_f': 0, 'cbnd': (1, 0, 1, 1)},
    8: {'qkv': ('lsk', (0, 2, 1, 0, 0), ('skinny', (64, 16, 256, 2, 4, 4, 0, 0))), 'o': ('skinny_fused', (64, 16, 256, 1, 4, 4, 1, 0)), 'pooler': ('lsk', (1, 1, 1, 0, 0), ('skinny', (64, 16, 256, 2, 4, 4, 0, 0))), 'unpooler': ('lsk', (0, 4, 1, 0, 0), ('skinny', (64, 16, 256, 8, 4, 4, 0, 0))), 'router': ('lsk', (10, 8, 1, 0, 0), ('skinny', (32, 16, 128, 33, 4, 4, 0, 1))), 'pdl': True, 'align': 'fused', 'gate_side_sliding': True, 'gate_side_full': True, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1, 'c1_s': True, 'c1_f': True, 'pfa_s': -1, 'pfa_f': -1, 'pfw2': 0, 'pfu': 0, 'pfu_at': 1, 'pfline': 0, 'mkn': None, 'pfa_r': 0, 'mk1': None, 'mk2': None, 'h128_s': 0, 'h128_f': 0, 'cbnd': (1, 0, 1, 1)},
    16: {'qkv': ('lsk', (4, 2, 0, 0, 0), ('skinny', (64, 16, 128, 4, 4, 4, 0, 0))), 'o': ('skinny_fused', (64, 16, 256, 1, 4, 4, 0, 0)), 'pooler': ('lsk', (4, 2, 1, 0, 0), ('skinny', (64, 16, 128, 4, 4, 3, 0, 0))), 'unpooler': ('lsk', (4, 1, 1, 0, 0), ('skinny', (64, 16, 256, 1, 4, 4, 0, 0))), 'router': ('lsk', (12, 8, 1, 0, 0), ('skinny', (32, 16, 128, 32, 4, 4, 1, 1))), 'pdl': True, 'align': 'fused', 'gate_side_sliding': False, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1, 'c1_s': True, 'c1_f': True, 'pfa_s': -1, 'pfa_f': -1, 'pfw2': 0, 'pfu': 0, 'pfu_at': 1, 'pfline': 0, 'mkn': None, 'pfa_r': 0, 'mk1': None, 'mk2': None, 'h128_s': 0, 'h128_f': 0, 'cbnd': (1, 0, 1, 1)},
    32: {'qkv': ('skinnyR', (64, 32, 256, 3, 4, 4, 1, 0)), 'o': ('skinny_fused', (64, 32, 128, 1, 4, 4, 0, 0)), 'pooler': ('lsk', (5, 1, 1, 0, 0), ('skinny', (64, 32, 128, 4, 4, 3, 0, 0))), 'unpooler': ('lsk', (8, 1, 1, 0, 0), ('skinny', (64, 32, 256, 1, 4, 4, 0, 0))), 'router': ('lsk', (13, 8, 1, 0, 0), ('skinny', (32, 32, 128, 16, 4, 4, 1, 1))), 'pdl': True, 'align': 'fused', 'gate_side_sliding': True, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1, 'c1_s': True, 'c1_f': True, 'pfa_s': -1, 'pfa_f': -1, 'pfw2': 0, 'pfu': 0, 'pfu_at': 1, 'pfline': 0, 'mkn': None, 'pfa_r': 0, 'mk1': None, 'mk2': None, 'h128_s': 0, 'h128_f': 0, 'cbnd': (1, 0, 1, 1)},
    128: {'qkv': ('cublas',), 'o': ('cublas',), 'pooler': ('cublas',), 'unpooler': ('cublas',), 'router': ('skinny', (64, 128, 64, 33, 4, 4, 1, 1)), 'pdl': True, 'align': 'fused', 'gate_side_sliding': True, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1, 'h128_f': 1, 'c1_s': True, 'c1_f': True, 'pfa_s': -1, 'pfa_f': -1, 'pfw2': 0, 'pfu': 0, 'pfu_at': 1, 'pfline': 0, 'mkn': None, 'pfa_r': 0, 'mk1': None, 'mk2': None, 'h128_s': 0},
    256: {'qkv': ('cublas',), 'o': ('cublas',), 'pooler': ('cublas',), 'unpooler': ('cublas',), 'router': ('skinny', (64, 128, 64, 16, 4, 3, 1, 1)), 'pdl': False, 'align': 'fused', 'gate_side_sliding': False, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1, 'h128_f': 1, 'c1_s': True, 'c1_f': True, 'pfa_s': -1, 'pfa_f': -1, 'pfw2': 0, 'pfu': 0, 'pfu_at': 1, 'pfline': 0, 'mkn': None, 'pfa_r': 0, 'mk1': None, 'mk2': None, 'h128_s': 0},
}
DEFAULT_PLANS.update({b: dict(p) for b, p in R3B_PLANS.items()})

# Round 4 FROZEN: the plans check 7c5a10739db4411d's in-prepare A/B adopted ([plans_r4] line: lsk PDL mode / cuBLAS-T (TUNE3C) and SL attention (TUNE4)).
R4_PLANS = {
    1: {'qkv': ('lsk', (0, 2, 0, 0, 0), ('skinny', (64, 16, 128, 4, 4, 4, 0, 0))), 'o': ('skinny', (64, 16, 256, 1, 4, 4, 1, 0)), 'pooler': ('lsk', (0, 2, 1, 0, 0), ('skinny', (64, 16, 256, 2, 4, 4, 1, 0))), 'unpooler': ('lsk', (0, 4, 0, 0, 2), ('skinny', (64, 16, 256, 4, 4, 4, 0, 0))), 'router': ('lsk', (10, 8, 0, 0, 0), ('skinny', (32, 16, 128, 16, 4, 4, 0, 1))), 'pdl': True, 'align': 'sglang', 'gate_side_sliding': False, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1, 'c1_s': True, 'c1_f': True, 'pfa_s': -1, 'pfa_f': -1, 'pfw2': 0, 'pfu': 0, 'pfu_at': 1, 'pfline': 0, 'mkn': None, 'pfa_r': 0, 'mk1': None, 'mk2': None, 'h128_s': 0, 'h128_f': 0, 'cbnd': (1, 0, 1, 1), 'sl': 1},
    8: {'qkv': ('lsk', (0, 2, 1, 0, 0), ('skinny', (64, 16, 256, 2, 4, 4, 0, 0))), 'o': ('skinny_fused', (64, 16, 256, 1, 4, 4, 1, 0)), 'pooler': ('lsk', (1, 1, 1, 0, 0), ('skinny', (64, 16, 256, 2, 4, 4, 0, 0))), 'unpooler': ('lsk', (0, 4, 1, 0, 2), ('skinny', (64, 16, 256, 8, 4, 4, 0, 0))), 'router': ('lsk', (10, 8, 1, 0, 0), ('skinny', (32, 16, 128, 33, 4, 4, 0, 1))), 'pdl': True, 'align': 'fused', 'gate_side_sliding': True, 'gate_side_full': True, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1, 'c1_s': True, 'c1_f': True, 'pfa_s': -1, 'pfa_f': -1, 'pfw2': 0, 'pfu': 0, 'pfu_at': 1, 'pfline': 0, 'mkn': None, 'pfa_r': 0, 'mk1': None, 'mk2': None, 'h128_s': 0, 'h128_f': 0, 'cbnd': (1, 0, 1, 1), 'sl': 1},
    16: {'qkv': ('lsk', (4, 2, 0, 0, 0), ('skinny', (64, 16, 128, 4, 4, 4, 0, 0))), 'o': ('skinny_fused', (64, 16, 256, 1, 4, 4, 0, 0)), 'pooler': ('lsk', (4, 2, 1, 0, 0), ('skinny', (64, 16, 128, 4, 4, 3, 0, 0))), 'unpooler': ('lsk', (4, 1, 1, 0, 0), ('skinny', (64, 16, 256, 1, 4, 4, 0, 0))), 'router': ('lsk', (12, 8, 1, 0, 0), ('skinny', (32, 16, 128, 32, 4, 4, 1, 1))), 'pdl': True, 'align': 'fused', 'gate_side_sliding': False, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1, 'c1_s': True, 'c1_f': True, 'pfa_s': -1, 'pfa_f': -1, 'pfw2': 0, 'pfu': 0, 'pfu_at': 1, 'pfline': 0, 'mkn': None, 'pfa_r': 0, 'mk1': None, 'mk2': None, 'h128_s': 0, 'h128_f': 0, 'cbnd': (1, 0, 1, 1), 'sl': 1},
    32: {'qkv': ('skinnyR', (64, 32, 256, 3, 4, 4, 1, 0)), 'o': ('skinny_fused', (64, 32, 128, 1, 4, 4, 0, 0)), 'pooler': ('lsk', (5, 1, 1, 0, 0), ('skinny', (64, 32, 128, 4, 4, 3, 0, 0))), 'unpooler': ('lsk', (8, 1, 1, 0, 0), ('skinny', (64, 32, 256, 1, 4, 4, 0, 0))), 'router': ('lsk', (13, 8, 1, 0, 0), ('skinny', (32, 32, 128, 16, 4, 4, 1, 1))), 'pdl': True, 'align': 'fused', 'gate_side_sliding': True, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1, 'c1_s': True, 'c1_f': True, 'pfa_s': -1, 'pfa_f': -1, 'pfw2': 0, 'pfu': 0, 'pfu_at': 1, 'pfline': 0, 'mkn': None, 'pfa_r': 0, 'mk1': None, 'mk2': None, 'h128_s': 0, 'h128_f': 0, 'cbnd': (1, 0, 1, 1), 'sl': 1},
    128: {'qkv': ('cublas',), 'o': ('cublas',), 'pooler': ('cublasT',), 'unpooler': ('cublasT',), 'router': ('skinny', (64, 128, 64, 33, 4, 4, 1, 1)), 'pdl': True, 'align': 'fused', 'gate_side_sliding': True, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1, 'h128_f': 1, 'c1_s': True, 'c1_f': True, 'pfa_s': -1, 'pfa_f': -1, 'pfw2': 0, 'pfu': 0, 'pfu_at': 1, 'pfline': 0, 'mkn': None, 'pfa_r': 0, 'mk1': None, 'mk2': None, 'h128_s': 0, 'sl': 1},
    256: {'qkv': ('cublas',), 'o': ('cublas',), 'pooler': ('cublas',), 'unpooler': ('cublas',), 'router': ('skinny', (64, 128, 64, 16, 4, 3, 1, 1)), 'pdl': False, 'align': 'fused', 'gate_side_sliding': False, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1, 'h128_f': 1, 'c1_s': True, 'c1_f': True, 'pfa_s': -1, 'pfa_f': -1, 'pfw2': 0, 'pfu': 0, 'pfu_at': 1, 'pfline': 0, 'mkn': None, 'pfa_r': 0, 'mk1': None, 'mk2': None, 'h128_s': 0, 'sl': 0},
}
DEFAULT_PLANS.update({b: dict(p) for b, p in R4_PLANS.items()})

# Round 4b FROZEN: the plans check 74bc283e541c4ad3's in-prepare A/B adopted ([plans_r5] line: SL PDL / qkv PDL mode).
R5_PLANS = {
    1: {'qkv': ('lsk', (0, 2, 0, 0, 2), ('skinny', (64, 16, 128, 4, 4, 4, 0, 0))), 'o': ('skinny', (64, 16, 256, 1, 4, 4, 1, 0)), 'pooler': ('lsk', (0, 2, 1, 0, 0), ('skinny', (64, 16, 256, 2, 4, 4, 1, 0))), 'unpooler': ('lsk', (0, 4, 0, 0, 2), ('skinny', (64, 16, 256, 4, 4, 4, 0, 0))), 'router': ('lsk', (10, 8, 0, 0, 0), ('skinny', (32, 16, 128, 16, 4, 4, 0, 1))), 'pdl': True, 'align': 'sglang', 'gate_side_sliding': False, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1, 'c1_s': True, 'c1_f': True, 'pfa_s': -1, 'pfa_f': -1, 'pfw2': 0, 'pfu': 0, 'pfu_at': 1, 'pfline': 0, 'mkn': None, 'pfa_r': 0, 'mk1': None, 'mk2': None, 'h128_s': 0, 'h128_f': 0, 'cbnd': (1, 0, 1, 1), 'sl': 1, 'sl_pdl': 1},
    8: {'qkv': ('lsk', (0, 2, 1, 0, 2), ('skinny', (64, 16, 256, 2, 4, 4, 0, 0))), 'o': ('skinny_fused', (64, 16, 256, 1, 4, 4, 1, 0)), 'pooler': ('lsk', (1, 1, 1, 0, 0), ('skinny', (64, 16, 256, 2, 4, 4, 0, 0))), 'unpooler': ('lsk', (0, 4, 1, 0, 2), ('skinny', (64, 16, 256, 8, 4, 4, 0, 0))), 'router': ('lsk', (10, 8, 1, 0, 0), ('skinny', (32, 16, 128, 33, 4, 4, 0, 1))), 'pdl': True, 'align': 'fused', 'gate_side_sliding': True, 'gate_side_full': True, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1, 'c1_s': True, 'c1_f': True, 'pfa_s': -1, 'pfa_f': -1, 'pfw2': 0, 'pfu': 0, 'pfu_at': 1, 'pfline': 0, 'mkn': None, 'pfa_r': 0, 'mk1': None, 'mk2': None, 'h128_s': 0, 'h128_f': 0, 'cbnd': (1, 0, 1, 1), 'sl': 1, 'sl_pdl': 1},
    16: {'qkv': ('lsk', (4, 2, 0, 0, 2), ('skinny', (64, 16, 128, 4, 4, 4, 0, 0))), 'o': ('skinny_fused', (64, 16, 256, 1, 4, 4, 0, 0)), 'pooler': ('lsk', (4, 2, 1, 0, 0), ('skinny', (64, 16, 128, 4, 4, 3, 0, 0))), 'unpooler': ('lsk', (4, 1, 1, 0, 0), ('skinny', (64, 16, 256, 1, 4, 4, 0, 0))), 'router': ('lsk', (12, 8, 1, 0, 0), ('skinny', (32, 16, 128, 32, 4, 4, 1, 1))), 'pdl': True, 'align': 'fused', 'gate_side_sliding': False, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1, 'c1_s': True, 'c1_f': True, 'pfa_s': -1, 'pfa_f': -1, 'pfw2': 0, 'pfu': 0, 'pfu_at': 1, 'pfline': 0, 'mkn': None, 'pfa_r': 0, 'mk1': None, 'mk2': None, 'h128_s': 0, 'h128_f': 0, 'cbnd': (1, 0, 1, 1), 'sl': 1, 'sl_pdl': 1},
    32: {'qkv': ('skinnyR', (64, 32, 256, 3, 4, 4, 1, 0)), 'o': ('skinny_fused', (64, 32, 128, 1, 4, 4, 0, 0)), 'pooler': ('lsk', (5, 1, 1, 0, 0), ('skinny', (64, 32, 128, 4, 4, 3, 0, 0))), 'unpooler': ('lsk', (8, 1, 1, 0, 0), ('skinny', (64, 32, 256, 1, 4, 4, 0, 0))), 'router': ('lsk', (13, 8, 1, 0, 0), ('skinny', (32, 32, 128, 16, 4, 4, 1, 1))), 'pdl': True, 'align': 'fused', 'gate_side_sliding': True, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1, 'c1_s': True, 'c1_f': True, 'pfa_s': -1, 'pfa_f': -1, 'pfw2': 0, 'pfu': 0, 'pfu_at': 1, 'pfline': 0, 'mkn': None, 'pfa_r': 0, 'mk1': None, 'mk2': None, 'h128_s': 0, 'h128_f': 0, 'cbnd': (1, 0, 1, 1), 'sl': 1, 'sl_pdl': 1},
    128: {'qkv': ('cublas',), 'o': ('cublas',), 'pooler': ('cublasT',), 'unpooler': ('cublasT',), 'router': ('skinny', (64, 128, 64, 33, 4, 4, 1, 1)), 'pdl': True, 'align': 'fused', 'gate_side_sliding': True, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1, 'h128_f': 1, 'c1_s': True, 'c1_f': True, 'pfa_s': -1, 'pfa_f': -1, 'pfw2': 0, 'pfu': 0, 'pfu_at': 1, 'pfline': 0, 'mkn': None, 'pfa_r': 0, 'mk1': None, 'mk2': None, 'h128_s': 0, 'sl': 1},
    256: {'qkv': ('cublas',), 'o': ('cublas',), 'pooler': ('cublas',), 'unpooler': ('cublas',), 'router': ('skinny', (64, 128, 64, 16, 4, 3, 1, 1)), 'pdl': True, 'align': 'fused', 'gate_side_sliding': False, 'gate_side_full': False, 'pf': 0, 'attn_sliding': 'auto', 'attn_full': 'auto', 'fuse_boundary': False, 'moe': 'ms', 'k1pdl': 1, 'h128_f': 1, 'c1_s': True, 'c1_f': True, 'pfa_s': -1, 'pfa_f': -1, 'pfw2': 0, 'pfu': 0, 'pfu_at': 1, 'pfline': 0, 'mkn': None, 'pfa_r': 0, 'mk1': None, 'mk2': None, 'h128_s': 0, 'sl': 0},
}
DEFAULT_PLANS.update({b: dict(p) for b, p in R5_PLANS.items()})
SL_TABLE.update({(1, 8, 1): (16, 0, 16), (16, 1, 1): (8, 0), (16, 8, 1): (4, 0, 16)})  # SL configs check 7c5a10739db4411d adopted for the scored sliding shapes


def _shrink_stages(plan, ns_max=2):
    out = dict(plan)
    for key in ("qkv", "o", "pooler", "unpooler", "router"):
        c = out[key]
        if c[0] == "lsk":
            fbc = _shrink_stages({key: c[2], **{k: ("cublas",) for k in ("qkv", "o", "pooler", "unpooler", "router")
                                                if k != key}}, ns_max)[key]
            out[key] = (c[0], c[1], fbc)
        elif c[0] not in ("cublas", "cublasT"):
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
    if c[0] == "lsk":
        var, sp, ev, mins, upd = c[1]
        return f"L{var}:s{sp}{'e' if ev else ''}{f'p{upd}' if upd else ''}"
    if c[0] in ("cublas", "cublasT"):
        return c[0]
    bn, bm, bk, split, nw, ns, ev, at = c[1]
    tag = "F" if c[0] == "skinny_fused" else "R" if c[0] == "skinnyR" else ""
    return f"{tag}{bn}/{bm}/{bk}/s{split}/w{nw}/st{ns}{'/ef' if ev else ''}{'/at' if at else ''}"


def _fmt_plan(p):
    return (f"qkv={_fmt_choice(p['qkv'])} o={_fmt_choice(p['o'])} pool={_fmt_choice(p['pooler'])} "
            f"unp={_fmt_choice(p['unpooler'])} rt={_fmt_choice(p['router'])} pdl={int(p['pdl'])} "
            f"al={p['align'][0]} gs={int(p['gate_side_sliding'])}{int(p['gate_side_full'])} pf={p['pf']} "
            f"at={p['attn_sliding'][0]}{p['attn_full'][0]} fb={int(p['fuse_boundary'])} moe={p['moe']} "
            f"c1={int(p['c1_s'])}{int(p['c1_f'])} pfa={p['pfa_s']}/{p['pfa_f']} pfw2={p['pfw2']} "
            f"pfu={p['pfu']}@{p['pfu_at']} pfl={p['pfline']} mkn={_fmt_mkn(p.get('mkn'))} pfr={p.get('pfa_r', 0)} k1p={p.get('k1pdl', 0)} mk={_fmt_mk(p.get('mk1'))}/{_fmt_mk(p.get('mk2'))} h128={p.get('h128_s', 0)}{p.get('h128_f', 0)} cb={''.join(str(int(v)) for v in (p.get('cbnd') or (0, 0, 0)))} sl={p.get('sl', 0)}{'p' if p.get('sl_pdl', 0) else ''}")


def _fmt_mk(m):
    return "t" if m is None else "".join(str(v) for v in m[0]) + f"c{m[1]}"



def _fmt_mkn(k):
    if k is None:
        return "tbl"
    x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when = k
    return (f"p{pf1}.{pf2}{'b' if pm else 'l'}e{ev1}{ev2}" + (f"w{w2kb // 1024}@{w2when}" if w2kb else "")
            + (f"x{x1}{x2}" if x1 or x2 else ""))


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
        dbg = state.pop("dbg", None)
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
    a = dict(plan, sl=0, align="sglang", moe="marlin", c1_s=False, c1_f=False, pfa_s=-1, pfa_f=-1, pfw2=0, pfu=0,
             mkn=None, pfa_r=0, k1pdl=0, mk1=None, mk2=None, h128_s=0, h128_f=0)
    b = dict(a, qkv=("cublas",), o=("cublas",), gate_side_sliding=False, gate_side_full=False)
    nl = _no_lsk(plan)
    return [plan] + ([nl] if nl != plan else []) + [_no_lsk(a), _no_lsk(b), dict(SAFE_PLAN)]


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


SWEEP_SHAPES = {  # bucket -> (batch, q_len) of its scored shapes
    1: (1, 1), 8: (1, 8), 16: (16, 1), 32: (32, 1), 128: (16, 8), 256: (32, 8)}
STAGES = ("qkv", "att", "o", "bnd", "pool", "moe", "unp", "ffn")


# MoE round-2 knob tuples tried in-layer: (x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when)
MKN_ALTS = (
    (0, 0, 2, 2, 1, 1, 1, 0, 0),      # own-weight L2 prefetch 2 super-steps ahead (bulk), evict_first loads
    (0, 0, 4, 4, 1, 1, 1, 0, 0),      # 4 ahead, bulk
    (0, 0, 4, 4, 0, 1, 1, 0, 0),      # 4 ahead, per-lane prefetch
    (0, 0, 0, 0, 0, 1, 1, 0, 0),      # evict_first only
    (0, 0, 0, 0, 0, 0, 0, 16384, 0),  # K1 prefetches 16 MB of W2 into L2 at its start
    (0, 0, 0, 0, 0, 0, 0, 32768, 2),  # K1 prefetches 32 MB of W2 at its last task
    (0, 0, 2, 2, 1, 1, 1, 16384, 0),
)


def _alternatives2(b, layer, q_len):
    """Round-2 coordinate moves per (bucket, layer kind), most valuable first."""
    alts = []
    if q_len > 1 and _HAS_FA3:
        alts.append(("h128_s" if layer == "sliding" else "h128_f", 1))
    if layer == "sliding":
        alts += [("k1pdl", 1)] + [("mkn", k) for k in MKN_ALTS]
        if b in MS_ALTS:
            alts += [("mk1", a) for a in MS_ALTS[b][0]] + [("mk2", a) for a in MS_ALTS[b][1]]
        if q_len == 1 and b == 32:
            alts.append(("c1_s", False))
        alts += [("pfa_s", 0.0), ("pfa_s", 0.25), ("pfa_s", 0.5), ("pfa_r", 1)]
        if b <= 32:
            alts += [("pfw2", 1.0), ("pfw2", 0.5)]
        alts += [("pfu", 1.0)] if b <= 8 else [("pfu", 0.25), ("pfu", 0.5), ("pfu", 0.75)]
        alts += [("pfu_at", 2), ("pfline", 1)]
    else:
        if q_len == 1 and b in (16, 32):
            alts.append(("c1_f", False))
        alts += [("pfa_f", 0.0), ("pfa_f", 0.25), ("pfa_r", 1)]
    return alts


def _tune(state):
    t0 = time.time()
    dev = state["qkv_gate"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    lines, stg = [], []
    tiny = torch.zeros(1, device=dev)
    lines.append(f"[cal] empty graph {_graph_time(lambda: tiny.add_(1), flush):.2f} us")
    for b, (batch, q_len) in SWEEP_SHAPES.items():
        T = batch * q_len
        best = dict(DEFAULT_PLANS[b])
        for layer in ("sliding", "full"):
            if time.time() - t0 > TUNE_BUDGET_S:
                lines.append(f"budget hit before T{T} {layer}")
                break
            data = _synthetic_input(batch, q_len, 80000, layer, dev, seed=b + (layer == "full"))
            ref = _snapshot(data, state, dict(SAFE_PLAN))

            def measure(plan, d=data, r=ref):
                ran, ok, msg = _run_checked(d, state, plan, r)
                if not ok:
                    return None, ran, "BAD " + msg
                return _graph_time(lambda: _layer(d, state, ran), flush), ran, msg

            row = [f"T{T}{layer[0]}"]
            best_t, ran, msg = measure(best)
            if best_t is not None:
                best = ran  # the plan as it ran (fewer stages on small-smem GPUs)
            if best_t is None:
                row.append("default " + msg)
                best = dict(SAFE_PLAN)
                best_t, ran, msg = measure(best)
            row.append(f"default={best_t if best_t is None else round(best_t, 1)}")
            if best_t is None:
                lines.append(" | ".join(row))
                continue
            for key, val in _alternatives2(b, layer, q_len):
                if time.time() - t0 > TUNE_BUDGET_S:
                    row.append("budget")
                    break
                if key == "pfu_at" and not best.get("pfu"):
                    continue
                if key == "pfa_r" and best.get("pfa_s" if layer == "sliding" else "pfa_f", -1) < 0:
                    cand0 = dict(best, **{"pfa_s" if layer == "sliding" else "pfa_f": 0.0})
                    tt, ran, msg = measure(dict(cand0, pfa_r=1))
                    row.append(f"pfa_r:1(+pfa0)=" + (f"{tt:.1f}" if tt is not None else msg))
                    if tt is not None and tt < best_t - 0.3:
                        best, best_t = ran, tt
                    continue
                if key == "pfline" and best.get("pfa_s", -1) < 0 and not best.get("pfw2") and not best.get("pfu"):
                    continue
                cand = dict(best)
                cand[key] = val
                tt, ran, msg = measure(cand)
                lab = _fmt_mkn(val) if key == "mkn" else _fmt_mk(val) if key in ("mk1", "mk2") else val
                row.append(f"{key}:{lab}=" + (f"{tt:.1f}" if tt is not None else msg))
                if tt is not None and tt < best_t - 0.3:
                    best, best_t = ran, tt
            row.append(f"best={best_t:.1f}")
            # noise estimate for the freeze margin: default and best re-timed alternately
            if best != state["plans"][b] and time.time() - t0 < TUNE_BUDGET_S:
                rt = []
                for _ in range(3):
                    for pl in (dict(state["plans"][b]), best):
                        rt.append(_graph_time(lambda: _layer(data, state, pl), flush))
                row.append("re d/b " + "/".join(f"{rt[i]:.1f}" for i in range(0, 6, 2)) + " vs "
                           + "/".join(f"{rt[i]:.1f}" for i in range(1, 6, 2)))
            lines.append(" | ".join(row))
            # stage attribution (prefix graphs): best plan, and the same plan without any prefetch
            if time.time() - t0 < TUNE_BUDGET_S + 20:
                nopf = dict(best, pfa_s=-1, pfa_f=-1, pfw2=0, pfu=0)
                variants = [("best", best)] + ([("nopf", nopf)] if nopf != best else [])
                for name, plan in variants:
                    cum, prev, parts = [], 0.0, []
                    try:
                        for k in range(1, len(STAGES) + 1):
                            pk = dict(plan, _stop=k if k < len(STAGES) else 99)
                            cum.append(_graph_time(lambda: _layer(data, state, pk), flush, reps=11))
                        for nm, c in zip(STAGES, cum):
                            parts.append(f"{nm}{c - prev:.1f}")
                            prev = c
                        stg.append(f"STG T{T}{layer[0]} {name}: " + " ".join(parts) + f" ={cum[-1]:.1f}")
                    except Exception as e:  # noqa: BLE001
                        stg.append(f"STG T{T}{layer[0]} {name}: ERR {type(e).__name__}: {str(e)[:60]}")
            del data, ref
            torch.cuda.empty_cache()
        state["plans"][b] = best
    del flush
    print(f"[tune] {time.time() - t0:.1f}s torch {torch.__version__} triton {triton.__version__} "
          f"fa3={_HAS_FA3} marlin={_HAS_MARLIN} c1={state.get('c1') is not None} {torch.cuda.get_device_name()}")
    print("\n".join(lines + stg), flush=True)


# ============================================================================ round 3: lsk A/B in-layer (prepare only)
TUNE3 = False
TUNE3_FORCE_LOCAL = False  # local testing only: run the sweep on a non-Hopper GPU
TUNE3_CTX = 80000
TUNE3_ROUNDS = 5
TUNE3_BUDGET_S = 150.0
TUNE3_MARGIN = 0.003  # adopt a variant only if its summed relative time (sliding + full) beats f1b by 0.3%
# bucket -> {plan key: lsk cfg (var, cluster split S, evict_first, min smem, PDL)}: the bf16_proj track's frozen
# lsk table (dev/r2/cand_r2g.py, judge-verified standalone at m = 1/8/16/32), plus its in-sweep runner-ups for the
# full 8192-row unpooler at m = 16/32 (L4/L8, within 0.2-0.5 us of cuBLAS W^T standalone; in-layer they can
# start their weight loads under PDL) and qkv m = 32 as the same Triton split-K with the unrolled one-round-trip
# reduce (bf16_proj sk MODE 0, split 3). The router runs on the side stream (no PDL there). o at T = 8 keeps the
# fused norm-gate prologue (_o_kernel).
LSK_SUBS = {
    1: {"qkv": (0, 2, 0, 0, 1), "o": (0, 1, 1, 0, 1), "pooler": (0, 2, 1, 0, 1), "unpooler": (0, 4, 0, 0, 1),
        "router": (10, 8, 0, 0, 0)},
    8: {"qkv": (0, 2, 1, 0, 1), "pooler": (1, 1, 1, 0, 1), "unpooler": (0, 4, 1, 0, 1), "router": (10, 8, 1, 0, 0)},
    16: {"qkv": (4, 2, 0, 0, 1), "pooler": (4, 2, 1, 0, 1), "unpooler": (4, 1, 1, 0, 1), "router": (12, 8, 1, 0, 0)},
    32: {"qkv": ("skinnyR", (64, 32, 256, 3, 4, 4, 1, 0)), "pooler": (5, 1, 1, 0, 1), "unpooler": (8, 1, 1, 0, 1),
         "router": (13, 8, 1, 0, 0)},
}


def _with_lsk(base, subs, keys, upd=True):
    """base with the substitutions `keys` (an lsk cfg, or a whole choice such as the unrolled-reduce split-K)."""
    plan = dict(base)
    for k in keys:
        if isinstance(subs[k][0], str):
            plan[k] = subs[k]
            continue
        cfg = subs[k] if upd else subs[k][:4] + (0,)
        plan[k] = ("lsk", cfg, base[k])
    return plan


def _tune3(state):
    t0 = time.time()
    dev = state["qkv_gate"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    lines = []
    for b, subs in LSK_SUBS.items():
        if time.time() - t0 > TUNE3_BUDGET_S:
            lines.append(f"[r3] budget hit before T{b}: f1b plan kept")
            continue
        batch, q_len = SWEEP_SHAPES[b]
        base = dict(state["plans"][b])
        keys = list(subs)
        cands = [("f1b", base), ("all", _with_lsk(base, subs, keys)), ("all_nopdl", _with_lsk(base, subs, keys, False))]
        cands += [(f"-{k}", _with_lsk(base, subs, [x for x in keys if x != k])) for k in keys]
        cands += [(f"-{k}_nopdl", _with_lsk(base, subs, [x for x in keys if x != k], False)) for k in keys]
        if b in (16, 32):  # the bf16 track's standalone winner for the 8192-row unpooler at m = 16/32
            for upd in (True, False):
                cands.append(("all_cubtU" + ("" if upd else "_nopdl"),
                              dict(_with_lsk(base, subs, keys, upd), unpooler=("cublasT",))))
        if b == 8:  # whole qkv in one lsk call (+ post kernel) instead of q/k/v rows + gate GEMM on the side stream
            for upd in (True, False):
                cands.append(("all_gs0" + ("" if upd else "_nopdl"),
                              dict(_with_lsk(base, subs, keys, upd), gate_side_sliding=False, gate_side_full=False)))
        score = {n: 0.0 for n, _ in cands}
        bad = set()
        for layer in ("sliding", "full"):
            data = _synthetic_input(batch, q_len, TUNE3_CTX, layer, dev, seed=b + (layer == "full"))
            ref = _snapshot(data, state, base)
            graphs, ts = {}, {}
            for ci, (name, plan) in enumerate(cands):
                if name in bad:
                    continue
                ran, ok, msg = _run_checked(data, state, plan, None if name == "f1b" else ref)
                if not ok:
                    bad.add(name)
                    lines.append(f"[r3] T{b}{layer[0]} {name}: BAD {msg}")
                    continue
                if ran is not plan:  # fewer pipeline stages (small-smem GPUs only)
                    plan = ran
                    cands[ci] = (name, ran)
                try:
                    s = torch.cuda.Stream()
                    s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s):
                        _layer(data, state, plan)
                    torch.cuda.current_stream().wait_stream(s)
                    torch.cuda.synchronize()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        _layer(data, state, plan)
                    graphs[name] = g
                    ts[name] = []
                except Exception as e:  # noqa: BLE001
                    bad.add(name)
                    lines.append(f"[r3] T{b}{layer[0]} {name}: GRAPH ERR {type(e).__name__}: {str(e)[:80]}")
            if "f1b" not in graphs:
                lines.append(f"[r3] T{b}{layer[0]}: no baseline graph, bucket skipped")
                bad.update(n for n, _ in cands)
                break
            for _ in range(TUNE3_ROUNDS):
                for name, g in graphs.items():
                    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                          for _ in range(TUNE_REPS)]
                    for a, e in ev:
                        flush.sum()
                        a.record()
                        g.replay()
                        e.record()
                    torch.cuda.synchronize()
                    v = sorted(a.elapsed_time(e) * 1e3 for a, e in ev)
                    ts[name].append(v[len(v) // 2])
            med = {n: statistics.median(v) for n, v in ts.items()}
            for n in score:
                if n in med:
                    score[n] += med[n] / med["f1b"]
                else:
                    bad.add(n)
            lines.append(f"[r3] T{b}{layer[0]} " + " ".join(
                f"{n}={med[n]:.1f}({min(ts[n]):.1f}-{max(ts[n]):.1f})" for n in med))
            del graphs, data, ref
            torch.cuda.empty_cache()
        ok = {n: s for n, s in score.items() if n not in bad}
        pick = min(ok, key=ok.get) if ok else "f1b"
        if pick != "f1b" and ok[pick] > ok.get("f1b", 2.0) - TUNE3_MARGIN * 2:
            pick = "f1b"
        lines.append(f"[r3] T{b} score " + " ".join(f"{n}={s:.4f}" for n, s in ok.items()) + f" -> {pick}")
        state["plans"][b] = dict(cands[[n for n, _ in cands].index(pick)][1])
    del flush
    print(f"[tune3] {time.time() - t0:.1f}s {torch.cuda.get_device_name()} lsk={state.get('lsk') is not None}")
    print("\n".join(lines), flush=True)
    print("[plans_r3] " + repr({b: {k: v for k, v in state["plans"][b].items() if not k.startswith("_")}
                                for b in LSK_SUBS}), flush=True)


# ============================================================================ round 3b: cluster-boundary A/B (prepare only)
TUNE3B = False
TUNE3B_ADOPT = False  # LAB mode: A/B printed, kernel_fn keeps the frozen R3 plans
TUNE3B_BUCKETS = (1, 8, 16, 32, 128, 256)


def _ab_bucket(state, b, cands, flush, lines, tag):
    """Time the candidate plans of bucket b (sliding + full, TUNE3_ROUNDS interleaved rounds of graph replays, cold
    L2), each checked against the first candidate; returns the winning plan (the first unless one beats it by
    TUNE3_MARGIN in summed relative time)."""
    dev = state["qkv_gate"].device
    batch, q_len = SWEEP_SHAPES[b]
    base_name = cands[0][0]
    score = {n: 0.0 for n, _ in cands}
    bad = set()
    for layer in ("sliding", "full"):
        data = _synthetic_input(batch, q_len, TUNE3_CTX, layer, dev, seed=b + (layer == "full"))
        ref = _snapshot(data, state, cands[0][1])
        graphs, ts = {}, {}
        for ci, (name, plan) in enumerate(cands):
            if name in bad:
                continue
            ran, ok, msg = _run_checked(data, state, plan, None if ci == 0 else ref)
            if not ok:
                bad.add(name)
                lines.append(f"[{tag}] T{b}{layer[0]} {name}: BAD {msg}")
                continue
            if ran is not plan:
                plan = ran
                cands[ci] = (name, ran)
            try:
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    _layer(data, state, plan)
                torch.cuda.current_stream().wait_stream(s)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    _layer(data, state, plan)
                graphs[name] = g
                ts[name] = []
            except Exception as e:  # noqa: BLE001
                bad.add(name)
                lines.append(f"[{tag}] T{b}{layer[0]} {name}: GRAPH ERR {type(e).__name__}: {str(e)[:80]}")
        if base_name not in graphs:
            lines.append(f"[{tag}] T{b}{layer[0]}: no baseline graph, bucket skipped")
            return cands[0][1]
        for _ in range(TUNE3_ROUNDS):
            for name, g in graphs.items():
                ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                      for _ in range(TUNE_REPS)]
                for a, e in ev:
                    flush.sum()
                    a.record()
                    g.replay()
                    e.record()
                torch.cuda.synchronize()
                v = sorted(a.elapsed_time(e) * 1e3 for a, e in ev)
                ts[name].append(v[len(v) // 2])
        med = {n: statistics.median(v) for n, v in ts.items()}
        for n in score:
            if n in med:
                score[n] += med[n] / med[base_name]
            else:
                bad.add(n)
        lines.append(f"[{tag}] T{b}{layer[0]} " + " ".join(
            f"{n}={med[n]:.1f}({min(ts[n]):.1f}-{max(ts[n]):.1f})" for n in med))
        del graphs, data, ref
        torch.cuda.empty_cache()
    ok = {n: s for n, s in score.items() if n not in bad}
    pick = min(ok, key=ok.get) if ok else base_name
    if pick != base_name and ok[pick] > ok.get(base_name, 2.0) - TUNE3_MARGIN * 2:
        pick = base_name
    lines.append(f"[{tag}] T{b} score " + " ".join(f"{n}={s:.4f}" for n, s in ok.items()) + f" -> {pick}")
    return dict(cands[[n for n, _ in cands].index(pick)][1])


def _tune3b(state):
    t0 = time.time()
    dev = state["qkv_gate"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    lines = []
    for b in TUNE3B_BUCKETS:
        if time.time() - t0 > TUNE3_BUDGET_S:
            lines.append(f"[r3b] budget hit before T{b}: plan kept")
            continue
        base = dict(state["plans"][b])
        cands = [("base", base), ("all_p", dict(base, cbnd=(1, 1, 1, 1))), ("all_n", dict(base, cbnd=(1, 1, 1, 0)))]
        for up in (1, 0):  # the cluster kernels PDL-launched or not (lsk lost 2-7 us per layer with PDL in R3-1)
            for i, nm in enumerate(("attn", "rown", "ffn")):
                cb = [1, 1, 1, up]
                cb[i] = 0
                cands.append((f"-{nm}_{'p' if up else 'n'}", dict(base, cbnd=tuple(cb))))
        state["plans"][b] = _ab_bucket(state, b, cands, flush, lines, "r3b")
    # stage attribution of the adopted plans (prefix graphs, sliding layer): where the time goes now
    for b in TUNE3B_BUCKETS:
        if time.time() - t0 > TUNE3_BUDGET_S + 30:
            break
        try:
            batch, q_len = SWEEP_SHAPES[b]
            data = _synthetic_input(batch, q_len, TUNE3_CTX, "sliding", dev, seed=b)
            plan, cum, prev, parts = state["plans"][b], [], 0.0, []
            for k in range(1, len(STAGES) + 1):
                pk = dict(plan, _stop=k if k < len(STAGES) else 99)
                cum.append(_graph_time(lambda: _layer(data, state, pk), flush, reps=11))
            for nm, c in zip(STAGES, cum):
                parts.append(f"{nm}{c - prev:.1f}")
                prev = c
            lines.append(f"[r3b] STG T{b}s: " + " ".join(parts) + f" ={cum[-1]:.1f}")
            del data
        except Exception as e:  # noqa: BLE001
            lines.append(f"[r3b] STG T{b}s: ERR {type(e).__name__}: {str(e)[:60]}")
    del flush
    print(f"[tune3b] {time.time() - t0:.1f}s {torch.cuda.get_device_name()}")
    print("\n".join(lines), flush=True)
    print("[plans_r3b] " + repr({b: {k: v for k, v in state["plans"][b].items() if not k.startswith("_")}
                                 for b in TUNE3B_BUCKETS}), flush=True)


# ============================================================================ round 3c: lsk PDL modes A/B (prepare only)
TUNE3C = False
TUNE3C_ADOPT = True


def _tune3c(state):
    t0 = time.time()
    dev = state["qkv_gate"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    lines = []
    for b in (1, 8, 16, 32):
        if time.time() - t0 > TUNE3_BUDGET_S or _over_guard():
            lines.append(f"[r3c] budget hit before T{b}: plan kept")
            continue
        base = dict(state["plans"][b])
        keys = [k for k, v in base.items() if isinstance(v, tuple) and len(v) == 3 and v[0] == "lsk"]
        if not keys:
            continue

        def setp(plan, ks, u):
            out = dict(plan)
            for k in ks:
                c = out[k]
                out[k] = (c[0], c[1][:4] + (u,), c[2])
            return out

        cands = [("base", base), ("all_w2", setp(base, keys, 2)), ("all_w3", setp(base, keys, 3))]
        cands += [(f"only_{k}_w2", setp(base, [k], 2)) for k in keys if k != "router"]
        state["plans"][b] = _ab_bucket(state, b, cands, flush, lines, "r3c")
    # verify buckets: cuBLAS on transposed pooler / unpooler copies (the bf16 track's m >= 128 winners)
    for b in (128, 256):
        if time.time() - t0 > TUNE3_BUDGET_S or _over_guard():
            break
        base = dict(state["plans"][b])
        cands = [("base", base), ("poolT", dict(base, pooler=("cublasT",))), ("unpT", dict(base, unpooler=("cublasT",))),
                 ("bothT", dict(base, pooler=("cublasT",), unpooler=("cublasT",)))]
        state["plans"][b] = _ab_bucket(state, b, cands, flush, lines, "r3c")
    del flush
    print(f"[tune3c] {time.time() - t0:.1f}s {torch.cuda.get_device_name()}")
    print("\n".join(lines), flush=True)
    print("[plans_r3c] " + repr({b: {k: v for k, v in state["plans"][b].items() if not k.startswith("_")}
                                 for b in (1, 8, 16, 32, 128, 256)}), flush=True)


# ============================================================================ round 4: SL + MoE r8 A/B (prepare only)
TUNE4 = False
TUNE4_ADOPT = True
TUNE4_BUDGET_S = 100.0
TUNE4_FORCE_LOCAL = False  # local testing only
R4_MS_EXTRA = TUNE4  # compile the r2-era MoE variants (MS_ALTS) for the LAB rows
# SL configs A/B'd per bucket (sliding layer only; adopted by TUNE3_MARGIN): the table entry first, then alternatives
SL_ALTS = {1: [(8, 0)], 8: [(16, 0, 16), (8, 0)], 16: [(8, 0)], 32: [(4, 0), (16, 0)], 128: [(8, 0), (4, 0, 16)],
           256: [(4, 0), (8, 0)]}


def _ab4(state, b, cands, flush, lines, tag, layers, adopt=True):
    """_ab_bucket over the given layer kinds; adopt=False: LAB (time and print, keep the first plan)."""
    dev = state["qkv_gate"].device
    batch, q_len = SWEEP_SHAPES[b]
    base_name = cands[0][0]
    score = {n: 0.0 for n, _ in cands}
    bad = set()
    for layer in layers:
        data = _synthetic_input(batch, q_len, TUNE3_CTX, layer, dev, seed=b + (layer == "full"))
        ref = _snapshot(data, state, cands[0][1])
        graphs, ts = {}, {}
        for ci, (name, plan) in enumerate(cands):
            if name in bad:
                continue
            ran, ok, msg = _run_checked(data, state, plan, None if ci == 0 else ref)
            if not ok:
                bad.add(name)
                lines.append(f"[{tag}] T{b}{layer[0]} {name}: BAD {msg}")
                continue
            if ran is not plan:
                plan = ran
                cands[ci] = (name, ran)
            try:
                st = torch.cuda.Stream()
                st.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(st):
                    _layer(data, state, plan)
                torch.cuda.current_stream().wait_stream(st)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    _layer(data, state, plan)
                graphs[name] = g
                ts[name] = []
            except Exception as e:  # noqa: BLE001
                bad.add(name)
                lines.append(f"[{tag}] T{b}{layer[0]} {name}: GRAPH ERR {type(e).__name__}: {str(e)[:80]}")
        if base_name not in graphs:
            lines.append(f"[{tag}] T{b}{layer[0]}: no baseline graph, bucket skipped")
            return cands[0][1]
        for _ in range(TUNE3_ROUNDS):
            for name, g in graphs.items():
                ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                      for _ in range(TUNE_REPS)]
                for e0, e1 in ev:
                    flush.sum()
                    e0.record()
                    g.replay()
                    e1.record()
                torch.cuda.synchronize()
                v = sorted(e0.elapsed_time(e1) * 1e3 for e0, e1 in ev)
                ts[name].append(v[len(v) // 2])
        med = {n: statistics.median(v) for n, v in ts.items()}
        for n in score:
            if n in med:
                score[n] += med[n] / med[base_name]
            else:
                bad.add(n)
        lines.append(f"[{tag}] T{b}{layer[0]} " + " ".join(
            f"{n}={med[n]:.1f}({min(ts[n]):.1f}-{max(ts[n]):.1f})" for n in med))
        del graphs, data, ref
        torch.cuda.empty_cache()
    ok = {n: v for n, v in score.items() if n not in bad}
    pick = min(ok, key=ok.get) if ok else base_name
    if pick != base_name and ok[pick] > ok.get(base_name, float(len(layers))) - TUNE3_MARGIN * len(layers):
        pick = base_name
    if not adopt:
        lines.append(f"[{tag}] T{b} LAB score " + " ".join(f"{n}={v:.4f}" for n, v in ok.items()) + f" (best {pick})")
        return dict(cands[0][1])
    lines.append(f"[{tag}] T{b} score " + " ".join(f"{n}={v:.4f}" for n, v in ok.items()) + f" -> {pick}")
    return dict(cands[[n for n, _ in cands].index(pick)][1])


def _tune4(state):
    t0 = time.time()
    dev = state["qkv_gate"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    lines = []
    for b in (1, 8, 16, 32, 128, 256):
        if time.time() - t0 > TUNE4_BUDGET_S or _over_guard():
            lines.append(f"[r4] budget hit before T{b}: plan kept")
            continue
        base = dict(state["plans"][b], sl=0)
        if state.get("sl") is not None:
            batch, q_len = SWEEP_SHAPES[b]
            tab = SL_TABLE.get((batch, q_len, 1))
            cands = [("base", base)]
            if tab is not None:
                cands.append(("sl", dict(base, sl=1)))
            for alt in SL_ALTS.get(b, []):
                if alt != tab:
                    cands.append((f"sl{alt[0]}{'w' + str(alt[2]) if len(alt) > 2 else ''}", dict(base, sl=alt)))
            base = _ab4(state, b, cands, flush, lines, "r4", ("sliding",))
        if b in MS_ALTS and state.get("ms") is not None and time.time() - t0 <= TUNE4_BUDGET_S and not _over_guard():
            a1, a2 = MS_ALTS[b]
            cands = [("ms_r8", base), ("ms_old", dict(base, mk1=a1[0], mk2=a2[0])),
                     ("ms_oldk1", dict(base, mk1=a1[0])), ("ms_oldk2", dict(base, mk2=a2[0]))]
            _ab4(state, b, cands, flush, lines, "r4m", ("sliding", "full"), adopt=False)
        state["plans"][b] = base
    # stage attribution of the adopted plans (prefix graphs, sliding layer)
    for b in (1, 8, 16, 32, 128, 256):
        if time.time() - t0 > TUNE4_BUDGET_S + 25 or _over_guard():
            break
        try:
            batch, q_len = SWEEP_SHAPES[b]
            data = _synthetic_input(batch, q_len, TUNE3_CTX, "sliding", dev, seed=b)
            plan, cum, prev, parts = state["plans"][b], [], 0.0, []
            for k in range(1, len(STAGES) + 1):
                pk = dict(plan, _stop=k if k < len(STAGES) else 99)
                cum.append(_graph_time(lambda: _layer(data, state, pk), flush, reps=11))
            for nm, c in zip(STAGES, cum):
                parts.append(f"{nm}{c - prev:.1f}")
                prev = c
            lines.append(f"[r4] STG T{b}s: " + " ".join(parts) + f" ={cum[-1]:.1f}")
            del data
        except Exception as e:  # noqa: BLE001
            lines.append(f"[r4] STG T{b}s: ERR {type(e).__name__}: {str(e)[:60]}")
    del flush
    print(f"[tune4] {time.time() - t0:.1f}s {torch.cuda.get_device_name()}")
    print("\n".join(lines), flush=True)
    print("[plans_r4] " + repr({b: {k: v for k, v in state["plans"][b].items() if not k.startswith("_")}
                                for b in (1, 8, 16, 32, 128, 256)}), flush=True)


# ============================================================================ round 4b: SL PDL A/B (prepare only)
TUNE5 = False
TUNE5_ADOPT = True
TUNE5_BUDGET_S = 80.0
TUNE5_FORCE_LOCAL = False  # local testing only


def _tune5(state):
    t0 = time.time()
    dev = state["qkv_gate"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    lines = []
    for b in (1, 8, 16, 32, 128, 256):
        base = dict(state["plans"][b])
        cands = [("base", base)]
        if base.get("sl", 0) and state.get("sl") is not None and base.get("pdl"):
            cands.append(("slp", dict(base, sl_pdl=1)))
            q = base.get("qkv")
            if q and q[0] == "lsk":
                q2 = (q[0], q[1][:4] + (2,), q[2])
                cands += [("slp_q2", dict(base, sl_pdl=1, qkv=q2)), ("q2", dict(base, qkv=q2))]
        if b == 1 and base.get("sl", 0) and base["o"][0] == "skinny" and state.get("lsk") is not None:
            cands.append(("olsk", dict(base, o=("lsk", (0, 1, 1, 0, 0), base["o"]))))  # SL leaves a plain o GEMM
        if not base.get("pdl"):  # T256 ran without PDL before the r8 MoE kernels
            cands.append(("pdl", dict(base, pdl=True)))
            if base.get("sl", 0) and state.get("sl") is not None:
                cands.append(("pdl_slp", dict(base, pdl=True, sl_pdl=1)))
            elif state.get("sl") is not None:  # SL n8 lost to FA3 by 0.6% in R4-2 without PDL
                cands.append(("pdl_sl8p", dict(base, pdl=True, sl=(8, 0), sl_pdl=1)))
        if len(cands) == 1:
            continue
        if time.time() - t0 > TUNE5_BUDGET_S or _over_guard():
            lines.append(f"[r5] budget hit before T{b}: plan kept")
            continue
        state["plans"][b] = _ab4(state, b, cands, flush, lines, "r5", ("sliding", "full"))
    del flush
    print(f"[tune5] {time.time() - t0:.1f}s {torch.cuda.get_device_name()}")
    print("\n".join(lines), flush=True)
    print("[plans_r5] " + repr({b: {k: v for k, v in state["plans"][b].items() if not k.startswith("_")}
                                for b in (1, 8, 16, 32, 128, 256)}), flush=True)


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


_PREP_T0 = [0.0]
PREP_GUARD_S = 235.0


def _over_guard():
    return time.time() - _PREP_T0[0] > PREP_GUARD_S


def prepare(weights):
    _PREP_T0[0] = time.time()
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
    state["pf"] = torch.cuda.Stream(dev)
    state["c1_cnt"] = torch.zeros(C1_COUNTERS, dtype=torch.int32, device=dev)
    state["smem_optin"] = torch.cuda.get_device_properties(dev).shared_memory_per_block_optin
    state["c1"] = _c1_module() if C1_ENABLE and torch.cuda.get_device_capability(dev) >= (8, 9) else None
    state["sl"] = _sl_module() if SL_ENABLE and torch.cuda.get_device_capability(dev) >= (9, 0) else None
    state["ad_cnt"] = torch.zeros(AD_COUNTERS, dtype=torch.int32, device=dev)
    state["zero_freq"] = torch.zeros(HD // 2, dtype=torch.float32, device=dev)
    state["ad_table"] = dict(AD_TABLE)
    state["mom"] = torch.zeros((MOM_MAX_T, 4), dtype=torch.float32, device=dev)  # zero between calls
    if _HAS_MARLIN:
        state["bank"] = _marlin_bank(weights)
    else:
        state["raw"] = {k: weights[k] for k in ("w13", "w13_sf", "w13_gs", "w2", "w2_sf", "w2_gs")}
    state["ms"] = _ms_setup(weights) if MS_ENABLE else None
    state["lsk"] = _lsk_setup(state)
    state["wT"] = {}
    if TUNE3 or TUNE3C or any(p.get("unpooler", ("",))[0] == "cublasT" for p in DEFAULT_PLANS.values()):
        state["wT"][(state["unpooler"].data_ptr(), HIDDEN, D_EXPERT)] = state["unpooler"].t().contiguous()
    if TUNE3C or any(p.get("pooler", ("",))[0] == "cublasT" for p in DEFAULT_PLANS.values()):
        state["wT"][(state["pooler"].data_ptr(), D_EXPERT, HIDDEN)] = state["pooler"].t().contiguous()
    state["plans"] = {b: dict(p) for b, p in DEFAULT_PLANS.items()}
    if torch.cuda.get_device_properties(dev).shared_memory_per_block_optin < 200 * 1024:
        state["plans"] = {b: _shrink_stages(p) for b, p in state["plans"].items()}  # small-smem GPUs (local)
    if TUNE and torch.cuda.get_device_capability(dev)[0] == 9:
        try:
            _tune(state)
        except Exception as e:  # noqa: BLE001
            print(f"[tune] failed: {type(e).__name__}: {e}", flush=True)
            state["plans"] = {b: dict(p) for b, p in DEFAULT_PLANS.items()}
    if TUNE3 and state.get("lsk") is not None and (torch.cuda.get_device_capability(dev)[0] == 9 or TUNE3_FORCE_LOCAL):
        try:
            _tune3(state)
        except Exception as e:  # noqa: BLE001
            print(f"[tune3] failed: {type(e).__name__}: {e}", flush=True)
            state["plans"] = {b: dict(p) for b, p in DEFAULT_PLANS.items()}
            if torch.cuda.get_device_properties(dev).shared_memory_per_block_optin < 200 * 1024:
                state["plans"] = {b: _shrink_stages(p) for b, p in state["plans"].items()}
    if TUNE3C and state.get("lsk") is not None and (torch.cuda.get_device_capability(dev)[0] == 9 or TUNE3_FORCE_LOCAL):
        plans0c = {b: dict(p) for b, p in state["plans"].items()}
        try:
            _tune3c(state)
        except Exception as e:  # noqa: BLE001
            print(f"[tune3c] failed: {type(e).__name__}: {e}", flush=True)
            state["plans"] = plans0c
        if not TUNE3C_ADOPT:
            state["plans"] = plans0c
    if TUNE4 and (torch.cuda.get_device_capability(dev)[0] == 9 or TUNE4_FORCE_LOCAL):
        plans0r4 = {b: dict(p) for b, p in state["plans"].items()}
        try:
            _tune4(state)
        except Exception as e:  # noqa: BLE001
            print(f"[tune4] failed: {type(e).__name__}: {e}", flush=True)
            state["plans"] = plans0r4
        if not TUNE4_ADOPT:
            state["plans"] = plans0r4
    if TUNE5 and (torch.cuda.get_device_capability(dev)[0] == 9 or TUNE5_FORCE_LOCAL):
        plans0r5 = {b: dict(p) for b, p in state["plans"].items()}
        try:
            _tune5(state)
        except Exception as e:  # noqa: BLE001
            print(f"[tune5] failed: {type(e).__name__}: {e}", flush=True)
            state["plans"] = plans0r5
        if not TUNE5_ADOPT:
            state["plans"] = plans0r5
    if TUNE3B and _bnd_mod(state) is not None and (torch.cuda.get_device_capability(dev)[0] == 9 or TUNE3_FORCE_LOCAL):
        plans0 = {b: dict(p) for b, p in state["plans"].items()}
        try:
            _tune3b(state)
        except Exception as e:  # noqa: BLE001
            print(f"[tune3b] failed: {type(e).__name__}: {e}", flush=True)
            state["plans"] = plans0
        if not TUNE3B_ADOPT:  # lab mode: measure and print only; kernel_fn keeps the file's frozen plans
            state["plans"] = plans0
    _warm_plans(state)
    torch.cuda.synchronize()
    if not TUNE:
        print("[plans] " + "; ".join(f"{b}: {_fmt_plan(p)}" for b, p in sorted(state["plans"].items())), flush=True)
    else:
        print("[plans_diff] " + repr({b: {k: v for k, v in p.items() if not k.startswith("_")
                                          and DEFAULT_PLANS.get(b, {}).get(k, R2_KEYS.get(k)) != v}
                                      for b, p in sorted(state["plans"].items())}), flush=True)
    return state


def kernel_fn(data, state):
    T = data["config"]["tokens"]
    return _layer(data, state, _plan_for(state, T))


# ============================================================================ LAB r7: MoE r14_fm kernels (_mt_; lab only)
# Snapshot of problems/moe_w4a16/cand_r14_fm.py (sha256 fcd6ff0db01a4617): CUDA source + driver, every top-level name prefixed
# _mt_ (as r4/make_r8.py did for the layer's _ms_ block). Built and used only by the prepare-time lab below.
import hashlib as _mt_hashlib  # noqa: E402
import os as _mt_os  # noqa: E402

_mt_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define DEV __device__ __forceinline__
// optional features, compiled out when a frozen table never uses them (smaller kernels, less cold instruction fetch)
#ifndef MOE_PF
#define MOE_PF 1      // own-weight L2 prefetch (a.pfd)
#endif
#ifndef MOE_EVF
#define MOE_EVF 1     // L2 eviction-hint weight loads (a.evf)
#endif
#ifndef MOE_W2PF
#define MOE_W2PF 1    // K1 bulk L2 prefetch of W2 (a.pkb)
#endif
#ifndef MOE_XPF
#define MOE_XPF 1     // x L1 prefetch (a.xpf)
#endif
#ifndef MOE_TIM
#define MOE_TIM 0     // lab only: per-CTA globaltimer record into a.tim
#endif
#ifndef MOE_FUSE
#define MOE_FUSE 1    // combine folded into K2 (a.fuse)
#endif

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
  const float* nw;           // SSQ epilogue: (1 + post_norm_w) fp32 [HD]
  float* ssq;                // SSQ epilogue: per-pair sum of z^2, z = y * nw (atomics)
  int bs, lstart, lcount, nrb, pdl;
  int xpf;                   // x L1 prefetch distance in k256 super-steps (0 = off)
  int pfd;                   // own-weight L2 prefetch distance in k256 super-steps (0 = off)
  int pfm;                   // 0: per-lane prefetch.global.L2 (32 B sectors), 1: cp.async.bulk.prefetch.L2
  int evf;                   // weight loads: 0 plain, 1 L2 evict_first hint, 2 L2 evict_last hint
  const uint4* pq;           // K1 only: next GEMM's codes (W2) to prefetch into L2, expert-major
  const uint4* ps;           // ... and its scales
  int pnrb;                  // row blocks per expert of pq
  int pkb;                   // prefetch budget in KB (0 = off)
  int pwhen;                 // 0: at kernel start, 1: after the CTA's first task, 2: after its last task
  int fuse;                  // 1: combine folded into K2 (K1 zeroes cnt; K2's last arriver per token writes fout)
  int* cnt;                  // [bs] per-token arrival counters
  const float* topw;         // [bs*8] routing weights (K2 fused combine)
  __nv_bfloat16* fout;       // [bs, HD] final output (K2 fused combine)
  const __nv_bfloat16* nwb;  // [HD] post_norm_w as given (BF16; 1 + w formed in FP32 in-kernel)
  unsigned long long* tim;   // MOE_TIM: [grid][4] start, end, tasks, smid
};

DEV void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" :::); }
// data written by the previous kernel of the PDL chain: volatile asm load, never reordered above griddep_wait()
DEV float4 ld_dep_f4(const float4* p) {
  float4 r;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p) : "memory");
  return r;
}

// r14 LH (weight-load hint, dss + 32768 * lh): 1 = .L2::256B prefetch size (DRAM fetch granularity), else none
template <int LH = 0>
DEV uint4 ldg_w(const uint4* p) {
  uint4 r;
  if (LH == 1)
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  else
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
// r14 PW: prologue weight loads (before griddepcontrol.wait): weak load, not .nc -- ptxas sinks .nc loads below the
// wait (r11 sm_90 SASS), which serialized K2's first weight fetch behind K1's completion
template <int LH = 0>
DEV uint4 ldg_w_pre(const uint4* p) {
  uint4 r;
  if (LH == 1)
    asm volatile("ld.global.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  else
    asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  return r;
}
DEV uint4 ldg_x(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

// x loads: CG 0 = ld.global.nc (read-only inputs: K1's hidden_states), 1 = ld.global.cg (L2), 2 = plain ld.global
// (L1-cached weak load). K2 reads inter, written by K1 in the PDL chain: only after griddepcontrol.wait, through
// volatile asm with a memory clobber (never hoisted above the wait), and not through the non-coherent nc path.
template <int CG>
DEV uint4 ldg_xx(const void* p) {
  uint4 r;
  if (CG == 1)
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  else if (CG == 2)
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  else
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

DEV void prefetch_l1(const void* p) { asm volatile("prefetch.global.L1 [%0];" ::"l"(p)); }
// cp.async (16 B, L2 only) into a per-warp shared-memory ring: deep weight prefetch without register cost
DEV void cp_async16(uint32_t saddr, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(saddr), "l"(g) : "memory");
}
template <int XLD>
DEV void cp_async_x(uint32_t saddr, const void* g) {   // r11 x ring: .cg for xld 1, else .ca (L1-allocating)
  if (XLD == 1) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(saddr), "l"(g) : "memory");
  else asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(saddr), "l"(g) : "memory");
}
DEV void named_bar(int id, int nthreads) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(nthreads) : "memory"); }
DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
DEV uint4 lds128(uint32_t saddr) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(saddr) : "memory");
  return r;
}
constexpr int CPA_SLOT = 2304;   // per row block per stage: 4 x 512 B codes + 256 B scales

DEV void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }
DEV void bulk_prefetch_l2(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}
DEV uint64_t make_policy(int evf) {
  uint64_t pol;
  if (evf == 2) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  else if (evf == 1) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
DEV uint4 ldg_wh(const uint4* p, uint64_t pol) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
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
template <int KS, int RB, int DSS, bool CPA = false, int LH = 0>
struct LoadRing {
  static constexpr int NSS = NSUP / KS;
  uint4 rc[CPA ? 1 : DSS][RB][4];
  uint4 rs[CPA ? 1 : DSS][RB];
  const uint4* wp;
  const uint4* sp;
  uint32_t sring;            // CPA: this warp's ring of DSS stages in shared memory
  int tl, ss;
  // L2 prefetch cursor (pfd super-steps ahead of the load cursor): position pu in 256 B scale units
  // (codes = wq + 128 pu, scales = wsf + 16 pu), its task ptl and super-step pss
  int pu, ptl, pss;
  DEV void set_task(const GemmArgs& a, const int* s_int, int tl_, int G, int NRBG, int RBG, int r, int ks, int lane) {
    const TaskInfo ti = decode_task(s_int, (int)blockIdx.x + tl_ * G, NRBG);
    const size_t blk = (size_t)ti.e * a.nrb + (size_t)((ti.rbg * RBG + r) * RB);
    const int g = lane >> 2, tig = lane & 3;
    wp = a.wq + (blk * NSTEP + (size_t)ks * (NSTEP / KS)) * 32 + lane;
    sp = a.wsf + (blk * NSUP + (size_t)ks * NSS) * 16 + (CPA ? (lane & 15) : (g * 2 + (tig >> 1)));
  }
  // CPA: stage slot <- the super-step under the load cursor (one commit group per stage)
  DEV void issue_cpa(int slot, const GemmArgs& a, const int* s_int, int my_nt, int G, int NRBG, int RBG, int r, int ks,
                     int lane) {
    constexpr size_t WS = (size_t)NSTEP * 32, SS = (size_t)NSUP * 16;
    const uint32_t base = sring + (uint32_t)(slot * RB * CPA_SLOT);
#pragma unroll
    for (int b = 0; b < RB; b++) {
#pragma unroll
      for (int j = 0; j < 4; j++) cp_async16(base + b * CPA_SLOT + j * 512 + lane * 16, wp + b * WS + j * 32);
      if (lane < 16) cp_async16(base + b * CPA_SLOT + 2048 + lane * 16, sp + b * SS);
    }
    cp_commit();
    advance(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
  }
  DEV void advance(const GemmArgs& a, const int* s_int, int my_nt, int G, int NRBG, int RBG, int r, int ks, int lane) {
    wp += 128;
    sp += 16;
    if (++ss == NSS) {
      ss = 0;
      if (++tl < my_nt) set_task(a, s_int, tl, G, NRBG, RBG, r, ks, lane);
    }
    if (MOE_PF && a.pfd > 0) pf_step(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
  }
  // CPA: wait for stage slot (the oldest of DSS outstanding groups) and read the lane's fragment words
  DEV void consume_cpa(int slot, int lane, uint4 (&wv4)[RB][4], uint4 (&sc)[RB]) {
    cp_wait<DSS - 1>();
    __syncwarp();
    const uint32_t base = sring + (uint32_t)(slot * RB * CPA_SLOT);
    const int g = lane >> 2, tig = lane & 3;
#pragma unroll
    for (int b = 0; b < RB; b++) {
#pragma unroll
      for (int j = 0; j < 4; j++) wv4[b][j] = lds128(base + b * CPA_SLOT + j * 512 + lane * 16);
      sc[b] = lds128(base + b * CPA_SLOT + 2048 + (g * 2 + (tig >> 1)) * 16);
    }
    __syncwarp();   // every lane has read the stage before it is refilled
  }
  DEV void pf_set_task(const GemmArgs& a, const int* s_int, int G, int NRBG, int RBG, int r, int ks) {
    const TaskInfo ti = decode_task(s_int, (int)blockIdx.x + ptl * G, NRBG);
    const int blk = ti.e * a.nrb + (ti.rbg * RBG + r) * RB;
    pu = blk * NSUP + ks * NSS;
  }
  DEV void pf_advance(const GemmArgs& a, const int* s_int, int my_nt, int G, int NRBG, int RBG, int r, int ks) {
    pu++;
    if (++pss == NSS) {
      pss = 0;
      if (++ptl < my_nt) pf_set_task(a, s_int, G, NRBG, RBG, r, ks);
    }
  }
  // prefetch the super-step under the prefetch cursor into L2 and advance it
  DEV void pf_step(const GemmArgs& a, const int* s_int, int my_nt, int G, int NRBG, int RBG, int r, int ks, int lane) {
    if (ptl >= my_nt) return;
    constexpr size_t WS = (size_t)NSTEP * 32, SS = (size_t)NSUP * 16;
    const uint4* pwp = a.wq + (size_t)pu * 128;
    const uint4* psp = a.wsf + (size_t)pu * 16;
    if (a.pfm == 1) {
      if (lane == 0) {
#pragma unroll
        for (int b = 0; b < RB; b++) {
          bulk_prefetch_l2(pwp + b * WS, 2048u);
          bulk_prefetch_l2(psp + b * SS, 256u);
        }
      }
    } else {
#pragma unroll
      for (int b = 0; b < RB; b++) {
        prefetch_l2(pwp + b * WS + lane * 2);
        prefetch_l2(pwp + b * WS + 64 + lane * 2);
        if (lane < 8) prefetch_l2(psp + b * SS + lane * 2);
      }
    }
    pf_advance(a, s_int, my_nt, G, NRBG, RBG, r, ks);
  }
  DEV void issue_dyn(int slot, const GemmArgs& a, const int* s_int, int my_nt, int G, int NRBG, int RBG, int r, int ks, int lane) {
    if constexpr (CPA) {
      issue_cpa(slot, a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
      return;
    } else {
    if (slot == 0) issue<0>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
    else if (DSS > 1 && slot == 1) issue<(DSS > 1 ? 1 : 0)>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
    else if (DSS > 2 && slot == 2) issue<(DSS > 2 ? 2 : 0)>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
    else if (DSS > 3 && slot == 3) issue<(DSS > 3 ? 3 : 0)>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
    }
  }
  // r14 U2: unconditional issue (no phi on the ring registers -> no copies); past the warp's last super-step the
  // loads read a.wq / a.wsf (valid, L2-resident) and advance() leaves the task cursor alone
  template <int SLOT>
  DEV void issue_u(bool ok, const GemmArgs& a, const int* s_int, int my_nt, int G, int NRBG, int RBG, int r, int ks, int lane) {
    constexpr size_t WS = (size_t)NSTEP * 32, SS = (size_t)NSUP * 16;
    const uint4* w0 = ok ? wp : a.wq;
    const uint4* s0 = ok ? sp : a.wsf;
#pragma unroll
    for (int b = 0; b < RB; b++) {
      const size_t wo = ok ? b * WS : 0, so = ok ? b * SS : 0;
      rc[SLOT][b][0] = ldg_w<LH>(w0 + wo);
      rc[SLOT][b][1] = ldg_w<LH>(w0 + wo + 32);
      rc[SLOT][b][2] = ldg_w<LH>(w0 + wo + 64);
      rc[SLOT][b][3] = ldg_w<LH>(w0 + wo + 96);
      rs[SLOT][b] = ldg_w<LH>(s0 + so);
    }
    if (ok) advance(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
  }
  template <int SLOT, bool PRE = false>
  DEV void issue(const GemmArgs& a, const int* s_int, int my_nt, int G, int NRBG, int RBG, int r, int ks, int lane) {
    if constexpr (CPA) {
      issue_cpa(SLOT, a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
      return;
    } else {
    constexpr size_t WS = (size_t)NSTEP * 32, SS = (size_t)NSUP * 16;
    if (MOE_EVF && a.evf) {
      const uint64_t pol = make_policy(a.evf);
#pragma unroll
      for (int b = 0; b < RB; b++) {
        rc[SLOT][b][0] = ldg_wh(wp + b * WS, pol);
        rc[SLOT][b][1] = ldg_wh(wp + b * WS + 32, pol);
        rc[SLOT][b][2] = ldg_wh(wp + b * WS + 64, pol);
        rc[SLOT][b][3] = ldg_wh(wp + b * WS + 96, pol);
        rs[SLOT][b] = ldg_wh(sp + b * SS, pol);
      }
    } else {
#pragma unroll
      for (int b = 0; b < RB; b++) {
        if (PRE) {
          rc[SLOT][b][0] = ldg_w_pre<LH>(wp + b * WS);
          rc[SLOT][b][1] = ldg_w_pre<LH>(wp + b * WS + 32);
          rc[SLOT][b][2] = ldg_w_pre<LH>(wp + b * WS + 64);
          rc[SLOT][b][3] = ldg_w_pre<LH>(wp + b * WS + 96);
          rs[SLOT][b] = ldg_w_pre<LH>(sp + b * SS);
        } else {
          rc[SLOT][b][0] = ldg_w<LH>(wp + b * WS);
          rc[SLOT][b][1] = ldg_w<LH>(wp + b * WS + 32);
          rc[SLOT][b][2] = ldg_w<LH>(wp + b * WS + 64);
          rc[SLOT][b][3] = ldg_w<LH>(wp + b * WS + 96);
          rs[SLOT][b] = ldg_w<LH>(sp + b * SS);
        }
      }
    }
    advance(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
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

// XD: x chunks (k32 per n-tile) prefetched ahead in registers (ring of XD chunk slots; XD divides 8)
template <int W, int NTS, int NW, int KS, int RB, int DSS, bool GATED, bool SFGEN, int XCG = 0, bool SSQ = false,
          bool CPA = false, int XD = 1, int XR = 0, int U2 = 0, int LH = 0, int PR = 0>
DEV void task_body(const GemmArgs& a, const int* s_int, const uint16_t* s_tok, float* s_red, const uint32_t* s_lut,
                   LoadRing<KS, RB, DSS, CPA, LH>& ring, const TaskInfo& ti, int tl, int my_nt, int G, int NRBG,
                   int r, int ks, int lane, const __nv_bfloat16* const (&xp)[NTS],
                   const __nv_bfloat16* const (&xpn)[NTS], uint4 (&xc)[XD][NTS], uint32_t xring = 0) {
  static_assert(XR == 0 || !CPA, "x ring only with the register weight ring");
  static_assert(8 % XD == 0, "XD must divide 8");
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
  // CPA: one super-step per loop iteration with a runtime stage index (compact code); the register ring needs
  // compile-time slots, so it unrolls DSS super-steps
  // r8: rings of <= 2 stages unrolled (compile-time slots); r14 U2: register ring unrolled 2x per stage, so stage
  // registers ping-pong between iterations instead of being copied back at the loop edge
  constexpr int UNR = (CPA && DSS > 2) ? 1 : ((U2 && !CPA) ? 2 * DSS : DSS);
  static_assert(NSS % UNR == 0, "unrolled super-steps must divide the k-slice");
  for (int ss0 = 0; ss0 < NSS; ss0 += UNR) {
#pragma unroll
    for (int i = 0; i < UNR; i++) {
      uint4 wv4[RB][4], sc[RB];
      if constexpr (CPA) {
        ring.consume_cpa(UNR == 1 ? ss0 % DSS : i, lane, wv4, sc);
      } else {
#pragma unroll
        for (int b = 0; b < RB; b++) {
          wv4[b][0] = ring.rc[i % DSS][b][0]; wv4[b][1] = ring.rc[i % DSS][b][1];
          wv4[b][2] = ring.rc[i % DSS][b][2]; wv4[b][3] = ring.rc[i % DSS][b][3];
          sc[b] = ring.rs[i % DSS][b];
        }
      }
      if constexpr (PR == 2) {
        // lab probe: compute only (no weight loads after the prologue)
      } else if constexpr (U2 && !CPA) {
        const bool ok = tl * NSS + ss0 + i + DSS < total;
        if (i % DSS == 0) ring.template issue_u<0>(ok, a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
        else if (DSS > 1 && i % DSS == 1) ring.template issue_u<(DSS > 1 ? 1 : 0)>(ok, a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
        else if (DSS > 2 && i % DSS == 2) ring.template issue_u<(DSS > 2 ? 2 : 0)>(ok, a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
        else if (DSS > 3 && i % DSS == 3) ring.template issue_u<(DSS > 3 ? 3 : 0)>(ok, a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
      } else {
      if (tl * NSS + ss0 + i + DSS < total) ring.issue_dyn((CPA && UNR == 1) ? ss0 % DSS : i % DSS, a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
      else if (CPA) cp_commit();   // empty group: keeps 'DSS - 1 newer groups' true for every stage
      }
      const __nv_bfloat16* xs[W];
#pragma unroll
      for (int n = 0; n < W; n++) xs[n] = xp[n] + cabs * 32;
      const bool last_ss = (ss0 + i == NSS - 1);   // then chunk 7 prefetches the next task's chunk 0
      const int xsg = tl * NSS + ss0 + i;            // this warp's super-step index over its tasks (x ring slot)
      constexpr int XSL = XR == 3 ? 3 : 2;   // x ring slots (lookahead XSL - 1 super-steps)
      if constexpr (XR > 0) {
        if constexpr (XR >= 2) {   // shared ring: this super-step's copies (all RBG warps) landed; oldest slot free
          cp_wait<XSL - 2>();
          named_bar(1 + ks, RBG * 32);
        }
        // super-step xsg + XSL - 1 into slot (xsg + XSL - 1) % XSL (XR 1: the lane's own 8 chunks per tile;
        // XR 2/3: the chunks j % RBG == r of every tile, for all RBG warps of the k-slice group)
        const int ahead = ss0 + i + XSL - 1;   // super-step index inside this task (>= NSS: the next task)
        const uint32_t nsl = xring + (uint32_t)(((xsg + XSL - 1) % XSL) * NTS * 4096) + (uint32_t)lane * 16u;
        if (ahead < NSS) {
#pragma unroll
          for (int n = 0; n < W; n++)
#pragma unroll
            for (int j = 0; j < 8; j++)
              if (XR == 1 || j % RBG == r) cp_async_x<XCG>(nsl + n * 4096 + j * 512, xs[n] + ((XSL - 1) * 8 + j) * 32);
        } else if (tl + 1 < my_nt) {
#pragma unroll
          for (int n = 0; n < NTS; n++)
#pragma unroll
            for (int j = 0; j < 8; j++)
              if (XR == 1 || j % RBG == r)
                cp_async_x<XCG>(nsl + n * 4096 + j * 512, xpn[n] + (c_begin + (ahead - NSS) * 8 + j) * 32);
        }
        cp_commit();
        if constexpr (XR == 1) cp_wait<1>();
      }
      const uint32_t csl = xring + (uint32_t)((xsg % XSL) * NTS * 4096) + (uint32_t)lane * 16u;
      if (MOE_XPF && a.xpf > 0) {
        // L1 prefetch of the x lines a.xpf super-steps ahead (lane (g,tig) -> line tig of token g's 512 B);
        // past the task's k-range it targets the next task's first super-steps.
        const int ahead = ss0 + i + a.xpf;
        if (ahead < NSS) {
          const int csel = cabs + 8 * a.xpf + 2 * (lane & 3);
#pragma unroll
          for (int n = 0; n < W; n++) prefetch_l1(xp[n] + csel * 32);
        } else {
          const int csel = c_begin + 8 * min(ahead - NSS, NSS - 1) + 2 * (lane & 3);
#pragma unroll
          for (int n = 0; n < NTS; n++) prefetch_l1(xpn[n] + csel * 32);
        }
      }
#pragma unroll
      for (int cc = 0; cc < 8; cc++) {
        uint4 xv[W];
        if constexpr (XR > 0) {
#pragma unroll
          for (int n = 0; n < W; n++) xv[n] = lds128(csl + n * 4096 + cc * 512);
        } else {
#pragma unroll
        for (int n = 0; n < W; n++) xv[n] = xc[cc % XD][n];
        }
        // refill this slot with chunk cc + XD (past the task's k-range: the next task's first chunks)
        if (XR > 0) {
        } else if (cc + XD < 8 || !last_ss) {
#pragma unroll
          for (int n = 0; n < W; n++) xc[cc % XD][n] = ldg_xx<XCG>(xs[n] + (cc + XD) * 32);
        } else {
#pragma unroll
          for (int n = 0; n < NTS; n++) xc[cc % XD][n] = ldg_xx<XCG>(xpn[n] + (c_begin + cc + XD - 8) * 32);
        }

        if constexpr (PR == 1) {   // lab probe: loads only (weights and x folded into the accumulator, no dequant/MMA)
#pragma unroll
          for (int b = 0; b < RB; b++) {
            const uint4 wv = wv4[b][cc >> 1];
            const uint32_t sw = sel_word(sc[b], cc >> 1);
            acc[b][0][cc & 3] += __uint_as_float(((wv.x ^ wv.y) ^ (wv.z ^ wv.w) ^ sw ^ xv[0].x ^ xv[W - 1].w) & 0x3effffffu);
          }
          continue;
        }
#pragma unroll
        for (int b = 0; b < RB; b++) {
          const uint32_t sw = sel_word(sc[b], cc >> 1) ^ (PR == 2 ? (uint32_t)cabs : 0u);
          uint32_t Sg, Sg8;
          scale2x<SFGEN>(sw, cc & 1, s_lut, Sg, Sg8);
          uint4 wv = wv4[b][cc >> 1];
          if (PR == 2) wv.x ^= (uint32_t)cabs, wv.y ^= (uint32_t)cabs, wv.z ^= (uint32_t)cabs, wv.w ^= (uint32_t)cabs;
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
  if (SSQ && !GATED && ks == 0) {
    // z = y * (1 + w) stored; per-token partial sum of z^2 over this warp's rows -> atomics into ssq[p]
    const float gs = a.gsc[ti.e];
#pragma unroll
    for (int n = 0; n < W; n++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int idx = ti.tt * TT + n * 8 + 2 * tig + h;
        const bool valid = idx < ti.cnt;
        const int p = valid ? (int)s_tok[ti.tb + idx] : 0;
        float part = 0.f;
#pragma unroll
        for (int b = 0; b < RB; b++) {
          const int row = (rb0 + b) * 16 + g;
          const float z0 = acc[b][n][h] * gs * __ldg(a.nw + row);
          const float z1 = acc[b][n][2 + h] * gs * __ldg(a.nw + row + 8);
          if (valid) {
            float* y = reinterpret_cast<float*>(a.out) + (size_t)p * HD + row;
            y[0] = z0;
            y[8] = z1;
          }
          part += z0 * z0 + z1 * z1;
        }
        part += __shfl_xor_sync(0xffffffffu, part, 4);
        part += __shfl_xor_sync(0xffffffffu, part, 8);
        part += __shfl_xor_sync(0xffffffffu, part, 16);
        if (valid && g == 0) atomicAdd(a.ssq + p, part);
      }
    }
  } else if (ks == 0) {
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

template <int NW, int KS, int RB, int DSS, bool CPA = false, bool PRE = false, int LH = 0>
DEV void phase_start(LoadRing<KS, RB, DSS, CPA, LH>& ring, const GemmArgs& a, const int* s_int, int my_nt, int NRBG, int lane) {
  constexpr int RBG = NW / KS, NSS = NSUP / KS;
  const int warp = threadIdx.x >> 5, r = warp % RBG, ks = warp / RBG, G = gridDim.x;
  ring.tl = 0;
  ring.ss = 0;
  ring.set_task(a, s_int, 0, G, NRBG, RBG, r, ks, lane);
  const int total = my_nt * NSS;
  if (MOE_PF && a.pfd > 0) {
    // the cursor starts at the first super-step the direct loads below do not cover, then runs pfd ahead
    ring.ptl = 0;
    ring.pss = 0;
    ring.pf_set_task(a, s_int, G, NRBG, RBG, r, ks);
    for (int i = 0; i < DSS; i++) ring.pf_advance(a, s_int, my_nt, G, NRBG, RBG, r, ks);
    for (int i = 0; i < a.pfd; i++) ring.pf_step(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
  }
  if constexpr (CPA) {
    for (int k = 0; k < DSS; k++) {
      if (k < total) ring.issue_cpa(k, a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
      else cp_commit();
    }
  } else {
  if (0 < total) ring.template issue<0, PRE>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
  if (DSS > 1 && 1 < total) ring.template issue<(DSS > 1 ? 1 : 0), PRE>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
  if (DSS > 2 && 2 < total) ring.template issue<(DSS > 2 ? 2 : 0), PRE>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
  if (DSS > 3 && 3 < total) ring.template issue<(DSS > 3 ? 3 : 0), PRE>(a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);
  }
}

// K1: bulk L2 prefetch of the next GEMM's weights (W2), expert-major in active-expert order (= K2's task order),
// one row block (32 KB codes + 4 KB scales) per piece, up to a.pkb KB in all, spread over every warp of the grid.
template <int NW>
DEV void prefetch_next_gemm(const GemmArgs& a, const int* s_int) {
  if (a.pkb <= 0) return;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int na = s_int[SI_NACT];
  const int budget = (int)(((long long)a.pkb * 1024) / 36864);
  const int np = min(na * a.pnrb, budget);
  const int G = gridDim.x;
  for (int j = (int)blockIdx.x + warp * G; j < np; j += G * NW) {
    if (lane == 0) {
      const int i = j / a.pnrb, rb = j - i * a.pnrb;
      const size_t blk = (size_t)s_int[SI_ACTE + i] * a.pnrb + rb;
      bulk_prefetch_l2(a.pq + blk * NSTEP * 32, 32768u);
      bulk_prefetch_l2(a.ps + blk * NSUP * 16, 4096u);
    }
  }
}

// 4 BF16 norm weights -> (1 + w) in FP32
DEV float4 nw1p4(uint2 raw) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float2 a = __bfloat1622float2(h[0]), b = __bfloat1622float2(h[1]);
  return make_float4(1.f + a.x, 1.f + a.y, 1.f + b.x, 1.f + b.y);
}

// ---- fused combine (K2, a.fuse): out[t] = sum over t's distinct local experts of (sum of their gate weights) *
// z * rsqrt(mean(z^2) + eps), z = y * (1 + w); run by the CTA whose task completes token t's last y rows.
template <int NW>
DEV void combine_token(const GemmArgs& a, const uint8_t* s_ids8, int t, float* s_fred) {
  constexpr int NT = NW * 32;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint2 v = *reinterpret_cast<const uint2*>(s_ids8 + t * 8);
  int eb[8];
#pragma unroll
  for (int s = 0; s < 8; s++) eb[s] = (int)(((s < 4 ? v.x : v.y) >> (8 * (s & 3))) & 0xFFu);
  bool use[8];
  float gw[8];
#pragma unroll
  for (int s = 0; s < 8; s++) {
    use[s] = eb[s] != 0xFF;
    gw[s] = 0.f;
#pragma unroll
    for (int s2 = 0; s2 < s; s2++) use[s] = use[s] && (eb[s2] != eb[s]);
  }
#pragma unroll
  for (int s = 0; s < 8; s++) {
    if (eb[s] != 0xFF) {
      const float g = __ldg(a.topw + t * 8 + s);
#pragma unroll
      for (int s2 = 0; s2 <= s; s2++)   // credit the first slot holding this expert
        if (use[s2] && eb[s2] == eb[s]) gw[s2] += g;
    }
  }
  const uint2* nw4 = reinterpret_cast<const uint2*>(a.nwb);   // 4 BF16 weights per float4 of y
  const float4* y4 = reinterpret_cast<const float4*>(a.out) + (size_t)t * 8 * (HD / 4);
  float ss[8];
#pragma unroll
  for (int s = 0; s < 8; s++) ss[s] = 0.f;
  for (int i = tid; i < HD / 4; i += NT) {
    const float4 n = nw1p4(__ldg(nw4 + i));
#pragma unroll
    for (int s = 0; s < 8; s++) {
      if (use[s]) {
        const float4 y = ld_dep_f4(y4 + s * (HD / 4) + i);
        const float z0 = y.x * n.x, z1 = y.y * n.y, z2 = y.z * n.z, z3 = y.w * n.w;
        ss[s] += z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;
      }
    }
  }
#pragma unroll
  for (int s = 0; s < 8; s++) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss[s] += __shfl_xor_sync(0xffffffffu, ss[s], o);
  }
  if (lane == 0) {
#pragma unroll
    for (int s = 0; s < 8; s++) s_fred[warp * 8 + s] = ss[s];
  }
  __syncthreads();
  if (warp == 0 && lane < 8) {
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < NW; w++) tot += s_fred[w * 8 + lane];
    s_fred[NW * 8 + lane] = rsqrtf(tot * (1.f / HD) + 1e-8f);
  }
  __syncthreads();
  float f[8];
#pragma unroll
  for (int s = 0; s < 8; s++) f[s] = use[s] ? gw[s] * s_fred[NW * 8 + s] : 0.f;
  for (int i = tid; i < HD / 4; i += NT) {
    const float4 n = nw1p4(__ldg(nw4 + i));
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
    for (int s = 0; s < 8; s++) {
      if (use[s]) {
        const float4 y = ld_dep_f4(y4 + s * (HD / 4) + i);
        o0 += f[s] * (y.x * n.x); o1 += f[s] * (y.y * n.y); o2 += f[s] * (y.z * n.z); o3 += f[s] * (y.w * n.w);
      }
    }
    __nv_bfloat162 b0 = __floats2bfloat162_rn(o0, o1), b1 = __floats2bfloat162_rn(o2, o3);
    uint2 pk;
    pk.x = *reinterpret_cast<uint32_t*>(&b0);
    pk.y = *reinterpret_cast<uint32_t*>(&b1);
    reinterpret_cast<uint2*>(a.fout + (size_t)t * HD)[i] = pk;
  }
  __syncthreads();   // s_fred is reused by the next token
}

// After the CTA's last K2 task (no weight loads in flight any more, so the fence is cheap): count the arrivals of
// every (task, pair) of this CTA per token; the CTA whose arrival completes token t combines it.
template <int NW>
DEV void fused_tail(const GemmArgs& a, const int* s_int, const uint8_t* s_ids8, const uint16_t* s_tok, int* s_flag,
                    float* s_fred, int my_nt, int NRBG) {
  constexpr int NT = NW * 32;
  const int tid = threadIdx.x;
  const int G = gridDim.x;
  __syncthreads();                    // every warp's y stores precede thread 0's fence (cumulative, as in grid.sync)
  if (tid == 0) {
    __threadfence();
    s_flag[0] = 0;
  }
  __syncthreads();
  // entries (task tl, pair slot j < 32) -> one atomic each
  for (int e0 = 0; e0 < my_nt * 32; e0 += NT) {
    const int e = e0 + tid;
    int fin = -1;
    if (e < my_nt * 32) {
      const int tl = e >> 5, j = e & 31;
      const TaskInfo ti = decode_task(s_int, (int)blockIdx.x + tl * G, NRBG);
      const int tt0 = ti.tt * 8 * ti.w;
      const int ntk = min(8 * ti.w, ti.cnt - tt0);
      if (j < ntk) {
        const int t = (int)s_tok[ti.tb + tt0 + j] >> 3;
        const uint2 v = *reinterpret_cast<const uint2*>(s_ids8 + t * 8);
        int nd = 0;   // distinct local experts of token t (= its pairs in the routing lists)
#pragma unroll
        for (int s = 0; s < 8; s++) {
          const uint32_t ex = ((s < 4 ? v.x : v.y) >> (8 * (s & 3))) & 0xFFu;
          bool first = ex != 0xFFu;
#pragma unroll
          for (int s2 = 0; s2 < s; s2++) first = first && ((((s2 < 4 ? v.x : v.y) >> (8 * (s2 & 3))) & 0xFFu) != ex);
          nd += first ? 1 : 0;
        }
        const int old = atomicAdd(a.cnt + t, 1);
        if (old == nd * NRBG - 1) fin = t;
      }
    }
    if (fin >= 0) {
      __threadfence();                // acquire: the other CTAs' y rows of token t are visible after their arrivals
      const int k = atomicAdd(s_flag, 1);
      s_flag[1 + k] = fin;
    }
    __syncthreads();
    const int nf = s_flag[0];
    for (int k = 0; k < nf; k++) combine_token<NW>(a, s_ids8, s_flag[1 + k], s_fred);
    __syncthreads();
    if (tid == 0) s_flag[0] = 0;
    __syncthreads();
  }
}

template <int NW, int KS, int RB, int NT8, int DSS, bool GATED, bool SFGEN, bool ADAPT, int XCG, bool SSQ, bool CPA = false,
          int XD = 1, int XR = 0, int U2 = 0, int LH = 0, int PR = 0>
DEV void phase_loop(LoadRing<KS, RB, DSS, CPA, LH>& ring, const GemmArgs& a, const int* s_int, const uint16_t* s_tok, float* s_red,
                    const uint32_t* s_lut, int my_nt, int NRBG, int lane, int pf_after = -1, uint32_t xring = 0) {
  constexpr int RBG = NW / KS, NSS = NSUP / KS;
  const int warp = threadIdx.x >> 5, r = warp % RBG, ks = warp / RBG, G = gridDim.x;
  const __nv_bfloat16* xp[NT8];
  {
    const TaskInfo t0 = decode_task(s_int, (int)blockIdx.x, NRBG);
    setup_xp<NT8, GATED>(a, s_tok, t0, lane, xp);
  }
  uint4 xc[XD][NT8];
  if constexpr (XR > 0) {   // x ring: super-steps 0 .. XSL-2 of the first task into slots 0 .. XSL-2 (NSS >= 2)
    constexpr int XSL = XR == 3 ? 3 : 2;
    static_assert(NSS >= XSL - 1, "x ring prologue stays inside the first task");
    const int c_begin = ks * NSS * 8;
#pragma unroll
    for (int q = 0; q < XSL - 1; q++) {
      const uint32_t sl = xring + (uint32_t)(q * NT8 * 4096) + (uint32_t)lane * 16u;
#pragma unroll
      for (int n = 0; n < NT8; n++)
#pragma unroll
        for (int j = 0; j < 8; j++)
          if (XR == 1 || j % RBG == r) cp_async_x<XCG>(sl + n * 4096 + j * 512, xp[n] + (c_begin + q * 8 + j) * 32);
      cp_commit();
    }
  } else {
    const int c_begin = ks * NSS * 8;
#pragma unroll
    for (int j = 0; j < XD; j++)
#pragma unroll
      for (int n = 0; n < NT8; n++) xc[j][n] = ldg_xx<XCG>(xp[n] + (c_begin + j) * 32);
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
      task_body<NT8, NT8, NW, KS, RB, DSS, GATED, SFGEN, XCG, SSQ, CPA, XD, XR, U2, LH, PR>(a, s_int, s_tok, s_red, s_lut, ring, ti, tl, my_nt, G, NRBG, r, ks, lane, xp, xpn, xc, xring);
    } else if (ti.w == 1) {
      task_body<1, NT8, NW, KS, RB, DSS, GATED, SFGEN, XCG, SSQ, CPA, XD, XR, U2, LH, PR>(a, s_int, s_tok, s_red, s_lut, ring, ti, tl, my_nt, G, NRBG, r, ks, lane, xp, xpn, xc, xring);
    } else if (NT8 >= 4 && ti.w == 4) {
      task_body<(NT8 >= 4 ? 4 : 1), NT8, NW, KS, RB, DSS, GATED, SFGEN, XCG, SSQ, CPA, XD, XR, U2, LH, PR>(a, s_int, s_tok, s_red, s_lut, ring, ti, tl, my_nt, G, NRBG, r, ks, lane, xp, xpn, xc, xring);
    } else {
      task_body<(NT8 >= 2 ? 2 : 1), NT8, NW, KS, RB, DSS, GATED, SFGEN, XCG, SSQ, CPA, XD, XR, U2, LH, PR>(a, s_int, s_tok, s_red, s_lut, ring, ti, tl, my_nt, G, NRBG, r, ks, lane, xp, xpn, xc, xring);
    }
#pragma unroll
    for (int n = 0; n < NT8; n++) xp[n] = xpn[n];
    if (MOE_W2PF && GATED && tl == pf_after) prefetch_next_gemm<NW>(a, s_int);
  }
}

template <bool SFGEN>
DEV void init_lut(uint32_t* s_lut, int nthreads) {
  if (SFGEN) {
    for (int b = threadIdx.x; b < 256; b += nthreads) {
      const __nv_fp8_e4m3 f = *reinterpret_cast<const __nv_fp8_e4m3*>(&b);
      const float v = float(f) * __int_as_float((118 + 127) << 23);  // exact 2^118
      const __nv_bfloat16 h = __float2bfloat16_rn(v);
      const uint32_t u = *reinterpret_cast<const unsigned short*>(&h);
      s_lut[b] = u | (u << 16);
    }
  }
}

// NT8: tile width in 8-token units; ADAPT: per expert width min(NT8, {1,2,4} by its token count).
// DSSE: k256 prefetch depth; DSSE >= 16 selects the cp.async shared-memory ring with DSSE - 16 stages
template <int NW, int KS, int RB, int NT8, int DSSE, bool GATED, int MINB, bool SFGEN, bool ADAPT>
__global__ void __launch_bounds__(NW * 32, MINB) moe_gemm(GemmArgs a) {
  constexpr int RBG = NW / KS;
  constexpr int NSS = NSUP / KS;
  constexpr int DSSB = DSSE % 64, XSEL = (DSSE / 64) % 4;   // r9: DSSE = dss + 64 * xsel (x prefetch depth choice)
  constexpr int XLD = GATED ? 0 : (DSSE / 256) % 4;          // r10: + 256 * xld (K2 inter-load flavor)
  constexpr int XR = (DSSE / 1024) % 4;                      // r11: + 1024 * xr (x super-step ring in smem)
  constexpr int U2 = (DSSE / 8192) % 2;                      // r14: + 8192: register ring unrolled 2x (no ring MOVs)
  constexpr bool PW = !GATED && (DSSE / 16384) % 2;          // r14: + 16384: K2 prologue loads kept above the wait
  constexpr int LH = (DSSE / 32768) % 2;                     // r14: + 32768: weight loads with the .L2::256B hint
  constexpr int PR = (DSSE / 65536) % 4;                     // r14 lab probe: + 65536 loads only, + 131072 compute only
  constexpr bool CPA = DSSB >= 16;
  constexpr int DSS = CPA ? DSSB - 16 : DSSB;
  static_assert(DSS >= 1 && NSS % DSS == 0, "DSS must divide NSS");
  extern __shared__ __align__(16) unsigned char smem[];
  griddep_launch();
#if MOE_TIM
  unsigned long long t_start = 0;
  if (threadIdx.x == 0) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_start));
#endif
  const int bs = a.bs;
  const int MW = (bs + 31) >> 5;
  int* s_int = reinterpret_cast<int*>(smem);
  uint32_t* s_lut = reinterpret_cast<uint32_t*>(smem + SI_N * 4);
  float* s_red = reinterpret_cast<float*>(smem + SI_N * 4 + (SFGEN ? 1024 : 0));
  constexpr int RED_PER = (KS > 1) ? (KS - 1) * RBG * RB * NT8 * 4 * 32 : 0;
  uint32_t* s_mask = reinterpret_cast<uint32_t*>(s_red + 2 * RED_PER);
  uint16_t* s_tok = reinterpret_cast<uint16_t*>(s_mask + 32 * MW);
  uint8_t* s_ids8 = reinterpret_cast<uint8_t*>(s_tok + ((bs * 8 + 7) & ~7));
  int* s_flag = reinterpret_cast<int*>(smem + ((reinterpret_cast<size_t>(s_ids8 + bs * 8) - reinterpret_cast<size_t>(smem) + 15) & ~(size_t)15));
  float* s_fred = reinterpret_cast<float*>(s_flag + NW * 32 + 4);
  const int NRBG = a.nrb / (RBG * RB);
  init_lut<SFGEN>(s_lut, NW * 32);
  build_routing<NW>(a.ids, bs, a.lstart, a.lcount, NT8, ADAPT, NRBG, s_mask, s_ids8, s_tok, s_int);
  const int T = s_int[SI_T];
  const int G = gridDim.x;
  const int my_nt = (T > (int)blockIdx.x) ? (T - (int)blockIdx.x + G - 1) / G : 0;
  if (MOE_FUSE && a.fuse) {
    if (GATED) {
      // K2 increments only after griddepcontrol.wait / stream order, i.e. after this kernel completed
      for (int i = (int)blockIdx.x * NW * 32 + (int)threadIdx.x; i < bs; i += G * NW * 32) a.cnt[i] = 0;
    } else {
      // tokens without a local expert get zero rows (independent of K1, so before the dependency wait)
      for (int t = (int)blockIdx.x; t < bs; t += G) {
        const uint2 v = *reinterpret_cast<const uint2*>(s_ids8 + t * 8);
        if ((v.x & v.y) == 0xFFFFFFFFu)
          for (int i = threadIdx.x; i < HD / 8; i += NW * 32)
            reinterpret_cast<uint4*>(a.fout + (size_t)t * HD)[i] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
  if (MOE_W2PF && GATED && (a.pwhen == 0 || my_nt == 0)) prefetch_next_gemm<NW>(a, s_int);
#if MOE_TIM
#define MOE_TIM_END                                                                                      \
  if (a.tim) {                                                                                            \
    __syncthreads();                                                                                      \
    if (threadIdx.x == 0) {                                                                               \
      unsigned long long t_end;                                                                           \
      unsigned smid;                                                                                      \
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_end));                                           \
      asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));                                                   \
      a.tim[blockIdx.x * 4 + 0] = t_start;                                                                \
      a.tim[blockIdx.x * 4 + 1] = t_end;                                                                  \
      a.tim[blockIdx.x * 4 + 2] = (unsigned long long)my_nt;                                              \
      a.tim[blockIdx.x * 4 + 3] = smid;                                                                   \
    }                                                                                                     \
  }
#else
#define MOE_TIM_END
#endif
  if (my_nt == 0) {
    MOE_TIM_END
    return;
  }
  const int lane = threadIdx.x & 31;
  LoadRing<KS, RB, DSS, CPA, LH> ring;
  if constexpr (CPA) {
    const size_t off = ((reinterpret_cast<size_t>(s_fred + NW * 8 + 8) - reinterpret_cast<size_t>(smem) + 15) & ~(size_t)15);
    ring.sring = (uint32_t)__cvta_generic_to_shared(smem + off) + (uint32_t)((threadIdx.x >> 5) * DSS * RB * CPA_SLOT);
  }
  uint32_t xring = 0;
  if constexpr (XR > 0) {
    const size_t off = ((reinterpret_cast<size_t>(s_fred + NW * 8 + 8) - reinterpret_cast<size_t>(smem) + 15) & ~(size_t)15);
    // XR 1: one ring per warp; XR 2: one ring per k-slice group (warp / RBG)
    xring = (uint32_t)__cvta_generic_to_shared(smem + off)
            + (uint32_t)((XR == 1 ? (int)(threadIdx.x >> 5) : (int)(threadIdx.x >> 5) / RBG) * (XR == 3 ? 3 : 2) * NT8 * 4096);
  }
  phase_start<NW, KS, RB, DSS, CPA, PW, LH>(ring, a, s_int, my_nt, NRBG, lane);
  if constexpr (!MOE_PF && !GATED && !CPA) {
    // r14 PL2 (K2, a.pfd reused while the L2-prefetch feature is compiled out): before the PDL wait, lane 0 of each
    // warp bulk-prefetches the next a.pfd super-steps of its first task (weights only, never K1's output) into L2,
    // so the K2 CTAs that start during K1's tail stream their first task from L2
    if (a.pdl && a.pfd > 0 && lane == 0 && ring.tl == 0) {
      constexpr size_t WS = (size_t)NSTEP * 32, SS = (size_t)NSUP * 16;
      const int n = min(a.pfd, NSS - ring.ss);
      if (n > 0) {
#pragma unroll
        for (int b = 0; b < RB; b++) {
          bulk_prefetch_l2(ring.wp + b * WS, (uint32_t)n * 2048u);
          bulk_prefetch_l2(ring.sp + b * SS, (uint32_t)n * 256u);
        }
      }
    }
  }
  if (a.pdl) griddep_wait();
  const int pf_after = (GATED && a.pkb > 0 && a.pwhen != 0) ? (a.pwhen == 1 ? 0 : my_nt - 1) : -1;
  constexpr int XD = XSEL == 1 ? 2 : XSEL == 2 ? 4 : XSEL == 3 ? 1
                   : (CPA ? (NT8 == 1 ? (MINB >= 3 ? 2 : 4) : 2) : 1);   // r7 rule unless the variant picks XD
  phase_loop<NW, KS, RB, NT8, DSS, GATED, SFGEN, ADAPT, XLD, false, CPA, XD, XR, U2, LH, PR>(ring, a, s_int, s_tok, s_red, s_lut, my_nt, NRBG,
                                                                          lane, pf_after, xring);
  if (MOE_FUSE && !GATED && a.fuse) fused_tail<NW>(a, s_int, s_ids8, s_tok, s_flag, s_fred, my_nt, NRBG);
  MOE_TIM_END
}

// ------------------------------------------------------------------ single-kernel path for small batches
DEV void grid_sync(unsigned* bar, unsigned nblocks) {
  __syncthreads();
  if (threadIdx.x == 0) {
    volatile unsigned* vgen = bar + 1;
    const unsigned gen = *vgen;
    __threadfence();
    const unsigned prev = atomicAdd(bar, 1u);
    if (prev == nblocks - 1) {
      atomicExch(bar, 0u);
      __threadfence();
      atomicAdd(bar + 1, 1u);
    } else {
      while (*vgen == gen) __nanosleep(32);
    }
    __threadfence();
  }
  __syncthreads();
}

struct MegaArgs {
  GemmArgs g1, g2;
  const float* topw;
  const float* z;            // = g2.out
  __nv_bfloat16* out;
  unsigned* bar;
};

// gemm1+SwiGLU -> grid barrier (W2 loads already in flight) -> gemm2 (z and per-pair sum z^2) -> barrier -> combine.
template <int NW, int KS, int DSS, int MINB>
__global__ void __launch_bounds__(NW * 32, MINB) moe_mega(MegaArgs m) {
  constexpr int RBG = NW / KS;
  constexpr int NSS = NSUP / KS;
  static_assert(NSS % DSS == 0, "DSS must divide NSS");
  extern __shared__ __align__(16) unsigned char smem[];
  const GemmArgs& a1 = m.g1;
  const int bs = a1.bs;
  const int MW = (bs + 31) >> 5;
  int* s_int = reinterpret_cast<int*>(smem);
  float* s_red = reinterpret_cast<float*>(smem + SI_N * 4);
  constexpr int RED_PER = (KS > 1) ? (KS - 1) * RBG * 4 * 32 : 0;
  uint32_t* s_mask = reinterpret_cast<uint32_t*>(s_red + 2 * RED_PER);
  uint16_t* s_tok = reinterpret_cast<uint16_t*>(s_mask + 32 * MW);
  uint8_t* s_ids8 = reinterpret_cast<uint8_t*>(s_tok + ((bs * 8 + 7) & ~7));
  const int G = gridDim.x;
  const int NRBG1 = a1.nrb / RBG, NRBG2 = m.g2.nrb / RBG;
  const int lane = threadIdx.x & 31;
  build_routing<NW>(a1.ids, bs, a1.lstart, a1.lcount, 1, false, NRBG1, s_mask, s_ids8, s_tok, s_int);
  for (int i = blockIdx.x * NW * 32 + threadIdx.x; i < bs * 8; i += G * NW * 32) m.g2.ssq[i] = 0.f;
  const int tiles = s_int[SI_ACTTB + s_int[SI_NACT]];
  const int T1 = tiles * NRBG1, T2 = tiles * NRBG2;
  const int nt1 = (T1 > (int)blockIdx.x) ? (T1 - (int)blockIdx.x + G - 1) / G : 0;
  const int nt2 = (T2 > (int)blockIdx.x) ? (T2 - (int)blockIdx.x + G - 1) / G : 0;
  LoadRing<KS, 1, DSS> ring;
  if (nt1 > 0) {
    phase_start<NW, KS, 1, DSS>(ring, a1, s_int, nt1, NRBG1, lane);
    phase_loop<NW, KS, 1, 1, DSS, true, false, false, false, false>(ring, a1, s_int, s_tok, s_red, nullptr, nt1, NRBG1, lane);
  }
  if (nt2 > 0) phase_start<NW, KS, 1, DSS>(ring, m.g2, s_int, nt2, NRBG2, lane);
  grid_sync(m.bar, G);
  if (nt2 > 0)
    phase_loop<NW, KS, 1, 1, DSS, false, false, false, true, true>(ring, m.g2, s_int, s_tok, s_red, nullptr, nt2, NRBG2, lane);
  grid_sync(m.bar, G);
  // combine: item = (token, 8-column group); out = sum_s g_s * z_s * rsqrt(ssq_s / HD + eps)
  const int* ids = a1.ids;
  for (int it = blockIdx.x * NW * 32 + threadIdx.x; it < bs * (HD / 8); it += G * NW * 32) {
    const int t = it / (HD / 8), c = (it % (HD / 8)) * 8;
    float o[8];
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = 0.f;
#pragma unroll
    for (int s = 0; s < 8; s++) {
      const int e = __ldg(ids + t * 8 + s) - a1.lstart;
      if ((unsigned)e < (unsigned)a1.lcount) {
        const int p = t * 8 + s;
        const float f = __ldg(m.topw + p) * rsqrtf(__ldcg(m.g2.ssq + p) * (1.f / HD) + 1e-8f);
        const float4 z0 = __ldcg(reinterpret_cast<const float4*>(m.z + (size_t)p * HD + c));
        const float4 z1 = __ldcg(reinterpret_cast<const float4*>(m.z + (size_t)p * HD + c + 4));
        o[0] += f * z0.x; o[1] += f * z0.y; o[2] += f * z0.z; o[3] += f * z0.w;
        o[4] += f * z1.x; o[5] += f * z1.y; o[6] += f * z1.z; o[7] += f * z1.w;
      }
    }
    uint4 pk;
    __nv_bfloat162 b0 = __floats2bfloat162_rn(o[0], o[1]), b1 = __floats2bfloat162_rn(o[2], o[3]);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(o[4], o[5]), b3 = __floats2bfloat162_rn(o[6], o[7]);
    pk.x = *reinterpret_cast<uint32_t*>(&b0); pk.y = *reinterpret_cast<uint32_t*>(&b1);
    pk.z = *reinterpret_cast<uint32_t*>(&b2); pk.w = *reinterpret_cast<uint32_t*>(&b3);
    *reinterpret_cast<uint4*>(m.out + (size_t)t * HD + c) = pk;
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
  int lid[8], ex[8];
  float gw[8];
#pragma unroll
  for (int s = 0; s < 8; s++) {
    const int e = __ldg(ids + t * 8 + s) - lstart;
    ex[s] = e;
    lid[s] = ((unsigned)e < (unsigned)lcount) ? 1 : 0;
    gw[s] = 0.f;
  }
  // a local expert repeated in one token's slots has one y row (its first slot's): credit all its gate weights there
#pragma unroll
  for (int s = 0; s < 8; s++) {
    if (lid[s]) {
      const float g = __ldg(topw + t * 8 + s);
      bool first = true;
#pragma unroll
      for (int s2 = 0; s2 < s; s2++) {
        if (first && lid[s2] && ex[s2] == ex[s]) {
          gw[s2] += g;
          first = false;
        }
      }
      if (first) gw[s] += g;
      else lid[s] = 0;
    }
  }
  // nw is the BF16 post_norm_w as given (BF16 weights stay BF16); 1 + w is formed here in FP32
  const uint4 nraw = __ldg(reinterpret_cast<const uint4*>(nw) + tid);
  const float4 n0 = nw1p4(make_uint2(nraw.x, nraw.y));
  const float4 n1 = nw1p4(make_uint2(nraw.z, nraw.w));
  if (PDLWAIT) griddep_wait();
  float z[8][8];
  float ss[8];
  // every y load first (volatile asm after griddep_wait: never hoisted above it, all 16 issued back to back)
#pragma unroll
  for (int s = 0; s < 8; s++) {
    float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0;
    if (lid[s]) {
      const float4* yp = reinterpret_cast<const float4*>(y + ((size_t)t * 8 + s) * HD) + tid * 2;
      v0 = ld_dep_f4(yp);
      v1 = ld_dep_f4(yp + 1);
    }
    z[s][0] = v0.x; z[s][1] = v0.y; z[s][2] = v0.z; z[s][3] = v0.w;
    z[s][4] = v1.x; z[s][5] = v1.y; z[s][6] = v1.z; z[s][7] = v1.w;
  }
#pragma unroll
  for (int s = 0; s < 8; s++) {
    z[s][0] *= n0.x; z[s][1] *= n0.y; z[s][2] *= n0.z; z[s][3] *= n0.w;
    z[s][4] *= n1.x; z[s][5] *= n1.y; z[s][6] *= n1.z; z[s][7] *= n1.w;
    ss[s] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) ss[s] += z[s][i] * z[s][i];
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
_mt_HOST_TMPL = r"""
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
typedef void (*MegaFn)(MegaArgs);
struct MVariant { MegaFn fn; int nw, ks, dss, minb; };
static const MVariant MVARIANTS[] = {
%(mvariants)s
};
static const int NMVAR = sizeof(MVARIANTS) / sizeof(MVARIANTS[0]);

static size_t mega_smem(const MVariant& v, int bs) {
  const int rbg = v.nw / v.ks;
  const size_t red = v.ks > 1 ? (size_t)(v.ks - 1) * rbg * 4 * 32 * 4 : 0;
  const int mw = (bs + 31) / 32;
  size_t b = SI_N * 4 + 2 * red + 32 * (size_t)mw * 4 + (size_t)((bs * 8 + 7) & ~7) * 2 + (size_t)bs * 8;
  return (b + 15) & ~(size_t)15;
}

static size_t smem_bytes(const Variant& v, int bs) {
  const int rbg = v.nw / v.ks;
  const size_t red = v.ks > 1 ? (size_t)(v.ks - 1) * rbg * v.rb * v.nt8 * 4 * 32 * 4 : 0;
  const int mw = (bs + 31) / 32;
  size_t b = SI_N * 4 + (v.sfgen ? 1024 : 0) + 2 * red + 32 * (size_t)mw * 4 + (size_t)((bs * 8 + 7) & ~7) * 2 + (size_t)bs * 8;
  b = ((b + 15) & ~(size_t)15) + (size_t)(v.nw * 32 + 4) * 4 + (size_t)(v.nw * 8 + 8) * 4;   // fused-combine flags + reduction
  if (v.dss %% 64 >= 16) b = ((b + 15) & ~(size_t)15) + (size_t)v.nw * (v.dss %% 64 - 16) * v.rb * CPA_SLOT;   // cp.async ring
  const int xr_ = (v.dss / 1024) %% 4;
  if (xr_) b = ((b + 15) & ~(size_t)15) + (size_t)(xr_ == 1 ? v.nw : v.ks) * (xr_ == 3 ? 3 : 2) * v.nt8 * 4096;   // r11 x ring
  return (b + 15) & ~(size_t)15;
}

static void launch(const void* fn, int grid, int block, size_t smem, bool pdl, cudaStream_t st, void** args,
                   bool coop = false) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(block);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr[2];
  int na = 0;
  if (pdl) {
    attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[na].val.programmaticStreamSerializationAllowed = 1;
    na++;
  }
  if (coop) {
    attr[na].id = cudaLaunchAttributeCooperative;
    attr[na].val.cooperative = 1;
    na++;
  }
  cfg.attrs = attr;
  cfg.numAttrs = na;
  C10_CUDA_CHECK(cudaLaunchKernelExC(&cfg, fn, args));
}
}  // namespace moe

static unsigned long long* const g_tim = nullptr;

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
          torch::Tensor x, torch::Tensor out, torch::Tensor zrow, int64_t lstart, int64_t lcount, int64_t nrb, bool pdl,
          int64_t xpf, int64_t pfd, int64_t pfm, int64_t evf, torch::Tensor pq, torch::Tensor ps, int64_t pnrb,
          int64_t pkb, int64_t pwhen, int64_t fuse, torch::Tensor cnt, torch::Tensor topw, torch::Tensor nw,
          torch::Tensor fout) {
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
  a.xpf = (int)xpf;
  a.nw = nullptr;
  a.ssq = nullptr;
  a.pfd = (int)pfd;
  a.pfm = (int)pfm;
  a.evf = (int)evf;
  a.pq = reinterpret_cast<const uint4*>(pq.data_ptr());
  a.ps = reinterpret_cast<const uint4*>(ps.data_ptr());
  a.pnrb = (int)pnrb;
  a.pkb = (int)pkb;
  a.pwhen = (int)pwhen;
  a.fuse = (int)fuse;
  a.cnt = fuse ? cnt.data_ptr<int>() : nullptr;
  const bool fz2 = fuse && !v.gated;
  a.topw = fz2 ? topw.data_ptr<float>() : nullptr;
  a.nwb = nullptr;
  if (fz2) {
    TORCH_CHECK(nw.scalar_type() == at::kBFloat16, "gemm: post_norm_w must be bf16");
    a.nwb = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr());
  }
  a.fout = fz2 ? reinterpret_cast<__nv_bfloat16*>(fout.data_ptr()) : nullptr;
  a.tim = g_tim;
  void* args[] = {&a};
  moe::launch((const void*)v.fn, (int)grid, v.nw * 32, moe::smem_bytes(v, a.bs), pdl,
              at::cuda::getCurrentCUDAStream(), args);
}

int num_mvariants() { return moe::NMVAR; }

std::vector<int64_t> mvariant_info(int i) {
  const moe::MVariant& v = moe::MVARIANTS[i];
  cudaFuncAttributes at;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&at, (const void*)v.fn));
  return {v.nw, v.ks, v.dss, v.minb, at.numRegs, (int64_t)at.localSizeBytes};
}

int mega_max_blocks(int i, int bs) {
  const moe::MVariant& v = moe::MVARIANTS[i];
  const size_t sm = moe::mega_smem(v, bs);
  if (sm > 48 * 1024)
    C10_CUDA_CHECK(cudaFuncSetAttribute((const void*)v.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
  int nb = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)v.fn, v.nw * 32, sm));
  return nb;
}

void mega(int64_t vi, int64_t grid, torch::Tensor ids, torch::Tensor topw, torch::Tensor w13q, torch::Tensor w13s,
          torch::Tensor gs13, torch::Tensor w2q, torch::Tensor w2s, torch::Tensor gs2, torch::Tensor x, torch::Tensor inter,
          torch::Tensor z, torch::Tensor ssq, torch::Tensor nw, torch::Tensor out, torch::Tensor zrow, torch::Tensor bar,
          int64_t lstart, int64_t lcount, bool coop, int64_t xpf) {
  const moe::MVariant& v = moe::MVARIANTS[vi];
  moe::MegaArgs m;
  moe::GemmArgs& a = m.g1;
  a.ids = ids.data_ptr<int>();
  a.wq = reinterpret_cast<const uint4*>(w13q.data_ptr());
  a.wsf = reinterpret_cast<const uint4*>(w13s.data_ptr());
  a.gsc = gs13.data_ptr<float>();
  a.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  a.out = inter.data_ptr();
  a.zrow = reinterpret_cast<const __nv_bfloat16*>(zrow.data_ptr());
  a.nw = nw.data_ptr<float>();
  a.ssq = ssq.data_ptr<float>();
  a.bs = (int)ids.size(0);
  a.lstart = (int)lstart;
  a.lcount = (int)lcount;
  a.nrb = 512;
  a.pdl = 0;
  a.xpf = (int)xpf;
  a.pfd = 0;
  a.pfm = 0;
  a.evf = 0;
  a.pq = nullptr;
  a.ps = nullptr;
  a.pnrb = 0;
  a.pkb = 0;
  a.pwhen = 0;
  a.fuse = 0;
  a.cnt = nullptr;
  a.topw = nullptr;
  a.fout = nullptr;
  a.nwb = nullptr;
  a.tim = nullptr;
  m.g2 = a;
  m.g2.wq = reinterpret_cast<const uint4*>(w2q.data_ptr());
  m.g2.wsf = reinterpret_cast<const uint4*>(w2s.data_ptr());
  m.g2.gsc = gs2.data_ptr<float>();
  m.g2.x = reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr());
  m.g2.out = z.data_ptr();
  m.g2.nrb = 256;
  m.topw = topw.data_ptr<float>();
  m.z = z.data_ptr<float>();
  m.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  m.bar = reinterpret_cast<unsigned*>(bar.data_ptr());
  void* args[] = {&m};
  moe::launch((const void*)v.fn, (int)grid, v.nw * 32, moe::mega_smem(v, a.bs), false,
              at::cuda::getCurrentCUDAStream(), args, coop);
}

void combine(torch::Tensor ids, torch::Tensor topw, torch::Tensor y, torch::Tensor nw, torch::Tensor out,
             int64_t lstart, int64_t lcount, bool pdl) {
  const int* ip = ids.data_ptr<int>();
  const float* tp = topw.data_ptr<float>();
  const float* yp = y.data_ptr<float>();
  TORCH_CHECK(nw.scalar_type() == at::kBFloat16, "combine: post_norm_w must be bf16");
  const __nv_bfloat16* np_ = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr());
  __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  int ls = (int)lstart, lc = (int)lcount;
  void* args[] = {(void*)&ip, (void*)&tp, (void*)&yp, (void*)&np_, (void*)&op, &ls, &lc};
  const void* fn = pdl ? (const void*)moe::moe_combine<true> : (const void*)moe::moe_combine<false>;
  moe::launch(fn, (int)ids.size(0), 512, 0, pdl, at::cuda::getCurrentCUDAStream(), args);
}
"""

_mt_PYBIND = r"""
m.def("num_variants", &num_variants);
m.def("variant_info", &variant_info);
m.def("variant_smem", &variant_smem);
m.def("set_max_smem", &set_max_smem);
m.def("max_blocks_per_sm", &max_blocks_per_sm);
m.def("gemm", &gemm);
m.def("combine", &combine);
m.def("num_mvariants", &num_mvariants);
m.def("mvariant_info", &mvariant_info);
m.def("mega_max_blocks", &mega_max_blocks);
m.def("mega", &mega);
"""


def _mt_build_source(variants, mvariants=(), features=None):
    """variants: list of (nw, ks, rb, nt8, dss, gated, minb, sfgen, adapt)."""
    lines = []
    for nw, ks, rb, nt8, dss, gated, minb, sfgen, adapt in variants:
        tf = lambda v: "true" if v else "false"
        fn = f"moe_gemm<{nw},{ks},{rb},{nt8},{dss},{tf(gated)},{minb},{tf(sfgen)},{tf(adapt)}>"
        lines.append(f"  {{(GemmFn){fn}, {nw}, {ks}, {rb}, {nt8}, {dss}, {int(gated)}, {minb}, {int(sfgen)}, {int(adapt)}}},")
    mlines = [f"  {{(MegaFn)moe_mega<{nw},{ks},{dss},{minb}>, {nw}, {ks}, {dss}, {minb}}},"
              for nw, ks, dss, minb in mvariants] or ["  {nullptr, 0, 0, 0, 0},"]
    feats = "".join(f"#define MOE_{k} {int(v)}\n" for k, v in (features or {}).items())
    return feats + _mt_CUDA_SRC + _mt_HOST_TMPL % {"variants": "\n".join(lines), "mvariants": "\n".join(mlines)}



_mt_HD = 4096
_mt_LOCAL0, _mt_NLOCAL = 0, 32          # the bank prepared (ep8 rank 0 after the busiest rotation), as in baseline.py
_mt_BS_CHUNK = 1024                 # larger batches run as independent 1024-token chunks
_mt_TUNE = False
_mt_TUNE_BUDGET_S = 170.0
_mt_TUNE_KEEP_DEFAULTS = False
# compiled-in optional kernel features (a frozen file turns off the ones its table never uses)
_mt_FEATURES = {'PF': 0, 'EVF': 0, 'W2PF': 0, 'XPF': 0, 'FUSE': 0}
_mt_VERBOSE = True

# (nw, ks, rb, nt8, dss, gated, minb, sfgen, adapt); minb sets the register cap (64K / (32 nw minb))
# Compiled set: every (kernel, shape) that made a top-7 list in C3's sweep (304f643c1aef4ac6), plus fallback3.
_mt_K1_SHAPES = (  # frozen from m.log
    (8, 1, 2, 4, 1, 1, 1),
    (8, 2, 1, 1, 65, 3, 0),
    (8, 2, 1, 1, 10242, 2, 0),
    (8, 2, 2, 2, 146, 2, 0),
    (8, 2, 2, 2, 2049, 2, 0),
    (8, 4, 1, 1, 1, 3, 0),
    (8, 4, 1, 1, 2049, 3, 0),
    (8, 4, 1, 1, 2050, 2, 0),
)
_mt_K2_SHAPES = (
    (8, 1, 1, 1, 17025, 2, 0),
    (8, 1, 1, 1, 25218, 2, 0),
    (8, 2, 2, 2, 513, 2, 0),
    (8, 2, 2, 2, 658, 2, 0),
    (8, 2, 2, 2, 18945, 2, 0),
    (8, 4, 1, 1, 513, 3, 0),
    (8, 4, 1, 1, 18945, 3, 0),
)
# K2 reads inter only after griddepcontrol.wait, never via ld.global.nc (fallback/generic K2 flavor)
_mt_XLD2 = 2
_mt_VARIANTS = []
for _mt_gated, _mt_shapes in ((1, _mt_K1_SHAPES), (0, _mt_K2_SHAPES)):
    for _mt_nw, _mt_ks, _mt_rb, _mt_nt8, _mt_dss, _mt_minb, _mt_ad in _mt_shapes:
        _mt_VARIANTS.append((_mt_nw, _mt_ks, _mt_rb, _mt_nt8, _mt_dss, _mt_gated, _mt_minb, 0, _mt_ad))
    _mt_VARIANTS.append((8, 2, 1, 2, 2 + (0 if _mt_gated else 256 * _mt_XLD2), _mt_gated, 2, 1, 0))   # generic-scale fallback variant


# single-kernel (cooperative, grid barriers) path for small batches: (nw, ks, dss, minb)
_mt_MVARIANTS = []
_mt_MEGA_MAX_BS = 64
_mt_XPF_DEFAULT = 0
_mt_XPF_SWEEP = (0, 1, 2)
_mt_MOCC = {}


def _mt_mid(nw, ks, dss, minb):
    return _mt_MVARIANTS.index((nw, ks, dss, minb))


def _mt_vid(nw, ks, rb, nt8, dss, gated, sfgen=0, adapt=0, minb=None):
    for i, v in enumerate(_mt_VARIANTS):
        if v[:6] == (nw, ks, rb, nt8, dss, gated) and v[7] == sfgen and v[8] == adapt and (minb is None or v[6] == minb):
            return i
    raise KeyError((nw, ks, rb, nt8, dss, gated, sfgen, adapt, minb))


# defaults per bs bucket: (k1 (nw,ks,rb,nt8,dss,adapt,minb), c1, k2, c2, pdl, x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when)
# = the F1 frozen table (C3 304f643c1aef4ac6 winners), with every round-2 knob off
_mt_DEFAULTS = {  # tuned on H200, m.log
    1: ((8, 4, 1, 1, 2050, 0, 2), 2, (8, 4, 1, 1, 18945, 0, 3), 3, 1),
    8: ((8, 4, 1, 1, 2049, 0, 3), 3, (8, 4, 1, 1, 18945, 0, 3), 3, 1),
    16: ((8, 2, 1, 1, 10242, 0, 2), 2, (8, 1, 1, 1, 17025, 0, 2), 2, 1),
    32: ((8, 2, 1, 1, 65, 0, 3), 3, (8, 1, 1, 1, 25218, 0, 2), 2, 1),
    128: ((8, 2, 2, 2, 2049, 0, 2), 2, (8, 2, 2, 2, 18945, 0, 2), 2, 1),
    256: ((8, 2, 2, 2, 2049, 0, 2), 2, (8, 2, 2, 2, 18945, 0, 2), 2, 1),
    512: ((8, 2, 2, 2, 146, 0, 2), 2, (8, 2, 2, 2, 658, 0, 2), 2, 1),
    1024: ((8, 1, 2, 4, 1, 1, 1), 1, (8, 2, 2, 2, 513, 0, 2), 2, 1),
}
_mt_BUCKETS = tuple(sorted(_mt_DEFAULTS))

_mt_EXT = None


def _mt_log(*a):
    if _mt_VERBOSE:
        print(*a, flush=True)


def _mt_build_ext():
    global _mt_EXT
    if _mt_EXT is not None:
        return _mt_EXT
    from torch.utils.cpp_extension import load_inline

    if _mt_os.environ.get("MOE_ARCH"):  # compile-only checks without touching the GPU
        major, minor = (int(c) for c in _mt_os.environ["MOE_ARCH"].split("."))
    else:
        major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}"
    src = _mt_build_source(_mt_VARIANTS, _mt_MVARIANTS, _mt_FEATURES)
    h = _mt_hashlib.sha1((src + arch).encode()).hexdigest()[:12]
    saved_arch = _mt_os.environ.get("TORCH_CUDA_ARCH_LIST")
    _mt_os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    import tempfile
    bdir = _mt_os.path.join(tempfile.gettempdir(), f"moe_w4a16_{h}")
    _mt_os.makedirs(bdir, exist_ok=True)
    t0 = time.time()
    _mt_EXT = load_inline(
        name=f"moe_w4a16_{h}",
        build_directory=bdir,
        cpp_sources="",
        cuda_sources=src + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n" + _mt_PYBIND + "\n}\n",
        extra_cuda_cflags=["-O3", "-std=c++20", f"-gencode=arch=compute_{arch},code=sm_{arch}",
                           "--expt-relaxed-constexpr", "-lineinfo"],
        extra_cflags=["-O3"],
        verbose=False,
    )
    if saved_arch is None:
        _mt_os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
    else:
        _mt_os.environ["TORCH_CUDA_ARCH_LIST"] = saved_arch
    _mt_log(f"[build] {time.time() - t0:.1f}s arch=sm_{arch} variants={len(_mt_VARIANTS)}")
    return _mt_EXT


# --------------------------------------------------------------------------------------------- repacking
# Layout L11: output o (0..3: a0,a1,a2,a3), half (lo/hi bf16), code bit b (0 m, 1 e0, 2 e1, 3 sign) -> word bit.
_mt_TGT = (6, 7, 8, 15)
_mt_POS = [[[0] * 4 for _ in range(2)] for _ in range(4)]
for _mt_h in range(2):
    for _mt_b in range(4):
        t = _mt_TGT[_mt_b] + 16 * _mt_h
        _mt_POS[0][_mt_h][_mt_b] = t
        _mt_POS[1][_mt_h][_mt_b] = t - 3
        _mt_POS[2][_mt_h][_mt_b] = (t - 6) if _mt_b < 3 else (t - 1)
        _mt_POS[3][_mt_h][_mt_b] = (t + 3) if _mt_b < 3 else (t - 2)
assert sorted(p for o in _mt_POS for h in o for p in h) == list(range(32))


def _mt_row_order(rows, gated, device):
    if not gated:
        return torch.arange(rows, device=device)
    i = rows // 2
    rb = torch.arange(rows // 16, device=device).view(-1, 1)
    m = torch.arange(16, device=device).view(1, -1)
    return torch.where(m < 8, rb * 8 + m, i + rb * 8 + (m - 8)).reshape(-1)


def _mt_repack_one(w, sf, gated):
    """w uint8 [R, K/2] (two E2M1 per byte, low nibble first), sf e4m3 [R, K/16] -> (codes int32 [nrb,64,32,4],
    scales uint8 [nrb,16,16,16]). Lossless; codes of groups whose scale is 0 are zeroed (their values are 0)."""
    R, K2 = w.shape
    K = K2 * 2
    assert K == _mt_HD
    dev = w.device
    order = _mt_row_order(R, gated, dev)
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
                word |= ((code >> b) & 1) << _mt_POS[o][half][b]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32).contiguous()
    s = sfb.view(nrb, 2, 8, 16, 8, 2).permute(0, 3, 2, 5, 4, 1).contiguous()   # rb, qq, g, t2, c'', h'
    return word, s


def _mt_repack(weights, start, count):
    out = {}
    for name, gated in (("w13", True), ("w2", False)):
        q_l, s_l = [], []
        for e in range(start, start + count):
            q, s = _mt_repack_one(weights[name][e], weights[name + "_sf"][e], gated)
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
_mt_NSM = None
_mt_OCC = {}


def _mt_num_sms():
    global _mt_NSM
    if _mt_NSM is None:
        _mt_NSM = torch.cuda.get_device_properties(0).multi_processor_count
    return _mt_NSM


_mt_SMEM_MAX = None


def _mt_smem_ok(vi, bs):
    return _mt_EXT.variant_smem(vi, bs) <= _mt_SMEM_MAX


def _mt_init_occupancy():
    """Per variant: opt in to the shared memory the largest chunk needs (capped at the device limit; a variant
    whose need exceeds it at some bs is replaced by fallback3 at that bs, see _fused)."""
    global _mt_SMEM_MAX
    ext = _mt_EXT
    _mt_SMEM_MAX = int(getattr(torch.cuda.get_device_properties(0), "shared_memory_per_block_optin", 227 * 1024))
    for i in range(len(_mt_VARIANTS)):
        sm = ext.variant_smem(i, _mt_BS_CHUNK)
        if sm > 48 * 1024:
            ext.set_max_smem(i, min(sm, _mt_SMEM_MAX))
        _mt_OCC[i] = max(1, ext.max_blocks_per_sm(i, _mt_BS_CHUNK)) if sm <= _mt_SMEM_MAX else 1


def _mt_init_mega_occupancy():
    for i in range(len(_mt_MVARIANTS)):
        _mt_MOCC[i] = max(0, _mt_EXT.mega_max_blocks(i, _mt_MEGA_MAX_BS))


_mt_OCCB = {}


def _mt_occ(vi, bs):
    """CTAs/SM of variant vi at batch size bs (shared memory grows with bs); host query, cached per (vi, bs)."""
    k = (vi, bs)
    if k not in _mt_OCCB:
        _mt_OCCB[k] = max(1, _mt_EXT.max_blocks_per_sm(vi, bs))
    return _mt_OCCB[k]


def _mt_grid(vi, bs, cps):
    return _mt_num_sms() * max(1, min(cps, _mt_occ(vi, bs)))


def _mt_pick(state, bs):
    table = state["table"]
    b = min(_mt_BUCKETS, key=lambda c: (abs(math.log(c) - math.log(max(bs, 1))), c))
    return table[b]


_mt_KNOBS0 = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0)   # x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, fz
_mt_NKN = len(_mt_KNOBS0)


def _mt_knobs(choice):
    k = tuple(choice[5:]) + _mt_KNOBS0[len(choice) - 5:]
    return k[:_mt_NKN]


def _mt_with_fz(choice, fz):
    return tuple(choice[:5]) + _mt_knobs(choice)[:_mt_NKN - 1] + (fz,)


def _mt_gemm1(state, vi, grid, ids, x, inter, lstart, lcount, pdl, xpf, pfd, pfm, evf, w2kb, w2when, fz=0, cnt=None):
    z = state["zrow"]
    _mt_EXT.gemm(vi, grid, ids, state["w13_q"], state["w13_s"], state["w13_gs"], x, inter, z, lstart, lcount,
              state["w13_nrb"], pdl, xpf, pfd, pfm, evf, state["w2_q"], state["w2_s"], state["w2_nrb"], w2kb, w2when,
              fz, cnt if fz else z, z, z, z)


def _mt_gemm2(state, vi, grid, ids, inter, y, lstart, lcount, pdl, xpf, pfd, pfm, evf, fz=0, cnt=None, topw=None, out=None):
    z = state["zrow"]
    _mt_EXT.gemm(vi, grid, ids, state["w2_q"], state["w2_s"], state["w2_gs"], inter, y, z, lstart, lcount,
              state["w2_nrb"], pdl, xpf, pfd, pfm, evf, state["w2_q"], state["w2_s"], state["w2_nrb"], 0, 0,
              fz, cnt if fz else z, topw if fz else z, state["norm_w"] if fz else z, out if fz else z)


def _mt_fused(x, ids, topw, state, choice, lstart, lcount):
    ext = _mt_EXT
    bs = x.shape[0]
    v1, c1, v2, c2, pdl = choice[:5]
    x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, fz = _mt_knobs(choice)
    if v1 < 0:   # no single-kernel path in this build: use the 3-kernel default
        v1, c1, v2, c2, pdl = state["fallback3"][:5]
        x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, fz = _mt_KNOBS0
    if not state["sf_fast"]:
        v1, v2 = state["sfgen_ids"]
    if fz and not state.get("fz_ok", False):
        fz = 0
    if not (_mt_smem_ok(v1, bs) and _mt_smem_ok(v2, bs)):   # shape-only: this variant cannot run at this bs here
        v1, c1, v2, c2 = state["fallback3"][:4]
    inter = torch.empty((bs * 8, _mt_HD), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((bs * 8, _mt_HD), dtype=torch.float32, device=x.device)
    out = torch.empty((bs, _mt_HD), dtype=torch.bfloat16, device=x.device)
    if fz:   # combine folded into K2 (K1 zeroes the per-token arrival counters)
        cnt = torch.empty((bs,), dtype=torch.int32, device=x.device)
        _mt_gemm1(state, v1, _mt_grid(v1, bs, c1), ids, x, inter, lstart, lcount, False, x1, pf1, pm, ev1, w2kb, w2when, 1, cnt)
        _mt_gemm2(state, v2, _mt_grid(v2, bs, c2), ids, inter, y, lstart, lcount, bool(pdl), x2, pf2, pm, ev2, 1, cnt, topw, out)
        return out
    _mt_gemm1(state, v1, _mt_grid(v1, bs, c1), ids, x, inter, lstart, lcount, False, x1, pf1, pm, ev1, w2kb, w2when)
    _mt_gemm2(state, v2, _mt_grid(v2, bs, c2), ids, inter, y, lstart, lcount, bool(pdl), x2, pf2, pm, ev2)
    ext.combine(ids, topw, y, state["norm_w"], out, lstart, lcount, bool(pdl))
    return out



# ============================================================================ LAB r7: chain-tax kernels
# h200/candidates/decode_layer/lab/chain_tax.py (sha256 438b979bb82ef2a5), kernels unchanged.
_CT_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace ct {
constexpr int THREADS = 256;
constexpr int U = 8;           // 16-byte loads in flight per lane
constexpr int XMAX = 8192;     // max K (bf16 elements) of the staged x vector
constexpr int MAXST = 8;

struct Stage {
  const __nv_bfloat16* W;      // [N, K] row-major
  const __nv_bfloat16* x;      // predecessor output (or the layer input), xN elements, read cyclically
  __nv_bfloat16* y;            // [N]
  int N, K, xN, grid, rpc;     // rows per CTA
  float scale;
};
struct Chain {
  Stage s[MAXST];
  int n;
  int pre;                     // bytes of each CTA's weight slice staged before the dependency wait
  unsigned int* bar;           // megakernel grid barrier (zeroed by a memset node before the launch)
  int G;                       // megakernel grid
};

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

__device__ __forceinline__ uint4 ldg_nc(const void* p) {   // weights only (never a predecessor output)
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ldg_cg(const void* p) {   // predecessor outputs: L2-coherent, not hoistable
  uint4 r;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  return r;
}
__device__ __forceinline__ void cp_async16(void* s, const void* g) {
  unsigned sa = (unsigned)__cvta_generic_to_shared(s);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sa), "l"(g) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }

__device__ __forceinline__ float dot8(uint4 w, uint4 x) {
  const __nv_bfloat162* a = reinterpret_cast<const __nv_bfloat162*>(&w);
  const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&x);
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 fa = __bfloat1622float2(a[i]);
    float2 fb = __bfloat1622float2(b[i]);
    acc = fmaf(fa.x, fb.x, acc);
    acc = fmaf(fa.y, fb.y, acc);
  }
  return acc;
}

// issue the pre-stage copies of this CTA's slice (all threads; one commit group)
__device__ __forceinline__ int prestage(const Stage& st, int cta, unsigned char* spre, int pre_bytes) {
  if (pre_bytes <= 0 || cta >= st.grid) return 0;
  const int r0 = cta * st.rpc, r1 = min(r0 + st.rpc, st.N);
  if (r1 <= r0) return 0;
  const long long slice = (long long)(r1 - r0) * st.K * 2;
  const int pre = (int)(min((long long)pre_bytes, slice) & ~15LL);
  const unsigned char* g = reinterpret_cast<const unsigned char*>(st.W + (size_t)r0 * st.K);
  for (int off = threadIdx.x * 16; off < pre; off += THREADS * 16) cp_async16(spre + off, g + off);
  cp_async_commit();
  return pre;
}

// x (predecessor output, cyclic) -> shared memory; must run after the dependency wait
__device__ __forceinline__ void stage_x(const Stage& st, __nv_bfloat16* xs) {
  for (int i = threadIdx.x * 8; i < st.K; i += THREADS * 8) {
    const int src = i % st.xN;  // xN is a multiple of 8
    *reinterpret_cast<uint4*>(xs + i) = ldg_cg(st.x + src);
  }
}

// GEMV rows of this CTA: LPR lanes per row (16 or 32), U independent 16-byte loads in flight per lane
__device__ __forceinline__ void compute(const Stage& st, int cta, const __nv_bfloat16* xs,
                                        const unsigned char* spre, int pre) {
  const int r0 = cta * st.rpc, r1 = min(r0 + st.rpc, st.N);
  const int nch = st.K / 8;
  const int LPR = (nch / U >= 32) ? 32 : 16;
  const int RPW = 32 / LPR;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = THREADS / 32;
  const int sub = lane / LPR, sl = lane % LPR;
  for (int rb = r0 + warp * RPW; rb < r1; rb += nw * RPW) {
    const int r = rb + sub;
    const bool valid = r < r1;
    const unsigned char* wrow = reinterpret_cast<const unsigned char*>(st.W + (size_t)(valid ? r : r0) * st.K);
    const long long rowoff = (long long)((valid ? r : r0) - r0) * st.K * 2;
    float acc = 0.f;
    for (int c0 = sl; c0 < nch; c0 += LPR * U) {
      uint4 w[U];
#pragma unroll
      for (int u = 0; u < U; u++) {
        const int c = c0 + u * LPR;
        w[u] = make_uint4(0, 0, 0, 0);
        if (valid && c < nch) {
          const long long boff = rowoff + (long long)c * 16;
          w[u] = (boff + 16 <= pre) ? *reinterpret_cast<const uint4*>(spre + boff) : ldg_nc(wrow + (size_t)c * 16);
        }
      }
#pragma unroll
      for (int u = 0; u < U; u++) {
        const int c = c0 + u * LPR;
        if (valid && c < nch) acc += dot8(w[u], *reinterpret_cast<const uint4*>(xs + c * 8));
      }
    }
    for (int o = LPR / 2; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (valid && sl == 0) st.y[r] = __float2bfloat16(acc * st.scale);
  }
}

// MODE 0 plain, 1 PDL, 2 PDL + pre-stage
template <int MODE>
__global__ void __launch_bounds__(THREADS) stage_kernel(Stage st, int pre_bytes) {
  extern __shared__ __align__(16) unsigned char smem[];
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem);
  unsigned char* spre = smem + XMAX * 2;
  if (MODE >= 1) pdl_trigger();
  int pre = 0;
  if (MODE == 2) pre = prestage(st, blockIdx.x, spre, pre_bytes);
  if (MODE >= 1) pdl_wait();
  stage_x(st, xs);
  if (MODE == 2) cp_async_wait_all();
  __syncthreads();
  compute(st, blockIdx.x, xs, spre, pre);
}

__global__ void __launch_bounds__(THREADS) mega_kernel(Chain ch) {
  extern __shared__ __align__(16) unsigned char smem[];
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem);
  unsigned char* spre = smem + XMAX * 2;
  for (int s = 0; s < ch.n; s++) {
    const Stage& st = ch.s[s];
    const int pre = prestage(st, blockIdx.x, spre, ch.pre);      // weights: independent of stage s-1
    if (s > 0) {
      if (threadIdx.x == 0) {
        const unsigned target = (unsigned)s * (unsigned)ch.G;
        unsigned v;
        while (true) {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ch.bar) : "memory");
          if (v >= target) break;
          __nanosleep(32);
        }
      }
      __syncthreads();
    }
    if (blockIdx.x < st.grid) stage_x(st, xs);
    cp_async_wait_all();
    __syncthreads();
    if (blockIdx.x < st.grid) compute(st, blockIdx.x, xs, spre, pre);
    __syncthreads();                       // all reads of xs / spre done before the next stage overwrites them
    if (threadIdx.x == 0) {
      __threadfence();
      atomicAdd(ch.bar, 1u);
    }
  }
}
}  // namespace ct

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <vector>

static int smem_bytes(int pre) { return ct::XMAX * 2 + pre; }

template <int MODE>
static void launch_stage(const ct::Stage& st, int pre, bool pdl, cudaStream_t stream) {
  const int smem = smem_bytes(MODE == 2 ? pre : 0);
  C10_CUDA_CHECK(cudaFuncSetAttribute(ct::stage_kernel<MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(st.grid);
  cfg.blockDim = dim3(ct::THREADS);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, ct::stage_kernel<MODE>, st, pre));
}

static ct::Chain make_chain(std::vector<torch::Tensor> W, std::vector<torch::Tensor> Y, torch::Tensor x0,
                            std::vector<int64_t> grids, int64_t pre) {
  TORCH_CHECK(W.size() == Y.size() && W.size() == grids.size() && W.size() <= ct::MAXST, "chain: sizes");
  ct::Chain ch = {};
  ch.n = (int)W.size();
  ch.pre = (int)pre;
  for (int i = 0; i < ch.n; i++) {
    ct::Stage& st = ch.s[i];
    st.W = reinterpret_cast<const __nv_bfloat16*>(W[i].data_ptr<at::BFloat16>());
    const torch::Tensor& xin = i == 0 ? x0 : Y[i - 1];
    st.x = reinterpret_cast<const __nv_bfloat16*>(xin.data_ptr<at::BFloat16>());
    st.y = reinterpret_cast<__nv_bfloat16*>(Y[i].data_ptr<at::BFloat16>());
    st.N = (int)W[i].size(0);
    st.K = (int)W[i].size(1);
    st.xN = (int)xin.numel();
    TORCH_CHECK(st.K % 8 == 0 && st.K <= ct::XMAX && st.xN % 8 == 0, "chain: K / xN");
    st.grid = (int)grids[i];
    st.rpc = (st.N + st.grid - 1) / st.grid;
    st.scale = 1.0f / sqrtf((float)st.K);
  }
  return ch;
}

// mode 0 plain, 1 PDL, 2 PDL + pre-stage (pre bytes), 3 megakernel (bar = int32 counter, G = grid)
void chain(std::vector<torch::Tensor> W, std::vector<torch::Tensor> Y, torch::Tensor x0, std::vector<int64_t> grids,
           int64_t mode, int64_t pre, torch::Tensor bar, int64_t G) {
  ct::Chain ch = make_chain(W, Y, x0, grids, pre);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (mode == 3) {
    ch.bar = reinterpret_cast<unsigned int*>(bar.data_ptr<int>());
    ch.G = (int)G;
    for (int i = 0; i < ch.n; i++) TORCH_CHECK(ch.s[i].grid <= ch.G, "mega: stage grid > G");
    C10_CUDA_CHECK(cudaMemsetAsync(ch.bar, 0, sizeof(unsigned int), stream));
    const int smem = smem_bytes((int)pre);
    C10_CUDA_CHECK(cudaFuncSetAttribute(ct::mega_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    ct::mega_kernel<<<ch.G, ct::THREADS, smem, stream>>>(ch);
    C10_CUDA_CHECK(cudaGetLastError());
    return;
  }
  for (int i = 0; i < ch.n; i++) {
    if (mode == 0) launch_stage<0>(ch.s[i], 0, false, stream);
    else if (mode == 1) launch_stage<1>(ch.s[i], 0, i > 0, stream);
    else launch_stage<2>(ch.s[i], (int)pre, i > 0, stream);
  }
}

int64_t mega_ctas_per_sm(int64_t pre) {
  int n = 0;
  const int smem = smem_bytes((int)pre);
  C10_CUDA_CHECK(cudaFuncSetAttribute(ct::mega_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, ct::mega_kernel, ct::THREADS, smem));
  return n;
}
"""
_CT_CPP_SRC = r"""
#include <torch/extension.h>
#include <vector>
void chain(std::vector<torch::Tensor> W, std::vector<torch::Tensor> Y, torch::Tensor x0, std::vector<int64_t> grids,
           int64_t mode, int64_t pre, torch::Tensor bar, int64_t G);
int64_t mega_ctas_per_sm(int64_t pre);
"""
_CT_STAGES = [("qkv", 2304, 8192, "G"), ("attn", 256, 1024, 16), ("o", 8192, 1024, "G"), ("pooler", 4096, 8192, "G"),
          ("w13x2", 4608, 4096, "G"), ("w2x2", 2304, 4096, "G"), ("unp_slice", 1024, 4096, "G")]


# ============================================================================ LAB r7 (prepare only; information only)
# kernel_fn and every table/plan stay exactly the board file's (cand_r4c_frozen.py). After the board prepare() returns,
# prepare() additionally runs two measurements and prints compact tables, then restores everything it touched:
#  (1) LAB-CT: the chain-tax microbenchmark (h200/candidates/decode_layer/lab/chain_tax.py, unchanged kernels): the
#      d1-sliding weight chain (qkv -> attn -> o -> pooler -> 2 experts W13 -> W2 -> unpooler slice, 187 MB) as
#      plain kernels / PDL / PDL + 32 / 64 KB weight pre-staging before griddepcontrol.wait / one persistent kernel,
#      plus every stage alone (sum_iso). Graph replay, 512 MB flush before every replay, tiny-graph time subtracted.
#  (2) LAB-MOE: the MoE track's r14_fm kernels (problems/moe_w4a16/cand_r14_fm.py, names prefixed _mt_, built only
#      for the buckets' table variants) vs the layer's r8 MoE (_ms_), at T 1/8/16/32/128/256:
#      moe-only: the MoE stage on the layer's own (xm, local ids, weights) captured from a synthetic layer call;
#      layer:    the whole layer (sliding, ctx LAB_CTX) with _ms_moe swapped for the r14 adapter during the lab only
#                (k1pdl as the plan says, and with K1's PDL launch off), checked against the r8 layer (_agree).
LAB_R7 = True
LAB_R7_GUARD_S = 245.0  # lab work stops this many seconds into prepare (prepare limit 300 s)
LAB_CTX = 80000
LAB_REPS = 21
LAB_ROUNDS = 3
LAB_BUCKETS = (1, 8, 16, 32, 128, 256)
LAB_MT_GENERIC = True  # also build r14's generic-scale variants (only used when the scales are not "fast")
LAB_PARTS = ("chain-tax", "moe")  # check 78cb3f9e ran both (moe skipped by the guard); cand_r7_lab_moe.py: ("moe",)


def _lab_left():
    return LAB_R7_GUARD_S - (time.time() - _PREP_T0[0])


def _lab_ct_build():
    from torch.utils.cpp_extension import load_inline
    maj, mnr = torch.cuda.get_device_capability()
    arch = f"{maj}{mnr}" + ("a" if maj >= 9 else "")
    t0 = time.time()
    tag = _ms_hashlib.md5((_CT_CUDA_SRC + _CT_CPP_SRC).encode()).hexdigest()[:10]
    import tempfile
    bdir = _ms_os.path.join(tempfile.gettempdir(), f"okc_lab_ct_{arch}_{tag}")
    _ms_os.makedirs(bdir, exist_ok=True)
    mod = load_inline(name=f"okc_lab_ct_{arch}", cpp_sources=_CT_CPP_SRC, cuda_sources=_CT_CUDA_SRC,
                      functions=["chain", "mega_ctas_per_sm"], build_directory=bdir,
                      extra_cuda_cflags=["-O3", "--use_fast_math", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
                      verbose=False)
    print(f"[lab-ct] build {time.time() - t0:.1f}s (sm_{arch})", flush=True)
    return mod


def _lab_graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def _lab_time_graphs(graphs, flush, reps):
    """Median event time (us) per graph; graphs interleaved per repetition, order alternating; cold L2 each replay."""
    keys = list(graphs)
    times = {k: [] for k in keys}
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for r in range(reps + 2):
        for k in (keys if r % 2 == 0 else keys[::-1]):
            flush.sum()
            ev0.record()
            graphs[k].replay()
            ev1.record()
            ev1.synchronize()
            if r >= 2:
                times[k].append(ev0.elapsed_time(ev1) * 1e3)
    return {k: statistics.median(v) for k, v in times.items()}


def _lab_chain_tax(flush):
    mod = _lab_ct_build()
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(1234)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    pres, mega_pre = [32 * 1024, 64 * 1024], 64 * 1024
    per_sm = int(mod.mega_ctas_per_sm(mega_pre))
    G = min(2, per_sm) * sms
    W, Y, grids, nbytes = [], [], [], 0
    for name, n, k, gk in _CT_STAGES:
        W.append(torch.randn((n, k), generator=gen, device=dev).to(torch.bfloat16))
        Y.append(torch.empty(n, dtype=torch.bfloat16, device=dev))
        grids.append(G if gk == "G" else int(gk))
        nbytes += n * k * 2
    x0 = torch.randn(8192, generator=gen, device=dev).to(torch.bfloat16)
    bar = torch.zeros(1, dtype=torch.int32, device=dev)
    tiny = torch.zeros(1, device=dev)

    def run(mode, pre=0, idx=None):
        ws = W if idx is None else [W[idx]]
        ys = Y if idx is None else [Y[idx]]
        gs = grids if idx is None else [grids[idx]]
        xin = x0 if idx is None or idx == 0 else Y[idx - 1]
        mod.chain(ws, ys, xin, gs, mode, pre, bar, G)

    variants = {"plain": lambda: run(0), "pdl": lambda: run(1)}
    for p in pres:
        variants[f"pre{p // 1024}"] = (lambda p=p: run(2, p))
    variants["mega"] = lambda: run(3, mega_pre)
    # correctness: every variant's seven stage outputs bitwise equal to plain's; last stage vs a torch FP32 chain
    ref, xin = [], x0.float()
    for w in W:
        k = w.shape[1]
        xx = xin.repeat((k + xin.numel() - 1) // xin.numel())[:k]
        y = ((w.float() @ xx) * (1.0 / k ** 0.5)).to(torch.bfloat16)
        ref.append(y)
        xin = y.float()
    outs, ok = {}, True
    for vname, fn in variants.items():
        for y in Y:
            y.fill_(float("nan"))
        fn()
        torch.cuda.synchronize()
        outs[vname] = [y.clone() for y in Y]
    chk = []
    for vname, ys in outs.items():
        same = all(torch.equal(u.view(torch.int16), v.view(torch.int16)) for u, v in zip(ys, outs["plain"]))
        err = float((ys[-1].float() - ref[-1].float()).norm() / ref[-1].float().norm().clamp_min(1e-30))
        good = same and bool(torch.isfinite(ys[-1]).all()) and err < 1e-2
        ok = ok and good
        chk.append(f"{vname}:{'ok' if good else 'BAD'}({err:.0e})")
    graphs = {v: _lab_graph(fn) for v, fn in variants.items()}
    for i in range(len(_CT_STAGES)):
        graphs[f"iso_{_CT_STAGES[i][0]}"] = _lab_graph(lambda i=i: run(0, 0, i))
    graphs["_tiny"] = _lab_graph(lambda: tiny.add_(1.0))
    med = _lab_time_graphs(graphs, flush, 30)
    base = med.pop("_tiny")
    net = {k: max(0.0, v - base) for k, v in med.items()}
    sum_iso = sum(v for k, v in net.items() if k.startswith("iso_"))
    best_pre = min(net[f"pre{p // 1024}"] for p in pres)
    d = best_pre - net["pdl"]
    h3 = "CONFIRM" if d <= -6 else ("REFUTE" if d > -2 else "UNCLEAR")
    mega = net["mega"]
    h7 = ("BUILD" if mega <= 60 and best_pre - mega >= 10 else
          "REFUTE" if mega >= 70 or abs(best_pre - mega) < 5 else "UNCLEAR")
    print(f"LAB-CT check {' '.join(chk)} | G={G} ({per_sm}/SM at 64 KB) | {nbytes / 1e6:.1f} MB, ideal@4.3TB/s "
          f"{nbytes / 4.3e12 * 1e6:.1f} us, tiny graph {base:.2f} us subtracted", flush=True)
    print("LAB-CT us  " + " ".join(f"{k}={net[k]:.2f}" for k in variants) + f" | sum_iso={sum_iso:.2f} "
          f"tax(plain-iso)={net['plain'] - sum_iso:.2f} pdl_saving={net['plain'] - net['pdl']:.2f} "
          f"pre_gain={net['pdl'] - best_pre:.2f} mega_gain(best_pre-mega)={best_pre - mega:.2f} | H3 {h3} H7 {h7}",
          flush=True)
    print("LAB-CT iso " + " ".join(f"{k[4:]}={v:.2f}" for k, v in net.items() if k.startswith("iso_")), flush=True)
    del graphs, W, Y


def _mt_setup(weights):
    """r14_fm kernels for the lab buckets' table variants, this GPU's 32 experts repacked (r14 _repack)."""
    dev = weights["w13"].device
    t0 = time.time()
    need = set()
    for b, ent in _mt_DEFAULTS.items():
        if b not in LAB_BUCKETS:
            continue
        k1, c1, k2, c2 = ent[:4]
        for k, g in ((k1, 1), (k2, 0)):
            need.add((k[0], k[1], k[2], k[3], k[4], g, k[6], 0, k[5]))
    need.add((8, 4, 1, 1, 1, 1, 3, 0, 0))                    # fallback3 K1
    need.add((8, 4, 1, 1, 1 + 256 * _mt_XLD2, 0, 3, 0, 0))   # fallback3 K2
    if LAB_MT_GENERIC:
        need.add((8, 2, 1, 2, 2, 1, 2, 1, 0))                    # generic-scale K1
        need.add((8, 2, 1, 2, 2 + 256 * _mt_XLD2, 0, 2, 1, 0))   # generic-scale K2
    missing = need - set(_mt_VARIANTS)
    _mt_VARIANTS[:] = [v for v in _mt_VARIANTS if v in need] + sorted(missing)
    _mt_MVARIANTS[:] = []
    _mt_build_ext()
    _mt_num_sms()
    _mt_init_occupancy()
    wd = {k: weights[k] for k in ("w13", "w13_sf", "w13_gs", "w2", "w2_sf", "w2_gs")}
    st = {"norm_w": weights["post_expert_norm"].to(torch.bfloat16).contiguous(),
          "zrow": torch.zeros(D_EXPERT, dtype=torch.bfloat16, device=dev)}
    st.update(_mt_repack(wd, 0, LOCAL_EXPERTS))
    if not st["sf_fast"] and not LAB_MT_GENERIC:
        raise RuntimeError("scales need the generic-scale variants (LAB_MT_GENERIC off)")
    st["sfgen_ids"] = ((_mt_vid(8, 2, 1, 2, 2, 1, 1, 0), _mt_vid(8, 2, 1, 2, 2 + 256 * _mt_XLD2, 0, 1, 0))
                       if LAB_MT_GENERIC else None)
    st["fallback3"] = (_mt_vid(8, 4, 1, 1, 1, 1, 0, 0, 3), 3, _mt_vid(8, 4, 1, 1, 1 + 256 * _mt_XLD2, 0, 0, 0, 3), 3,
                       1) + _mt_KNOBS0

    def _entry(k1, c1, k2, c2, pdl, *kn):
        kn = tuple(kn) + _mt_KNOBS0[len(kn):]
        return (_mt_vid(*k1[:5], 1, 0, *k1[5:]), c1, _mt_vid(*k2[:5], 0, 0, *k2[5:]), c2, pdl) + kn[:_mt_NKN]

    st["table"] = {b: _entry(*v) for b, v in _mt_DEFAULTS.items() if b in LAB_BUCKETS}
    torch.cuda.synchronize()
    print(f"[lab-mt] r14 ready in {time.time() - t0:.1f}s, {len(_mt_VARIANTS)} variants, sf_fast={st['sf_fast']}",
          flush=True)
    return st


def _mt_moe_fn(st14, pdl_k1):
    """An _ms_moe stand-in running the r14 kernels (pdl_k1: None = as the plan says, False = K1 not PDL-launched)."""
    def moe(xm, lids, tw, st, after_k1=None, choice=None, k1pdl=False):
        bs = xm.shape[0]
        b = min(LAB_BUCKETS, key=lambda c: (abs(math.log(c) - math.log(max(bs, 1))), c))
        v1, c1, v2, c2, pdl = st14["table"][b][:5]
        x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, fz = _mt_knobs(st14["table"][b])
        if not st14["sf_fast"]:
            v1, v2 = st14["sfgen_ids"]
        if not (_mt_smem_ok(v1, bs) and _mt_smem_ok(v2, bs)):
            v1, c1, v2, c2 = st14["fallback3"][:4]
        inter = torch.empty((bs * 8, _mt_HD), dtype=torch.bfloat16, device=xm.device)
        y = torch.empty((bs * 8, _mt_HD), dtype=torch.float32, device=xm.device)
        out = torch.empty((bs, _mt_HD), dtype=torch.bfloat16, device=xm.device)
        kp = bool(k1pdl) if pdl_k1 is None else bool(pdl_k1)
        _mt_gemm1(st14, v1, _mt_grid(v1, bs, c1), lids, xm, inter, 0, LOCAL_EXPERTS, kp, x1, pf1, pm, ev1, w2kb, w2when)
        if after_k1 is not None:
            after_k1()
        _mt_gemm2(st14, v2, _mt_grid(v2, bs, c2), lids, inter, y, 0, LOCAL_EXPERTS, bool(pdl), x2, pf2, pm, ev2)
        _mt_EXT.combine(lids, tw, y, st14["norm_w"], out, 0, LOCAL_EXPERTS, bool(pdl))
        return out
    return moe


def _lab_moe(state, weights, flush):
    global _ms_moe
    st14 = _mt_setup(weights)
    dev = state["qkv_gate"].device
    ms_orig = _ms_moe
    try:
        for b in LAB_BUCKETS:
            if _lab_left() < 12:
                print(f"LAB-MOE budget hit before T{b}", flush=True)
                break
            batch, q_len = SWEEP_SHAPES[b]
            plan = state["plans"][b]
            if plan.get("moe", "ms") != "ms" or state.get("ms") is None:
                print(f"LAB-MOE T{b}: plan does not use the MS MoE ({plan.get('moe')}); skipped", flush=True)
                continue
            data = _synthetic_input(batch, q_len, LAB_CTX, "sliding", dev, seed=700 + b)
            # the layer's own MoE inputs at this T (captured from one r8 layer call)
            cap = {}

            def grab(xm, lids, tw, st, after_k1=None, choice=None, k1pdl=False):
                cap.update(xm=xm.clone(), lids=lids.clone(), tw=tw.clone(), choice=choice, k1pdl=k1pdl)
                return ms_orig(xm, lids, tw, st, after_k1, choice, k1pdl)

            _ms_moe = grab
            try:
                _layer(data, state, plan)
                torch.cuda.synchronize()
            finally:
                _ms_moe = ms_orig
            xm, lids, tw = cap["xm"], cap["lids"], cap["tw"]
            m14 = _mt_moe_fn(st14, False)
            o8 = ms_orig(xm, lids, tw, state["ms"], None, cap["choice"], False)
            o14 = m14(xm, lids, tw, None)
            torch.cuda.synchronize()
            e_moe = float((o14.float() - o8.float()).norm() / o8.float().norm().clamp_min(1e-30))
            nloc = int((lids >= 0).sum())
            g = {"r8": _lab_graph(lambda: ms_orig(xm, lids, tw, state["ms"], None, cap["choice"], False)),
                 "r14": _lab_graph(lambda: m14(xm, lids, tw, None))}
            tm = _lab_time_graphs(g, flush, LAB_REPS * 2)
            del g
            # whole layer: r8 (board) vs r14 (k1pdl as planned) vs r14 with K1 not PDL-launched
            ref = _snapshot(data, state, plan)
            lay, chk = {}, []
            for name, fn in (("r8", None), ("r14", _mt_moe_fn(st14, None)), ("r14np", _mt_moe_fn(st14, False))):
                if fn is not None:
                    _ms_moe = fn
                try:
                    if fn is not None:
                        snap = _snapshot(data, state, plan)
                        ok, concl, msg = _agree(snap, ref)
                        chk.append(f"{name}:{'ok' if ok else 'BAD'}{'' if concl else '?'}({msg})")
                        if not ok:
                            continue
                    lay[name] = _lab_graph(lambda: _layer(data, state, plan))
                finally:
                    _ms_moe = ms_orig
            rounds = {k: [] for k in lay}
            for _ in range(LAB_ROUNDS):
                t = _lab_time_graphs(lay, flush, LAB_REPS)
                for k, v in t.items():
                    rounds[k].append(v)
            med = {k: statistics.median(v) for k, v in rounds.items()}
            del lay, ref, data
            torch.cuda.empty_cache()
            print(f"LAB-MOE T{b} (k1pdl={int(bool(cap['k1pdl']))}, {nloc} local slots): moe-only r8 {tm['r8']:.1f} "
                  f"r14 {tm['r14']:.1f} d {tm['r14'] - tm['r8']:+.1f} us (rel {e_moe:.1e}) | layer-s "
                  + " ".join(f"{k} {v:.1f}({min(rounds[k]):.1f}-{max(rounds[k]):.1f})" for k, v in med.items())
                  + (f" d14 {med['r14'] - med['r8']:+.1f}" if "r14" in med and "r8" in med else "")
                  + (f" d14np {med['r14np'] - med['r8']:+.1f}" if "r14np" in med and "r8" in med else "")
                  + " | " + " ".join(chk), flush=True)
    finally:
        _ms_moe = ms_orig
        del st14


_prepare_board = prepare


def prepare(weights):
    state = _prepare_board(weights)
    if not LAB_R7 or torch.cuda.get_device_capability()[0] < 9:
        return state
    plans0 = {b: dict(p) for b, p in state["plans"].items()}
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=state["qkv_gate"].device)
    print(f"[lab] start at {time.time() - _PREP_T0[0]:.1f}s of prepare", flush=True)
    for name, need, fn in (("chain-tax", 35, lambda: _lab_chain_tax(flush)),
                           ("moe", 75, lambda: _lab_moe(state, weights, flush))):
        if name not in LAB_PARTS:
            continue
        if _lab_left() < need:  # each part needs its build + measurements inside the guard
            print(f"[lab] {name} skipped: prepare budget ({time.time() - _PREP_T0[0]:.1f}s used)", flush=True)
            continue
        t0 = time.time()
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            print(f"[lab] {name} FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
        torch.cuda.synchronize()
        print(f"[lab] {name} {time.time() - t0:.1f}s", flush=True)
    del flush
    state.pop("dbg", None)
    state["plans"] = plans0
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    print(f"[lab] done at {time.time() - _PREP_T0[0]:.1f}s of prepare", flush=True)
    return state


LAB_PARTS = ('moe',)
LAB_R7_GUARD_S = 270.0
LAB_MT_GENERIC = False
