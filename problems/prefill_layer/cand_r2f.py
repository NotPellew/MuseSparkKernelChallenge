# okc: problem=muse_prefill_layer
"""Muse Spark prefill decoder layer: fused Triton small kernels + a fused NVFP4 grouped-GEMM MoE.

Pipeline (about 18 kernels vs SGLang's ~28):
  qkv GEMM (cuBLAS) -> one Triton kernel: per-head RMSNorm of q/k, interleaved RoPE (sliding), q -> FP8,
  k/v -> FP8 (/ kv scale) stored to the paged cache -> FA3 (FP8, paged; knobs/contiguous-gather variants)
  -> per-head norm x sigmoid(gate) -> o GEMM -> fused post-norm/residual/pre-norm -> router (BF16 hi+lo,
  FP32 accumulation, one GEMM) on a side stream + one routing kernel (sigmoid, biased top-8, renorm,
  local ids, per-expert counts) || pooler GEMM -> pre-expert norm -> align + scatter (graph safe) ->
  MoE: fused Triton NVFP4 grouped GEMMs (exact in-kernel e2m1 decode, SiLU*up epilogue) or SGLang Marlin
  -> post-expert-norm weighted sum -> unpooler GEMM -> fused boundary.

TUNE (check runs only): prepare() times the alternatives per T-bucket / attention config on synthetic
inputs (CUDA-graph replay, cold L2), self-validates them, prints compact tables and uses the winners.
"""
from __future__ import annotations

import math
import time
import types
from typing import Any, TypedDict

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

_HAVE = {}
try:
    import deep_gemm as _dg

    _HAVE["dg"] = hasattr(_dg, "m_grouped_bf16_gemm_nt_contiguous") and \
        int(_dg.get_mk_alignment_for_contiguous_layout()) == 128
except Exception:  # noqa: BLE001
    _dg = None
try:
    from sgl_kernel.flash_attn import flash_attn_with_kvcache as _fa3

    _HAVE["fa3"] = True
except Exception:  # noqa: BLE001
    _fa3 = None
try:
    from sgl_kernel.scalar_type import scalar_types as _scalar_types
    from sglang.kernels.ops.activation.activation import silu_and_mul as _sgl_silu_and_mul
    from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm as _marlin_gemm
    from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
        fused_post_expert_norm_weighted_sum as _sgl_wsum,
    )
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size as _sgl_align
    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace as _marlin_ws
    from sglang.srt.layers.quantization.marlin_utils_fp4 import (
        prepare_moe_nvfp4_layer_for_marlin as _marlin_prep,
    )

    _HAVE["marlin"] = True
except Exception:  # noqa: BLE001
    pass


class Weights(TypedDict):
    qkv_gate: torch.Tensor            # bfloat16 [2304, 8192]: q 16x64, k 2x64, v 2x64, output gate 16x64
    o: torch.Tensor                   # bfloat16 [8192, 1024]
    attn_residual_gate: torch.Tensor  # bfloat16 [8192]
    pre_ffn_norm: torch.Tensor        # bfloat16 [8192] (applied as 1 + w)
    router: torch.Tensor              # float32 [256, 8192]
    router_bias: torch.Tensor         # float32 [256]
    pooler: torch.Tensor              # bfloat16 [4096, 8192]
    pre_expert_norm: torch.Tensor     # bfloat16 [4096] (applied as 1 + w)
    w13: torch.Tensor                 # uint8 [32, 8192, 2048]: gate then up rows, packed E2M1
    w13_sf: torch.Tensor              # float8_e4m3fn [32, 8192, 256]
    w13_gs: torch.Tensor              # float32 [32]
    w2: torch.Tensor                  # uint8 [32, 4096, 2048]
    w2_sf: torch.Tensor               # float8_e4m3fn [32, 4096, 256]
    w2_gs: torch.Tensor               # float32 [32]
    post_expert_norm: torch.Tensor    # bfloat16 [4096] (applied as 1 + w, before normalizing)
    unpooler: torch.Tensor            # bfloat16 [8192, 4096]
    post_ffn_norm: torch.Tensor       # bfloat16 [8192]
    ffn_residual_gate: torch.Tensor   # bfloat16 [8192]
    next_pre_attn_norm: torch.Tensor  # bfloat16 [8192]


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


TUNE = True
TUNE_BUDGET_S = 215.0
TUNE_REPS = 7
HIDDEN = 8192
D_EXPERT = 4096
HQ, HKV, HD = 16, 2, 64
N_EXPERTS = 256
TOPK = 8
N_LOCAL = 32
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
ROUTER_MULT = 0.1767766952966369
ROUTE_EPS = 1e-15
FP8 = torch.float8_e4m3fn
T_BUCKETS = (753, 3012, 16384)
SMALL_T = 753      # buckets up to this use the small-M MoE config lists
DEQ_MIN_T = 753    # buckets from this try the dequant-scratch paths (experts without routes are not dequantized)
# synthetic routing skew per T bucket, matched to judge-like inputs (reference.generate_input, measured locally):
# T=753/3012: top expert ~40% of the local routes, 13-18 experts touched; T=16384: top expert ~94% of tokens, 11 touched
SWEEP_SKEW = {753: 1.5, 3012: 1.5, 16384: 2.5}
ROUTES_PER_TOKEN = 1.8  # the busiest GPU's local routes per token on the scored loads (synthetic tuning)
NUM_SMS = 132
SF_SHIFT = 118
GS_SHIFT = 2.0 ** 8
# scored attention configs: (batch, ctx, layer, q_len)
ATTN_CASES = ((1, 80000, "sliding", 753), (1, 80000, "full", 753), (4, 80000, "sliding", 753),
              (4, 80000, "full", 753), (1, 0, "full", 16384), (1, 32768, "sliding", 16384),
              (1, 32768, "full", 16384), (1, 65536, "full", 16384))


def _t_bucket(t: int) -> int:
    return min(T_BUCKETS, key=lambda b: abs(math.log(t / b)))


# ------------------------------------------------------------------ decode
# 4 packed bytes [b0 b1 b2 b3] (lo nibble -> w_lo, hi nibble -> w_hi), scales as bf16x2 pairs.
# A nibble placed at bits 15:12 of a bf16 (sign at 15, magnitude >> 6 into exponent/mantissa bits 8:6) is
# exactly e2m1 * 2^-126 (code 1 = 0.5 becomes the subnormal 2^-127); fma.rn.bf16x2 handles subnormals and
# the product with sf * 2^118 is exact (<= 6 significant bits, in the normal range).
DECODE_ASM: tl.constexpr = tl.constexpr("""
{
.reg .b32 t, x, u, d, nz;
mov.b32 nz, 0x80008000;
prmt.b32 t, $4, 0, 0x1404;
and.b32 d, t, 0x80008000;
shr.b32 u, t, 6;
and.b32 u, u, 0x01C001C0;
or.b32 d, d, u;
fma.rn.bf16x2 $2, d, $7, nz;
shl.b32 x, t, 4;
and.b32 d, x, 0x80008000;
shr.b32 u, x, 6;
and.b32 u, u, 0x01C001C0;
or.b32 d, d, u;
fma.rn.bf16x2 $0, d, $5, nz;
prmt.b32 t, $4, 0, 0x3424;
and.b32 d, t, 0x80008000;
shr.b32 u, t, 6;
and.b32 u, u, 0x01C001C0;
or.b32 d, d, u;
fma.rn.bf16x2 $3, d, $8, nz;
shl.b32 x, t, 4;
and.b32 d, x, 0x80008000;
shr.b32 u, x, 6;
and.b32 u, u, 0x01C001C0;
or.b32 d, d, u;
fma.rn.bf16x2 $1, d, $6, nz;
}
""")


@triton.jit
def _e2m1_val(c):
    """code (int32, 0..15) -> e2m1 value fp32, exact (pure arithmetic, used by the non-asm variant)."""
    m3 = c & 7
    e = m3 >> 1
    m = (m3 & 1).to(tl.float32)
    mag = tl.where(e == 0, m * 0.5, (1.0 + 0.5 * m) * (1 << tl.maximum(e - 1, 0)).to(tl.float32))
    return tl.where((c & 8) != 0, -mag, mag)


@triton.jit
def _decode(p, s_lo, s_hi, ASM: tl.constexpr):
    """p uint8, s_lo/s_hi bf16 (= block scale * 2^118), all the same shape -> (w_lo, w_hi) bf16 equal to
    e2m1 * block_scale * 2^-8 exactly."""
    if ASM:
        w_lo, w_hi = tl.inline_asm_elementwise(
            DECODE_ASM, "=r,=r,=r,=r,r,r,r,r,r", [p, s_lo, s_hi],
            dtype=(tl.bfloat16, tl.bfloat16), is_pure=True, pack=4)
    else:
        pi = p.to(tl.int32)
        lo = _e2m1_val(pi & 15)
        hi = _e2m1_val(pi >> 4)
        w_lo = (lo * (s_lo.to(tl.float32) * (2.0 ** -126))).to(tl.bfloat16)
        w_hi = (hi * (s_hi.to(tl.float32) * (2.0 ** -126))).to(tl.bfloat16)
    return w_lo, w_hi


@triton.jit
def _load_w(w_base, sf_base, rows, k0, stride_wn, stride_sn, BK: tl.constexpr, ASM: tl.constexpr):
    """Rows `rows` [BN] of one expert's NVFP4 weight (as stored: byte j = e[2j] | e[2j+1] << 4, e4m3 block
    scales per 16) at K offset k0 -> bf16 [BN, BK] = e2m1 * sf * 2^-8 in natural K order (exact)."""
    BN: tl.constexpr = rows.shape[0]
    G: tl.constexpr = BK // 16
    g3 = tl.arange(0, G)[None, :, None]
    i3 = tl.arange(0, 8)[None, None, :]
    p = tl.load(w_base + rows[:, None, None] * stride_wn + (k0 // 2 + g3 * 8 + i3))  # [BN, G, 8] uint8
    s = tl.load(sf_base + rows[:, None] * stride_sn + (k0 // 16 + tl.arange(0, G))[None, :])  # [BN, G] e4m3
    s = (s.to(tl.float32) * (2.0 ** 118)).to(tl.bfloat16)
    s = tl.broadcast_to(s[:, :, None], (BN, G, 8))
    w_lo, w_hi = _decode(p, s, s, ASM)  # even / odd K elements
    return tl.reshape(tl.join(w_lo, w_hi), (BN, BK))


@triton.jit
def _moe_gemm_kernel(
    a_ptr, w_ptr, sf_ptr, gs_ptr, out_ptr,
    sorted_ptr, bexp_ptr, total_ptr,
    N, K, n_routes, up_off,
    stride_am, stride_we, stride_wn, stride_se, stride_sn, stride_om,
    GATED: tl.constexpr, GATHER: tl.constexpr, SCATTER: tl.constexpr, SWAP: tl.constexpr,
    WBF16: tl.constexpr, ASM: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr,
):
    """[BM routes x BN cols] tiles of a grouped GEMM over sorted, per-expert-padded routes; the program
    count may be below the tile count (persistent) or at the static maximum (one tile each).

    GEMM1 (GATED, GATHER): out[pos, n] = silu(x[tok] . Wg[n]) * (x[tok] . Wu[n]), Wu rows at up_off + n.
    GEMM2 (SCATTER):       out[route, n] = inter[pos] . W2[n].
    Weights: NVFP4 (as stored, e4m3 block scales) decoded in-kernel, or (WBF16)
    bf16 holding e2m1 * sf * 2^-8 (the dequant-scratch path); global scale * 2^8 in the epilogue."""
    n_tiles = N // BN
    total = tl.load(total_ptr)
    num_m = total // BM
    num_tiles = num_m * n_tiles
    for tile in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        if GM == 1:
            pid_m = tile // n_tiles
            pid_n = tile % n_tiles
        else:  # GM route blocks share each weight tile while it is in L2
            width = GM * n_tiles
            first_m = (tile // width) * GM
            gsz = tl.minimum(num_m - first_m, GM)
            r_ = tile % width
            pid_m = first_m + r_ % gsz
            pid_n = r_ // gsz
        e = tl.load(bexp_ptr + pid_m).to(tl.int64)
        offs_m = pid_m * BM + tl.arange(0, BM)
        rid = tl.load(sorted_ptr + offs_m)
        valid = rid < n_routes
        if GATHER:
            arow = tl.where(valid, rid // 8, 0).to(tl.int64)
        else:
            arow = offs_m.to(tl.int64)
        rows = pid_n * BN + tl.arange(0, BN)
        w_base = w_ptr + e * stride_we
        sf_base = sf_ptr + e * stride_se
        if SWAP:
            acc = tl.zeros((BN, BM), dtype=tl.float32)
            acc2 = tl.zeros((BN, BM), dtype=tl.float32)
        else:
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            acc2 = tl.zeros((BM, BN), dtype=tl.float32)
        a_rows = a_ptr + arow[:, None] * stride_am
        amask = valid[:, None]
        if WBF16:
            kk = tl.arange(0, BK)
            for k0 in range(0, K, BK):
                a = tl.load(a_rows + (k0 + kk)[None, :], mask=amask, other=0.0)
                w = tl.load(w_base + rows[:, None] * stride_wn + (k0 + kk)[None, :])
                if SWAP:
                    acc = tl.dot(w, tl.trans(a), acc)
                else:
                    acc = tl.dot(a, tl.trans(w), acc)
                if GATED:
                    w2 = tl.load(w_base + (up_off + rows)[:, None] * stride_wn + (k0 + kk)[None, :])
                    if SWAP:
                        acc2 = tl.dot(w2, tl.trans(a), acc2)
                    else:
                        acc2 = tl.dot(a, tl.trans(w2), acc2)
        else:
            kk = tl.arange(0, BK)
            for k0 in range(0, K, BK):
                a = tl.load(a_rows + (k0 + kk)[None, :], mask=amask, other=0.0)
                w = _load_w(w_base, sf_base, rows, k0, stride_wn, stride_sn, BK, ASM)
                if SWAP:
                    acc = tl.dot(w, tl.trans(a), acc)
                else:
                    acc = tl.dot(a, tl.trans(w), acc)
                if GATED:
                    u = _load_w(w_base, sf_base, up_off + rows, k0, stride_wn, stride_sn, BK, ASM)
                    if SWAP:
                        acc2 = tl.dot(u, tl.trans(a), acc2)
                    else:
                        acc2 = tl.dot(a, tl.trans(u), acc2)
        gs = tl.load(gs_ptr + e)
        acc = acc * gs
        if GATED:
            acc2 = acc2 * gs
            res = acc / (1.0 + tl.exp(-acc)) * acc2
        else:
            res = acc
        res = res.to(out_ptr.dtype.element_ty)
        if SCATTER:
            orow = tl.where(valid, rid, 0).to(tl.int64)
        else:
            orow = offs_m.to(tl.int64)
        if SWAP:
            tl.store(out_ptr + orow[None, :] * stride_om + rows[:, None], res, mask=valid[None, :])
        else:
            tl.store(out_ptr + orow[:, None] * stride_om + rows[None, :], res, mask=valid[:, None])


def moe_gemm(a, w, sf, gs, out, sorted_ids, bexp, total, n_routes, n_out, k, cfg, gated, gather, scatter,
             wbf16=False, max_blocks=None, nprog=0):
    """cfg = (BM, BN, BK, swap, warps, stages, asm[, group_m[, tma]]); nprog = 0: one tile per program."""
    if len(cfg) > 8 and cfg[8] and wbf16 and not scatter:
        return moe_gemm_tma(a, w, gs, out, sorted_ids, bexp, total, n_routes, n_out, k, cfg, gated, gather,
                            max_blocks if max_blocks is not None else bexp.shape[0], nprog)
    bm, bn, bk, swap, nw, ns, asm = cfg[:7]
    gm = cfg[7] if len(cfg) > 7 else 1
    if max_blocks is None:
        max_blocks = bexp.shape[0]
    tiles = max_blocks * (n_out // bn)
    grid = (min(tiles, nprog) if nprog else tiles,)
    sfv = sf
    _moe_gemm_kernel[grid](
        a, w, sfv if sfv is not None else w, gs, out, sorted_ids, bexp, total,
        n_out, k, n_routes, n_out,
        a.stride(0), w.stride(0), w.stride(1), sfv.stride(0) if sfv is not None else 0,
        sfv.stride(1) if sfv is not None else 0, out.stride(0),
        GATED=gated, GATHER=gather, SCATTER=scatter, SWAP=bool(swap), WBF16=wbf16, ASM=bool(asm),
        BM=bm, BN=bn, BK=bk, GM=gm, num_warps=nw, num_stages=ns)
    return out


@triton.jit
def _moe_gemm_tma_kernel(
    a_ptr, a_desc, w_desc, gs_ptr, out_ptr,
    sorted_ptr, bexp_ptr, total_ptr,
    N, K, n_routes, up_off, w_rows_per_e, stride_am, stride_om,
    GATED: tl.constexpr, GATHER: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr,
):
    """The dequant-scratch (bf16 weights) grouped GEMM with TMA: weight tiles [BN, BK] through a 2-D descriptor over
    all experts' rows; GEMM2's A tiles (sorted-order rows) through a descriptor too; GEMM1 gathers its A rows.
    Same tiles, epilogue and persistent schedule as _moe_gemm_kernel (non-swap, WBF16)."""
    n_tiles = N // BN
    total = tl.load(total_ptr)
    num_m = total // BM
    num_tiles = num_m * n_tiles
    for tile in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        if GM == 1:
            pid_m = tile // n_tiles
            pid_n = tile % n_tiles
        else:
            width = GM * n_tiles
            first_m = (tile // width) * GM
            gsz = tl.minimum(num_m - first_m, GM)
            r_ = tile % width
            pid_m = first_m + r_ % gsz
            pid_n = r_ // gsz
        e = tl.load(bexp_ptr + pid_m)
        offs_m = pid_m * BM + tl.arange(0, BM)
        rid = tl.load(sorted_ptr + offs_m)
        valid = rid < n_routes
        wrow = e * w_rows_per_e + pid_n * BN
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        acc2 = tl.zeros((BM, BN), dtype=tl.float32)
        kk = tl.arange(0, BK)
        if GATHER:
            arow = tl.where(valid, rid // 8, 0).to(tl.int64)
            a_rows = a_ptr + arow[:, None] * stride_am
        for k0 in range(0, K, BK):
            if GATHER:
                a = tl.load(a_rows + (k0 + kk)[None, :], mask=valid[:, None], other=0.0)
            else:
                a = a_desc.load([pid_m * BM, k0])
            w = w_desc.load([wrow, k0])
            acc = tl.dot(a, tl.trans(w), acc)
            if GATED:
                u = w_desc.load([wrow + up_off, k0])
                acc2 = tl.dot(a, tl.trans(u), acc2)
        gs = tl.load(gs_ptr + e)
        acc = acc * gs
        if GATED:
            acc2 = acc2 * gs
            res = acc / (1.0 + tl.exp(-acc)) * acc2
        else:
            res = acc
        rows = pid_n * BN + tl.arange(0, BN)
        orow = offs_m.to(tl.int64)
        tl.store(out_ptr + orow[:, None] * stride_om + rows[None, :], res.to(out_ptr.dtype.element_ty),
                 mask=valid[:, None])


@triton.jit
def _gather_rows_kernel(x_ptr, sorted_ptr, total_ptr, out_ptr, n_routes, H: tl.constexpr, BLK: tl.constexpr):
    """out[pos] = x[sorted[pos] // 8] for the padded sorted positions < total holding a route (GEMM1's A in
    sorted order, so it can be read with TMA); other rows are left alone (their GEMM outputs are never stored)."""
    pos = tl.program_id(0)
    if pos < tl.load(total_ptr):
        rid = tl.load(sorted_ptr + pos)
        if rid < n_routes:
            c = tl.program_id(1) * BLK + tl.arange(0, BLK)
            v = tl.load(x_ptr + (rid // 8).to(tl.int64) * H + c)
            tl.store(out_ptr + pos.to(tl.int64) * H + c, v)


def moe_gemm_tma(a, w, gs, out, sorted_ids, bexp, total, n_routes, n_out, k, cfg, gated, gather, max_blocks, nprog=0):
    """cfg = (BM, BN, BK, 0, warps, stages, 0, group_m, tma): weights w [E, R, K] bf16 (the dequant scratch).
    tma = 2 on GEMM1: gather A into sorted order first, then read it with TMA too."""
    bm, bn, bk, _, nw, ns = cfg[:6]
    gm = cfg[7]
    if gather and cfg[8] == 2:
        xs = torch.empty((max_blocks * bm, a.shape[1]), dtype=a.dtype, device=a.device)
        _gather_rows_kernel[(max_blocks * bm, a.shape[1] // 1024)](a, sorted_ids, total, xs, n_routes, H=a.shape[1],
                                                                   BLK=1024, num_warps=4)
        a, gather = xs, False
    E, R, K = w.shape
    w_desc = TensorDescriptor.from_tensor(w.view(E * R, K), [bn, bk])
    a_desc = a_desc_dummy = None
    if gather:
        a_desc = w_desc  # unused
    else:
        a_desc = TensorDescriptor.from_tensor(a, [bm, bk])
    del a_desc_dummy
    tiles = max_blocks * (n_out // bn)
    grid = (min(tiles, nprog) if nprog else tiles,)
    _moe_gemm_tma_kernel[grid](
        a, a_desc, w_desc, gs, out, sorted_ids, bexp, total,
        n_out, k, n_routes, n_out, R, a.stride(0), out.stride(0),
        GATED=gated, GATHER=gather, BM=bm, BN=bn, BK=bk, GM=gm, num_warps=nw, num_stages=ns)
    return out


# ------------------------------------------------------------------ align (graph safe, no host sync)

@triton.jit
def _align_kernel(cnt_ptr, cur_ptr, base_ptr, sorted_ptr, bexp_ptr, total_ptr, n_routes, max_blocks,
                  E: tl.constexpr, BM: tl.constexpr, PADW: tl.constexpr):
    """One CTA: takes the per-expert counts, padded per-expert offsets, block -> expert map, sentinel fill of each
    expert's padding tail; resets the scatter cursors. base[E + e] keeps the count, so the scatter can bound its slots.
    It never writes cnt: the counts tensor is replicated across this CTA's warps, and zeroing it here raced with the
    other warps' loads (round 1/2 bug: warps that loaded after the zeroing built the block->expert map from zero
    counts; seen on the H200 as ~1 in 3 graph replays wrong, never on sm_120). Each call memsets cnt before routing."""
    ee = tl.arange(0, E)
    c = tl.load(cnt_ptr + ee)
    c = tl.minimum(tl.maximum(c, 0), n_routes)
    tl.store(cur_ptr + ee, tl.zeros((E,), dtype=tl.int32))
    padded = (c + BM - 1) // BM * BM
    end = tl.cumsum(padded, 0)
    start = end - padded
    tl.store(base_ptr + ee, start)
    tl.store(base_ptr + E + ee, c)
    total = tl.minimum(tl.sum(padded, 0), max_blocks * BM)
    tl.store(total_ptr, total)
    for b0 in range(0, max_blocks, 1024):
        b = b0 + tl.arange(0, 1024)
        pos = b * BM
        ex = tl.sum((pos[:, None] >= end[None, :]).to(tl.int32), 1)
        ex = tl.minimum(ex, E - 1)
        tl.store(bexp_ptr + b, ex, mask=b < max_blocks)
    pp = tl.arange(0, PADW)
    for e in range(E):
        s_e = tl.sum(tl.where(ee == e, start + c, 0), 0)
        e_e = tl.sum(tl.where(ee == e, end, 0), 0)
        tl.store(sorted_ptr + s_e + pp, n_routes, mask=((s_e + pp) < e_e) & ((s_e + pp) < max_blocks * BM))


@triton.jit
def _scatter_kernel(lid_ptr, cur_ptr, base_ptr, sorted_ptr, posmap_ptr, n_routes, cap, E: tl.constexpr,
                    BLOCK: tl.constexpr):
    """Each local route takes a slot in its expert's segment; posmap gets each route's sorted position
    (-1 off this GPU). A block reserves one contiguous range per expert with a single atomic (vector of E), and
    ranks its routes inside it by a one-hot prefix count (no per-route atomics: fast under heavy skew, and
    in route order). Every store is bounds-masked (slots beyond the expert's count or the buffer are dropped)."""
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = r < n_routes
    e = tl.load(lid_ptr + r, mask=m, other=-1)
    live = m & (e >= 0) & (e < E)
    ee = tl.arange(0, E)
    onehot = ((e[:, None] == ee[None, :]) & live[:, None]).to(tl.int32)  # [BLOCK, E]
    cnt_b = tl.sum(onehot, 0)
    first = tl.atomic_add(cur_ptr + ee, cnt_b, mask=cnt_b > 0, sem="relaxed")  # this block's first slot per expert
    first = tl.where(cnt_b > 0, first, 0)
    rank = tl.sum(tl.cumsum(onehot, 0) * onehot, 1) - 1  # 0-based rank among this block's routes of the same expert
    old = tl.sum(onehot * first[None, :], 1) + rank
    es = tl.where(live, e, 0)
    base = tl.load(base_ptr + es, mask=live, other=0)
    cnt = tl.load(base_ptr + E + es, mask=live, other=0)
    pos = base + old
    ok = live & (old < cnt) & (pos < cap)
    tl.store(sorted_ptr + pos, r, mask=ok)
    tl.store(posmap_ptr + r, tl.where(ok, pos, -1), mask=m)


# ------------------------------------------------------------------ routing

@triton.jit
def _routing_kernel(logits_ptr, logits2_ptr, bias_ptr, ids_ptr, w_ptr, lid_ptr, cnt_ptr, local_start_ptr, T,
                    stride_l, mult, eps, TWO: tl.constexpr, NE: tl.constexpr, TOPK_: tl.constexpr, BT: tl.constexpr,
                    NL: tl.constexpr):
    """sigmoid(logits * mult) (+ bias to choose), iterative top-8, renormalized weights, local ids
    ((id - local_start) mod 256 if < 32 else -1) and the per-expert local route counts."""
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    tm = t < T
    ee = tl.arange(0, NE)
    t64 = t.to(tl.int64)
    lg = tl.load(logits_ptr + t64[:, None] * stride_l + ee[None, :], mask=tm[:, None], other=0.0)
    if TWO:
        lg += tl.load(logits2_ptr + t64[:, None] * stride_l + ee[None, :], mask=tm[:, None], other=0.0)
    sc = tl.sigmoid(lg * mult)
    biased = sc + tl.load(bias_ptr + ee)[None, :]
    ls = tl.load(local_start_ptr)
    kk = tl.arange(0, TOPK_)
    ids = tl.zeros((BT, TOPK_), dtype=tl.int32)
    wts = tl.zeros((BT, TOPK_), dtype=tl.float32)
    for k in tl.static_range(TOPK_):
        mx = tl.max(biased, 1)
        # lowest index among the maxima (as torch.topk on ties is unspecified, any is fine)
        idx = tl.min(tl.where(biased == mx[:, None], ee[None, :], NE), 1)
        sel = ee[None, :] == idx[:, None]
        sv = tl.sum(tl.where(sel, sc, 0.0), 1)
        biased = tl.where(sel, -float("inf"), biased)
        ids = tl.where(kk[None, :] == k, idx[:, None], ids)
        wts = tl.where(kk[None, :] == k, sv[:, None], wts)
    wts = wts / (tl.sum(wts, 1)[:, None] + eps)
    off = t[:, None] * TOPK_ + kk[None, :]
    tl.store(ids_ptr + off, ids, mask=tm[:, None])
    tl.store(w_ptr + off, wts, mask=tm[:, None])
    loc = (ids - ls + NE) % NE
    islocal = (loc < NL) & tm[:, None]
    lid = tl.where(islocal, loc, -1)
    tl.store(lid_ptr + off, lid, mask=tm[:, None])
    # per-expert counts of this block as a one-hot sum (exact; no tl.histogram), one atomic per touched expert
    eh = tl.arange(0, NL)
    onehot = (tl.where(islocal, loc, NL).reshape(BT * TOPK_)[:, None] == eh[None, :]).to(tl.int32)
    hist = tl.sum(onehot, 0)
    tl.atomic_add(cnt_ptr + eh, hist, mask=hist > 0, sem="relaxed")



# ------------------------------------------------------------------ H200 diagnosis (prepare only): round-1 histogram/scatter
# (tl.histogram + one atomic per route) vs the round-2 one-hot versions, under judge-like skew.

@triton.jit
def _routing_kernel_r1(logits_ptr, logits2_ptr, bias_ptr, ids_ptr, w_ptr, lid_ptr, cnt_ptr, local_start_ptr, T,
                    stride_l, mult, eps, TWO: tl.constexpr, NE: tl.constexpr, TOPK_: tl.constexpr, BT: tl.constexpr,
                    NL: tl.constexpr):
    """sigmoid(logits * mult) (+ bias to choose), iterative top-8, renormalized weights, local ids
    ((id - local_start) mod 256 if < 32 else -1) and the per-expert local route counts."""
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    tm = t < T
    ee = tl.arange(0, NE)
    t64 = t.to(tl.int64)
    lg = tl.load(logits_ptr + t64[:, None] * stride_l + ee[None, :], mask=tm[:, None], other=0.0)
    if TWO:
        lg += tl.load(logits2_ptr + t64[:, None] * stride_l + ee[None, :], mask=tm[:, None], other=0.0)
    sc = tl.sigmoid(lg * mult)
    biased = sc + tl.load(bias_ptr + ee)[None, :]
    ls = tl.load(local_start_ptr)
    kk = tl.arange(0, TOPK_)
    ids = tl.zeros((BT, TOPK_), dtype=tl.int32)
    wts = tl.zeros((BT, TOPK_), dtype=tl.float32)
    for k in tl.static_range(TOPK_):
        mx = tl.max(biased, 1)
        # lowest index among the maxima (as torch.topk on ties is unspecified, any is fine)
        idx = tl.min(tl.where(biased == mx[:, None], ee[None, :], NE), 1)
        sel = ee[None, :] == idx[:, None]
        sv = tl.sum(tl.where(sel, sc, 0.0), 1)
        biased = tl.where(sel, -float("inf"), biased)
        ids = tl.where(kk[None, :] == k, idx[:, None], ids)
        wts = tl.where(kk[None, :] == k, sv[:, None], wts)
    wts = wts / (tl.sum(wts, 1)[:, None] + eps)
    off = t[:, None] * TOPK_ + kk[None, :]
    tl.store(ids_ptr + off, ids, mask=tm[:, None])
    tl.store(w_ptr + off, wts, mask=tm[:, None])
    loc = (ids - ls + NE) % NE
    islocal = (loc < NL) & tm[:, None]
    lid = tl.where(islocal, loc, -1)
    tl.store(lid_ptr + off, lid, mask=tm[:, None])
    hist = tl.histogram(tl.where(islocal, loc, NL).reshape(BT * TOPK_), NL * 2)
    eh = tl.arange(0, NL * 2)
    tl.atomic_add(cnt_ptr + eh, hist, mask=(eh < NL) & (hist > 0), sem="relaxed")


@triton.jit
def _scatter_kernel_r1(lid_ptr, cur_ptr, base_ptr, sorted_ptr, posmap_ptr, n_routes, cap, E: tl.constexpr,
                    BLOCK: tl.constexpr):
    """Each local route takes a slot in its expert's segment; posmap gets each route's sorted position
    (-1 off this GPU). Every store is bounds-masked (slots beyond the expert's count or the buffer are dropped)."""
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = r < n_routes
    e = tl.load(lid_ptr + r, mask=m, other=-1)
    live = m & (e >= 0) & (e < E)
    es = tl.where(live, e, 0)
    old = tl.atomic_add(cur_ptr + es, tl.where(live, 1, 0), mask=live, sem="relaxed")
    base = tl.load(base_ptr + es, mask=live, other=0)
    cnt = tl.load(base_ptr + E + es, mask=live, other=0)
    pos = base + old
    ok = live & (old < cnt) & (pos < cap)
    tl.store(sorted_ptr + pos, r, mask=ok)
    tl.store(posmap_ptr + r, tl.where(ok, pos, -1), mask=m)



def _diag_counts(state, lines, bad):
    dev = state["qkv_gate"].device
    gen = torch.Generator(device=dev).manual_seed(23)
    out = []
    for T in (16384, 3012):
        for skew in (2.5, 3.5, 0.5):
            lg = _synth_logits(T, gen, dev, skew)
            zb = torch.zeros(N_EXPERTS, device=dev)
            ls = torch.zeros(1, dtype=torch.int32, device=dev)
            n_routes = T * TOPK
            res = []
            for name, rk, sk in (("r1", _routing_kernel_r1, _scatter_kernel_r1), ("r2", _routing_kernel, _scatter_kernel)):
                ids = torch.empty((T, TOPK), dtype=torch.int32, device=dev)
                w = torch.empty((T, TOPK), dtype=torch.float32, device=dev)
                lid = torch.empty((T * TOPK,), dtype=torch.int32, device=dev)
                state["cnt"].zero_()
                rk[(triton.cdiv(T, 16),)](lg, lg, zb, ids, w, lid, state["cnt"], ls, T, N_EXPERTS, ROUTER_MULT, ROUTE_EPS,
                                          TWO=False, NE=N_EXPERTS, TOPK_=TOPK, BT=16, NL=N_LOCAL, num_warps=4)
                torch.cuda.synchronize()
                ref = torch.bincount(lid[lid >= 0].long(), minlength=N_LOCAL).int()
                cnt_ok = bool(torch.equal(state["cnt"][:N_LOCAL], ref))
                bm = 128
                max_blocks = triton.cdiv(n_routes + N_LOCAL * (bm - 1), bm)
                sorted_ids = torch.full((max_blocks * bm,), -7, dtype=torch.int32, device=dev)
                bexp = torch.empty(max_blocks, dtype=torch.int32, device=dev)
                total = torch.empty(1, dtype=torch.int32, device=dev)
                base = torch.empty(2 * N_LOCAL, dtype=torch.int32, device=dev)
                posmap = torch.empty(n_routes, dtype=torch.int32, device=dev)
                state["cnt"].copy_(torch.cat((ref, torch.zeros_like(ref))))  # exact counts: isolates the scatter
                _align_kernel[(1,)](state["cnt"], state["cur"], base, sorted_ids, bexp, total, n_routes, max_blocks,
                                    E=N_LOCAL, BM=bm, PADW=bm, num_warps=4)
                blk = 1024 if name == "r1" else SCATTER_BLOCK
                sk[(triton.cdiv(n_routes, blk),)](lid, state["cur"], base, sorted_ids, posmap, n_routes,
                                                  max_blocks * bm, E=N_LOCAL, BLOCK=blk, num_warps=4)
                torch.cuda.synchronize()
                live = (lid >= 0).nonzero().squeeze(1)
                pm = posmap[live].long()
                placed = int((pm >= 0).sum())
                back = bool((pm >= 0).all()) and bool(torch.equal(sorted_ids[pm.clamp(min=0)].long(), live))
                holes = int((sorted_ids[: int(total)] == -7).sum())
                res.append(f"{name}:cnt{'OK' if cnt_ok else 'BAD'}/placed{placed}/{live.numel()}/{'OK' if back else 'BAD'}/holes{holes}")
                state["cnt"].zero_()
            out.append(f"T{T} sk{skew} max{int(ref.max())} " + " ".join(res))
    lines.append("LAB counts " + " | ".join(out))


# ------------------------------------------------------------------ post-expert norm weighted sum

@triton.jit
def _wsum_kernel(y_ptr, w_ptr, lid_ptr, posmap_ptr, gs_ptr, nw_ptr, out_ptr, eps, H: tl.constexpr, TOPK_: tl.constexpr,
                 POSMAP: tl.constexpr, GS: tl.constexpr):
    """Per token: sum over its local routes of topk_w * rmsnorm(y * (1 + w_post_expert)); y rows by route id,
    or (POSMAP) by sorted position; GS: y still needs its expert's global scale."""
    tok = tl.program_id(0)
    offs = tl.arange(0, H)
    nw = tl.load(nw_ptr + offs)
    acc = tl.zeros((H,), dtype=tl.float32)
    for k in tl.static_range(TOPK_):
        r = tok * TOPK_ + k
        e = tl.load(lid_ptr + r)
        if POSMAP:
            row = tl.load(posmap_ptr + r).to(tl.int64)
        else:
            row = r.to(tl.int64)
        if (e >= 0) & (row >= 0):
            x = tl.load(y_ptr + row * H + offs).to(tl.float32)
            if GS:
                x = x * tl.load(gs_ptr + e)
            x = x * nw
            rs = tl.rsqrt(tl.sum(x * x, 0) / H + eps)
            acc += x * (rs * tl.load(w_ptr + r))
    tl.store(out_ptr + tok.to(tl.int64) * H + offs, acc.to(tl.bfloat16))


# ------------------------------------------------------------------ small fused kernels

@triton.jit
def _qkpost_kernel(qkv_ptr, pos_ptr, loc_ptr, invf_ptr, q8_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, eps,
                   ROPE: tl.constexpr, NQ: tl.constexpr, NKV: tl.constexpr, D: tl.constexpr, QKVW: tl.constexpr):
    """Per token: RMSNorm of each q/k head, interleaved RoPE (sliding layers), q -> FP8, k / k_scale and
    v / v_scale -> FP8 written to the cache row cache_loc[t]."""
    t = tl.program_id(0).to(tl.int64)
    row = qkv_ptr + t * QKVW
    hq = tl.arange(0, NQ)[:, None]
    hk = tl.arange(0, NKV)[:, None]
    i2 = 2 * tl.arange(0, D // 2)[None, :]
    qe = tl.load(row + hq * D + i2).to(tl.float32)
    qo = tl.load(row + hq * D + i2 + 1).to(tl.float32)
    ke = tl.load(row + NQ * D + hk * D + i2).to(tl.float32)
    ko = tl.load(row + NQ * D + hk * D + i2 + 1).to(tl.float32)
    rq = tl.rsqrt((tl.sum(qe * qe, 1) + tl.sum(qo * qo, 1)) / D + eps)[:, None]
    rk = tl.rsqrt((tl.sum(ke * ke, 1) + tl.sum(ko * ko, 1)) / D + eps)[:, None]
    qe = qe * rq
    qo = qo * rq
    ke = ke * rk
    ko = ko * rk
    if ROPE:
        ang = tl.load(pos_ptr + t).to(tl.float32) * tl.load(invf_ptr + tl.arange(0, D // 2))[None, :]
        c = tl.cos(ang)
        s = tl.sin(ang)
        qe, qo = qe * c - qo * s, qe * s + qo * c
        ke, ko = ke * c - ko * s, ke * s + ko * c
    qrow = q8_ptr + t * (NQ * D) + hq * D + i2
    tl.store(qrow, qe.to(tl.float8e4nv))
    tl.store(qrow + 1, qo.to(tl.float8e4nv))
    loc = tl.load(loc_ptr + t).to(tl.int64)
    inv_ks = 1.0 / tl.load(ks_ptr)
    inv_vs = 1.0 / tl.load(vs_ptr)
    krow = kc_ptr + loc * (NKV * D) + hk * D + i2
    tl.store(krow, (ke * inv_ks).to(tl.float8e4nv))
    tl.store(krow + 1, (ko * inv_ks).to(tl.float8e4nv))
    vsrc = row + NQ * D + NKV * D + hk * D + i2
    ve = tl.load(vsrc).to(tl.float32)
    vo = tl.load(vsrc + 1).to(tl.float32)
    vrow = vc_ptr + loc * (NKV * D) + hk * D + i2
    tl.store(vrow, (ve * inv_vs).to(tl.float8e4nv))
    tl.store(vrow + 1, (vo * inv_vs).to(tl.float8e4nv))


@triton.jit
def _onorm_kernel(attn_ptr, qkv_ptr, out_ptr, eps, NQ: tl.constexpr, D: tl.constexpr, QKVW: tl.constexpr,
                  GOFF: tl.constexpr):
    """Per token: RMSNorm of each attention-output head x sigmoid(gate) -> bf16."""
    t = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, NQ)[:, None]
    d = tl.arange(0, D)[None, :]
    x = tl.load(attn_ptr + t * (NQ * D) + h * D + d).to(tl.float32)
    g = tl.load(qkv_ptr + t * QKVW + GOFF + h * D + d).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, 1) / D + eps)[:, None]
    tl.store(out_ptr + t * (NQ * D) + h * D + d, (x * r * tl.sigmoid(g)).to(tl.bfloat16))


@triton.jit
def _boundary_kernel(br_ptr, s_ptr, out_ptr, sout_ptr, alpha_ptr, beta_ptr, postw_ptr, prew_ptr, eps_post, eps_pre, T,
                     H: tl.constexpr, POSTW: tl.constexpr, R: tl.constexpr = 1):
    """s' = alpha * s + beta * rmsnorm(branch [* post_w]); out = bf16(rmsnorm(s') * pre_w). R rows per program
    (the four weight vectors are read once per program; identical math per row whatever R is)."""
    offs = tl.arange(0, H)
    al = tl.load(alpha_ptr + offs)
    be = tl.load(beta_ptr + offs)
    pw = tl.load(prew_ptr + offs)
    if POSTW:
        qw = tl.load(postw_ptr + offs)
    for i in tl.static_range(R):
        t = tl.program_id(0).to(tl.int64) * R + i
        if t < T:
            b = tl.load(br_ptr + t * H + offs).to(tl.float32)
            if POSTW:
                b = b * qw
            nb = b * tl.rsqrt(tl.sum(b * b, 0) / H + eps_post)
            sn = al * tl.load(s_ptr + t * H + offs) + be * nb
            tl.store(sout_ptr + t * H + offs, sn)
            r = tl.rsqrt(tl.sum(sn * sn, 0) / H + eps_pre)
            tl.store(out_ptr + t * H + offs, (sn * r * pw).to(tl.bfloat16))


BOUND_DEFAULT = (1, 16)  # (rows per program, warps)
BOUND_VARIANTS = ((1, 16), (2, 16), (4, 16), (2, 8), (4, 8), (1, 8))


def _boundary(br, s, out, sout, alpha, beta, postw, prew, postw_on, cfg):
    T = br.shape[0]
    r, nw = cfg
    _boundary_kernel[(triton.cdiv(T, r),)](br, s, out, sout, alpha, beta, postw, prew, POST_NORM_EPS, RMS_EPS, T,
                                           H=HIDDEN, POSTW=postw_on, R=r, num_warps=nw)


@triton.jit
def _rownorm_kernel(x_ptr, w_ptr, out_ptr, eps, H: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, H)
    x = tl.load(x_ptr + t * H + offs).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, 0) / H + eps)
    tl.store(out_ptr + t * H + offs, (x * r * tl.load(w_ptr + offs)).to(tl.bfloat16))


@triton.jit
def _kv_gather_kernel(kc_ptr, vc_ptr, pt_ptr, len_ptr, ko_ptr, vo_ptr, S, max_pages, PAGE: tl.constexpr,
                      BLK: tl.constexpr, W: tl.constexpr):
    """Contiguous [B, S, W bytes] copies of each request's first cache_seqlens[b] cache rows."""
    b = tl.program_id(0)
    j = tl.program_id(1) * BLK + tl.arange(0, BLK)
    m = j < tl.load(len_ptr + b)
    page = tl.load(pt_ptr + b * max_pages + j // PAGE, mask=m, other=0)
    phys = page.to(tl.int64) * PAGE + (j % PAGE)
    c = tl.arange(0, W)[None, :]
    dst = (b * S + j).to(tl.int64)[:, None] * W + c
    tl.store(ko_ptr + dst, tl.load(kc_ptr + phys[:, None] * W + c, mask=m[:, None]), mask=m[:, None])
    tl.store(vo_ptr + dst, tl.load(vc_ptr + phys[:, None] * W + c, mask=m[:, None]), mask=m[:, None])


@triton.jit
def _dequant_kernel(w_ptr, sf_ptr, out_ptr, cnt_ptr, K, RPE, BR: tl.constexpr, BK: tl.constexpr, ASM: tl.constexpr,
                    SKIP: tl.constexpr):
    """NVFP4 rows -> bf16 e2m1 * sf * 2^-8 (exact), natural K order (the dequant-scratch path).
    SKIP: experts with no routes this call (cnt[e] == 0, from the align kernel) are left alone; no GEMM tile reads them."""
    r0 = tl.program_id(0) * BR
    go = True
    if SKIP:
        go = tl.load(cnt_ptr + r0 // RPE) > 0
    if go:
        rows = (r0 + tl.arange(0, BR)).to(tl.int64)
        k0 = tl.program_id(1) * BK
        w = _load_w(w_ptr, sf_ptr, rows, k0, K // 2, K // 16, BK, ASM)
        tl.store(out_ptr + rows[:, None] * K + (k0 + tl.arange(0, BK))[None, :], w)


@triton.jit
def _silu_rows_kernel(h_ptr, out_ptr, bexp_ptr, gs_ptr, total_ptr, NI: tl.constexpr, BM: tl.constexpr,
                      BLK: tl.constexpr):
    """[P, 2*NI] -> [P, NI]: silu(gs*g) * (gs*u) for sorted rows < total (dequant + grouped-mm path)."""
    r = tl.program_id(0)
    if r < tl.load(total_ptr):
        gs = tl.load(gs_ptr + tl.load(bexp_ptr + r // BM))
        c = tl.program_id(1) * BLK + tl.arange(0, BLK)
        base = h_ptr + r.to(tl.int64) * (2 * NI)
        g = tl.load(base + c).to(tl.float32) * gs
        u = tl.load(base + NI + c).to(tl.float32) * gs
        tl.store(out_ptr + r.to(tl.int64) * NI + c, (g / (1.0 + tl.exp(-g)) * u).to(tl.bfloat16))


# ------------------------------------------------------------------ attention

def _attn_torch(q8, data, cfg):
    """Local fallback (no FA3): every position the page table can hold, masked; FP32."""
    batch, length = cfg["batch"], cfg["q_len"]
    page = cfg["page_size"]
    table = data["page_table"].long()
    t = torch.arange(table.shape[1] * page, device=q8.device)
    kf = data["k_cache"].view(-1, HKV, HD)
    vf = data["v_cache"].view(-1, HKV, HD)
    pos = data["positions"].view(batch, length)
    scale = cfg["sm_scale"] * cfg["qk_scale_factor"]
    q = q8.view(batch, length, HKV, HQ // HKV, HD)
    out = torch.empty((batch, length, HQ, HD), device=q8.device, dtype=torch.bfloat16)
    for b in range(batch):
        rows = table[b].clamp(min=0)[t // page] * page + t % page
        keys = kf[rows].float() * data["k_scale"]
        vals = vf[rows].float() * data["v_scale"]
        for c in range(0, length, 256):
            j = slice(c, min(c + 256, length))
            vis = t[None, :] <= pos[b, j][:, None]
            if cfg["window"]:
                vis &= t[None, :] > pos[b, j][:, None] - cfg["window"]
            att = torch.einsum("lkgd,skd->lkgs", q[b, j].float(), keys) * scale
            att = att.masked_fill(~vis[:, None, None, :], float("-inf")).softmax(-1)
            out[b, j] = torch.einsum("lkgs,skd->lkgd", att, vals).reshape(-1, HQ, HD).to(torch.bfloat16)
    return out.view(-1, HQ, HD)


def _attention(q8, data, cfg, choice):
    """choice: ("torch",) | ("fa3", num_splits, pack_gqa) | ("fa3c", num_splits, pack_gqa) (contiguous KV)."""
    if choice[0] == "torch" or _fa3 is None:
        return _attn_torch(q8, data, cfg)
    batch, length = cfg["batch"], cfg["q_len"]
    window = cfg["window"]
    descale = {}
    if cfg["kv_scale"] != 1.0:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, HKV),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, HKV))
    kw = dict(cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
              softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
              window_size=(window - 1, 0) if window else (-1, -1),
              scheduler_metadata=data["scheduler_metadata"], num_splits=choice[1], pack_gqa=choice[2], **descale)
    if choice[0] == "fa3c":
        page = cfg["page_size"]
        table = data["page_table"]
        s_max = table.shape[1] * page
        kc = torch.empty((batch, s_max, HKV, HD), dtype=FP8, device=q8.device)
        vc = torch.empty_like(kc)
        blk = 128
        _kv_gather_kernel[(batch, triton.cdiv(s_max, blk))](
            data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8), table, data["cache_seqlens"],
            kc.view(torch.uint8), vc.view(torch.uint8), s_max, table.shape[1], PAGE=page, BLK=blk,
            W=HKV * HD, num_warps=4)
        out = _fa3(q=q8, k_cache=kc, v_cache=vc, page_table=None, **kw)
    else:
        out = _fa3(q=q8, k_cache=data["k_cache"], v_cache=data["v_cache"], page_table=data["page_table"], **kw)
    if isinstance(out, tuple):
        out = out[0]
    return out


# ------------------------------------------------------------------ MoE

def _marlin_bank(weights):
    """The local experts in Marlin's layout, via SGLang's own loader step (as baseline.py)."""
    device = weights["w13"].device
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"].contiguous(), w2_weight=weights["w2"].contiguous(),
        w13_weight_scale=weights["w13_sf"].contiguous(), w2_weight_scale=weights["w2_sf"].contiguous(),
        w13_weight_scale_2=weights["w13_gs"].contiguous(), w2_weight_scale_2=weights["w2_gs"].contiguous(),
    )
    _marlin_prep(layer)
    expert_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=device)
    expert_map[:N_LOCAL] = torch.arange(N_LOCAL, dtype=torch.int32, device=device)
    return {
        "w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
        "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
        "size_n": layer.intermediate_size_per_partition,
        "workspace": _marlin_ws(device, max_blocks_per_sm=4),
    }


def _moe_marlin(x, topk_w, lid, state, bsm=None):
    """MuseSpark1xFp4Experts._marlin_expert_outputs + its post-expert-norm finalize (baseline.py). bsm: Marlin's
    moe block size (None: SGLang's choice from the token count)."""
    bank = state["bank"]
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    local_ids = lid.view(num_tokens, TOPK)
    for block_size_m in (8, 16, 32, 48, 64):
        if num_tokens * TOPK / N_LOCAL / block_size_m < 0.9:
            break
    if bsm is not None:
        block_size_m = bsm
    sorted_ids, block_experts, n_padded = _sgl_align(local_ids, block_size_m, N_EXPERTS)
    cache2 = torch.empty((num_tokens * TOPK, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * TOPK * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: num_tokens * TOPK * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * TOPK * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
                  b_q_type=_scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                  use_fp32_reduce=True, is_zp_float=False)
    ws = bank["workspace"]
    cache1 = _marlin_gemm(x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
                          sorted_ids, block_experts, n_padded, topk_w, top_k=TOPK,
                          size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    _sgl_silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = _marlin_gemm(cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
                     sorted_ids, block_experts, n_padded, topk_w, top_k=1,
                     size_m=num_tokens * TOPK, size_n=size_k, size_k=size_n, **common).view(num_tokens, TOPK, size_k)
    return _sgl_wsum(y, topk_w, norm_weight=state["post_expert_w_bf16"], eps=POST_NORM_EPS, weight_first=True,
                     slot_expert_ids=local_ids)


SCATTER_BLOCK = 256


def _align(lid, T, bm, state):
    """-> (sorted route ids, block experts, total padded, posmap, max_blocks, per-expert counts): graph safe."""
    n_routes = T * TOPK
    max_blocks = triton.cdiv(n_routes + N_LOCAL * (bm - 1), bm)
    dev = lid.device
    sorted_ids = torch.empty(max_blocks * bm, dtype=torch.int32, device=dev)
    bexp = torch.empty(max_blocks, dtype=torch.int32, device=dev)
    total = torch.empty(1, dtype=torch.int32, device=dev)
    base = torch.empty(2 * N_LOCAL, dtype=torch.int32, device=dev)
    posmap = torch.empty(n_routes, dtype=torch.int32, device=dev)
    _align_kernel[(1,)](state["cnt"], state["cur"], base, sorted_ids, bexp, total, n_routes, max_blocks, E=N_LOCAL,
                        BM=bm, PADW=bm, num_warps=4)
    _scatter_kernel[(triton.cdiv(n_routes, SCATTER_BLOCK),)](lid, state["cur"], base, sorted_ids, posmap, n_routes,
                                                             max_blocks * bm, E=N_LOCAL, BLOCK=SCATTER_BLOCK, num_warps=4)
    return sorted_ids, bexp, total, posmap, max_blocks, base[N_LOCAL:]


def _moe_ours(x, topk_w, lid, state, choice):
    """choice: ("tri", cfg1, cfg2, nprog1, nprog2) fused NVFP4 | ("deq", cfg1, cfg2, nprog1, nprog2) dequant
    scratch + bf16 grouped GEMM | ("gmm", bm) dequant scratch + torch._grouped_mm | ("dg", 128) dequant scratch +
    DeepGEMM m-grouped contiguous bf16 GEMM."""
    T = x.shape[0]
    n_routes = T * TOPK
    kind = choice[0]
    bm = choice[1][0] if kind not in ("gmm", "dg") else choice[1]
    sorted_ids, bexp, total, posmap, max_blocks, counts = _align(lid, T, bm, state)
    dev = x.device
    out = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
    if kind in ("tri", "deq"):
        cfg1, cfg2, np1, np2 = choice[1:5]
        if kind == "tri":
            w13, s13, w2, s2, wb = state["w13r"], state["w13s"], state["w2r"], state["w2s"], False
        else:
            w13, w2 = state["scratch13"], state["scratch2"]
            dc = state.get("deq_cfg", DEQ_DEFAULT)
            _dequant(state["w13r"], state["w13s"], w13, dc, counts)
            _dequant(state["w2r"], state["w2s"], w2, dc, counts)
            s13 = s2 = None
            wb = True
        inter = torch.empty((max_blocks * bm, D_EXPERT), dtype=torch.bfloat16, device=dev)
        moe_gemm(x, w13, s13, state["gs13"], inter, sorted_ids, bexp, total, n_routes, D_EXPERT, D_EXPERT,
                 cfg1, True, True, False, wbf16=wb, max_blocks=max_blocks, nprog=np1)
        # GEMM2 rows stay in sorted order (no scattered stores); the weighted sum reads them through posmap, so a
        # route without a slot can never pick up another route's (or a stale) row
        y = torch.empty((max_blocks * bm, D_EXPERT), dtype=torch.bfloat16, device=dev)
        moe_gemm(inter, w2, s2, state["gs2"], y, sorted_ids, bexp, total, n_routes, D_EXPERT, D_EXPERT,
                 cfg2, False, False, False, wbf16=wb, max_blocks=max_blocks, nprog=np2)
        _wsum_kernel[(T,)](y, topk_w, lid, posmap, state["gs2"], state["post_expert_w"], out, POST_NORM_EPS,
                           H=D_EXPERT, TOPK_=TOPK, POSMAP=True, GS=False, num_warps=8)
        return out
    # gmm / dg: dequant scratch + a library grouped GEMM (torch._grouped_mm | DeepGEMM m-grouped contiguous) on the
    # routes' rows gathered into sorted order; rows past the padded total are never computed into anything read
    w13, w2 = state["scratch13"], state["scratch2"]
    dc = state.get("deq_cfg", DEQ_DEFAULT)
    _dequant(state["w13r"], state["w13s"], w13, dc, counts)
    _dequant(state["w2r"], state["w2s"], w2, dc, counts)
    M = max_blocks * bm
    a = torch.empty((M, D_EXPERT), dtype=torch.bfloat16, device=dev)
    _gather_rows_kernel[(M, D_EXPERT // 1024)](x, sorted_ids, total, a, n_routes, H=D_EXPERT, BLK=1024, num_warps=4)
    inter = torch.empty((M, D_EXPERT), dtype=torch.bfloat16, device=dev)
    if kind == "dg":
        layout = torch.empty((M,), dtype=torch.int32, device=dev)
        _layout_kernel[(triton.cdiv(M, 1024),)](bexp, total, layout, M, BM=bm, BLK=1024, num_warps=4)
        h = torch.empty((M, 2 * D_EXPERT), dtype=torch.bfloat16, device=dev)
        _dg.m_grouped_bf16_gemm_nt_contiguous(a, w13, h, layout)
    else:
        ends = state["ends_buf"]
        _ends_kernel[(1,)](bexp, total, ends, max_blocks, BM=bm, E=N_LOCAL, num_warps=4)
        h = torch._grouped_mm(a, w13.view(N_LOCAL, HIDDEN, D_EXPERT // 1).transpose(1, 2), offs=ends)
    _silu_rows_kernel[(M, D_EXPERT // 1024)](h, inter, bexp, state["gs13"], total, NI=D_EXPERT, BM=bm,
                                             BLK=1024, num_warps=4)
    if kind == "dg":
        y = torch.empty((M, D_EXPERT), dtype=torch.bfloat16, device=dev)
        _dg.m_grouped_bf16_gemm_nt_contiguous(inter, w2, y, layout)
    else:
        y = torch._grouped_mm(inter, w2.view(N_LOCAL, D_EXPERT, D_EXPERT).transpose(1, 2), offs=ends)
    _wsum_kernel[(T,)](y, topk_w, lid, posmap, state["gs2"], state["post_expert_w"], out, POST_NORM_EPS,
                       H=D_EXPERT, TOPK_=TOPK, POSMAP=True, GS=True, num_warps=8)
    return out


@triton.jit
def _layout_kernel(bexp_ptr, total_ptr, out_ptr, M, BM: tl.constexpr, BLK: tl.constexpr):
    """DeepGEMM's contiguous layout: each padded sorted row's expert, -1 past the padded total."""
    r = tl.program_id(0) * BLK + tl.arange(0, BLK)
    m = r < M
    tot = tl.load(total_ptr)
    e = tl.load(bexp_ptr + r // BM, mask=m & (r < tot), other=-1)
    tl.store(out_ptr + r, tl.where(r < tot, e, -1), mask=m)


@triton.jit
def _ends_kernel(bexp_ptr, total_ptr, ends_ptr, max_blocks, BM: tl.constexpr, E: tl.constexpr):
    """Cumulative padded row ends per expert (torch._grouped_mm offs) from the block -> expert map."""
    ee = tl.arange(0, E)
    nb = tl.load(total_ptr) // BM
    acc = tl.zeros((E,), dtype=tl.int32)
    for b0 in range(0, max_blocks, 1024):
        b = b0 + tl.arange(0, 1024)
        ex = tl.load(bexp_ptr + b, mask=b < nb, other=E)
        acc += tl.sum((ex[:, None] <= ee[None, :]).to(tl.int32), 0)
    tl.store(ends_ptr + ee, acc * BM)


DEQ_DEFAULT = (64, 128, 4)  # (rows, K, warps) per dequant program
DEQ_VARIANTS = ((64, 128, 4), (128, 128, 8), (64, 256, 8), (128, 256, 8), (32, 256, 4), (256, 128, 8), (64, 128, 8))


def _dequant(wr, ws, out, cfg=DEQ_DEFAULT, counts=None):
    """counts: [E] int32 routes per expert of this call (device); experts without routes are skipped."""
    br, bk, nw = cfg
    rows = wr.shape[0] * wr.shape[1]
    k = wr.shape[2] * 2
    _dequant_kernel[(rows // br, k // bk)](wr.view(rows, k // 2), ws.view(rows, k // 16), out.view(rows, k),
                                           counts if counts is not None else wr, k, wr.shape[1],
                                           BR=br, BK=bk, ASM=True, SKIP=counts is not None, num_warps=nw)


# ------------------------------------------------------------------ the layer

def _router_logits(h, state, kind):
    if kind == "cat":
        lg = torch.mm(h, state["router_cat_t"], out_dtype=torch.float32)
        return lg, lg[:, N_EXPERTS:], lg.stride(0)
    l1 = torch.mm(h, state["router_hi_t"], out_dtype=torch.float32)
    l2 = torch.mm(h, state["router_lo_t"], out_dtype=torch.float32)
    return l1, l2, l1.stride(0)


def _layer(data, state, plan):
    cfg = data["config"]
    T = cfg["tokens"]
    dev = data["stream"].device
    qkv = F.linear(data["attn_input"], state["qkv_gate"])
    q8 = torch.empty((T, HQ, HD), dtype=FP8, device=dev)
    rope = bool(cfg["rope_theta"])
    _qkpost_kernel[(T,)](qkv, data["positions"], data["cache_loc"], state["inv_freq"], q8,
                         data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"], RMS_EPS,
                         ROPE=rope, NQ=HQ, NKV=HKV, D=HD, QKVW=qkv.shape[1], num_warps=4)
    attn = _attention(q8, data, cfg, plan["attn"])
    o = torch.empty((T, HQ * HD), dtype=torch.bfloat16, device=dev)
    _onorm_kernel[(T,)](attn, qkv, o, RMS_EPS, NQ=HQ, D=HD, QKVW=qkv.shape[1], GOFF=HQ * HD + 2 * HKV * HD,
                        num_warps=4)
    a = F.linear(o, state["o"])
    h = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    s1 = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
    _boundary(a, data["stream"], h, s1, state["alpha1"], state["beta1"], state["alpha1"], state["pre_ffn_w"], False,
              plan.get("bound", BOUND_DEFAULT))
    ids = torch.empty((T, TOPK), dtype=torch.int32, device=dev)
    topk_w = torch.empty((T, TOPK), dtype=torch.float32, device=dev)
    lid = torch.empty((T * TOPK,), dtype=torch.int32, device=dev)
    side = plan.get("side", True)
    main_stream = torch.cuda.current_stream()
    if side:
        ss = state["side_stream"]
        ss.wait_stream(main_stream)
        ctx = torch.cuda.stream(ss)
    else:
        ctx = torch.cuda.stream(main_stream)
    with ctx:
        state["cnt"].zero_()  # every call starts its histogram from zero (no state carried between replays)
        l1, l2, sl = _router_logits(h, state, plan["router"])
        _routing_kernel[(triton.cdiv(T, 16),)](l1, l2, state["router_bias"], ids, topk_w, lid, state["cnt"],
                                               data["local_start"], T, sl, ROUTER_MULT, ROUTE_EPS, TWO=True,
                                               NE=N_EXPERTS, TOPK_=TOPK, BT=16, NL=N_LOCAL, num_warps=4)
    p = F.linear(h, state["pooler"])
    pn = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
    _rownorm_kernel[(T,)](p, state["pre_expert_w"], pn, RMS_EPS, H=D_EXPERT, num_warps=8)
    if side:
        main_stream.wait_stream(ss)
        if not torch.cuda.is_current_stream_capturing():
            for tensor in (ids, topk_w, lid, l1, l2):
                tensor.record_stream(main_stream)
    mc = plan["moe"]
    if mc[0] == "marlin":
        # Marlin's path consumes lid as SGLang's expert_map[local ids]; our cnt histogram is unused there
        # (each call zeroes it before its routing kernel).
        moe = _moe_marlin(pn, topk_w, lid, state, mc[1] if len(mc) > 1 else None)
    else:
        moe = _moe_ours(pn, topk_w, lid, state, mc)
    f = F.linear(moe, state["unpooler"])
    hidden = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    s2 = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
    _boundary(f, s1, hidden, s2, state["alpha2"], state["beta2"], state["post_ffn_w"], state["next_pre_w"], True,
              plan.get("bound", BOUND_DEFAULT))
    return hidden, s2, ids


# ------------------------------------------------------------------ plans

def _default_moe(tb):
    if _HAVE.get("marlin"):
        return ("marlin",)
    if tb <= SMALL_T:
        return ("tri", (64, 128, 64, 1, 4, 2, 1), (64, 128, 64, 1, 4, 2, 1), 0, 0)
    return ("tri", (128, 128, 64, 0, 8, 2, 1), (128, 128, 64, 0, 8, 2, 1), 0, 0)


def _default_attn():
    return ("fa3", 0, None) if _fa3 is not None else ("torch",)


CTX_BUCKETS = (32768, 65536, 80000)


def _attn_key(data):
    """(layer, T bucket, context bucket) from shapes/config only (the page table's static width)."""
    cfg = data["config"]
    ctx = data["page_table"].shape[1] * cfg["page_size"] - cfg["q_len"]
    cb = 0 if ctx < 1024 else min(CTX_BUCKETS, key=lambda b: abs(math.log(ctx / b)))
    return ("sliding" if cfg["window"] else "full", _t_bucket(cfg["tokens"]), cb)


def _plan_for(data, state):
    cfg = data["config"]
    tb = _t_bucket(cfg["tokens"])
    tuned = state["tuned"]
    moe = tuned.get(("moe", tb), _default_moe(tb))
    attn = tuned.get(("attn",) + _attn_key(data), _default_attn())
    if attn[0] != "torch" and _fa3 is None:
        attn = ("torch",)
    return dict(moe=moe, attn=attn, router=tuned.get(("router", tb), "two"), side=tuned.get(("side", tb), True),
                bound=tuned.get(("bound", tb), BOUND_DEFAULT))


# ------------------------------------------------------------------ tuning helpers (prepare only)

def _graph_time(fn, flush, reps=TUNE_REPS):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for a, b in ev:
        flush.add_(1.0)
        a.record()
        g.replay()
        b.record()
    torch.cuda.synchronize()
    ts = sorted(a.elapsed_time(b) * 1e3 for a, b in ev)
    del g
    return ts[len(ts) // 2]


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12))


def _synth_logits(T, gen, dev, skew=0.5):
    """Synthetic router logits whose top-8 puts ~ROUTES_PER_TOKEN routes per token on experts 0..31, Zipf-skewed by
    `skew` (0.5: spread over all 32; 2-3: most tokens on a few experts, like real prefill batches)."""
    base = torch.randn((T, N_EXPERTS), generator=gen, device=dev)
    sk = torch.zeros(N_EXPERTS, device=dev)
    sk[:N_LOCAL] = -skew * torch.log1p(torch.arange(N_LOCAL, device=dev, dtype=torch.float32))
    lo, hi = -2.0, 8.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        boost = sk.clone()
        boost[:N_LOCAL] += mid
        loc = ((base + boost).topk(TOPK, -1).indices < N_LOCAL).sum(-1).float().mean()
        if float(loc) < ROUTES_PER_TOKEN:
            lo = mid
        else:
            hi = mid
    boost = sk.clone()
    boost[:N_LOCAL] += 0.5 * (lo + hi)
    return ((base + boost) / ROUTER_MULT).contiguous()


def _moe_replay_check(state, choice, T, dev, gen):
    """The MoE path alone (routing kernel + align + GEMMs + weighted sum) captured once and replayed on fresh
    inputs, with spread and heavily skewed routing: each replay vs the torch reference. -> [(skew, err, counts_ok)]"""
    x_s = torch.randn((T, D_EXPERT), generator=gen, device=dev).to(torch.bfloat16)
    lg_s = _synth_logits(T, gen, dev, 0.5)
    zb = torch.zeros(N_EXPERTS, device=dev)
    ls = torch.zeros(1, dtype=torch.int32, device=dev)
    ids = torch.empty((T, TOPK), dtype=torch.int32, device=dev)
    w = torch.empty((T, TOPK), dtype=torch.float32, device=dev)
    lid = torch.empty((T * TOPK,), dtype=torch.int32, device=dev)
    cnt_copy = torch.zeros(N_LOCAL, dtype=torch.int32, device=dev)

    def run():
        state["cnt"].zero_()
        _routing_kernel[(triton.cdiv(T, 16),)](lg_s, lg_s, zb, ids, w, lid, state["cnt"], ls, T, N_EXPERTS,
                                               ROUTER_MULT, ROUTE_EPS, TWO=False, NE=N_EXPERTS, TOPK_=TOPK, BT=16,
                                               NL=N_LOCAL, num_warps=4)
        cnt_copy.copy_(state["cnt"][:N_LOCAL])
        if choice[0] == "marlin":
            return _moe_marlin(x_s, w, lid, state, choice[1] if len(choice) > 1 else None)
        return _moe_ours(x_s, w, lid, state, choice)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        run()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = run()
    res = []
    for i, skew in enumerate((2.5, 0.5, 3.5)):
        lsv = REPLAY_LS[i % len(REPLAY_LS)]
        ls.fill_(lsv)
        x_s.copy_(torch.randn((T, D_EXPERT), generator=gen, device=dev).to(torch.bfloat16))
        lg_s.copy_(torch.roll(_synth_logits(T, gen, dev, skew), lsv, dims=1))
        g.replay()
        torch.cuda.synchronize()
        lv = lid.view(T, TOPK)
        cnt_ref = torch.bincount(lv[lv >= 0].long(), minlength=N_LOCAL)
        counts_ok = bool(torch.equal(cnt_ref.int(), cnt_copy))
        ref = _moe_reference(x_s, w, lid, state)
        res.append((skew, _rel(out, ref), counts_ok, int(cnt_ref.max())))
        del ref
    del g
    state["cnt"].zero_()
    return res


def _synth_routing(T, state, gen, dev):
    """Synthetic top-8 over 256 experts with ~ROUTES_PER_TOKEN local (0..31, Zipf-skewed) routes per token,
    through the real routing kernel. Returns (ids, topk_w, lid) and leaves state['cnt'] holding the counts."""
    logits = _synth_logits(T, gen, dev, SWEEP_SKEW.get(_t_bucket(T), 2.0))  # the kernel multiplies by ROUTER_MULT
    zero_bias = torch.zeros(N_EXPERTS, device=dev)
    ids = torch.empty((T, TOPK), dtype=torch.int32, device=dev)
    w = torch.empty((T, TOPK), dtype=torch.float32, device=dev)
    lid = torch.empty((T * TOPK,), dtype=torch.int32, device=dev)
    ls = torch.zeros(1, dtype=torch.int32, device=dev)
    state["cnt"].zero_()
    _routing_kernel[(triton.cdiv(T, 16),)](logits, logits, zero_bias, ids, w, lid, state["cnt"], ls, T,
                                           N_EXPERTS, ROUTER_MULT, ROUTE_EPS, TWO=False, NE=N_EXPERTS, TOPK_=TOPK,
                                           BT=16, NL=N_LOCAL, num_warps=4)
    return ids, w, lid, logits, zero_bias, ls


def _moe_reference(x, w, lid, state):
    """Torch MoE on the same routes: bf16 weights decoded by a pure-torch path (exact), FP32 accumulation."""
    T = x.shape[0]
    out = torch.zeros((T, D_EXPERT), dtype=torch.float32, device=x.device)
    lidv = lid.view(T, TOPK).long()
    for e in range(N_LOCAL):
        tok, slot = (lidv == e).nonzero(as_tuple=True)
        if tok.numel() == 0:
            continue
        w13 = _torch_decode(state["w13r"][e], state["w13s"][e])
        h = (x[tok] @ w13.T).float() * state["gs13"][e]
        inter = (F.silu(h[:, :D_EXPERT]) * h[:, D_EXPERT:]).to(torch.bfloat16)
        w2 = _torch_decode(state["w2r"][e], state["w2s"][e])
        y = ((inter @ w2.T).float() * state["gs2"][e]).to(torch.bfloat16).float() * state["post_expert_w"]
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + POST_NORM_EPS)
        out.index_add_(0, tok, y * w.view(T, TOPK)[tok, slot, None])
    return out.to(torch.bfloat16)


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _torch_decode(wr, sf):
    """NVFP4 [N, K/2] + e4m3 [N, K/16] -> bf16 e2m1 * sf * 2^-8 [N, K] (pure torch, exact)."""
    grid = torch.tensor(_E2M1, device=wr.device)
    n, kb = wr.shape

    def val(c):
        m = grid[c & 7]
        return torch.where((c & 8) != 0, -m, m)
    v = torch.stack((val((wr & 15).long()), val((wr >> 4).long())), dim=-1).reshape(n, kb * 2)
    s = sf.float().repeat_interleave(16, dim=1)
    return (v * s * 2.0 ** -8).to(torch.bfloat16)


def _fmt_cfg(c):
    if not isinstance(c, tuple) or len(c) not in (7, 8, 9):
        return str(c)
    bm, bn, bk, sw, nw, ns, asm = c[:7]
    gm = c[7] if len(c) > 7 else 1
    tma = c[8] if len(c) > 8 else 0
    return (f"{bm}x{bn}x{bk}{'S' if sw else 'N'}w{nw}s{ns}{'' if asm else 'p'}{f'g{gm}' if gm != 1 else ''}"
            f"{'T' * tma}")


def _fmt_choice(k):
    return k[0] + "".join("/" + _fmt_cfg(x) for x in k[1:3])


def _gemm1_cfgs(tb):
    """(BM, BN, BK, swap, warps, stages, asm) for the gated GEMM1 (two accumulators). swap = weights as the
    register (RS) wgmma operand, routes on the MMA's N side (keeps a wgmma in flight). Lists trimmed to check 2's
    leaders (80a598265ccc428c); none for T=16384, where the dequant path won by 1.5x."""
    if tb <= SMALL_T:
        return [(64, 64, 128, 1, 4, 3, 1), (64, 64, 128, 1, 4, 4, 1), (64, 128, 128, 1, 8, 3, 1)]
    if tb >= 16384:
        return []
    return [(128, 64, 64, 1, 4, 4, 1), (128, 64, 64, 1, 4, 3, 1), (128, 64, 64, 1, 4, 5, 1), (128, 128, 128, 1, 8, 3, 1)]


def _gemm2_cfgs(tb):
    if tb <= SMALL_T:
        return [(64, 128, 128, 1, 4, 3, 1), (64, 64, 128, 1, 4, 4, 1), (64, 128, 64, 1, 4, 5, 1)]
    if tb >= 16384:
        return []
    return [(128, 64, 128, 1, 4, 3, 1), (128, 128, 64, 1, 4, 4, 1), (128, 64, 128, 1, 4, 4, 1), (128, 128, 128, 1, 8, 3, 1)]


def _deq_cfgs(which, tb=16384):
    """bf16 grouped GEMM on the dequantized scratch; the 8th field groups 8 route blocks per weight tile (L2 reuse)."""
    if tb <= SMALL_T:
        if which == 1:
            return [(64, 128, 64, 0, 4, 3, 0), (64, 128, 64, 0, 4, 3, 0, 8), (64, 128, 64, 0, 4, 4, 0, 8),
                    (64, 64, 64, 0, 4, 4, 0, 8), (128, 128, 64, 0, 8, 3, 0, 8),
                    (64, 128, 64, 0, 4, 4, 0, 8, 1), (128, 128, 64, 0, 8, 3, 0, 8, 1), (64, 128, 64, 0, 4, 4, 0, 8, 2)]
        return [(64, 128, 64, 0, 4, 3, 0), (64, 256, 64, 0, 8, 3, 0, 8), (64, 128, 64, 0, 4, 4, 0, 8),
                (128, 256, 64, 0, 8, 3, 0, 8), (64, 256, 64, 0, 8, 4, 0, 8, 1), (128, 256, 64, 0, 8, 3, 0, 8, 1)]
    if which == 1:
        return [(128, 128, 64, 0, 8, 3, 0), (128, 128, 64, 0, 8, 3, 0, 8), (128, 128, 64, 0, 8, 4, 0),
                (128, 128, 64, 0, 8, 4, 0, 8), (128, 128, 64, 1, 8, 4, 0, 8),
                (128, 128, 64, 0, 8, 3, 0, 8, 1), (128, 128, 64, 0, 8, 4, 0, 8, 1), (128, 128, 64, 0, 8, 4, 0, 8, 2)]
    return [(128, 256, 64, 0, 8, 3, 0), (128, 256, 64, 0, 8, 3, 0, 8), (128, 256, 64, 0, 8, 4, 0, 8),
            (128, 128, 64, 0, 8, 4, 0, 8), (128, 256, 64, 1, 8, 3, 0, 8),
            (128, 256, 64, 0, 8, 3, 0, 8, 1), (128, 256, 64, 0, 8, 4, 0, 8, 1), (128, 128, 64, 0, 8, 4, 0, 8, 1)]


NPROG_SWEEP = 2  # programs per SM while sweeping configs (persistent tile loop)
REPLAY_TOL = 3e-2  # residual-update agreement of a tuned plan's graph replay with the eager default plan
REPLAYS = 3  # fresh inputs replayed per judge-like replay check
MARLIN_BSM = (16, 32, 48, 64)  # Marlin moe block sizes tried per bucket (SGLang picks 64 at every prefill T)
REPLAY_LS = (96, 0, 224)  # local_start of the successive fresh inputs (the judge's inputs move it too)


def _tune_moe(state, flush, lines, bad, t0, budget):
    dev = state["qkv_gate"].device
    gen = torch.Generator(device=dev).manual_seed(4321)
    for tb in sorted(T_BUCKETS, reverse=True):  # the biggest load first (T=3012 reuses its compiled configs)
        T = tb
        x = (torch.randn((T, D_EXPERT), generator=gen, device=dev)).to(torch.bfloat16)
        ids, w, lid, logits, zb, ls = _synth_routing(T, state, gen, dev)
        cnt_synth = state["cnt"].clone()
        n_loc = int((lid >= 0).sum())
        ref = _moe_reference(x, w, lid, state)
        res = {}
        common = {}
        # Marlin (baseline)
        if _HAVE.get("marlin"):
            try:
                state["cnt"].zero_()
                out = _moe_marlin(x, w, lid, state)
                err = _rel(out, ref)
                if err < 2e-2:
                    res[("marlin",)] = _graph_time(lambda: _moe_marlin(x, w, lid, state), flush)
                else:
                    bad.append(f"BAD marlin T{T} err={err:.1e}")
            except Exception as e:  # noqa: BLE001
                bad.append(f"ERR marlin T{T} {type(e).__name__}: {str(e)[:80]}")
            for bsm in MARLIN_BSM:
                try:
                    out = _moe_marlin(x, w, lid, state, bsm)
                    err = _rel(out, ref)
                    if err < 2e-2:
                        common[("marlin", bsm)] = _graph_time(lambda: _moe_marlin(x, w, lid, state, bsm), flush)
                    else:
                        bad.append(f"BAD marlin bsm{bsm} T{T} err={err:.1e}")
                except Exception as e:  # noqa: BLE001
                    bad.append(f"ERR marlin bsm{bsm} T{T} {type(e).__name__}: {str(e)[:60]}")
            mb_t = {k[1]: v for k, v in common.items() if isinstance(k, tuple) and k[0] == "marlin"}
            if mb_t and ("marlin",) in res:
                bsm_best = min(mb_t, key=mb_t.get)
                if mb_t[bsm_best] < 0.97 * res[("marlin",)]:
                    res[("marlin", bsm_best)] = mb_t[bsm_best]
        # overhead of routing + align + scatter + wsum (shared by our paths), per BM
        def route_align(bm):
            state["cnt"].zero_()
            _routing_kernel[(triton.cdiv(T, 16),)](logits, logits, zb, ids, w, lid, state["cnt"], ls, T,
                                                   N_EXPERTS, ROUTER_MULT, ROUTE_EPS, TWO=False, NE=N_EXPERTS,
                                                   TOPK_=TOPK, BT=16, NL=N_LOCAL, num_warps=4)
            return _align(lid, T, bm, state)
        state["cnt"].zero_()
        bms = sorted({c[0] for c in _gemm1_cfgs(tb) + (_deq_cfgs(1, tb) if tb >= DEQ_MIN_T else [])})
        aligned = {}
        for bm in bms:
            state["cnt"].zero_()
            aligned[bm] = route_align(bm)
            state["cnt"].zero_()
            common[("ra", bm)] = _graph_time(lambda: route_align(bm), flush)
        state["cnt"].zero_()
        y_dummy = torch.empty((T * TOPK, D_EXPERT), dtype=torch.bfloat16, device=dev)
        outb = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
        common["wsum"] = _graph_time(lambda: _wsum_kernel[(T,)](
            y_dummy, w, lid, lid, state["gs2"], state["post_expert_w"], outb, POST_NORM_EPS, H=D_EXPERT,
            TOPK_=TOPK, POSMAP=False, GS=False, num_warps=8), flush)
        g1, g2 = {}, {}
        for wb, cfgs1, cfgs2 in ((False, _gemm1_cfgs(tb), _gemm2_cfgs(tb)),
                                 (True, _deq_cfgs(1, tb) if tb >= DEQ_MIN_T else [], _deq_cfgs(2, tb) if tb >= DEQ_MIN_T else [])):
            if wb and not cfgs1:
                continue
            if wb and "scratch13" not in state:
                try:
                    state["scratch13"] = torch.empty((N_LOCAL, 2 * D_EXPERT, HIDDEN // 2), dtype=torch.bfloat16,
                                                     device=dev)
                    state["scratch2"] = torch.empty((N_LOCAL, D_EXPERT, D_EXPERT), dtype=torch.bfloat16, device=dev)
                    _dequant(state["w13r"], state["w13s"], state["scratch13"])
                    _dequant(state["w2r"], state["w2s"], state["scratch2"])
                    chk = _torch_decode(state["w13r"][3], state["w13s"][3])
                    if not torch.equal(chk, state["scratch13"][3]):
                        bad.append("BAD dequant kernel mismatch")
                        continue
                    # dequant tile variants: each must reproduce the default bit for bit (sampled experts)
                    probe = [0, 13, N_LOCAL - 1]
                    ref13 = state["scratch13"][probe].clone()
                    ref2 = state["scratch2"][probe].clone()
                    dt = {}
                    for dcfg in DEQ_VARIANTS:
                        try:
                            fnd = lambda: (_dequant(state["w13r"], state["w13s"], state["scratch13"], dcfg),
                                           _dequant(state["w2r"], state["w2s"], state["scratch2"], dcfg))
                            state["scratch13"][probe] = 0
                            state["scratch2"][probe] = 0
                            fnd()
                            torch.cuda.synchronize()
                            if not (torch.equal(state["scratch13"][probe], ref13) and torch.equal(state["scratch2"][probe], ref2)):
                                bad.append(f"BAD dequant {dcfg}")
                                continue
                            dt[dcfg] = _graph_time(fnd, flush)
                        except Exception as e:  # noqa: BLE001
                            bad.append(f"ERR dequant {dcfg} {type(e).__name__}: {str(e)[:60]}")
                    del ref13, ref2
                    best_d = min(dt, key=dt.get)
                    if DEQ_DEFAULT in dt and dt[best_d] > 0.97 * dt[DEQ_DEFAULT]:
                        best_d = DEQ_DEFAULT
                    state["deq_cfg"] = best_d
                    state["tuned"][("deq_cfg",)] = best_d
                    state["deq_us"] = dt[best_d]
                    lines.append("deq: " + " ".join(f"{a}x{b}w{c}={t:.0f}" for (a, b, c), t in dt.items())
                                 + f" -> {best_d}")
                    _dequant(state["w13r"], state["w13s"], state["scratch13"], best_d)
                    _dequant(state["w2r"], state["w2s"], state["scratch2"], best_d)
                except Exception as e:  # noqa: BLE001
                    bad.append(f"ERR dequant {type(e).__name__}: {str(e)[:80]}")
                    continue
            if wb:
                # this bucket's dequant: only the experts its (synthetic, judge-like skewed) routing touches
                cts = aligned[min(aligned)][5]
                dcfg = state.get("deq_cfg", DEQ_DEFAULT)
                try:
                    common["deq"] = _graph_time(lambda: (
                        _dequant(state["w13r"], state["w13s"], state["scratch13"], dcfg, cts),
                        _dequant(state["w2r"], state["w2s"], state["scratch2"], dcfg, cts)), flush)
                except Exception as e:  # noqa: BLE001
                    bad.append(f"ERR deq skip {type(e).__name__}: {str(e)[:80]}")
            for which, cfgs in ((1, cfgs1), (2, cfgs2)):
                for cfg in cfgs:
                    if time.time() - t0 > budget:
                        break
                    bm = cfg[0]
                    if bm not in aligned:
                        continue
                    sorted_ids, bexp, total, posmap, mb, counts_bm = aligned[bm]
                    if which == 1:
                        w_, s_, gs_ = (state["scratch13"], None, state["gs13"]) if wb else \
                            (state["w13r"], state["w13s"], state["gs13"])
                        a_ = x
                        o_ = torch.empty((mb * bm, D_EXPERT), dtype=torch.bfloat16, device=dev)
                        fn = lambda: moe_gemm(a_, w_, s_, gs_, o_, sorted_ids, bexp, total, T * TOPK, D_EXPERT,
                                              D_EXPERT, cfg, True, True, False, wbf16=wb, max_blocks=mb,
                                              nprog=NPROG_SWEEP * NUM_SMS)
                    else:
                        w_, s_, gs_ = (state["scratch2"], None, state["gs2"]) if wb else \
                            (state["w2r"], state["w2s"], state["gs2"])
                        a_ = g1.get(("inter", bm))
                        if a_ is None:
                            continue
                        o_ = torch.empty((mb * bm, D_EXPERT), dtype=torch.bfloat16, device=dev)
                        fn = lambda: moe_gemm(a_, w_, s_, gs_, o_, sorted_ids, bexp, total, T * TOPK, D_EXPERT,
                                              D_EXPERT, cfg, False, False, False, wbf16=wb, max_blocks=mb,
                                              nprog=NPROG_SWEEP * NUM_SMS)
                    try:
                        fn()
                        torch.cuda.synchronize()
                        tag = ("deq" if wb else "tri", cfg)
                        if which == 1:
                            if ("inter", bm) not in g1:
                                g1[("inter", bm)] = o_
                                live_rows = (sorted_ids[: int(total)] < T * TOPK).nonzero().squeeze(1)
                                g1[("live", bm)] = live_rows
                            else:
                                lr = g1[("live", bm)]
                                err = _rel(o_[lr], g1[("inter", bm)][lr])
                                if not err < 1e-2:
                                    bad.append(f"BAD g1 T{T} {_fmt_cfg(cfg)} wb{int(wb)} err={err:.1e}")
                                    continue
                            g1[tag] = _graph_time(fn, flush)
                        else:
                            # validate the whole chain for this GEMM2 config
                            outv = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
                            _wsum_kernel[(T,)](o_, w, lid, posmap, state["gs2"], state["post_expert_w"], outv,
                                               POST_NORM_EPS, H=D_EXPERT, TOPK_=TOPK, POSMAP=True, GS=False,
                                               num_warps=8)
                            err = _rel(outv, ref)
                            if not err < 2e-2:
                                bad.append(f"BAD g2 T{T} {_fmt_cfg(cfg)} wb{int(wb)} err={err:.1e}")
                                continue
                            g2[tag] = _graph_time(fn, flush)
                    except Exception as e:  # noqa: BLE001
                        bad.append(f"ERR g{which} T{T} {_fmt_cfg(cfg)} {type(e).__name__}: {str(e)[:70]}")
            # check GEMM1 outputs of every config agree (first config's inter is the one validated end to end)
        # combine: best GEMM1 + best GEMM2 per (kind, BM)
        for kind in ("tri", "deq"):
            for bm in bms:
                c1 = [(t, c) for (k, c), t in g1.items() if k == kind and isinstance(c, tuple) and c[0] == bm]
                c2 = [(t, c) for (k, c), t in g2.items() if k == kind and c[0] == bm]
                if not c1 or not c2:
                    continue
                t1, cf1 = min(c1, key=lambda r: r[0])
                t2, cf2 = min(c2, key=lambda r: r[0])
                tot = t1 + t2 + common[("ra", bm)] + common["wsum"] + (common.get("deq", 1e9) if kind == "deq" else 0)
                res[(kind, cf1, cf2, NPROG_SWEEP * NUM_SMS, NPROG_SWEEP * NUM_SMS)] = tot
        lib_paths = ([("gmm", 128)] if hasattr(torch, "_grouped_mm") else []) + ([("dg", 128)] if _HAVE.get("dg") else [])
        for c in (lib_paths if tb >= DEQ_MIN_T and "scratch13" in state and time.time() - t0 < budget else []):
            try:
                state["cnt"].copy_(cnt_synth)
                outg = _moe_ours(x, w, lid, state, c)
                torch.cuda.synchronize()
                err = _rel(outg, ref)
                if err < 2e-2:
                    def gmm_fn():
                        state["cnt"].zero_()
                        _routing_kernel[(triton.cdiv(T, 16),)](logits, logits, zb, ids, w, lid, state["cnt"], ls, T,
                                                               N_EXPERTS, ROUTER_MULT, ROUTE_EPS, TWO=False,
                                                               NE=N_EXPERTS, TOPK_=TOPK, BT=16, NL=N_LOCAL, num_warps=4)
                        return _moe_ours(x, w, lid, state, c)
                    state["cnt"].zero_()
                    res[c] = _graph_time(gmm_fn, flush)
                else:
                    bad.append(f"BAD {c[0]} T{T} err={err:.1e}")
            except Exception as e:  # noqa: BLE001
                bad.append(f"ERR {c[0]} T{T} {type(e).__name__}: {str(e)[:80]}")
            state["cnt"].zero_()
            torch.cuda.synchronize()
        line = [f"moe T{T} loc={n_loc / T:.2f}/tok"]
        line.append(" ".join(f"ra{bm}={common[('ra', bm)]:.0f}" for bm in bms) + f" wsum={common['wsum']:.0f}"
                    + (f" deq={common['deq']:.0f} (all32={state.get('deq_us', 0):.0f})" if "deq" in common else "")
                    + f" touched={int((cnt_synth[:N_LOCAL] > 0).sum())} max={int(cnt_synth[:N_LOCAL].max())}")
        g1t = {k: v for k, v in g1.items() if k[0] in ("tri", "deq")}
        line.append("g1: " + " ".join(f"{k[0][0]}{_fmt_cfg(k[1])}={t:.0f}" for k, t in sorted(g1t.items(), key=lambda kv: kv[1])[:7]))
        line.append("g2: " + " ".join(f"{k[0][0]}{_fmt_cfg(k[1])}={t:.0f}" for k, t in sorted(g2.items(), key=lambda kv: kv[1])[:7]))
        best = sorted(res.items(), key=lambda kv: kv[1])
        line.append("total: " + " ".join(f"{_fmt_choice(k)}={t:.0f}" for k, t in best[:5]))
        if best:
            choice = best[0][0]
            base = res.get(("marlin",))
            if base is not None and choice != ("marlin",) and best[0][1] > 0.97 * base:
                choice = ("marlin",)
            state["tuned"][("moe", tb)] = choice
            # persistent-grid variants of the winner
            if choice[0] in ("tri", "deq") and len(choice) == 5:
                bm = choice[1][0]
                sorted_ids, bexp, total, posmap, mb, counts_bm = aligned[bm]
                for which in (1, 2):
                    cfg = choice[which]
                    wb = choice[0] == "deq"
                    if which == 1:
                        w_, s_, gs_ = (state["scratch13"], None, state["gs13"]) if wb else (state["w13r"], state["w13s"], state["gs13"])
                        a_, o_ = x, g1[("inter", bm)]
                    else:
                        w_, s_, gs_ = (state["scratch2"], None, state["gs2"]) if wb else (state["w2r"], state["w2s"], state["gs2"])
                        a_, o_ = g1[("inter", bm)], torch.empty((mb * bm, D_EXPERT), dtype=torch.bfloat16, device=dev)
                    tt = {}
                    # the same config at the validated sweep grid: tiles are computed identically whatever program
                    # runs them, so every grid variant must reproduce it bit for bit
                    moe_gemm(a_, w_, s_, gs_, o_, sorted_ids, bexp, total, T * TOPK, D_EXPERT, D_EXPERT, cfg,
                             which == 1, which == 1, False, wbf16=wb, max_blocks=mb, nprog=NPROG_SWEEP * NUM_SMS)
                    torch.cuda.synchronize()
                    ref_o = o_.clone()
                    live = g1[("live", bm)]
                    for occ in (0, 1, 2, 3, 4):
                        npg = occ * NUM_SMS
                        try:
                            run = lambda: moe_gemm(a_, w_, s_, gs_, o_, sorted_ids, bexp, total, T * TOPK, D_EXPERT,
                                                   D_EXPERT, cfg, which == 1, which == 1, False, wbf16=wb,
                                                   max_blocks=mb, nprog=npg)
                            o_.zero_()
                            run()
                            torch.cuda.synchronize()
                            err = _rel(o_[live], ref_o[live])
                            if not err < 1e-6:
                                bad.append(f"BAD persist g{which} occ{occ} err={err:.1e}")
                                continue
                            tt[occ] = _graph_time(run, flush)
                        except Exception as e:  # noqa: BLE001
                            bad.append(f"ERR persist g{which} occ{occ} {type(e).__name__}")
                    occ = min(tt, key=tt.get) if tt else NPROG_SWEEP
                    if NPROG_SWEEP in tt and tt[occ] > 0.98 * tt[NPROG_SWEEP]:
                        occ = NPROG_SWEEP  # the validated sweep grid unless clearly better
                    line.append(f"persist g{which}: " + " ".join(f"o{k}={v:.0f}" for k, v in tt.items()))
                    choice = choice[:3 + which - 1] + (occ * NUM_SMS,) + choice[3 + which:]
                state["tuned"][("moe", tb)] = choice
            line.append(f"-> {_fmt_choice(choice)} np={choice[3:] if len(choice) > 3 else ''}")
        lines.append("\n  ".join(line))
        state["cnt"].zero_()
        del x, ref, g1, g2, aligned
        torch.cuda.empty_cache()
    if not any(state["tuned"].get(("moe", b), ("",))[0] in ("deq", "gmm", "dg") for b in T_BUCKETS):
        state.pop("scratch13", None)
        state.pop("scratch2", None)
        torch.cuda.empty_cache()


def _synth_case(B, ctx, layer, L, page, dev, gen, kv_scale=1.0):
    """Inputs shaped like the judge's (synthetic values)."""
    T = B * L
    seq = torch.full((B,), ctx, dtype=torch.int64, device=dev)
    pages_per = (seq + L + page - 1) // page
    max_pages = int(pages_per.max())
    total = B * max_pages
    perm = torch.randperm(total, generator=gen, device=dev).to(torch.int32)
    table = torch.full((B, max_pages), -1, dtype=torch.int32, device=dev)
    for b in range(B):
        table[b, : int(pages_per[b])] = perm[b * max_pages: b * max_pages + int(pages_per[b])]
    positions = (seq[:, None] + torch.arange(L, device=dev)).reshape(-1)
    pos = positions.view(B, L)
    cache_loc = (torch.gather(table.long(), 1, pos // page) * page + pos % page).reshape(-1)
    kc = (torch.randn((total, page, HKV, HD), generator=gen, device=dev)).to(FP8)
    vc = (torch.randn((total, page, HKV, HD), generator=gen, device=dev)).to(FP8)
    stream = torch.randn((T, HIDDEN), generator=gen, device=dev)
    x = (stream * torch.rsqrt(stream.pow(2).mean(-1, keepdim=True) + RMS_EPS)).to(torch.bfloat16)
    return {
        "stream": stream, "attn_input": x, "positions": positions, "cache_loc": cache_loc,
        "cache_seqlens": (seq + L).to(torch.int32),
        "cu_seqlens_q": torch.arange(0, T + 1, L, dtype=torch.int32, device=dev), "scheduler_metadata": None,
        "k_cache": kc, "v_cache": vc,
        "k_scale": torch.tensor(kv_scale, dtype=torch.float32, device=dev),
        "v_scale": torch.tensor(kv_scale, dtype=torch.float32, device=dev),
        "page_table": table, "seq_lens": seq.to(torch.int32), "local_start": torch.zeros(1, dtype=torch.int32, device=dev),
        "config": {"batch": B, "q_len": L, "tokens": T, "hidden": HIDDEN, "num_q_heads": HQ, "num_kv_heads": HKV,
                   "head_dim": HD, "page_size": page, "window": 2048 if layer == "sliding" else 0,
                   "rope_theta": 500000.0 if layer == "sliding" else 0.0, "qk_scale_factor": 5.4730064863875,
                   "sm_scale": HD ** -0.5, "kv_scale": kv_scale, "n_experts": N_EXPERTS, "top_k": TOPK,
                   "local_experts": N_LOCAL},
    }


def _tune_attn(state, flush, lines, bad, t0, budget):
    if _fa3 is None:
        return
    dev = state["qkv_gate"].device
    gen = torch.Generator(device=dev).manual_seed(99)
    out_lines = []
    for (B, ctx, layer, L) in ATTN_CASES:
        if time.time() - t0 > budget:
            break
        data = _synth_case(B, ctx, layer, L, 1, dev, gen)
        cfg = data["config"]
        q8 = torch.randn((B * L, HQ, HD), generator=gen, device=dev).to(FP8)
        cands = [("fa3", 0, None), ("fa3", 1, None), ("fa3", 0, True), ("fa3", 0, False)]
        if layer == "full" and ctx > 0:
            cands += [("fa3c", 0, None), ("fa3c", 0, True)]
        ref = None
        res = []
        for c in cands:
            try:
                out = _attention(q8, data, cfg, c)
                torch.cuda.synchronize()
                if ref is None:
                    ref = out.clone()
                err = _rel(out, ref)
                if not err < 1e-2:
                    bad.append(f"BAD attn {B}/{ctx}/{layer}/{L} {c} err={err:.1e}")
                    continue
                res.append((_graph_time(lambda: _attention(q8, data, cfg, c), flush), c))
            except Exception as e:  # noqa: BLE001
                bad.append(f"ERR attn {c} {type(e).__name__}: {str(e)[:60]}")
        if not res:
            continue
        base = next((t for t, c in res if c == ("fa3", 0, None)), None)
        best_t, best = min(res, key=lambda r: r[0])
        if base is not None and best_t > 0.98 * base:
            best = ("fa3", 0, None)
        state["tuned"][("attn",) + _attn_key(data)] = best
        out_lines.append(f"attn B{B} ctx{ctx} {layer[0]} L{L}: " + " ".join(
            f"{c[0][3:] or 'p'}{c[1]}{'' if c[2] is None else 'TF'[int(c[2])]}={t:.0f}" for t, c in res)
            + f" -> {best}")
        del data, q8, ref
        torch.cuda.empty_cache()
    lines.extend(out_lines)


def _tune_misc(state, flush, lines, bad, t0):
    """Dense GEMMs, router variants and our small kernels at each T bucket (breakdown + router choice)."""
    dev = state["qkv_gate"].device
    gen = torch.Generator(device=dev).manual_seed(7)
    for tb in T_BUCKETS:
        T = tb
        h = torch.randn((T, HIDDEN), generator=gen, device=dev).to(torch.bfloat16)
        o = torch.randn((T, HQ * HD), generator=gen, device=dev).to(torch.bfloat16)
        m = torch.randn((T, D_EXPERT), generator=gen, device=dev).to(torch.bfloat16)
        tm = {}
        tm["qkv"] = _graph_time(lambda: F.linear(h, state["qkv_gate"]), flush)
        tm["o"] = _graph_time(lambda: F.linear(o, state["o"]), flush)
        tm["pool"] = _graph_time(lambda: F.linear(h, state["pooler"]), flush)
        tm["unpool"] = _graph_time(lambda: F.linear(m, state["unpooler"]), flush)
        ref = h.double() @ state["router"].double().T
        rt = {}
        for kind in ("two", "cat"):
            l1, l2, _ = _router_logits(h, state, kind)
            err = _rel(l1[:, :N_EXPERTS] + l2[:, :N_EXPERTS], ref)
            if err < 1e-5:
                rt[kind] = _graph_time(lambda: _router_logits(h, state, kind), flush)
            else:
                bad.append(f"BAD router {kind} err={err:.1e}")
        if rt:
            state["tuned"][("router", tb)] = min(rt, key=rt.get)
        s32 = torch.randn((T, HIDDEN), generator=gen, device=dev)
        hb = torch.empty_like(h)
        s1 = torch.empty_like(s32)
        bt = {}
        ref_hb = ref_s1 = None
        for bc in BOUND_VARIANTS:
            try:
                fnb = lambda: _boundary(h, s32, hb, s1, state["alpha2"], state["beta2"], state["post_ffn_w"],
                                        state["next_pre_w"], True, bc)
                hb.zero_()
                s1.zero_()
                fnb()
                torch.cuda.synchronize()
                if ref_hb is None:
                    ref_hb, ref_s1 = hb.clone(), s1.clone()
                elif not (_rel(hb, ref_hb) < 1e-4 and _rel(s1, ref_s1) < 1e-6):  # warps change the reduction order only
                    bad.append(f"BAD bound {bc} T{T}")
                    continue
                bt[bc] = _graph_time(fnb, flush)
            except Exception as e:  # noqa: BLE001
                bad.append(f"ERR bound {bc} {type(e).__name__}: {str(e)[:60]}")
        del ref_hb, ref_s1
        if bt:
            best_b = min(bt, key=bt.get)
            if BOUND_DEFAULT in bt and bt[best_b] > 0.97 * bt[BOUND_DEFAULT]:
                best_b = BOUND_DEFAULT
            state["tuned"][("bound", tb)] = best_b
            tm["bound"] = bt[best_b]
            lines.append(f"bound T{T}: " + " ".join(f"r{a}w{b}={t:.0f}" for (a, b), t in bt.items()) + f" -> {best_b}")
        pn = torch.empty_like(m)
        tm["prenorm"] = _graph_time(lambda: _rownorm_kernel[(T,)](m, state["pre_expert_w"], pn, RMS_EPS, H=D_EXPERT,
                                                                  num_warps=8), flush)
        lines.append(f"misc T{T}: " + " ".join(f"{k}={v:.0f}" for k, v in tm.items())
                     + " router " + " ".join(f"{k}={v:.0f}" for k, v in rt.items()))
        del h, o, m, s32, hb, s1, pn
    torch.cuda.empty_cache()


BOOST_PER_LOGIT = 0.172  # score-space skew per unit of logit-space skew (router scores of random tokens have std ~0.17)


def _router_boost(state, dev, skew):
    """A selection-only bias boost on experts 0..31 (Zipf-skewed like real prefill routing: the first experts take most
    tokens) so random tokens put ~ROUTES_PER_TOKEN routes per token on this GPU during the synthetic e2e timing.
    Returns (boost [256], routes/token, top-expert share)."""
    gen = torch.Generator(device=dev).manual_seed(3)
    h = torch.randn((4096, HIDDEN), generator=gen, device=dev).to(torch.bfloat16)
    sc = torch.sigmoid((h.float() @ state["router"].T) * ROUTER_MULT) + state["router_bias"]
    sk = -BOOST_PER_LOGIT * skew * torch.log1p(torch.arange(N_LOCAL, device=dev, dtype=torch.float32))
    lo, hi = -1.0, 4.0
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        b = sc.clone()
        b[:, :N_LOCAL] += mid + sk
        if float((b.topk(TOPK, -1).indices < N_LOCAL).sum(-1).float().mean()) < ROUTES_PER_TOKEN:
            lo = mid
        else:
            hi = mid
    boost = torch.zeros(N_EXPERTS, device=dev)
    boost[:N_LOCAL] = 0.5 * (lo + hi) + sk
    top = (sc + boost).topk(TOPK, -1).indices
    loc = top[top < N_LOCAL]
    return boost, loc.numel() / 4096, float(torch.bincount(loc, minlength=N_LOCAL).max()) / 4096


def _replay_check(data_a, data_bs, plan, base_plan, state):
    """Judge-like: capture _layer(plan) on copies of data_a's tensors, then for each fresh input in data_bs copy its
    values in, replay, and compare the residual update (and the experts) with the eager base plan on a copy of it.
    -> (worst err, all ids equal, per-replay errs)"""
    def copy(d):
        return {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in d.items()}
    static = copy(data_a)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _layer(static, state, plan)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = _layer(static, state, plan)
    errs, same = [], True
    a12 = state["alpha1"] * state["alpha2"]
    for i, data_b in enumerate(data_bs):
        ls = REPLAY_LS[i % len(REPLAY_LS)]
        data_b["local_start"].fill_(ls)
        if "_boost" in state:  # the routing follows the GPU's expert range, as on the judge
            real, boost = state["_boost"]
            state["router_bias"].copy_(real + torch.roll(boost, ls))
        for k, v in data_b.items():
            if isinstance(v, torch.Tensor):
                static[k].copy_(v)
        g.replay()
        torch.cuda.synchronize()
        ref = _layer(copy(data_b), state, base_plan)
        torch.cuda.synchronize()
        errs.append(_rel(out[1] - a12 * data_b["stream"], ref[1] - a12 * data_b["stream"]))
        same &= bool(torch.equal(out[2], ref[2]))
        del ref
    if "_boost" in state:
        real, boost = state["_boost"]
        state["router_bias"].copy_(real + boost)
    state["cnt"].zero_()
    del g
    return max(errs), same, errs


def _tune_e2e(state, flush, lines, bad, t0, budget):
    """Whole layer per scored shape (synthetic inputs, ~ROUTES_PER_TOKEN local routes/token): tuned plan vs the
    baseline-like plan, and vs the tuned plan with the default MoE / attention, to revert any per-bucket pick
    that does not win end to end."""
    dev = state["qkv_gate"].device
    gen = torch.Generator(device=dev).manual_seed(5)
    real_bias = state["router_bias"]
    boosts = {}
    for tb_ in sorted(set(SWEEP_SKEW)):
        boosts[tb_] = _router_boost(state, dev, SWEEP_SKEW[tb_])
    lines.append("e2e routing: " + " ".join(f"T{k}: {v[1]:.2f} routes/tok top {v[2]:.2f}" for k, v in boosts.items()))
    rb = (real_bias + boosts[max(boosts)][0]).contiguous()
    state["router_bias"] = rb
    moe_sum, attn_cmp = {}, {}
    validated_moe, validated_attn = set(), set()
    moe_checked = {}
    try:
        for (B, ctx, layer, L) in ATTN_CASES:
            if time.time() - t0 > budget:
                lines.append("e2e: budget")
                break
            data = _synth_case(B, ctx, layer, L, 1, dev, gen)
            cfg = data["config"]
            tb = _t_bucket(cfg["tokens"])
            boost = boosts.get(tb, boosts[max(boosts)])[0]
            rb.copy_(real_bias + boost)
            state["_boost"] = (real_bias, boost)
            tuned = _plan_for(data, state)
            plans = {"base": dict(moe=_default_moe(tb), attn=_default_attn(), router="two", side=True), "tuned": tuned}
            if tuned["moe"] != _default_moe(tb):
                plans["dmoe"] = dict(tuned, moe=_default_moe(tb))
            if tuned["attn"] != _default_attn():
                plans["dattn"] = dict(tuned, attn=_default_attn())
            r = {}
            for name, plan in plans.items():
                try:
                    state["cnt"].zero_()
                    r[name] = _graph_time(lambda: _layer(data, state, plan), flush, reps=5)
                except Exception as e:  # noqa: BLE001
                    bad.append(f"ERR e2e {name} {type(e).__name__}: {str(e)[:80]}")
                state["cnt"].zero_()
            if tuned["moe"] != plans["base"]["moe"] or tuned["attn"] != plans["base"]["attn"]:
                errs = []
                try:
                    data_bs = [_synth_case(B, ctx, layer, L, 1, dev, gen) for _ in range(REPLAYS)]
                    err, same_ids, errs = _replay_check(data, data_bs, tuned, plans["base"], state)
                    del data_bs
                except Exception as e:  # noqa: BLE001
                    err, same_ids = float("inf"), False
                    bad.append(f"ERR replay {type(e).__name__}: {str(e)[:80]}")
                if tuned["moe"] != plans["base"]["moe"] and (tb, tuned["moe"]) not in moe_checked:
                    try:
                        mr = _moe_replay_check(state, tuned["moe"], cfg["tokens"], dev, gen)
                    except Exception as e:  # noqa: BLE001
                        mr = [(-1.0, float("inf"), False, 0)]
                        bad.append(f"ERR moe replay {type(e).__name__}: {str(e)[:80]}")
                    moe_checked[(tb, tuned["moe"])] = all(e_ < 2e-2 and c_ for _, e_, c_, _ in mr)
                    lines.append(f"  moe replay T{tb}: " + " ".join(
                        f"sk{sk_}:{e_:.1e}{'' if c_ else '!cnt'}/max{m_}" for sk_, e_, c_, m_ in mr))
                if not moe_checked.get((tb, tuned["moe"]), True):
                    err = max(err, 1.0)
                lines.append(f"  replay check B{B} ctx{ctx} {layer[0]}: update err vs default {err:.2e} ids_equal={same_ids}"
                             f" [{' '.join(f'{e_:.1e}' for e_ in errs)}]")
                if err < REPLAY_TOL:
                    validated_moe.add((tb, tuned["moe"]))
                    validated_attn.add(_attn_key(data))
                else:
                    lines.append(f"e2e: replay mismatch -> revert moe T{tb} and attn {_attn_key(data)}")
                    state["tuned"].pop(("moe", tb), None)
                    state["tuned"].pop(("attn",) + _attn_key(data), None)
                    moe_sum.pop(tb, None)
                    del data
                    torch.cuda.empty_cache()
                    continue
            if "tuned" in r and "dmoe" in r:
                acc = moe_sum.setdefault(tb, [0.0, 0.0])
                acc[0] += r["tuned"]
                acc[1] += r["dmoe"]
            if "tuned" in r and "dattn" in r:
                attn_cmp[_attn_key(data)] = (r["tuned"], r["dattn"])
            lines.append(f"e2e B{B} ctx{ctx} {layer[0]} L{L} [{tuned['moe'][0]} {tuned['attn']}]: "
                         + " ".join(f"{k}={v:.0f}" for k, v in r.items())
                         + (f" x{r['base'] / r['tuned']:.3f}" if "base" in r and "tuned" in r else ""))
            del data
            torch.cuda.empty_cache()
    finally:
        state["router_bias"] = real_bias
        state.pop("_boost", None)
    for tb, (t_tuned, t_def) in moe_sum.items():
        if t_tuned > 0.99 * t_def:
            lines.append(f"e2e: revert moe T{tb} ({t_tuned:.0f} vs default {t_def:.0f})")
            state["tuned"].pop(("moe", tb), None)
    for key, (t_tuned, t_def) in attn_cmp.items():
        if t_tuned > t_def:
            lines.append(f"e2e: revert attn {key}")
            state["tuned"].pop(("attn",) + key, None)
    # nothing non-default ships without a passing judge-like replay check
    for key in [k for k in state["tuned"] if k[0] == "moe"]:
        if state["tuned"][key] != _default_moe(key[1]) and (key[1], state["tuned"][key]) not in validated_moe:
            lines.append(f"e2e: unvalidated moe T{key[1]} -> default")
            state["tuned"].pop(key)
    for key in [k for k in state["tuned"] if k[0] == "attn"]:
        if state["tuned"][key] != _default_attn() and key[1:] not in validated_attn:
            lines.append(f"e2e: unvalidated attn {key[1:]} -> default")
            state["tuned"].pop(key)


LAB_DG_T = 16384
LAB_DG_MAX_ELAPSED = 165.0  # run the DeepGEMM lab only if prepare's sweep left room (each JIT build ~20-40 s)


def _lab_deepgemm(state, lines, t0):
    """H200 lab (check runs only): DeepGEMM's grouped contiguous bf16 GEMM on our dequant scratch at the T=16384
    judge-like layout (rows grouped per expert, 128-row padded blocks, padding rows -1), vs the torch reference on
    sampled rows; graph-replay times. Decides whether the deq path's GEMMs should move to DeepGEMM."""
    import deep_gemm as dg  # noqa: PLC0415
    dev = state["qkv_gate"].device
    tag = "LAB dg"
    align = int(dg.get_mk_alignment_for_contiguous_layout())
    if align != 128:
        lines.append(f"{tag} align={align} (not 128: skipped)")
        return
    made = "scratch13" not in state
    if made:
        state["scratch13"] = torch.empty((N_LOCAL, 2 * D_EXPERT, D_EXPERT), dtype=torch.bfloat16, device=dev)
        state["scratch2"] = torch.empty((N_LOCAL, D_EXPERT, D_EXPERT), dtype=torch.bfloat16, device=dev)
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    try:
        gen = torch.Generator(device=dev).manual_seed(31)
        T = LAB_DG_T
        n_routes = T * TOPK
        x = torch.randn((T, D_EXPERT), generator=gen, device=dev).to(torch.bfloat16)
        ids, w, lid, logits, zb, ls = _synth_routing(T, state, gen, dev)
        sorted_ids, bexp, total, posmap, mb, counts = _align(lid, T, 128, state)
        _dequant(state["w13r"], state["w13s"], state["scratch13"], state.get("deq_cfg", DEQ_DEFAULT), counts)
        _dequant(state["w2r"], state["w2s"], state["scratch2"], state.get("deq_cfg", DEQ_DEFAULT), counts)
        torch.cuda.synchronize()
        M = mb * 128
        nt = int(total)
        rows = torch.arange(M, device=dev)
        sid = sorted_ids.long()
        valid = (rows < nt) & (sid >= 0) & (sid < n_routes)
        layout = torch.where(rows < nt, bexp.long().repeat_interleave(128)[:M], -1).to(torch.int32).contiguous()
        a = torch.zeros((M, D_EXPERT), dtype=torch.bfloat16, device=dev)
        a[valid] = x[(sid[valid] // TOPK)]
        d1 = torch.empty((M, 2 * D_EXPERT), dtype=torch.bfloat16, device=dev)
        d2 = torch.empty((M, D_EXPERT), dtype=torch.bfloat16, device=dev)
        tc = time.time()
        dg.m_grouped_bf16_gemm_nt_contiguous(a, state["scratch13"], d1, layout)
        torch.cuda.synchronize()
        c1 = time.time() - tc
        a2 = (d1[:, :D_EXPERT] * 0.05).contiguous()
        tc = time.time()
        dg.m_grouped_bf16_gemm_nt_contiguous(a2, state["scratch2"], d2, layout)
        torch.cuda.synchronize()
        c2 = time.time() - tc
        vr = valid.nonzero().squeeze(1)
        pick = vr[torch.randperm(vr.numel(), generator=gen, device=dev)[:64]]
        e = layout[pick].long()
        ref1 = torch.empty((pick.numel(), 2 * D_EXPERT), device=dev)
        ref2 = torch.empty((pick.numel(), D_EXPERT), device=dev)
        for g in torch.unique(e).tolist():
            sel = (e == g).nonzero().squeeze(1)
            ref1[sel] = a[pick[sel]].float() @ state["scratch13"][g].float().T
            ref2[sel] = a2[pick[sel]].float() @ state["scratch2"][g].float().T
        err1, err2 = _rel(d1[pick], ref1), _rel(d2[pick], ref2)
        del ref1, ref2
        t1 = _graph_time(lambda: dg.m_grouped_bf16_gemm_nt_contiguous(a, state["scratch13"], d1, layout), flush)
        t2 = _graph_time(lambda: dg.m_grouped_bf16_gemm_nt_contiguous(a2, state["scratch2"], d2, layout), flush)
        fl1 = 2.0 * nt * 2 * D_EXPERT * D_EXPERT
        lines.append(f"{tag} T{T} total={nt} M={M} g1={t1:.0f}us ({fl1 / t1 / 1e6:.0f}TF) err={err1:.1e} build={c1:.0f}s"
                     f" | g2={t2:.0f}us ({fl1 / 2 / t2 / 1e6:.0f}TF) err={err2:.1e} build={c2:.0f}s")
        del a, a2, d1, d2, x
    finally:
        del flush
        if made:
            state.pop("scratch13", None)
            state.pop("scratch2", None)
        state["cnt"].zero_()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _tune(state):
    t0 = time.time()
    dev = state["qkv_gate"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    lines, bad = [], []
    lines.append(f"[env] torch {torch.__version__} triton {triton.__version__} {torch.cuda.get_device_name()} "
                 f"have={sorted(_HAVE)} grouped_mm={hasattr(torch, '_grouped_mm')}")
    try:
        _diag_counts(state, lines, bad)
    except Exception as e:  # noqa: BLE001
        bad.append(f"ERR diag {type(e).__name__}: {str(e)[:100]}")
    state["cnt"].zero_()
    torch.cuda.synchronize()
    for name, fn in (("moe", lambda: _tune_moe(state, flush, lines, bad, t0, TUNE_BUDGET_S * 0.58)),
                     ("attn", lambda: _tune_attn(state, flush, lines, bad, t0, TUNE_BUDGET_S * 0.72)),
                     ("misc", lambda: _tune_misc(state, flush, lines, bad, t0)),
                     ("e2e", lambda: _tune_e2e(state, flush, lines, bad, t0, max(TUNE_BUDGET_S, time.time() - t0 + 40)))):
        t1 = time.time()
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            bad.append(f"ERR phase {name} {type(e).__name__}: {str(e)[:120]}")
        lines.append(f"[{name} {time.time() - t1:.0f}s]")
        state["cnt"].zero_()
    del flush
    torch.cuda.empty_cache()
    if time.time() - t0 < LAB_DG_MAX_ELAPSED:
        try:
            _lab_deepgemm(state, lines, t0)
        except Exception as e:  # noqa: BLE001
            lines.append(f"LAB dg ERR {type(e).__name__}: {str(e)[:160]}")
        torch.cuda.synchronize()
    print(f"[tune] {time.time() - t0:.1f}s", flush=True)
    print("\n".join(lines), flush=True)
    print(f"[tune] {len(bad)} rejected: " + " | ".join(bad[:12]), flush=True)


# ------------------------------------------------------------------ API

TUNED: dict = {}


def _validate_frozen(state):
    """Frozen tables only (no timing): each non-default MoE choice is graph-captured and replayed on fresh synthetic
    routings (skewed like real prefill, moving local_start) and must match the torch reference with exact route
    counts; any failure falls back to the default (SGLang Marlin) for that bucket."""
    dev = state["qkv_gate"].device
    gen = torch.Generator(device=dev).manual_seed(17)
    for key in sorted([k for k in state["tuned"] if k[0] == "moe"], key=str):
        choice = state["tuned"][key]
        if choice == _default_moe(key[1]):
            continue
        try:
            res = _moe_replay_check(state, choice, key[1], dev, gen)
            ok = all(e_ < 2e-2 and c_ for _, e_, c_, _ in res)
            msg = " ".join(f"{e_:.1e}{'' if c_ else '!cnt'}" for _, e_, c_, _ in res)
        except Exception as e:  # noqa: BLE001
            ok, msg = False, f"{type(e).__name__}: {str(e)[:80]}"
        print(f"[validate] moe T{key[1]} {_fmt_choice(choice)}: {msg} -> {'ok' if ok else 'FALLBACK'}", flush=True)
        if not ok:
            state["tuned"].pop(key)
        torch.cuda.empty_cache()
    state["cnt"].zero_()
    torch.cuda.synchronize()


def prepare(weights):
    dev = weights["qkv_gate"].device
    state: dict[str, Any] = {}
    for name in ("qkv_gate", "o", "pooler", "unpooler"):
        state[name] = weights[name].contiguous()
    router = weights["router"].float().contiguous()
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state["router"] = router
    state["router_hi_t"] = hi.t().contiguous()
    state["router_lo_t"] = lo.t().contiguous()
    state["router_cat_t"] = torch.cat((hi, lo), 0).t().contiguous()  # [8192, 512]
    state["router_bias"] = weights["router_bias"].float().contiguous()
    state["inv_freq"] = (1.0 / (500000.0 ** (torch.arange(0, HD, 2, device=dev).float() / HD))).contiguous()

    def coeffs(g):
        w = g.float() / 0.3
        beta = torch.sigmoid(w)
        return torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3)).contiguous(), beta.contiguous()

    state["alpha1"], state["beta1"] = coeffs(weights["attn_residual_gate"])
    state["alpha2"], state["beta2"] = coeffs(weights["ffn_residual_gate"])
    state["pre_ffn_w"] = (1.0 + weights["pre_ffn_norm"].float()).contiguous()
    state["post_ffn_w"] = (1.0 + weights["post_ffn_norm"].float()).contiguous()
    state["next_pre_w"] = (1.0 + weights["next_pre_attn_norm"].float()).contiguous()
    state["pre_expert_w"] = (1.0 + weights["pre_expert_norm"].float()).contiguous()
    state["post_expert_w"] = (1.0 + weights["post_expert_norm"].float()).contiguous()
    state["post_expert_w_bf16"] = state["post_expert_w"].to(torch.bfloat16)
    # experts: NVFP4 exactly as given (decoded in-kernel)
    state["w13r"] = weights["w13"].contiguous().clone()
    state["w2r"] = weights["w2"].contiguous().clone()
    state["w13s"] = weights["w13_sf"].contiguous().clone()
    state["w2s"] = weights["w2_sf"].contiguous().clone()
    state["gs13"] = (weights["w13_gs"].float() * GS_SHIFT).contiguous()
    state["gs2"] = (weights["w2_gs"].float() * GS_SHIFT).contiguous()
    state["cnt"] = torch.zeros(2 * N_LOCAL, dtype=torch.int32, device=dev)
    state["cur"] = torch.zeros(N_LOCAL, dtype=torch.int32, device=dev)
    state["ends_buf"] = torch.zeros(N_LOCAL, dtype=torch.int32, device=dev)
    state["side_stream"] = torch.cuda.Stream(dev)
    if _HAVE.get("marlin"):
        try:
            state["bank"] = _marlin_bank(weights)
        except Exception as e:  # noqa: BLE001
            print(f"[prepare] marlin bank failed: {type(e).__name__}: {e}", flush=True)
            _HAVE.pop("marlin", None)
    state["tuned"] = dict(TUNED)
    state["deq_cfg"] = state["tuned"].get(("deq_cfg",), DEQ_DEFAULT)
    if not TUNE and any(k[0] == "moe" and v[0] in ("deq", "gmm", "dg") for k, v in state["tuned"].items()):
        state["scratch13"] = torch.empty((N_LOCAL, 2 * D_EXPERT, D_EXPERT), dtype=torch.bfloat16, device=dev)
        state["scratch2"] = torch.empty((N_LOCAL, D_EXPERT, D_EXPERT), dtype=torch.bfloat16, device=dev)
    torch.cuda.synchronize()
    if TUNE:
        _tune(state)
    else:
        _validate_frozen(state)
    print("[plan] " + "; ".join(f"{k}:{v}" for k, v in sorted(state["tuned"].items(), key=str)), flush=True)
    if not TUNE:  # compile every kernel variant the scored shapes use (the sweep's e2e phase does it when tuning)
        gen = torch.Generator(device=dev).manual_seed(11)
        for (B, ctx, layer, L) in ATTN_CASES:
            data = _synth_case(B, min(ctx, 4096), layer, L, 1, dev, gen)
            _layer(data, state, _plan_for(data, state))
            del data
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    state["cnt"].zero_()
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    return _layer(data, state, _plan_for(data, state))
