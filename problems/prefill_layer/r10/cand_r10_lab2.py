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

FROZEN (TUNE=False), round 4 = cand_f1_nw (scored 1.228x) plus:
  * MoE at T=16384 ("qk"): dequant scratch of the touched experts (natural [gate; up] rows, exact e2m1 * sf * 2^-8 in
    BF16, as f1) + quack's SM90 CuTe-DSL varlen grouped GEMMs (quack 0.6.5 ships in the judge image): GEMM1 gathers
    each route's token (A_idx) per expert segment (cu_seqlens_m, no padding rows) with a custom epilogue
    swiglu(acc * gs13[e]) (FP32; the expert's global scale per row via a varlen colvec), GEMM2 plain; the expert's gs2
    is applied in the post-expert-norm weighted sum. Explicit GemmConfigs (no autotuning: quack's autotuner compiles
    in a process pool). Judge-like routing, MoE alone on the H200: 4291 us vs 4592 (f1 Triton GEMMs).
  * MoE at T=3012 ("hy", 128): judge-like routing puts most routes on a few experts and a handful on many others
    (e.g. [1819, 922, 762, 430, 293, 204, 72, 44, 36, 16, 15, 11, 8, 6, 2, 1]). Experts with more than 128 routes this
    call take the dequant + quack path; the others go through SGLang Marlin straight from NVFP4 (no 100 MB dequant
    per expert for a few tokens); one weighted sum combines both. The split is device-side (graph safe).
    H200, MoE alone: 1371 us vs 1642 (f1) and 2021 (Marlin).
  * T <= 8: the unpooler output is this GPU's 1/8 slice only, rest zero (as the reference; f1 failed q_len 1..8).
  * A failing qk / hy choice falls back to the f1 Triton grouped GEMMs (FALLBACK), then to Marlin.
Round 6: the muse_moe_w4a16 track's fused route-in-CTA NVFP4 kernels (cand_r14_fm.py, CUDA source verbatim + one more
  K2 instantiation) for the cold experts ('hf', every T bucket): experts with more than 128 routes this call go through
  dequant + quack as in 'hy'; the others through K1 (routing in every CTA + W13 GEMM on mma.sync with in-register e2m1
  decode + SwiGLU) and K2 (W2 GEMM -> FP32 per route) instead of SGLang Marlin / the dequant scratch; one post-expert-norm
  weighted sum. Below 513 tokens every route goes through K1/K2/K3 with the MoE track's per-batch-size configs. Above 4096
  tokens the tokens with a cold route are compacted (graph-safe, fixed 32 * 128 rows) before K1/K2. T=753 bucket: the cold
  K1/K2 run on a second stream beside the hot dequant + quack path. Lossless repack of the same NVFP4 bytes. H200
  (checks 662f60206fcf4003 / 03f0b3e2f1bc4c0d, judge-like routing, MoE alone): T=753 580-710 us vs Marlin 716-789,
  T=3012 1332-1494 vs hy 1474-1690; frozen T=753/3012 table (cand_r6_f1.py, 91172fa75fba410b): 1.351x.
Kept from f1: SGLang Marlin at T=753 where the table has no entry, contiguous-KV FA3 on full layers with context, single-GEMM BF16 hi|lo router,
BF16 norm weights as given (1 + w formed in FP32 in-kernel). prepare() does no timing: it graph-replays every
non-default MoE choice on fresh synthetic inputs against the torch reference and the default (SGLang Marlin) plan.
Round 8 (checks bcf16d5bb20b4c61 / 050c7286eda44fdc / 18530b0121cd449c / a6f249477a20417f: LABs on the H200 with
  judge-like hot-expert routes; in-layer paired A/B): (1) the hot experts' dequant runs as a persistent kernel (16 rows x
  512 K, 4 warps, 16 programs per SM) over the row/K tiles of the experts with routes only (the grid kernel launched
  ~200k CTAs, ~90% early exits): 135 -> 108 us at T=753, 275 -> 243 at 3012, 316 -> 278 at 16K, bit-exact; (2) quack
  GEMM1 on a pre-gathered A (one Triton copy of the hot routes' token rows into their expert segments, so GEMM1 loads A
  by TMA instead of quack's cp.async gather warps) at T=753 (175 -> 152 us incl. the copy; in-layer -2.6%) and at 3012
  with the dynamic persistent scheduler + 128x192 cluster-2 pingpong tiles that quack only allows without its gather
  (561 -> 515 us; in-layer -2%); (3) quack GEMM2 tiles: 128x192 cluster 2 at T=753 (94.7 -> 74.2 us: 176 tiles were
  1.33 waves), 128x208 cluster-2 pingpong dynamic at 3012 (264 -> 254); (4) T=3012 bucket: cold K1/K2 on the second
  stream beside the hot path (as at 753; in-layer -1%); (5) T=16384 bucket: pre-expert rownorm 4 warps (79 -> 72 us),
  q/k post 2 warps (38 -> 34).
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

_HAVE = {}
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


TUNE = False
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
SWEEP_SKEW = 2.5   # synthetic routing skew for the sweep: judge-like (top expert ~95% of tokens, ~7-11 experts touched)
ROUTES_PER_TOKEN = 1.8  # the busiest GPU's local routes per token on the scored loads (synthetic tuning)
NUM_SMS = 132
_NSM = {}
_PREP_T0 = [0.0]  # prepare() start (wall clock), for the LAB's time guard


def _num_sms(dev):
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    if i not in _NSM:
        _NSM[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return _NSM[i]
SLICED_MAX_TOKENS = 8  # reference: up to 8 tokens the unpooler output is this GPU's slice only (the all-gather)
UNPOOL_SLICE = HIDDEN // 8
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
    """cfg = (BM, BN, BK, swap, warps, stages, asm[, group_m]); nprog = 0: one tile per program."""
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
    hist = tl.histogram(tl.where(islocal, loc, NL).reshape(BT * TOPK_), NL * 2)
    eh = tl.arange(0, NL * 2)
    tl.atomic_add(cnt_ptr + eh, hist, mask=(eh < NL) & (hist > 0), sem="relaxed")


# ------------------------------------------------------------------ post-expert norm weighted sum

@triton.jit
def _wsum_kernel(y_ptr, w_ptr, lid_ptr, posmap_ptr, gs_ptr, nw_ptr, out_ptr, eps, H: tl.constexpr, TOPK_: tl.constexpr,
                 POSMAP: tl.constexpr, GS: tl.constexpr):
    """Per token: sum over its local routes of topk_w * rmsnorm(y * (1 + w_post_expert)); y rows by route id,
    or (POSMAP) by sorted position; GS: y still needs its expert's global scale."""
    tok = tl.program_id(0)
    offs = tl.arange(0, H)
    nw = 1.0 + tl.load(nw_ptr + offs).to(tl.float32)  # BF16 weight as given; 1 + w in FP32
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
def _boundary_kernel(br_ptr, s_ptr, out_ptr, sout_ptr, alpha_ptr, beta_ptr, postw_ptr, prew_ptr, eps_post, eps_pre,
                     H: tl.constexpr, POSTW: tl.constexpr):
    """s' = alpha * s + beta * rmsnorm(branch [* post_w]); out = bf16(rmsnorm(s') * pre_w)."""
    t = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, H)
    b = tl.load(br_ptr + t * H + offs).to(tl.float32)
    if POSTW:
        b = b * (1.0 + tl.load(postw_ptr + offs).to(tl.float32))  # BF16 weight as given; 1 + w in FP32
    nb = b * tl.rsqrt(tl.sum(b * b, 0) / H + eps_post)
    sn = tl.load(alpha_ptr + offs) * tl.load(s_ptr + t * H + offs) + tl.load(beta_ptr + offs) * nb
    tl.store(sout_ptr + t * H + offs, sn)
    r = tl.rsqrt(tl.sum(sn * sn, 0) / H + eps_pre)
    tl.store(out_ptr + t * H + offs, (sn * r * (1.0 + tl.load(prew_ptr + offs).to(tl.float32))).to(tl.bfloat16))


@triton.jit
def _rownorm_kernel(x_ptr, w_ptr, out_ptr, eps, H: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, H)
    x = tl.load(x_ptr + t * H + offs).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, 0) / H + eps)
    tl.store(out_ptr + t * H + offs, (x * r * (1.0 + tl.load(w_ptr + offs).to(tl.float32))).to(tl.bfloat16))


@triton.jit
def _kv_gather_kernel(kc_ptr, vc_ptr, pt_ptr, len_ptr, ko_ptr, vo_ptr, S, max_pages, PAGE: tl.constexpr,
                      BLK: tl.constexpr, W: tl.constexpr):
    """Contiguous [B, S, W bytes] copies of each request's first cache_seqlens[b] cache rows."""
    b = tl.program_id(0)
    j = tl.program_id(1) * BLK + tl.arange(0, BLK)
    m = j < tl.load(len_ptr + b)
    inb = j < S  # rows past cache_seqlens[b] are zero-filled: FA3 reads whole KV tiles and 0 * NaN = NaN
    page = tl.load(pt_ptr + b * max_pages + j // PAGE, mask=m, other=0)
    phys = page.to(tl.int64) * PAGE + (j % PAGE)
    c = tl.arange(0, W)[None, :]
    dst = (b * S + j).to(tl.int64)[:, None] * W + c
    tl.store(ko_ptr + dst, tl.load(kc_ptr + phys[:, None] * W + c, mask=m[:, None], other=0), mask=inb[:, None])
    tl.store(vo_ptr + dst, tl.load(vc_ptr + phys[:, None] * W + c, mask=m[:, None], other=0), mask=inb[:, None])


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


def _moe_marlin(x, topk_w, lid, state):
    """MuseSpark1xFp4Experts._marlin_expert_outputs + its post-expert-norm finalize (baseline.py)."""
    bank = state["bank"]
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    local_ids = lid.view(num_tokens, TOPK)
    for block_size_m in (8, 16, 32, 48, 64):
        if num_tokens * TOPK / N_LOCAL / block_size_m < 0.9:
            break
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
    _scatter_kernel[(triton.cdiv(n_routes, 1024),)](lid, state["cur"], base, sorted_ids, posmap, n_routes,
                                                    max_blocks * bm, E=N_LOCAL, BLOCK=1024, num_warps=4)
    return sorted_ids, bexp, total, posmap, max_blocks, base[N_LOCAL:]


def _moe_ours(x, topk_w, lid, state, choice, predeq=False):
    """choice: ("tri", cfg1, cfg2, nprog1, nprog2) fused NVFP4 | ("deq", cfg1, cfg2, nprog1, nprog2) dequant
    scratch + bf16 grouped GEMM | ("gmm", bm) dequant scratch + torch._grouped_mm."""
    if choice[0] == "qk":
        return _moe_quack(x, topk_w, lid, state, choice, predeq)
    if choice[0] == "hy":
        return _moe_hybrid(x, topk_w, lid, state, choice)
    if choice[0] == "fu":
        return _moe_fused(x, topk_w, lid, state, choice)
    if choice[0] == "hf":
        return _moe_hybrid_fx(x, topk_w, lid, state, choice)
    T = x.shape[0]
    n_routes = T * TOPK
    kind = choice[0]
    bm = choice[1][0] if kind != "gmm" else choice[1]
    sorted_ids, bexp, total, posmap, max_blocks, counts = _align(lid, T, bm, state)
    dev = x.device
    out = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
    if kind in ("tri", "deq"):
        cfg1, cfg2, np1, np2 = choice[1:5]
        if kind == "tri":
            w13, s13, w2, s2, wb = state["w13r"], state["w13s"], state["w2r"], state["w2s"], False
        else:
            w13, w2 = state["scratch13"], state["scratch2"]
            if not predeq:  # (predeq: the layer already dequantized this call's touched experts on the side stream)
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
    # gmm: dequant scratch + torch._grouped_mm on gathered rows
    w13, w2 = state["scratch13"], state["scratch2"]
    dc = state.get("deq_cfg", DEQ_DEFAULT)
    _dequant(state["w13r"], state["w13s"], w13, dc, counts)
    _dequant(state["w2r"], state["w2s"], w2, dc, counts)
    # rows past the padded total are uninitialized: clamp both ways (their outputs are never read)
    rows = (sorted_ids // TOPK).clamp(0, T - 1).long()
    a = x.index_select(0, rows)
    ends = state["ends_buf"]
    _ends_kernel[(1,)](bexp, total, ends, max_blocks, BM=bm, E=N_LOCAL, num_warps=4)
    h = torch._grouped_mm(a, w13.view(N_LOCAL, HIDDEN, D_EXPERT // 1).transpose(1, 2), offs=ends)
    inter = torch.empty((max_blocks * bm, D_EXPERT), dtype=torch.bfloat16, device=dev)
    _silu_rows_kernel[(max_blocks * bm, D_EXPERT // 1024)](h, inter, bexp, state["gs13"], total, NI=D_EXPERT, BM=bm,
                                                           BLK=1024, num_warps=4)
    y = torch._grouped_mm(inter, w2.view(N_LOCAL, D_EXPERT, D_EXPERT).transpose(1, 2), offs=ends)
    _wsum_kernel[(T,)](y, topk_w, lid, posmap, state["gs2"], state["post_expert_w"], out, POST_NORM_EPS,
                       H=D_EXPERT, TOPK_=TOPK, POSMAP=True, GS=True, num_warps=8)
    return out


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


@triton.jit
def _dequant_p_kernel(w_ptr, sf_ptr, out_ptr, cnt_ptr, K, RPE, NPROG, BR: tl.constexpr, BK: tl.constexpr,
                      ASM: tl.constexpr, E: tl.constexpr):
    """Persistent _dequant_kernel over the experts with cnt[e] > 0 only: work item = (j-th such expert, row tile,
    K tile), K fastest; NPROG programs stride over the items. Same decode and stores as _dequant_kernel (bit-exact)."""
    pid = tl.program_id(0)
    ee = tl.arange(0, E)
    hot = tl.load(cnt_ptr + ee) > 0
    hi = hot.to(tl.int32)
    rank = tl.cumsum(hi, 0) - 1
    nhot = tl.sum(hi, 0)
    KT = K // BK
    per_e = (RPE // BR) * KT
    total = nhot * per_e
    for it in range(pid, total, NPROG):
        j = it // per_e
        rem = it - j * per_e
        e = tl.sum(tl.where(hot & (rank == j), ee, 0), 0)
        r0 = e * RPE + (rem // KT) * BR
        k0 = (rem % KT) * BK
        rows = (r0 + tl.arange(0, BR)).to(tl.int64)
        w = _load_w(w_ptr, sf_ptr, rows, k0, K // 2, K // 16, BK, ASM)
        tl.store(out_ptr + rows[:, None] * K + (k0 + tl.arange(0, BK))[None, :], w)


def _kwarps(state, T, name, default):
    """num_warps of a small row kernel for this call's T bucket (TUNED[("nw", bucket)][name], else the default)."""
    return state["tuned"].get(("nw", _t_bucket(T)), {}).get(name, default)


def _deq_cfg_for(state, T):
    """dequant cfg of this call: a LAB override, else the bucket's TUNED entry, else the global one."""
    f = state.get("deq_force")
    if f is not None:
        return f
    return state["tuned"].get(("deq_cfg", _t_bucket(T)), state.get("deq_cfg", DEQ_DEFAULT))


def _dequant(wr, ws, out, cfg=DEQ_DEFAULT, counts=None):
    """counts: [E] int32 routes per expert of this call (device); experts without routes are skipped.
    cfg (rows, K, warps) = grid kernel; (rows, K, warps, P) = persistent kernel, P programs per SM (needs counts)."""
    if len(cfg) == 4 and counts is not None:
        br, bk, nw, pp = cfg
        rows = wr.shape[0] * wr.shape[1]
        k = wr.shape[2] * 2
        nprog = pp * _num_sms(wr.device)
        _dequant_p_kernel[(nprog,)](wr.view(rows, k // 2), ws.view(rows, k // 16), out.view(rows, k), counts, k,
                                    wr.shape[1], nprog, BR=br, BK=bk, ASM=True, E=wr.shape[0], num_warps=nw)
        return
    br, bk, nw = cfg[:3]
    rows = wr.shape[0] * wr.shape[1]
    k = wr.shape[2] * 2
    _dequant_kernel[(rows // br, k // bk)](wr.view(rows, k // 2), ws.view(rows, k // 16), out.view(rows, k),
                                           counts if counts is not None else wr, k, wr.shape[1],
                                           BR=br, BK=bk, ASM=True, SKIP=counts is not None, num_warps=nw)


# ------------------------------------------------------------------ MoE via quack (SM90 CuTe-DSL varlen grouped GEMMs)
# quack 0.6.5 ships in the judge image. Its BF16 GEMM takes varlen_m (cu_seqlens_m) + a gathered A (A_idx) with a
# per-expert B: a grouped GEMM over the dequant scratch with no per-expert padding. GEMM1 runs a custom epilogue:
# swiglu(acc * gs13[e]) (the expert's global scale per row via a varlen colvec, applied in FP32 before the
# activation, exactly like our Triton epilogue); GEMM2 is plain, its expert scale goes in the weighted sum (GS=True).
# Explicit configs only (tuned=False): quack's autotuner compiles in a process pool, which a submission must not use.
_Q = {}
try:
    from quack.activation import swiglu as _q_swiglu
    from quack.epilogue.frontend import gemm_epilogue as _q_gemm_epilogue
    from quack.epilogue.math import unpack as _q_unpack
    from quack.epilogue.ops import ColVecLoad as _QColVecLoad
    from quack.gemm_config import GemmConfig as _QGemmConfig
    from quack.gemm_interface import gemm_tuned as _q_gemm_tuned

    @_q_gemm_epilogue(outputs=("postact",), mode="acc_pair", ops={"v": _QColVecLoad("v")})
    def _q_g1_epi(acc, v):
        g, u = _q_unpack(acc * v)
        return {"postact": _q_swiglu(g, u)}

    _HAVE["quack"] = True
except Exception as _e:  # noqa: BLE001
    _Q["import_error"] = f"{type(_e).__name__}: {str(_e)[:200]}"


@triton.jit
def _qalign_kernel(cnt_ptr, cu_ptr, cur_ptr, n_routes, E: tl.constexpr):
    """cu_seqlens [E + 1] of the unpadded expert-sorted route rows; resets the scatter cursors (never writes cnt)."""
    ee = tl.arange(0, E)
    c = tl.minimum(tl.maximum(tl.load(cnt_ptr + ee), 0), n_routes)
    end = tl.cumsum(c, 0)
    tl.store(cu_ptr + 1 + ee, end)
    tl.store(cu_ptr + ee, tl.zeros((E,), dtype=tl.int32), mask=ee == 0)
    tl.store(cur_ptr + ee, tl.zeros((E,), dtype=tl.int32))


@triton.jit
def _qscatter_kernel(lid_ptr, cur_ptr, cu_ptr, gs_ptr, idx_ptr, v_ptr, posmap_ptr, n_routes, E: tl.constexpr,
                     TOPK_: tl.constexpr, BLOCK: tl.constexpr):
    """Each local route takes a row in its expert's segment: A_idx = its token, v = its expert's GEMM1 scale,
    posmap[route] = its row (-1 off this GPU). Stores bounds-masked by the segment."""
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = r < n_routes
    e = tl.load(lid_ptr + r, mask=m, other=-1)
    live = m & (e >= 0) & (e < E)
    es = tl.where(live, e, 0)
    old = tl.atomic_add(cur_ptr + es, tl.where(live, 1, 0), mask=live, sem="relaxed")
    s0 = tl.load(cu_ptr + es, mask=live, other=0)
    s1 = tl.load(cu_ptr + es + 1, mask=live, other=0)
    pos = s0 + old
    ok = live & (pos < s1)
    tl.store(idx_ptr + pos, r // TOPK_, mask=ok)
    tl.store(v_ptr + pos, tl.load(gs_ptr + es, mask=live, other=0.0), mask=ok)
    tl.store(posmap_ptr + r, tl.where(ok, pos, -1), mask=m)


@triton.jit
def _qgather_kernel(x_ptr, idx_ptr, cu_ptr, out_ptr, E: tl.constexpr, K: tl.constexpr, BR: tl.constexpr):
    """out[r] = x[idx[r]] for the rows r < cu[E] (the routes of the call's segments); other rows untouched."""
    r0 = tl.program_id(0) * BR
    total = tl.load(cu_ptr + E)
    if r0 < total:
        rows = r0 + tl.arange(0, BR)
        m = rows < total
        src = tl.load(idx_ptr + rows, mask=m, other=0).to(tl.int64)
        c = tl.arange(0, K)
        v = tl.load(x_ptr + src[:, None] * K + c[None, :], mask=m[:, None], other=0.0)
        tl.store(out_ptr + rows.to(tl.int64)[:, None] * K + c[None, :], v, mask=m[:, None])


def _qcfg(c):
    """(tile_m, tile_n, cluster_m, pingpong[, pre-gather (GEMM1 only)[, dynamic persistent[, max swizzle]]]) ->
    GemmConfig (SM90; static persistent unless c[5]; dynamic needs a plain A, i.e. no quack gather)."""
    return _QGemmConfig(tile_m=c[0], tile_n=c[1], cluster_m=c[2], cluster_n=1, pingpong=bool(c[3]),
                        is_dynamic_persistent=bool(c[5]) if len(c) > 5 else False,
                        max_swizzle_size=c[6] if len(c) > 6 else 8, device_capacity=9)


def _quack_y(x, lid, cnt, state, choice, predeq=False):
    """Dequant scratch (experts with cnt > 0) + quack varlen GEMM1 (gathered tokens, swiglu(acc * gs13) epilogue)
    + quack varlen GEMM2 for the routes with lid >= 0 (cnt must be their per-expert counts).
    -> (y [T * TOPK, H] rows in expert-sorted order, expert global scale gs2 NOT applied; posmap route -> row or -1)"""
    T = x.shape[0]
    n_routes = T * TOPK
    dev = x.device
    cu = torch.empty(N_LOCAL + 1, dtype=torch.int32, device=dev)
    idx = torch.zeros(n_routes, dtype=torch.int32, device=dev)  # rows past the routes gather token 0 (never computed)
    vrow = torch.empty(n_routes, dtype=torch.float32, device=dev)
    posmap = torch.empty(n_routes, dtype=torch.int32, device=dev)
    _qalign_kernel[(1,)](cnt, cu, state["cur"], n_routes, E=N_LOCAL, num_warps=1)
    _qscatter_kernel[(triton.cdiv(n_routes, 1024),)](lid, state["cur"], cu, state["gs13"], idx, vrow, posmap,
                                                     n_routes, E=N_LOCAL, TOPK_=TOPK, BLOCK=1024, num_warps=4)
    if not predeq:
        dc = _deq_cfg_for(state, T)
        _dequant(state["w13r"], state["w13s"], state["scratch13"], dc, cnt)
        _dequant(state["w2r"], state["w2s"], state["scratch2"], dc, cnt)
    post = torch.empty((n_routes, D_EXPERT), dtype=torch.bfloat16, device=dev)
    # B's N = [gate rows; up rows] (the scratch's natural order): concat_layout pairs gate i with up i
    if len(choice[1]) > 4 and choice[1][4]:  # pre-gathered A (rows past cu[E] are never read by GEMM1)
        xs = torch.empty((n_routes, D_EXPERT), dtype=torch.bfloat16, device=dev)
        _qgather_kernel[(triton.cdiv(n_routes, 4),)](x, idx, cu, xs, E=N_LOCAL, K=D_EXPERT, BR=4, num_warps=4)
        _q_g1_epi(xs, state["q_b13"], None, out={"postact": post}, store_d=False, tuned=False,
                  config=_qcfg(choice[1]), cu_seqlens_m=cu, concat_layout=("B",), v=vrow)
    else:
        _q_g1_epi(x, state["q_b13"], None, out={"postact": post}, store_d=False, tuned=False, config=_qcfg(choice[1]),
                  cu_seqlens_m=cu, A_idx=idx, concat_layout=("B",), v=vrow)
    y = torch.empty((n_routes, D_EXPERT), dtype=torch.bfloat16, device=dev)
    _q_gemm_tuned.fn(post, state["q_b2"], y, cu_seqlens_m=cu, config=_qcfg(choice[2]))
    return y, posmap


def _moe_quack(x, topk_w, lid, state, choice, predeq=False):
    """choice = ("qk", cfg1, cfg2): _quack_y on all local routes + our post-expert-norm weighted sum (gs2 there)."""
    T = x.shape[0]
    y, posmap = _quack_y(x, lid, state["cnt"], state, choice, predeq)
    out = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=x.device)
    _wsum_kernel[(T,)](y, topk_w, lid, posmap, state["gs2"], state["post_expert_w"], out, POST_NORM_EPS,
                       H=D_EXPERT, TOPK_=TOPK, POSMAP=True, GS=True, num_warps=8)
    return out


# ------------------------------------------------------------------ MoE hybrid (T=753): hot experts via quack, cold via Marlin
# One expert usually holds ~40% of a 753-token batch's local routes. SGLang's Marlin re-reads and re-decodes that expert's
# weights for every 64-token block; the dequant-scratch + quack grouped GEMM path pays one dequant per expert and runs
# the hot expert's tokens on wgmma. Choice ("hy", thr, cfg1, cfg2): experts with more than thr routes this call go
# through _quack_y, the rest through Marlin; one weighted sum combines both (device-side split, graph safe).

@triton.jit
def _hsplit_kernel(lid_ptr, cnt_ptr, lidc_ptr, lidh_ptr, n_routes, thr, BLOCK: tl.constexpr):
    """route r -> lid_cold[r] (its local expert if that expert has <= thr routes, else -1) and lid_hot[r]."""
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = r < n_routes
    e = tl.load(lid_ptr + r, mask=m, other=-1)
    loc = m & (e >= 0)
    c = tl.load(cnt_ptr + tl.where(loc, e, 0), mask=loc, other=0)
    hot = loc & (c > thr)
    tl.store(lidc_ptr + r, tl.where(loc & (c <= thr), e, -1), mask=m)
    tl.store(lidh_ptr + r, tl.where(hot, e, -1), mask=m)


@triton.jit
def _hcnt_kernel(cnt_ptr, cnth_ptr, thr, E: tl.constexpr):
    """per-expert route counts of the hot experts only (0 for the others); reads cnt, writes a separate buffer."""
    ee = tl.arange(0, E)
    c = tl.load(cnt_ptr + ee)
    tl.store(cnth_ptr + ee, tl.where(c > thr, c, 0))


@triton.jit
def _wsum_h_kernel(yq_ptr, ym_ptr, w_ptr, lid_ptr, posmap_ptr, lidc_ptr, gs_ptr, nw_ptr, out_ptr, eps,
                   H: tl.constexpr, TOPK_: tl.constexpr):
    """Per token: sum over its local routes of topk_w * rmsnorm(y * (1 + w_post_expert)); y from the quack rows
    (posmap >= 0, expert global scale still to apply) or from Marlin's per-route rows (cold experts, scaled)."""
    tok = tl.program_id(0)
    offs = tl.arange(0, H)
    nw = 1.0 + tl.load(nw_ptr + offs).to(tl.float32)  # BF16 weight as given; 1 + w in FP32
    acc = tl.zeros((H,), dtype=tl.float32)
    for k in tl.static_range(TOPK_):
        r = tok * TOPK_ + k
        e = tl.load(lid_ptr + r)
        pos = tl.load(posmap_ptr + r).to(tl.int64)
        ec = tl.load(lidc_ptr + r)
        if (e >= 0) & ((pos >= 0) | (ec >= 0)):
            if pos >= 0:
                x = tl.load(yq_ptr + pos * H + offs).to(tl.float32) * tl.load(gs_ptr + e)
            else:
                x = tl.load(ym_ptr + r.to(tl.int64) * H + offs).to(tl.float32)
            x = x * nw
            rs = tl.rsqrt(tl.sum(x * x, 0) / H + eps)
            acc += x * (rs * tl.load(w_ptr + r))
    tl.store(out_ptr + tok.to(tl.int64) * H + offs, acc.to(tl.bfloat16))


def _marlin_y(x, topk_w, lid, state):
    """_moe_marlin without its weighted sum: Marlin GEMM1 + SiLU*up + GEMM2 on the routes with lid >= 0 ->
    per-route rows [T * TOPK, H] (expert global scale applied; rows of routes with lid < 0 are not written)."""
    bank = state["bank"]
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    local_ids = lid.view(num_tokens, TOPK)
    for block_size_m in (8, 16, 32, 48, 64):
        if num_tokens * TOPK / N_LOCAL / block_size_m < 0.9:
            break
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
    return _marlin_gemm(cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
                        sorted_ids, block_experts, n_padded, topk_w, top_k=1,
                        size_m=num_tokens * TOPK, size_n=size_k, size_k=size_n, **common)


def _moe_hybrid(x, topk_w, lid, state, choice):
    T = x.shape[0]
    if T <= choice[1]:  # an expert gets at most one route per token: none can be hot (shape-only branch)
        return _moe_marlin(x, topk_w, lid, state)
    n_routes = T * TOPK
    dev = x.device
    lidc = torch.empty(n_routes, dtype=torch.int32, device=dev)
    lidh = torch.empty(n_routes, dtype=torch.int32, device=dev)
    cnth = torch.empty(N_LOCAL, dtype=torch.int32, device=dev)
    _hsplit_kernel[(triton.cdiv(n_routes, 1024),)](lid, state["cnt"], lidc, lidh, n_routes, choice[1], BLOCK=1024,
                                                   num_warps=4)
    _hcnt_kernel[(1,)](state["cnt"], cnth, choice[1], E=N_LOCAL, num_warps=1)
    ym = _marlin_y(x, topk_w, lidc, state)
    yq, posmap = _quack_y(x, lidh, cnth, state, ("qk",) + tuple(choice[2:4]))
    out = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
    _wsum_h_kernel[(T,)](yq, ym, topk_w, lid, posmap, lidc, state["gs2"], state["post_expert_w"], out, POST_NORM_EPS,
                         H=D_EXPERT, TOPK_=TOPK, num_warps=8)
    return out



# ------------------------------------------------------------------ fused MoE kernels: CUDA source (verbatim from muse_moe_w4a16 cand_r14_fm.py)
_FX_CUDA = r"""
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
_FX_HOST = r"""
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

_FX_PYBIND = r"""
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


def _fx_build_source(variants, mvariants=(), features=None):
    """variants: list of (nw, ks, rb, nt8, dss, gated, minb, sfgen, adapt)."""
    lines = []
    for nw, ks, rb, nt8, dss, gated, minb, sfgen, adapt in variants:
        tf = lambda v: "true" if v else "false"
        fn = f"moe_gemm<{nw},{ks},{rb},{nt8},{dss},{tf(gated)},{minb},{tf(sfgen)},{tf(adapt)}>"
        lines.append(f"  {{(GemmFn){fn}, {nw}, {ks}, {rb}, {nt8}, {dss}, {int(gated)}, {minb}, {int(sfgen)}, {int(adapt)}}},")
    mlines = [f"  {{(MegaFn)moe_mega<{nw},{ks},{dss},{minb}>, {nw}, {ks}, {dss}, {minb}}},"
              for nw, ks, dss, minb in mvariants] or ["  {nullptr, 0, 0, 0, 0},"]
    feats = "".join(f"#define MOE_{k} {int(v)}\n" for k, v in (features or {}).items())
    return feats + _FX_CUDA + _FX_HOST % {"variants": "\n".join(lines), "mvariants": "\n".join(mlines)}


# Layout L11: output o (0..3: a0,a1,a2,a3), half (lo/hi bf16), code bit b (0 m, 1 e0, 2 e1, 3 sign) -> word bit.
_FX_TGT = (6, 7, 8, 15)
_FX_POS = [[[0] * 4 for _ in range(2)] for _ in range(4)]
for _h in range(2):
    for _b in range(4):
        t = _FX_TGT[_b] + 16 * _h
        _FX_POS[0][_h][_b] = t
        _FX_POS[1][_h][_b] = t - 3
        _FX_POS[2][_h][_b] = (t - 6) if _b < 3 else (t - 1)
        _FX_POS[3][_h][_b] = (t + 3) if _b < 3 else (t - 2)
assert sorted(p for o in _FX_POS for h in o for p in h) == list(range(32))


def _fx_row_order(rows, gated, device):
    if not gated:
        return torch.arange(rows, device=device)
    i = rows // 2
    rb = torch.arange(rows // 16, device=device).view(-1, 1)
    m = torch.arange(16, device=device).view(1, -1)
    return torch.where(m < 8, rb * 8 + m, i + rb * 8 + (m - 8)).reshape(-1)


def _fx_repack_one(w, sf, gated):
    """w uint8 [R, K/2] (two E2M1 per byte, low nibble first), sf e4m3 [R, K/16] -> (codes int32 [nrb,64,32,4],
    scales uint8 [nrb,16,16,16]). Lossless; codes of groups whose scale is 0 are zeroed (their values are 0)."""
    R, K2 = w.shape
    K = K2 * 2
    assert K == FX_HD
    dev = w.device
    order = _fx_row_order(R, gated, dev)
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
                word |= ((code >> b) & 1) << _FX_POS[o][half][b]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32).contiguous()
    s = sfb.view(nrb, 2, 8, 16, 8, 2).permute(0, 3, 2, 5, 4, 1).contiguous()   # rb, qq, g, t2, c'', h'
    return word, s


def _fx_repack(weights, start, count):
    out = {}
    for name, gated in (("w13", True), ("w2", False)):
        q_l, s_l = [], []
        for e in range(start, start + count):
            q, s = _fx_repack_one(weights[name][e], weights[name + "_sf"][e], gated)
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

# ------------------------------------------------------------------ fused route-in-CTA NVFP4 MoE (MoE track, r14)
# The muse_moe_w4a16 track's kernels (cand_r14_fm.py, judge 1.694x there): K1 = per-CTA routing of the local routes +
# W13 GEMM (mma.sync m16n8k16, weights as the A operand decoded in registers from a lossless fragment-ordered repack
# of the same NVFP4 bytes, tokens as B) + SwiGLU -> inter BF16 per route; K2 = W2 GEMM -> y FP32 per route (expert
# global scale applied); K3 = per token (1 + w) * y, RMSNorm per route, weighted sum -> BF16 (PDL chain K1->K2->K3).
# Here they run (a) for all local routes ("fu") or (b) for the cold experts of the hybrid ("hf": experts with more
# than thr routes this call go through dequant + quack as in "hy", the others through K1/K2 instead of SGLang Marlin).
FX_HD = 4096
FX_MAX_T = 4096   # shape guard: the kernels keep every route id of the call in shared memory (uint16 pair ids)
FX_XLD2 = 2       # K2 reads inter only after griddepcontrol.wait, never via ld.global.nc
# (nw, ks, rb, nt8, dss, minb, adapt) -- the r14_fm compiled set (bs 1..1024 buckets) + one K2 with 32-token tiles
_FX_K1 = (
    (8, 1, 2, 4, 1, 1, 1),
    (8, 2, 1, 1, 65, 3, 0),
    (8, 2, 1, 1, 10242, 2, 0),
    (8, 2, 2, 2, 146, 2, 0),
    (8, 2, 2, 2, 2049, 2, 0),
    (8, 4, 1, 1, 1, 3, 0),
    (8, 4, 1, 1, 2049, 3, 0),
    (8, 4, 1, 1, 2050, 2, 0),
)
_FX_K2 = (
    (8, 1, 1, 1, 17025, 2, 0),
    (8, 1, 1, 1, 25218, 2, 0),
    (8, 2, 2, 2, 513, 2, 0),
    (8, 2, 2, 2, 658, 2, 0),
    (8, 2, 2, 2, 18945, 2, 0),
    (8, 4, 1, 1, 513, 3, 0),
    (8, 4, 1, 1, 18945, 3, 0),
    (8, 1, 2, 4, 513, 1, 1),
)
FX_FEATURES = {'PF': 0, 'EVF': 0, 'W2PF': 0, 'XPF': 0, 'FUSE': 0}
FX_VARIANTS = []
for _gated, _shapes in ((1, _FX_K1), (0, _FX_K2)):
    for _nw, _ks, _rb, _nt8, _dss, _minb, _ad in _shapes:
        FX_VARIANTS.append((_nw, _ks, _rb, _nt8, _dss, _gated, _minb, 0, _ad))
    FX_VARIANTS.append((8, 2, 1, 2, 2 + (0 if _gated else 256 * FX_XLD2), _gated, 2, 1, 0))  # generic-scale variant
# named configs: (K1 (nw,ks,rb,nt8,dss,minb,adapt), CTAs/SM, K2 (...), CTAs/SM) -- r14_fm's per-bs table (H200-tuned)
FX_CFGS = {
    "b1": ((8, 4, 1, 1, 2050, 2, 0), 2, (8, 4, 1, 1, 18945, 3, 0), 3),
    "b8": ((8, 4, 1, 1, 2049, 3, 0), 3, (8, 4, 1, 1, 18945, 3, 0), 3),
    "b16": ((8, 2, 1, 1, 10242, 2, 0), 2, (8, 1, 1, 1, 17025, 2, 0), 2),
    "b32": ((8, 2, 1, 1, 65, 3, 0), 3, (8, 1, 1, 1, 25218, 2, 0), 2),
    "b256": ((8, 2, 2, 2, 2049, 2, 0), 2, (8, 2, 2, 2, 18945, 2, 0), 2),
    "b512": ((8, 2, 2, 2, 146, 2, 0), 2, (8, 2, 2, 2, 658, 2, 0), 2),
    "b1024": ((8, 1, 2, 4, 1, 1, 1), 1, (8, 2, 2, 2, 513, 2, 0), 2),
    "b1024n4": ((8, 1, 2, 4, 1, 1, 1), 1, (8, 1, 2, 4, 513, 1, 1), 1),
    "f3": ((8, 4, 1, 1, 1, 3, 0), 3, (8, 4, 1, 1, 513, 3, 0), 3),
}
# "auto": r14_fm's bucket per token count (nearest in log, ties to the smaller); 128 shares the 256 entry there
FX_AUTO = {1: "b1", 8: "b8", 16: "b16", 32: "b32", 128: "b256", 256: "b256", 512: "b512", 1024: "b1024"}
_FX = {}


def _fx_vid(k, gated, sfgen=0):
    nw, ks, rb, nt8, dss, minb, ad = k
    return FX_VARIANTS.index((nw, ks, rb, nt8, dss, gated, minb, sfgen, ad))


def _fx_build():
    if "ext" in _FX:
        return _FX["ext"]
    import hashlib
    import os
    import tempfile
    from torch.utils.cpp_extension import load_inline

    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}"
    src = _fx_build_source(FX_VARIANTS, (), FX_FEATURES)
    h = hashlib.sha1((src + arch).encode()).hexdigest()[:12]
    saved_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    bdir = os.path.join(tempfile.gettempdir(), f"pf_fxmoe_{h}")
    os.makedirs(bdir, exist_ok=True)
    t0 = time.time()
    try:
        ext = load_inline(
            name=f"pf_fxmoe_{h}", build_directory=bdir, cpp_sources="",
            cuda_sources=src + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n" + _FX_PYBIND + "\n}\n",
            extra_cuda_cflags=["-O3", "-std=c++20", f"-gencode=arch=compute_{arch},code=sm_{arch}",
                               "--expt-relaxed-constexpr", "-lineinfo"],
            extra_cflags=["-O3"], verbose=False)
    finally:
        if saved_arch is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = saved_arch
    print(f"[fx] build {time.time() - t0:.1f}s sm_{arch} variants={len(FX_VARIANTS)}", flush=True)
    _FX["ext"] = ext
    return ext


def _fx_prepare(state, weights):
    """Build the kernels, repack the 32 local experts (lossless, NVFP4 bytes permuted), resolve the named configs.
    Sets state['fx_ok'] only after a self-test against the torch reference."""
    ext = _fx_build()
    _FX["nsm"] = torch.cuda.get_device_properties(0).multi_processor_count
    _FX["smem_max"] = int(getattr(torch.cuda.get_device_properties(0), "shared_memory_per_block_optin", 227 * 1024))
    for i in range(len(FX_VARIANTS)):
        sm = ext.variant_smem(i, FX_MAX_T)
        if sm > 48 * 1024:
            ext.set_max_smem(i, min(sm, _FX["smem_max"]))
    rp = _fx_repack(weights, 0, N_LOCAL)
    for k in ("w13_q", "w13_s", "w13_gs", "w2_q", "w2_s", "w2_gs", "w13_nrb", "w2_nrb"):
        state["fx_" + k] = rp[k]
    state["fx_sf_fast"] = rp["sf_fast"]
    state["fx_zrow"] = torch.zeros(FX_HD, dtype=torch.bfloat16, device=weights["w13"].device)
    state["fx_stream"] = torch.cuda.Stream(weights["w13"].device)
    state["fx_cfg"] = {n: (_fx_vid(k1, 1), c1, _fx_vid(k2, 0), c2) for n, (k1, c1, k2, c2) in FX_CFGS.items()}
    state["fx_sfgen"] = (FX_VARIANTS.index((8, 2, 1, 2, 2, 1, 2, 1, 0)),
                         FX_VARIANTS.index((8, 2, 1, 2, 2 + 256 * FX_XLD2, 0, 2, 1, 0)))
    regs = []
    for i in range(len(FX_VARIANTS)):
        info = ext.variant_info(i)
        regs.append(f"{'K1' if FX_VARIANTS[i][5] else 'K2'}#{i}:{info[9]}r{info[10]}L")
    print("[fx] regs " + " ".join(regs), flush=True)
    # self-test: every named config on a judge-like routing (T=300) and a large one (T=1100) vs the torch reference
    state["fx_ok"] = True  # (the caller resets it if anything below raises)
    dev = weights["w13"].device
    gen = torch.Generator(device=dev).manual_seed(23)
    worst = 0.0
    for T, counts in ((300, (150, 80, 40, 20, 9, 3, 1)), (1100, (470, 206, 198, 84, 57, 36, 11, 8, 7, 6, 5, 5, 3, 2))):
        lid, w, _ = _lab_routing(T, counts, gen, dev)
        x = torch.randn((T, D_EXPERT), generator=gen, device=dev).to(torch.bfloat16)
        ref = _moe_reference(x, w, lid, state)
        for name in list(FX_CFGS) + ["auto"]:
            out = _fx_run(x, lid.view(T, TOPK), w, state, name)
            torch.cuda.synchronize()
            err = _rel(out, ref)
            worst = max(worst, err)
            if not (err < 2e-2) or not bool(torch.isfinite(out).all()):
                raise RuntimeError(f"fx self-test T={T} cfg {name}: rel err {err:.3e}")
        del x, ref, lid, w
    print(f"[fx] self-test ok, worst rel err {worst:.2e}, sf_fast={state['fx_sf_fast']}", flush=True)
    # occupancy (grid size) of every compiled variant at every token count the fused path accepts: no host occupancy
    # query is left for kernel_fn (as the MoE track's prepare)
    t_occ = time.time()
    for vi in range(len(FX_VARIANTS)):
        for T in range(1, FX_MAX_T + 1):
            if ext.variant_smem(vi, T) <= _FX["smem_max"]:
                _fx_occ(vi, T)
    print(f"[fx] occupancy table {time.time() - t_occ:.1f}s", flush=True)


def _fx_occ(vi, bs):
    k = (vi, bs)
    if k not in _FX:
        _FX[k] = max(1, _FX["ext"].max_blocks_per_sm(vi, bs))
    return _FX[k]


def _fx_pick(state, name, bs):
    """-> (v1, c1, v2, c2) for a named config at bs tokens, or None if no compiled config fits (shape-only)."""
    if not state.get("fx_ok") or bs > FX_MAX_T:
        return None
    if name == "auto":
        b = min(FX_AUTO, key=lambda c: (abs(math.log(c) - math.log(max(bs, 1))), c))
        name = FX_AUTO[b]
    ext = _FX["ext"]
    for nm in (name, "f3"):
        v1, c1, v2, c2 = state["fx_cfg"][nm]
        if not state["fx_sf_fast"]:
            v1, v2 = state["fx_sfgen"]
        if ext.variant_smem(v1, bs) <= _FX["smem_max"] and ext.variant_smem(v2, bs) <= _FX["smem_max"]:
            return v1, c1, v2, c2
    return None


def _fx_y(x, ids, state, pick, nsm=0):
    """K1 + K2 on the routes whose id in ids [T, 8] is a local expert 0..31 (others: -1) -> y FP32 [T * 8, 4096]
    (rows of other routes are not written). pick = _fx_pick(...); nsm: SMs' worth of CTAs (0 = all)."""
    ext = _FX["ext"]
    T = x.shape[0]
    v1, c1, v2, c2 = pick
    inter = torch.empty((T * TOPK, FX_HD), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((T * TOPK, FX_HD), dtype=torch.float32, device=x.device)
    z = state["fx_zrow"]
    nsm = min(nsm, _FX["nsm"]) if nsm else _FX["nsm"]
    ext.gemm(v1, nsm * max(1, min(c1, _fx_occ(v1, T))), ids, state["fx_w13_q"], state["fx_w13_s"],
             state["fx_w13_gs"], x, inter, z, 0, N_LOCAL, state["fx_w13_nrb"], False, 0, 0, 0, 0,
             state["fx_w2_q"], state["fx_w2_s"], state["fx_w2_nrb"], 0, 0, 0, z, z, z, z)
    ext.gemm(v2, nsm * max(1, min(c2, _fx_occ(v2, T))), ids, state["fx_w2_q"], state["fx_w2_s"],
             state["fx_w2_gs"], inter, y, z, 0, N_LOCAL, state["fx_w2_nrb"], True, 0, 0, 0, 0,
             state["fx_w2_q"], state["fx_w2_s"], state["fx_w2_nrb"], 0, 0, 0, z, z, z, z)
    return y


def _fx_run(x, ids, topw, state, name):
    """All local routes through K1/K2/K3 -> BF16 [T, 4096] (the post-expert-norm weighted sum)."""
    T = x.shape[0]
    pick = _fx_pick(state, name, T)
    if pick is None:
        raise RuntimeError(f"fused MoE: no config fits T={T}")
    y = _fx_y(x, ids, state, pick)
    out = torch.empty((T, FX_HD), dtype=torch.bfloat16, device=x.device)
    _FX["ext"].combine(ids, topw, y, state["post_expert_w"], out, 0, N_LOCAL, True)
    return out


def _moe_fused(x, topk_w, lid, state, choice):
    """choice ("fu", cfg name): every local route through the fused kernels (T <= FX_MAX_T, else SGLang Marlin)."""
    T = x.shape[0]
    if _fx_pick(state, choice[1], T) is None:  # shape-only
        return _moe_marlin(x, topk_w, lid, state)
    return _fx_run(x, lid.view(T, TOPK), topk_w, state, choice[1])


@triton.jit
def _wsum_hf_kernel(yq_ptr, yf_ptr, w_ptr, lid_ptr, posmap_ptr, lidc_ptr, gs_ptr, nw_ptr, out_ptr, cmap_ptr, eps,
                    H: tl.constexpr, TOPK_: tl.constexpr, CMAP: tl.constexpr):
    """_wsum_h_kernel with the cold experts' rows from the fused K2 (FP32 per route, global scale applied); CMAP: the
    cold rows are per compacted token (cmap[token] * TOPK + slot) instead of per route."""
    tok = tl.program_id(0)
    offs = tl.arange(0, H)
    if CMAP:
        crow = tl.load(cmap_ptr + tok).to(tl.int64) * TOPK_
    else:
        crow = tok.to(tl.int64) * TOPK_
    nw = 1.0 + tl.load(nw_ptr + offs).to(tl.float32)  # BF16 weight as given; 1 + w in FP32
    acc = tl.zeros((H,), dtype=tl.float32)
    for k in tl.static_range(TOPK_):
        r = tok * TOPK_ + k
        e = tl.load(lid_ptr + r)
        pos = tl.load(posmap_ptr + r).to(tl.int64)
        ec = tl.load(lidc_ptr + r)
        if (e >= 0) & ((pos >= 0) | (ec >= 0)):
            if pos >= 0:
                x = tl.load(yq_ptr + pos * H + offs).to(tl.float32) * tl.load(gs_ptr + e)
            else:
                x = tl.load(yf_ptr + (crow + k) * H + offs)
            x = x * nw
            rs = tl.rsqrt(tl.sum(x * x, 0) / H + eps)
            acc += x * (rs * tl.load(w_ptr + r))
    tl.store(out_ptr + tok.to(tl.int64) * H + offs, acc.to(tl.bfloat16))


# ------------------------------------------------------------------ cold-expert NVFP4 MoE kernels "ck" (round 9)
# The hybrid's cold experts (<= thr routes this call) through one fused NVFP4 kernel pair that decodes every weight
# row exactly once per call: a CTA task = (cold expert, 16 row blocks of 16 weight rows), ALL of the expert's routes
# (<= 128 per pass) as the mma.sync B operand (tokens), weights as the A operand decoded in registers from the MoE
# track's lossless fragment-ordered repack (fx_w13_q / fx_w13_s, same dequant() / scale math as its kernels). The fx
# kernels re-decode a cold expert once per 16-token task (an expert with 120 routes: 8 passes over its weights).
# Pipeline: cp.async ring of S k64 stages (x slices of all routes + the CTA's weight codes), scales one k256
# super-step ahead in registers; dynamic task counter (zeroed by ck_setup), heaviest experts first.
# K1: inter_c[pos] = silu(gs13 * x.Wg) * (gs13 * x.Wu) (BF16, pos = expert-sorted cold position);
# K2: y_c[pos] = gs2 * inter_c[pos].W2 (FP32). No PDL: plain stream-ordered launches.
_CK_CUDA = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#define DEV __device__ __forceinline__
namespace ck {
constexpr int HD = 4096;
constexpr int NK64 = 64;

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
// weights / scales: prepare-time constants (never written by a kernel of the call)
DEV uint4 ldg_c(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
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
// MoE track layout L11 (fx repack): a0 = q&M, a1 = (q<<3)&M, a2 = mag(q<<6)|sign(q<<1), a3 = mag(q>>3)|sign(q<<2)
DEV void dequant(uint32_t q, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t M = 0x81C081C0u, MM = 0x01C001C0u, MS = 0x80008000u;
  a0 = q & M;
  a1 = (q << 3) & M;
  a2 = ((q << 6) & MM) | ((q << 1) & MS);
  a3 = ((q >> 3) & MM) | ((q << 2) & MS);
}
DEV uint32_t sel_word(const uint4& v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w)); }
// fast scale path (fx sf_fast: every scale byte 0 or a positive normal E4M3): {b_g, b_g8} -> bf16 {S_g}, {S_g8}
DEV void scale2x(uint32_t sw, int cp, uint32_t& Sg, uint32_t& Sg8) {
  const uint32_t x = __byte_perm(sw, 0u, cp ? 0x4342u : 0x4140u);
  const uint32_t t = x * 16u + 0x77007700u;
  __nv_bfloat162 tt = *reinterpret_cast<const __nv_bfloat162*>(&t);
  __nv_bfloat162 lo = __low2bfloat162(tt), hi = __high2bfloat162(tt);
  Sg = *reinterpret_cast<uint32_t*>(&lo);
  Sg8 = *reinterpret_cast<uint32_t*>(&hi);
}

struct Args {
  const int* plan;            // [0] active cold experts na; [1 + 3j ..]: (expert, count, start) by count desc
  const int* xrow;            // K1: token of each expert-sorted cold position
  const uint4* wq;            // fx codes [E][nrb][64][32] uint4
  const uint4* wsf;           // fx scales [E][nrb][16][16] uint4
  const float* gsc;           // [E] global scale * 256
  const __nv_bfloat16* x;     // K1: pn [T, HD]; K2: inter_c [P, HD]
  void* out;                  // K1: inter_c bf16 [P, HD]; K2: y_c fp32 [P, HD]
  const __nv_bfloat16* zrow;  // HD zeros (x source of the padded token slots)
  int* ctr;                   // dynamic task counter (zeroed by ck_setup)
  int nrb;                    // row blocks of 16 rows per expert
};

// one pass of a task: the CTA's RBC row blocks x <= 8 * NTT routes of expert e (positions start .. start + cn - 1)
// over the full K, then the epilogue. Smem stages are sized for NTMAX (stage stride STB).
template <int NW, int RB, int NTT, int NTMAX, int S, bool GATED, int PR>
DEV void ck_pass(const Args& a, uint32_t sbase, int e, int cn, int start, int rb0, float gs) {
  constexpr int XST = NTMAX * 2 * 512;  // x bytes per stage (NTMAX n8 tiles x 2 k32 chunks x 32 lanes x 16 B)
  constexpr int WST = NW * RB * 512;    // weight code bytes per stage
  constexpr int STB = XST + WST;
  constexpr int NTH = NW * 32;
  constexpr int XCH = (NTT * 64 + NTH - 1) / NTH;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, tig = lane & 3;
  const int nt = (cn + 7) >> 3;
  const uint4* wq = a.wq + ((size_t)e * a.nrb + rb0) * (NK64 * 32) + lane;
  const uint4* wsf = a.wsf + ((size_t)e * a.nrb + rb0) * 256 + g * 2 + (tig >> 1);
  const __nv_bfloat16* xsrc[XCH];
#pragma unroll
  for (int i = 0; i < XCH; i++) {
    const int c = tid + i * NTH;
    const int n = c >> 6, cc2 = (c >> 5) & 1, ln = c & 31;
    const int idx = n * 8 + (ln >> 2);
    const __nv_bfloat16* p = a.zrow;
    if (n < nt && idx < cn) {
      const int pos = start + idx;
      const int row = GATED ? __ldg(a.xrow + pos) : pos;
      p = a.x + (size_t)row * HD;
    }
    xsrc[i] = p + cc2 * 32 + (ln & 3) * 8;
  }
  auto issue = [&](int k64, int slot) {
    const uint32_t xs = sbase + (uint32_t)(slot * STB);
#pragma unroll
    for (int i = 0; i < XCH; i++) {
      const int c = tid + i * NTH;
      if (c < (NTT <= 4 ? NTT : nt) * 64) cp_async16(xs + (uint32_t)(c * 16), xsrc[i] + k64 * 64);
    }
    const uint32_t ws = xs + (uint32_t)(XST + (warp * RB) * 512 + lane * 16);
    if (PR != 2)
#pragma unroll
      for (int b = 0; b < RB; b++) cp_async16(ws + (uint32_t)(b * 512), wq + (size_t)b * (NK64 * 32) + k64 * 32);
  };
  float acc[RB][NTT][4];
#pragma unroll
  for (int b = 0; b < RB; b++)
#pragma unroll
    for (int n = 0; n < NTT; n++)
#pragma unroll
      for (int v = 0; v < 4; v++) acc[b][n][v] = 0.f;
  uint4 sc[RB], scn[RB];
#pragma unroll
  for (int b = 0; b < RB; b++) {
    sc[b] = ldg_c(wsf + b * 256);
    scn[b] = sc[b];
  }
#pragma unroll
  for (int s = 0; s < S - 1; s++) {
    issue(s, s);
    cp_commit();
  }
#pragma unroll 1
  for (int k = 0; k < NK64; k++) {
    if ((k & 3) == 0 && k + 4 < NK64) {
#pragma unroll
      for (int b = 0; b < RB; b++) scn[b] = ldg_c(wsf + b * 256 + ((k >> 2) + 1) * 16);
    }
    cp_wait<S - 2>();
    __syncthreads();
    if (k + S - 1 < NK64) issue(k + S - 1, (k + S - 1) % S);
    cp_commit();
    const uint32_t sl = sbase + (uint32_t)((k % S) * STB);
    uint4 wv[RB];
#pragma unroll
    for (int b = 0; b < RB; b++) wv[b] = lds128(sl + (uint32_t)(XST + (warp * RB + b) * 512 + lane * 16));
    if (PR == 1) {
#pragma unroll
      for (int b = 0; b < RB; b++) {
        const uint4 xv = lds128(sl + (uint32_t)(lane * 16));
        acc[b][0][k & 3] += __uint_as_float(((wv[b].x ^ wv[b].y ^ wv[b].z ^ wv[b].w ^ xv.x ^ sc[b].x) & 0x3effffffu));
      }
    } else {
#pragma unroll
      for (int cc2 = 0; cc2 < 2; cc2++) {
        uint32_t A[RB][2][4];
#pragma unroll
        for (int b = 0; b < RB; b++) {
          uint32_t Sg, Sg8;
          scale2x(sel_word(sc[b], k & 3), cc2, Sg, Sg8);
#pragma unroll
          for (int jj = 0; jj < 2; jj++) {
            uint32_t a0, a1, a2, a3;
            dequant(sel_word(wv[b], cc2 * 2 + jj), a0, a1, a2, a3);
            A[b][jj][0] = hmul2(a0, Sg);
            A[b][jj][1] = hmul2(a1, Sg8);
            A[b][jj][2] = hmul2(a2, Sg);
            A[b][jj][3] = hmul2(a3, Sg8);
          }
        }
#pragma unroll
        for (int n = 0; n < NTT; n++) {
          if (NTT <= 4 || n < nt) {
            const uint4 xv = lds128(sl + (uint32_t)((n * 2 + cc2) * 512 + lane * 16));
#pragma unroll
            for (int b = 0; b < RB; b++) {
              mma16816(acc[b][n], A[b][0][0], A[b][0][1], A[b][0][2], A[b][0][3], xv.x, xv.y);
              mma16816(acc[b][n], A[b][1][0], A[b][1][1], A[b][1][2], A[b][1][3], xv.z, xv.w);
            }
          }
        }
      }
    }
    if ((k & 3) == 3) {
#pragma unroll
      for (int b = 0; b < RB; b++) sc[b] = scn[b];
    }
  }
  cp_wait<0>();
  // epilogue: rows g (gate / out row) and g + 8 (up / out row + 8) of each row block, tokens 2 tig + h
#pragma unroll
  for (int n = 0; n < NTT; n++) {
    if (n < nt) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int idx = n * 8 + 2 * tig + h;
        if (idx < cn) {
          const size_t pos = (size_t)(start + idx);
#pragma unroll
          for (int b = 0; b < RB; b++) {
            const int rb = rb0 + b;
            if (GATED) {
              const float gt = acc[b][n][h] * gs, up = acc[b][n][2 + h] * gs;
              const float v = gt / (1.f + __expf(-gt)) * up;
              reinterpret_cast<__nv_bfloat16*>(a.out)[pos * HD + rb * 8 + g] = __float2bfloat16_rn(v);
            } else {
              float* y = reinterpret_cast<float*>(a.out) + pos * HD + rb * 16 + g;
              y[0] = acc[b][n][h] * gs;
              y[8] = acc[b][n][2 + h] * gs;
            }
          }
        }
      }
    }
  }
}

// task loop: dynamic task counter, task = (active cold expert j by count desc, group of NW * RB row blocks); each
// pass covers <= 8 * NTMAX routes with the smallest compiled n-tile count (4 / 8 / 12 / 16) that holds them, so no
// MMA is issued for an empty token tile beyond the next multiple of 4 (a compile-time n loop over a runtime count
// is predicated, not skipped).
template <int NW, int RB, int NTMAX, int S, bool GATED, int PR = 0, int MINB = 1, bool T2 = false>
__global__ void __launch_bounds__(NW * 32, MINB) ck_gemm(Args a) {
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ int s_task;
  constexpr int RBC = NW * RB;  // row blocks per task
  const int tid = threadIdx.x, warp = tid >> 5;
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
  const int na = a.plan[0];
  const int tpe = a.nrb / RBC;
  const int ntask = na * tpe;
  while (true) {
    __syncthreads();  // every warp is done with the previous pass's stages and s_task
    if (tid == 0) s_task = atomicAdd(a.ctr, 1);
    __syncthreads();
    const int t = s_task;
    if (t >= ntask) break;
    const int j = t / tpe, rbg = t - j * tpe;
    const int e = a.plan[1 + 3 * j], cnt = a.plan[2 + 3 * j], start = a.plan[3 + 3 * j];
    const float gs = a.gsc[e];
    const int rb0 = rbg * RBC + warp * RB;
    for (int c0 = 0; c0 < cnt; c0 += NTMAX * 8) {
      if (c0 > 0) __syncthreads();  // previous pass's stages fully consumed
      const int cn = min(cnt - c0, NTMAX * 8);
      const int nt = (cn + 7) >> 3;
      if (NTMAX >= 16 && nt > 12) ck_pass<NW, RB, (NTMAX >= 16 ? 16 : 4), NTMAX, S, GATED, PR>(a, sbase, e, cn, start + c0, rb0, gs);
      else if (NTMAX >= 12 && nt > 8) ck_pass<NW, RB, (NTMAX >= 12 ? 12 : 4), NTMAX, S, GATED, PR>(a, sbase, e, cn, start + c0, rb0, gs);
      else if (NTMAX >= 8 && nt > 4) ck_pass<NW, RB, (NTMAX >= 8 ? 8 : 4), NTMAX, S, GATED, PR>(a, sbase, e, cn, start + c0, rb0, gs);
      else if (!T2 || nt > 2) ck_pass<NW, RB, 4, NTMAX, S, GATED, PR>(a, sbase, e, cn, start + c0, rb0, gs);
      else ck_pass<NW, RB, 2, NTMAX, S, GATED, PR>(a, sbase, e, cn, start + c0, rb0, gs);
    }
  }
}

// one warp: cold counts (0 < cnt <= thr), positions by local expert id, active list by count desc; zeroes the
// scatter cursors and both task counters
__global__ void ck_setup(const int* __restrict__ cnt, int thr, int* plan, int* pe, int* cur, int* ctr) {
  const int e = threadIdx.x;
  int c = cnt[e];
  c = (c > 0 && c <= thr) ? c : 0;
  int incl = c;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, o);
    if (e >= o) incl += v;
  }
  const int start = incl - c;
  int rank = 0;
#pragma unroll
  for (int o = 0; o < 32; o++) {
    const int co = __shfl_sync(0xffffffffu, c, o);
    rank += (co > c) || (co == c && o < e);
  }
  const int na = __popc(__ballot_sync(0xffffffffu, c > 0));
  if (c > 0) {
    plan[1 + 3 * rank] = e;
    plan[2 + 3 * rank] = c;
    plan[3 + 3 * rank] = start;
  }
  pe[e] = start;
  pe[32 + e] = c;
  cur[e] = 0;
  if (e == 0) {
    plan[0] = na;
    ctr[0] = 0;
    ctr[1] = 0;
  }
}

// each cold route (lidc >= 0) takes a slot of its expert's segment: xrow[pos] = token, posc[route] = pos (else -1)
__global__ void ck_scatter(const int* __restrict__ lidc, int n_routes, const int* __restrict__ pe, int* cur, int* xrow,
                           int* posc, int cap) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n_routes) return;
  const int e = lidc[r];
  int p = -1;
  if (e >= 0 && e < 32) {
    const int slot = atomicAdd(cur + e, 1);
    const int q = pe[e] + slot;
    if (slot < pe[32 + e] && q < cap) {
      p = q;
      xrow[q] = r >> 3;
    }
  }
  posc[r] = p;
}
}  // namespace ck

typedef void (*CkFn)(ck::Args);
struct CkVariant { CkFn fn; int nw, rb, nt, s, gated, pr, minb, t2; };
static const CkVariant CK_VARIANTS[] = {
@@VARIANTS@@
};
static const int CK_NVAR = sizeof(CK_VARIANTS) / sizeof(CK_VARIANTS[0]);

static int ck_smem(int vi) {
  const CkVariant& v = CK_VARIANTS[vi];
  return v.s * (v.nt * 2 * 512 + v.nw * v.rb * 512);
}
int ck_num_variants() { return CK_NVAR; }
std::vector<int64_t> ck_variant_info(int vi) {
  const CkVariant& v = CK_VARIANTS[vi];
  cudaFuncAttributes at;
  cudaFuncGetAttributes(&at, (const void*)v.fn);
  return {(int64_t)v.nw, (int64_t)v.rb, (int64_t)v.nt, (int64_t)v.s, (int64_t)v.gated, (int64_t)ck_smem(vi),
          (int64_t)at.numRegs, (int64_t)at.localSizeBytes};
}
int ck_prepare_variant(int vi) {
  const CkVariant& v = CK_VARIANTS[vi];
  const int sm = ck_smem(vi);
  if (cudaFuncSetAttribute((const void*)v.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, sm) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  int nb = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)v.fn, v.nw * 32, sm) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return nb;
}
void ck_setup(torch::Tensor cnt, int64_t thr, torch::Tensor plan, torch::Tensor pe, torch::Tensor cur, torch::Tensor ctr) {
  auto st = at::cuda::getCurrentCUDAStream();
  ck::ck_setup<<<1, 32, 0, st>>>(cnt.data_ptr<int>(), (int)thr, plan.data_ptr<int>(), pe.data_ptr<int>(),
                                 cur.data_ptr<int>(), ctr.data_ptr<int>());
}
void ck_scatter(torch::Tensor lidc, torch::Tensor pe, torch::Tensor cur, torch::Tensor xrow, torch::Tensor posc) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int n = (int)lidc.numel();
  ck::ck_scatter<<<(n + 255) / 256, 256, 0, st>>>(lidc.data_ptr<int>(), n, pe.data_ptr<int>(), cur.data_ptr<int>(),
                                                  xrow.data_ptr<int>(), posc.data_ptr<int>(), (int)xrow.numel());
}
void ck_gemm(int64_t vi, int64_t grid, torch::Tensor plan, torch::Tensor xrow, torch::Tensor wq, torch::Tensor wsf,
             torch::Tensor gsc, torch::Tensor x, torch::Tensor out, torch::Tensor zrow, torch::Tensor ctr, int64_t nrb) {
  const CkVariant& v = CK_VARIANTS[vi];
  ck::Args a;
  a.plan = plan.data_ptr<int>();
  a.xrow = xrow.data_ptr<int>();
  a.wq = reinterpret_cast<const uint4*>(wq.data_ptr());
  a.wsf = reinterpret_cast<const uint4*>(wsf.data_ptr());
  a.gsc = gsc.data_ptr<float>();
  a.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  a.out = out.data_ptr();
  a.zrow = reinterpret_cast<const __nv_bfloat16*>(zrow.data_ptr());
  a.ctr = ctr.data_ptr<int>();
  a.nrb = (int)nrb;
  auto st = at::cuda::getCurrentCUDAStream();
  v.fn<<<(int)grid, v.nw * 32, ck_smem((int)vi), st>>>(a);
}
"""
_CK_PYBIND = r"""
m.def("num_variants", &ck_num_variants);
m.def("variant_info", &ck_variant_info);
m.def("prepare_variant", &ck_prepare_variant);
m.def("setup", &ck_setup);
m.def("scatter", &ck_scatter);
m.def("gemm", &ck_gemm);
"""
# (nw, rb, nt, stages, gated): nt n8 token tiles per pass (8 * nt routes; more -> another pass over the weights)
CK_VARIANTS = [(8, 2, 16, 8, 1, 0, 1, 1), (8, 2, 16, 8, 0, 0, 1, 1)]
CK_SMEM_LOCAL = None  # set by tests: drop variants above this smem (sm_120: 99 KB)
CK_SELFTEST = []  # extra (K1, K2) variant pairs the prepare self-test runs (LAB)
_CK = {}


def _ck_build():
    if "ext" in _CK:
        return _CK["ext"]
    import hashlib
    import os
    import tempfile
    from torch.utils.cpp_extension import load_inline

    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}"
    lines = []
    for vv in CK_VARIANTS:
        nw, rb, nt, s, gated = vv[:5]
        pr = vv[5] if len(vv) > 5 else 0
        minb = vv[6] if len(vv) > 6 else 1
        t2 = vv[7] if len(vv) > 7 else 0
        lines.append(f"  {{(CkFn)ck::ck_gemm<{nw},{rb},{nt},{s},{'true' if gated else 'false'},{pr},{minb},"
                     f"{'true' if t2 else 'false'}>, {nw}, {rb}, {nt}, {s}, {gated}, {pr}, {minb}, {t2}}},")
    src = _CK_CUDA.replace("@@VARIANTS@@", "\n".join(lines)) + _ckw_source() + (_ckw2_source() if CKW2_VARIANTS else "")
    garch = arch + ("a" if major == 9 else "")  # wgmma needs sm_90a (same SASS for the ck kernels)
    h = hashlib.sha1((src + garch).encode()).hexdigest()[:12]
    saved_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    bdir = os.path.join(tempfile.gettempdir(), f"pf_ck_{h}")
    os.makedirs(bdir, exist_ok=True)
    t0 = time.time()
    try:
        ext = load_inline(
            name=f"pf_ck_{h}", build_directory=bdir, cpp_sources="",
            cuda_sources=src + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n" + _CK_PYBIND + _CKW_PYBIND + (_CKW2_PYBIND if CKW2_VARIANTS else "") +
            "\n}\n",
            extra_cuda_cflags=["-O3", "-std=c++20", f"-gencode=arch=compute_{garch},code=sm_{garch}",
                               "--expt-relaxed-constexpr", "-lineinfo"],
            extra_cflags=["-O3"], verbose=False)
    finally:
        if saved_arch is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = saved_arch
    occ = []
    for i in range(ext.num_variants()):
        info = list(ext.variant_info(i))
        nb = ext.prepare_variant(i) if (CK_SMEM_LOCAL is None or info[5] <= CK_SMEM_LOCAL) else 0
        occ.append(nb)
        info.append(nb)
    _CK["occ"] = occ
    print(f"[ck] build {time.time() - t0:.1f}s sm_{arch} " + " ".join(
        f"#{i}{CK_VARIANTS[i]}:{ext.variant_info(i)[6]}r{ext.variant_info(i)[7]}L/occ{occ[i]}"
        for i in range(len(CK_VARIANTS))), flush=True)
    occw = []
    for i in range(ext.ckw_num_variants()):
        info = list(ext.ckw_variant_info(i))
        occw.append(ext.ckw_prepare_variant(i) if (CKW_SMEM_LOCAL is None or info[5] <= CKW_SMEM_LOCAL) else 0)
    _CKW["occ"] = occw
    occ2 = []
    for i in range(ext.ckw2_num_variants() if CKW2_VARIANTS else 0):
        info = list(ext.ckw2_variant_info(i))
        occ2.append(ext.ckw2_prepare_variant(i) if (CKW_SMEM_LOCAL is None or info[5] <= CKW_SMEM_LOCAL) else 0)
    _CKW["occ2"] = occ2
    if CKW2_VARIANTS:
        print("[ckw2] " + " ".join(
            f"#{i}{CKW2_VARIANTS[i]}:{ext.ckw2_variant_info(i)[6]}r{ext.ckw2_variant_info(i)[7]}L"
            f"/{ext.ckw2_variant_info(i)[5] // 1024}KB/occ{occ2[i]}" for i in range(len(CKW2_VARIANTS))), flush=True)
    print(f"[ckw] sm_{garch} " + " ".join(
        f"#{i}{CKW_VARIANTS[i]}:{ext.ckw_variant_info(i)[6]}r{ext.ckw_variant_info(i)[7]}L"
        f"/{ext.ckw_variant_info(i)[5] // 1024}KB/occ{occw[i]}" for i in range(len(CKW_VARIANTS))), flush=True)
    _CK["ext"] = ext
    return ext


def _ck_y(x, lidc, state, thr, v1, v2, nsm=0):
    """Cold experts (0 < cnt <= thr) through the ck pair -> (y_c FP32 [P, H] by cold position, gs2 applied;
    posc [T * TOPK] route -> position or -1). x = pn [T, H] BF16."""
    ext = _CK["ext"]
    T = x.shape[0]
    n_routes = T * TOPK
    dev = x.device
    P = min(n_routes, N_LOCAL * thr)
    plan = torch.empty(1 + 3 * N_LOCAL, dtype=torch.int32, device=dev)
    pe = torch.empty(2 * N_LOCAL, dtype=torch.int32, device=dev)
    cur = torch.empty(N_LOCAL, dtype=torch.int32, device=dev)
    ctr = torch.empty(2, dtype=torch.int32, device=dev)
    xrow = torch.empty(P, dtype=torch.int32, device=dev)
    posc = torch.empty(n_routes, dtype=torch.int32, device=dev)
    inter = torch.empty((P, D_EXPERT), dtype=torch.bfloat16, device=dev)
    y = torch.empty((P, D_EXPERT), dtype=torch.float32, device=dev)
    ext.setup(state["cnt"], thr, plan, pe, cur, ctr)
    ext.scatter(lidc, pe, cur, xrow, posc)
    nsm = nsm or _num_sms(dev)
    z = state["fx_zrow"]
    ext.gemm(v1, nsm * max(1, _CK["occ"][v1]), plan, xrow, state["fx_w13_q"], state["fx_w13_s"], state["fx_w13_gs"],
             x, inter, z, ctr[0:1], state["fx_w13_nrb"])
    ext.gemm(v2, nsm * max(1, _CK["occ"][v2]), plan, xrow, state["fx_w2_q"], state["fx_w2_s"], state["fx_w2_gs"],
             inter, y, z, ctr[1:2], state["fx_w2_nrb"])
    return y, posc


@triton.jit
def _wsum_hc_kernel(yq_ptr, yc_ptr, w_ptr, lid_ptr, posmap_ptr, posc_ptr, gs_ptr, nw_ptr, out_ptr, eps,
                    H: tl.constexpr, TOPK_: tl.constexpr, HOT: tl.constexpr):
    """_wsum_hf_kernel with the cold experts' rows from the ck pair (FP32 by cold position posc[route], gs2 applied);
    HOT=False: every local route is a ck row (no quack rows, posmap unused)."""
    tok = tl.program_id(0)
    offs = tl.arange(0, H)
    nw = 1.0 + tl.load(nw_ptr + offs).to(tl.float32)  # BF16 weight as given; 1 + w in FP32
    acc = tl.zeros((H,), dtype=tl.float32)
    for k in tl.static_range(TOPK_):
        r = tok * TOPK_ + k
        e = tl.load(lid_ptr + r)
        if HOT:
            pos = tl.load(posmap_ptr + r).to(tl.int64)
        else:
            pos = tl.full((), -1, tl.int64)
        pc = tl.load(posc_ptr + r).to(tl.int64)
        if (e >= 0) & ((pos >= 0) | (pc >= 0)):
            if pos >= 0:
                x = tl.load(yq_ptr + pos * H + offs).to(tl.float32) * tl.load(gs_ptr + e)
            else:
                x = tl.load(yc_ptr + pc * H + offs)
            x = x * nw
            rs = tl.rsqrt(tl.sum(x * x, 0) / H + eps)
            acc += x * (rs * tl.load(w_ptr + r))
    tl.store(out_ptr + tok.to(tl.int64) * H + offs, acc.to(tl.bfloat16))


# ------------------------------------------------------------------ ckw: decode-once NVFP4 expert GEMMs on Hopper RS-wgmma
# Same task structure as ck (plan of active experts by count desc, dynamic task counter, K1 gated + SwiGLU -> inter
# BF16, K2 -> y FP32 with gs2), but the MMA is wgmma.m64nNk16 with A (the decoded weights) from registers and B (the
# expert's tokens) from a 128B-swizzled K-major smem tile, N = 16..256 tokens per instruction. Task = (expert, token
# chunk of <= NTMAX routes, group of NCW x RW x 64 weight rows); chunks of one row group run back to back (L2 reuse).
# Weights: a lossless natural-k fragment repack of the same NVFP4 bytes (_ckw_repack_one): per 16-row block and k64
# step, lane (g, tig) holds one uint4 = 4 k16 slices, each word = 8 E2M1 codes placed for the fx decode bit trick
# (a0 = rows g / k 2tig..+1, a1 = row g+8, a2 = row g / k +8, a3 = row g+8 / k +8: the m16n8k16 / wgmma A fragment);
# scales: 64 B per (16-row block, k64): [g][slice][row g, row g+8] (E4M3 bytes as given).
# Off Hopper (the local sm_120 test GPU) every wgmma runs as mma.sync m16n8k16 over the same smem tile and the same
# accumulator layout, so everything except the wgmma instruction itself is testable locally (bf16 r5 "wg" pattern).
_CKW_CUDA = r"""
namespace ckw {
constexpr int HD = 4096;
constexpr int NK64 = 64;
#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define CKW_HOPPER 1
#else
#define CKW_HOPPER 0
#endif
#define KDEV __device__ __forceinline__

KDEV void cp_async16(uint32_t saddr, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(saddr), "l"(g) : "memory");
}
KDEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
KDEV void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
KDEV uint4 lds128(uint32_t saddr) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(saddr) : "memory");
  return r;
}
KDEV uint2 lds64(uint32_t saddr) {
  uint2 r;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "r"(saddr) : "memory");
  return r;
}
KDEV uint32_t lds32(uint32_t saddr) {
  uint32_t r;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(saddr) : "memory");
  return r;
}
KDEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
KDEV uint32_t hmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
// fx decode (MoE track layout L11): a0 = q&M, a1 = (q<<3)&M, a2 = mag(q<<6)|sign(q<<1), a3 = mag(q>>3)|sign(q<<2)
KDEV void dequant(uint32_t q, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t M = 0x81C081C0u, MM = 0x01C001C0u, MS = 0x80008000u;
  a0 = q & M;
  a1 = (q << 3) & M;
  a2 = ((q << 6) & MM) | ((q << 1) & MS);
  a3 = ((q >> 3) & MM) | ((q << 2) & MS);
}
KDEV uint32_t sel_word(const uint4& v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w)); }
// fast scale path (every scale byte 0 or a positive normal E4M3): bytes {2cp, 2cp+1} -> bf16x2 {S_g}, {S_g8}
KDEV void scale2x(uint32_t sw, int cp, uint32_t& Sg, uint32_t& Sg8) {
  const uint32_t x = __byte_perm(sw, 0u, cp ? 0x4342u : 0x4140u);
  const uint32_t t = x * 16u + 0x77007700u;
  __nv_bfloat162 tt = *reinterpret_cast<const __nv_bfloat162*>(&t);
  __nv_bfloat162 lo = __low2bfloat162(tt), hi = __high2bfloat162(tt);
  Sg = *reinterpret_cast<uint32_t*>(&lo);
  Sg8 = *reinterpret_cast<uint32_t*>(&hi);
}
template <int N>
KDEV void fence_f(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+f"(d[i])::"memory");
}
template <int RW>
KDEV void fence_a(uint32_t (&a)[RW][4][4]) {
#pragma unroll
  for (int r = 0; r < RW; r++)
#pragma unroll
    for (int s = 0; s < 4; s++)
#pragma unroll
      for (int e = 0; e < 4; e++) asm volatile("" : "+r"(a[r][s][e])::"memory");
}

#if CKW_HOPPER
KDEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
KDEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
KDEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
// K-major operand tile in smem, 128B swizzle, rows of 128 B, 8-row groups 1024 B apart (SBO), tile 1024-B aligned
KDEV uint64_t wg_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
@@WGRS@@
template <int N>
KDEV void wgrs(float* d, const uint32_t* a, uint64_t db) {
  if constexpr (N == 16) wgrs_n16(d, a, db);
  else if constexpr (N == 32) wgrs_n32(d, a, db);
  else if constexpr (N == 64) wgrs_n64(d, a, db);
  else if constexpr (N == 128) wgrs_n128(d, a, db);
  else wgrs_n256(d, a, db);
}
#else
KDEV void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

struct Args {
  const int* plan;            // [0] active experts na; [1 + 3j ..]: (expert, count, start) by count desc
  const int* xrow;            // K1: token of each expert-sorted position
  const uint4* wq;            // codes [E][nrb][64][32] uint4
  const uint4* wsf;           // scales [E][nrb][64][4] uint4 (64 B per (row block, k64))
  const float* gsc;           // [E] global scale * 256
  const __nv_bfloat16* x;     // K1: pn [T, HD]; K2: inter [P, HD]
  void* out;                  // K1: inter bf16 [P, HD]; K2: y fp32 [P, HD]
  int* ctr;                   // dynamic task counter (zeroed by ck_setup)
  int nrb;                    // 16-row blocks per expert
};

template <int NCW, int RW, int NTMAX>
struct Cfg {
  static constexpr int NTH = NCW * 128;
  static constexpr int RBC = NCW * RW * 4;  // 16-row blocks per task
  static constexpr int XB = NTMAX * 128;    // x tile bytes per stage
  static constexpr int WB = RBC * 512;      // code bytes per stage
  static constexpr int SB = RBC * 64;       // scale bytes per stage
  static constexpr int STB = ((XB + WB + SB + 1023) / 1024) * 1024;
};

// one task: RBC row blocks x cn (<= NTC) routes (positions start ..) over the full K, then the epilogue
template <int NCW, int RW, int NTC, int NTMAX, int S, bool GATED>
KDEV void ckw_pass(const Args& a, uint32_t sbase, int e, int cn, int start, int rbt0, float gs) {
  using C = Cfg<NCW, RW, NTMAX>;
  constexpr int NTH = C::NTH, XB = C::XB, WB = C::WB, STB = C::STB;
  constexpr int P = S - 2;  // stages in flight ahead of the one being consumed (slot k-2 is refilled at step k)
  constexpr int XCH = (NTC * 8 + NTH - 1) / NTH;
  static_assert(S >= 4 && NK64 % 2 == 0, "stages");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int cw = warp >> 2, w4 = warp & 3;
  const int g = lane >> 2, tig = lane & 3;
  const __nv_bfloat16* xsrc[XCH];
  uint32_t xdst[XCH];
#pragma unroll
  for (int i = 0; i < XCH; i++) {
    const int ch = tid + i * NTH;
    const int n = ch >> 3, cc = ch & 7;
    xsrc[i] = nullptr;
    xdst[i] = (uint32_t)(n * 128 + ((cc ^ (n & 7)) << 4));
    if (ch < NTC * 8 && n < cn) {
      const int pos = start + n;
      const int row = GATED ? __ldg(a.xrow + pos) : pos;
      xsrc[i] = a.x + (size_t)row * HD + cc * 8;
    }
  }
  const uint4* wq[RW];
  const uint4* wsc[RW];
#pragma unroll
  for (int r = 0; r < RW; r++) {
    const int rb = rbt0 + (cw * RW + r) * 4 + w4;
    wq[r] = a.wq + ((size_t)e * a.nrb + rb) * (NK64 * 32) + lane;
    wsc[r] = a.wsf + ((size_t)e * a.nrb + rb) * (NK64 * 4) + (lane & 3);
  }
  auto issue = [&](int k, int slot) {
    const uint32_t st = sbase + (uint32_t)(slot * STB);
#pragma unroll
    for (int i = 0; i < XCH; i++)
      if (xsrc[i] != nullptr) cp_async16(st + xdst[i], xsrc[i] + k * 64);
#pragma unroll
    for (int r = 0; r < RW; r++) {
      const int bi = (cw * RW + r) * 4 + w4;
      cp_async16(st + (uint32_t)(XB + bi * 512 + lane * 16), wq[r] + k * 32);
      if (lane < 4) cp_async16(st + (uint32_t)(XB + WB + bi * 64 + lane * 16), wsc[r] + k * 4);
    }
  };
  float acc[RW][NTC / 2];
#pragma unroll
  for (int r = 0; r < RW; r++)
#pragma unroll
    for (int i = 0; i < NTC / 2; i++) acc[r][i] = 0.f;
  uint32_t A0[RW][4][4], A1[RW][4][4];
#pragma unroll
  for (int i = 0; i < P; i++) {
    issue(i, i);
    cp_commit();
  }
  auto step = [&](int k, uint32_t (&A)[RW][4][4], uint32_t (&Ap)[RW][4][4]) {
    cp_wait<P - 1>();
    fence_async_smem();  // this thread's cp.async writes of stage k -> visible to the async proxy (wgmma)
    __syncthreads();     // stage k complete for every thread; every warpgroup is past step k-1's wait<1> (k-2 done)
    if (k + P < NK64) issue(k + P, (k + P) % S);
    cp_commit();
    const uint32_t st = sbase + (uint32_t)((k % S) * STB);
#pragma unroll
    for (int r = 0; r < RW; r++) {
      const int bi = (cw * RW + r) * 4 + w4;
      const uint4 wv = lds128(st + (uint32_t)(XB + bi * 512 + lane * 16));
      const uint2 sv = lds64(st + (uint32_t)(XB + WB + bi * 64 + g * 8));
#pragma unroll
      for (int s = 0; s < 4; s++) {
        uint32_t Sg, Sg8, a0, a1, a2, a3;
        scale2x(s < 2 ? sv.x : sv.y, s & 1, Sg, Sg8);
        dequant(sel_word(wv, s), a0, a1, a2, a3);
        A[r][s][0] = hmul2(a0, Sg);
        A[r][s][1] = hmul2(a1, Sg8);
        A[r][s][2] = hmul2(a2, Sg);
        A[r][s][3] = hmul2(a3, Sg8);
      }
    }
#if CKW_HOPPER
    wg_fence();
#pragma unroll
    for (int s = 0; s < 4; s++) {
      const uint64_t db = wg_desc(st + (uint32_t)(s * 32));
#pragma unroll
      for (int r = 0; r < RW; r++) wgrs<NTC>(acc[r], A[r][s], db);
    }
    wg_commit();
    wg_wait<1>();
    fence_a<RW>(Ap);  // step k-1's A fragments were live until its wgmma group completed
#else
#pragma unroll
    for (int s = 0; s < 4; s++) {
#pragma unroll
      for (int j = 0; j < NTC / 8; j++) {
        if (j * 8 < cn) {
          const int n = j * 8 + g;
          const uint32_t rowb = st + (uint32_t)(n * 128 + tig * 4);
          const uint32_t b0 = lds32(rowb + (uint32_t)(((2 * s) ^ (n & 7)) << 4));
          const uint32_t b1 = lds32(rowb + (uint32_t)(((2 * s + 1) ^ (n & 7)) << 4));
#pragma unroll
          for (int r = 0; r < RW; r++) mma16816(&acc[r][4 * j], A[r][s][0], A[r][s][1], A[r][s][2], A[r][s][3], b0, b1);
        }
      }
    }
    (void)Ap;
#endif
  };
#pragma unroll 1
  for (int k = 0; k < NK64; k += 2) {
    step(k, A0, A1);
    step(k + 1, A1, A0);
  }
#if CKW_HOPPER
  wg_wait<0>();
#pragma unroll
  for (int r = 0; r < RW; r++) fence_f<NTC / 2>(acc[r]);
  fence_a<RW>(A0);
  fence_a<RW>(A1);
#endif
  cp_wait<0>();
  // epilogue: rows g (gate / out row) and g + 8 (up / out row + 8) of each row block, tokens 8j + 2 tig + h
#pragma unroll
  for (int r = 0; r < RW; r++) {
    const int rb = rbt0 + (cw * RW + r) * 4 + w4;
#pragma unroll
    for (int j = 0; j < NTC / 8; j++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int idx = j * 8 + 2 * tig + h;
        if (idx < cn) {
          const size_t pos = (size_t)(start + idx);
          if (GATED) {
            const float gt = acc[r][4 * j + h] * gs, up = acc[r][4 * j + 2 + h] * gs;
            const float v = gt / (1.f + __expf(-gt)) * up;
            reinterpret_cast<__nv_bfloat16*>(a.out)[pos * HD + rb * 8 + g] = __float2bfloat16_rn(v);
          } else {
            float* y = reinterpret_cast<float*>(a.out) + pos * HD + rb * 16 + g;
            y[0] = acc[r][4 * j + h] * gs;
            y[8] = acc[r][4 * j + 2 + h] * gs;
          }
        }
      }
    }
  }
}

// task loop: task t -> active expert j (by count desc), then (row group, token chunk) with the chunk fastest, so the
// chunks of one row group (same weights) run back to back
template <int NCW, int RW, int NTMAX, int S, bool GATED>
__global__ void __launch_bounds__(NCW * 128, 1) ckw_gemm(Args a) {
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ int s_t[4];
  using C = Cfg<NCW, RW, NTMAX>;
  const int tid = threadIdx.x;
  const uint32_t sbase = ((uint32_t)__cvta_generic_to_shared(smem) + 1023u) & ~1023u;
  const int na = a.plan[0];
  const int tpe = a.nrb / C::RBC;
  while (true) {
    __syncthreads();  // every warp is done with the previous task's stages and s_t
    if (tid == 0) {
      int t = atomicAdd(a.ctr, 1);
      int j = 0, nch = 0;
      for (; j < na; j++) {
        nch = (a.plan[2 + 3 * j] + NTMAX - 1) / NTMAX;
        if (t < nch * tpe) break;
        t -= nch * tpe;
      }
      s_t[0] = j;
      s_t[1] = j < na ? t / nch : 0;
      s_t[2] = j < na ? t - (t / nch) * nch : 0;
    }
    __syncthreads();
    const int j = s_t[0];
    if (j >= na) break;
    const int rbg = s_t[1], ci = s_t[2];
    const int e = a.plan[1 + 3 * j], cnt = a.plan[2 + 3 * j], start = a.plan[3 + 3 * j];
    const float gs = a.gsc[e];
    const int c0 = ci * NTMAX;
    const int cn = min(cnt - c0, NTMAX);
    const int rbt0 = rbg * C::RBC;
    if constexpr (NTMAX >= 256) {
      if (cn > 128) { ckw_pass<NCW, RW, 256, NTMAX, S, GATED>(a, sbase, e, cn, start + c0, rbt0, gs); continue; }
    }
    if constexpr (NTMAX >= 128) {
      if (cn > 64) { ckw_pass<NCW, RW, 128, NTMAX, S, GATED>(a, sbase, e, cn, start + c0, rbt0, gs); continue; }
    }
    if constexpr (NTMAX >= 64) {
      if (cn > 32) { ckw_pass<NCW, RW, 64, NTMAX, S, GATED>(a, sbase, e, cn, start + c0, rbt0, gs); continue; }
    }
    if (cn > 16) ckw_pass<NCW, RW, 32, NTMAX, S, GATED>(a, sbase, e, cn, start + c0, rbt0, gs);
    else ckw_pass<NCW, RW, 16, NTMAX, S, GATED>(a, sbase, e, cn, start + c0, rbt0, gs);
  }
}
}  // namespace ckw

typedef void (*CkwFn)(ckw::Args);
struct CkwVariant { CkwFn fn; int ncw, rw, nt, s, gated; };
static const CkwVariant CKW_VARIANTS[] = {
@@CKW_VARIANTS@@
};
static const int CKW_NVAR = sizeof(CKW_VARIANTS) / sizeof(CKW_VARIANTS[0]);

static int ckw_smem(int vi) {
  const CkwVariant& v = CKW_VARIANTS[vi];
  const int rbc = v.ncw * v.rw * 4;
  const int stb = ((v.nt * 128 + rbc * 576 + 1023) / 1024) * 1024;
  return v.s * stb + 1024;
}
int ckw_num_variants() { return CKW_NVAR; }
std::vector<int64_t> ckw_variant_info(int64_t vi) {
  const CkwVariant& v = CKW_VARIANTS[vi];
  cudaFuncAttributes at;
  cudaFuncGetAttributes(&at, (const void*)v.fn);
  return {(int64_t)v.ncw, (int64_t)v.rw, (int64_t)v.nt, (int64_t)v.s, (int64_t)v.gated, (int64_t)ckw_smem((int)vi),
          (int64_t)at.numRegs, (int64_t)at.localSizeBytes};
}
int ckw_prepare_variant(int64_t vi) {
  const CkwVariant& v = CKW_VARIANTS[vi];
  const int sm = ckw_smem((int)vi);
  if (cudaFuncSetAttribute((const void*)v.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, sm) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  int nb = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)v.fn, v.ncw * 128, sm) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return nb;
}
void ckw_gemm(int64_t vi, int64_t grid, torch::Tensor plan, torch::Tensor xrow, torch::Tensor wq, torch::Tensor wsf,
              torch::Tensor gsc, torch::Tensor x, torch::Tensor out, torch::Tensor ctr, int64_t nrb) {
  const CkwVariant& v = CKW_VARIANTS[vi];
  ckw::Args a;
  a.plan = plan.data_ptr<int>();
  a.xrow = xrow.data_ptr<int>();
  a.wq = reinterpret_cast<const uint4*>(wq.data_ptr());
  a.wsf = reinterpret_cast<const uint4*>(wsf.data_ptr());
  a.gsc = gsc.data_ptr<float>();
  a.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  a.out = out.data_ptr();
  a.ctr = ctr.data_ptr<int>();
  a.nrb = (int)nrb;
  auto st = at::cuda::getCurrentCUDAStream();
  v.fn<<<(int)grid, v.ncw * 128, ckw_smem((int)vi), st>>>(a);
}
"""
_CKW_PYBIND = r"""
m.def("ckw_num_variants", &ckw_num_variants);
m.def("ckw_variant_info", &ckw_variant_info);
m.def("ckw_prepare_variant", &ckw_prepare_variant);
m.def("ckw_gemm", &ckw_gemm);
"""


def _ckw_gen_rs():
    """RS wgmma wrappers: D[64 x N] += A[64 x 16] (bf16, 4 registers per thread) * B[N x 16]^T (K-major smem)."""
    src = []
    for n in (16, 32, 64, 128, 256):
        nr = n // 2
        regs = ", ".join("%" + str(i) for i in range(nr))
        cons = ", ".join('"+f"(d[' + str(i) + '])' for i in range(nr))
        src.append(
            "KDEV void wgrs_n" + str(n) + "(float* d, const uint32_t* a, uint64_t db) {\n"
            '  asm volatile("wgmma.mma_async.sync.aligned.m64n' + str(n) + 'k16.f32.bf16.bf16 {' + regs + '}, {%'
            + str(nr) + ", %" + str(nr + 1) + ", %" + str(nr + 2) + ", %" + str(nr + 3) + "}, %" + str(nr + 4)
            + ', 1, 1, 1, 0;\\n"\n'
            "               : " + cons + '\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));\n}\n')
    return "\n".join(src)


# (ncw consumer warpgroups, rw 64-row blocks per warpgroup, ntmax tokens per task, stages, gated)
CKW_VARIANTS = [(2, 1, 128, 8, 1), (2, 1, 128, 8, 0), (2, 1, 256, 5, 1), (2, 1, 256, 5, 0)]
CKW_SMEM_LOCAL = None  # set by tests: drop variants above this smem (sm_120: 99 KB)


def _ckw_source():
    lines = []
    for ncw, rw, nt, s, gated in CKW_VARIANTS:
        lines.append(f"  {{(CkwFn)ckw::ckw_gemm<{ncw},{rw},{nt},{s},{'true' if gated else 'false'}>, {ncw}, {rw}, "
                     f"{nt}, {s}, {gated}}},")
    return _CKW_CUDA.replace("@@WGRS@@", _ckw_gen_rs()).replace("@@CKW_VARIANTS@@", "\n".join(lines))


def _ckw_repack_one(w, sf, gated):
    """w uint8 [R, K/2] (two E2M1 per byte, low nibble first), sf e4m3 [R, K/16] -> (codes int32 [nrb, 64, 32, 4],
    scales uint8 [nrb, 64, 64]). Lossless permutation of the NVFP4 bytes (rows in fx order: gated blocks = 8 gate +
    8 up rows); codes of groups whose scale is 0 are zeroed (their values are 0)."""
    R, K2 = w.shape
    K = K2 * 2
    assert K == 4096
    dev = w.device
    order = _fx_row_order(R, gated, dev)
    w = w[order]
    sfb = sf.view(torch.uint8)[order]
    codes = torch.stack((w & 0xF, w >> 4), dim=-1).reshape(R, K)
    codes = codes * (sfb != 0).repeat_interleave(16, dim=1).to(torch.uint8)
    nrb = R // 16
    # k = 64 q + 16 s + 8 hk + 2 tig + e ; row m = 8 mh + g
    c = codes.view(nrb, 2, 8, 64, 4, 2, 4, 2)                 # rb, mh, g, q, s, hk, tig, e
    c = c.permute(0, 3, 2, 6, 4, 1, 5, 7).reshape(nrb, 64, 32, 4, 8).to(torch.int64)  # rb, q, lane, s, (mh, hk, e)
    word = torch.zeros((nrb, 64, 32, 4), dtype=torch.int64, device=dev)
    for mh in range(2):
        for hk in range(2):
            for e in range(2):
                o = 2 * hk + mh  # a0 (g, k), a1 (g+8, k), a2 (g, k+8), a3 (g+8, k+8)
                code = c[..., mh * 4 + hk * 2 + e]
                for b in range(4):
                    word |= ((code >> b) & 1) << _FX_POS[o][e][b]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32).contiguous()
    s = sfb.view(nrb, 2, 8, 64, 4).permute(0, 3, 2, 4, 1).reshape(nrb, 64, 64).contiguous()  # rb, q, (g, s, mh)
    return word, s


def _ckw_repack(weights, start, count):
    out = {}
    for name, gated in (("w13", True), ("w2", False)):
        q_l, s_l = [], []
        for e in range(start, start + count):
            q, s = _ckw_repack_one(weights[name][e], weights[name + "_sf"][e], gated)
            q_l.append(q)
            s_l.append(s)
        out[name + "_q"] = torch.stack(q_l).contiguous()
        out[name + "_s"] = torch.stack(s_l).contiguous()
        out[name + "_nrb"] = q_l[0].shape[0]
        del q_l, s_l
    return out


_CKW = {}


def _ckw_y(x, lidc, state, thr, v1, v2, nsm=0):
    """Experts with 0 < cnt <= thr through the ckw pair -> (y_c FP32 [P, H] by position, gs2 applied; posc [T * TOPK]
    route -> position or -1). x = pn [T, H] BF16. Setup / scatter: the ck module's kernels (same plan format)."""
    ext = _CK["ext"]
    T = x.shape[0]
    n_routes = T * TOPK
    dev = x.device
    P = min(n_routes, N_LOCAL * thr)
    plan = torch.empty(1 + 3 * N_LOCAL, dtype=torch.int32, device=dev)
    pe = torch.empty(2 * N_LOCAL, dtype=torch.int32, device=dev)
    cur = torch.empty(N_LOCAL, dtype=torch.int32, device=dev)
    ctr = torch.empty(2, dtype=torch.int32, device=dev)
    xrow = torch.empty(P, dtype=torch.int32, device=dev)
    posc = torch.empty(n_routes, dtype=torch.int32, device=dev)
    inter = torch.empty((P, D_EXPERT), dtype=torch.bfloat16, device=dev)
    y = torch.empty((P, D_EXPERT), dtype=torch.float32, device=dev)
    ext.setup(state["cnt"], thr, plan, pe, cur, ctr)
    ext.scatter(lidc, pe, cur, xrow, posc)
    nsm = nsm or _num_sms(dev)
    occ = _CKW["occ"]
    ext.ckw_gemm(v1, nsm * max(1, occ[v1]), plan, xrow, state["kw_w13_q"], state["kw_w13_s"], state["fx_w13_gs"],
                 x, inter, ctr[0:1], state["kw_w13_nrb"])
    ext.ckw_gemm(v2, nsm * max(1, occ[v2]), plan, xrow, state["kw_w2_q"], state["kw_w2_s"], state["fx_w2_gs"],
                 inter, y, ctr[1:2], state["kw_w2_nrb"])
    return y, posc


# ------------------------------------------------------------------ ckw2: warp-specialized ckw (lab4 PR1: the ck-style
# cp.async ring with one block barrier per k64 step streams only ~1.7 TB/s even without any MMA). One producer warp
# (lane 0) feeds an S-stage mbarrier ring: x tile = one TMA 2-D box (64 k x NTC rows, 128B swizzle) of the
# position-ordered activations (K1: a gather of pn by xrow; K2: inter), weights = 1-D bulk copies of contiguous
# (8 row blocks x k64) code / scale chunks. NCW consumer warpgroups: decode + RS-wgmma, release a stage once the
# wgmma that read it completed. Task meta travels with the stage (an end marker stops the consumers).
_CKW2_CUDA = r"""
#include <cuda.h>
namespace ckw2 {
using namespace ckw;
constexpr int GR = 8;  // 16-row blocks per bulk group (contiguous 4 KB codes + 512 B scales per k64)
constexpr long long TIMEOUT = 1ll << 31;

KDEV uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
KDEV void mb_init(uint32_t bar, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt) : "memory");
}
KDEV void mb_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
KDEV void mb_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
KDEV uint32_t mb_try(uint32_t bar, uint32_t ph) {
  uint32_t ok;
  asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}"
               : "=r"(ok) : "r"(bar), "r"(ph) : "memory");
  return ok;
}
// bounded wait: a broken pipeline sets the error flag and the kernel finishes (garbage, rejected by the self-test)
KDEV void mb_wait(uint32_t bar, uint32_t ph, int* err, bool& dead) {
  if (dead || mb_try(bar, ph)) return;
  const long long t0 = clock64();
  while (!mb_try(bar, ph)) {
    if (clock64() - t0 > TIMEOUT) { dead = true; atomicOr(err, 1); return; }
  }
}
KDEV void tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
KDEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
KDEV int ntc_class(int cn, int ntmax) {
  return (cn > 128 && ntmax >= 256) ? 256 : (cn > 64 && ntmax >= 128) ? 128 : (cn > 32 && ntmax >= 64) ? 64 : (cn > 16) ? 32 : 16;
}

struct Args2 {
  const int* plan;     // [0] active experts na; [1 + 3j ..]: (expert, count, start) by count desc
  const uint8_t* wq;   // codes [E][ngr][64][GR * 512]
  const uint8_t* wsf;  // scales [E][ngr][64][GR * 64]
  const float* gsc;    // [E] global scale * 256
  void* out;           // K1: inter bf16 [P, HD]; K2: y fp32 [P, HD]
  int* ctr;            // dynamic task counter (zeroed by ck_setup)
  int* err;            // pipeline timeout flag
  int nrb;             // 16-row blocks per expert
};

template <int NCW, int RW, int NTC, int NTMAX, int S, bool GATED>
KDEV void consume(const Args2& a, uint32_t sbase, uint32_t full0, uint32_t empty0, int& s, uint32_t& ph, bool& dead,
                  int e, int cn, int start, int rbt0) {
  using C = Cfg<NCW, RW, NTMAX>;
  constexpr int XB = C::XB, WB = C::WB, STB = C::STB;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int cw = warp >> 2, w4 = warp & 3;
  const int g = lane >> 2, tig = lane & 3;
  const float gs = a.gsc[e];
  float acc[RW][NTC / 2];
#pragma unroll
  for (int r = 0; r < RW; r++)
#pragma unroll
    for (int i = 0; i < NTC / 2; i++) acc[r][i] = 0.f;
  uint32_t A0[RW][4][4], A1[RW][4][4];
  int prev = -1;
  auto step = [&](int k, uint32_t (&A)[RW][4][4], uint32_t (&Ap)[RW][4][4]) {
    if (k > 0) mb_wait(full0 + 8 * s, ph, a.err, dead);  // (step 0: waited by the task loop)
    const uint32_t st = sbase + (uint32_t)(s * STB);
#pragma unroll
    for (int r = 0; r < RW; r++) {
      const int bi = (cw * RW + r) * 4 + w4;
      const uint4 wv = lds128(st + (uint32_t)(XB + bi * 512 + lane * 16));
      const uint2 sv = lds64(st + (uint32_t)(XB + WB + bi * 64 + g * 8));
#pragma unroll
      for (int q = 0; q < 4; q++) {
        uint32_t Sg, Sg8, a0, a1, a2, a3;
        scale2x(q < 2 ? sv.x : sv.y, q & 1, Sg, Sg8);
        dequant(sel_word(wv, q), a0, a1, a2, a3);
        A[r][q][0] = hmul2(a0, Sg);
        A[r][q][1] = hmul2(a1, Sg8);
        A[r][q][2] = hmul2(a2, Sg);
        A[r][q][3] = hmul2(a3, Sg8);
      }
    }
#if CKW_HOPPER
    wg_fence();
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const uint64_t db = wg_desc(st + (uint32_t)(q * 32));
#pragma unroll
      for (int r = 0; r < RW; r++) wgrs<NTC>(acc[r], A[r][q], db);
    }
    wg_commit();
    wg_wait<1>();
    fence_a<RW>(Ap);
#else
#pragma unroll
    for (int q = 0; q < 4; q++) {
#pragma unroll
      for (int j = 0; j < NTC / 8; j++) {
        if (j * 8 < cn) {
          const int n = j * 8 + g;
          const uint32_t rowb = st + (uint32_t)(n * 128 + tig * 4);
          const uint32_t b0 = lds32(rowb + (uint32_t)(((2 * q) ^ (n & 7)) << 4));
          const uint32_t b1 = lds32(rowb + (uint32_t)(((2 * q + 1) ^ (n & 7)) << 4));
#pragma unroll
          for (int r = 0; r < RW; r++) mma16816(&acc[r][4 * j], A[r][q][0], A[r][q][1], A[r][q][2], A[r][q][3], b0, b1);
        }
      }
    }
    (void)Ap;
#endif
    if (prev >= 0) mb_arrive(empty0 + 8 * prev);  // the previous stage's wgmma group has completed
    prev = s;
    if (++s == S) { s = 0; ph ^= 1u; }
  };
#pragma unroll 1
  for (int k = 0; k < NK64; k += 2) {
    step(k, A0, A1);
    step(k + 1, A1, A0);
  }
#if CKW_HOPPER
  wg_wait<0>();
#pragma unroll
  for (int r = 0; r < RW; r++) fence_f<NTC / 2>(acc[r]);
  fence_a<RW>(A0);
  fence_a<RW>(A1);
#endif
  mb_arrive(empty0 + 8 * prev);
#pragma unroll
  for (int r = 0; r < RW; r++) {
    const int rb = rbt0 + (cw * RW + r) * 4 + w4;
#pragma unroll
    for (int j = 0; j < NTC / 8; j++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int idx = j * 8 + 2 * tig + h;
        if (idx < cn) {
          const size_t pos = (size_t)(start + idx);
          if (GATED) {
            const float gt = acc[r][4 * j + h] * gs, up = acc[r][4 * j + 2 + h] * gs;
            const float v = gt / (1.f + __expf(-gt)) * up;
            reinterpret_cast<__nv_bfloat16*>(a.out)[pos * HD + rb * 8 + g] = __float2bfloat16_rn(v);
          } else {
            float* y = reinterpret_cast<float*>(a.out) + pos * HD + rb * 16 + g;
            y[0] = acc[r][4 * j + h] * gs;
            y[8] = acc[r][4 * j + 2 + h] * gs;
          }
        }
      }
    }
  }
}

template <int NCW, int RW, int NTMAX, int S, bool GATED>
__global__ void __launch_bounds__(NCW * 128 + 32, 1)
ckw2_gemm(const __grid_constant__ CUtensorMap m16, const __grid_constant__ CUtensorMap m32,
          const __grid_constant__ CUtensorMap m64, const __grid_constant__ CUtensorMap m128,
          const __grid_constant__ CUtensorMap m256, Args2 a) {
  using C = Cfg<NCW, RW, NTMAX>;
  constexpr int RBC = C::RBC, XB = C::XB, WB = C::WB, STB = C::STB;
  static_assert(RBC % GR == 0, "task rows must be whole bulk groups");
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t bars[2 * S];
  __shared__ int4 meta[S];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t sbase = (su32(smem) + 1023u) & ~1023u;
  const uint32_t full0 = su32(&bars[0]), empty0 = su32(&bars[S]);
  if (tid == 0) {
    for (int i = 0; i < S; i++) {
      mb_init(full0 + 8 * i, 1);
      mb_init(empty0 + 8 * i, NCW * 128);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();
  const int na = a.plan[0];
  const int tpe = a.nrb / RBC;
  const int ngr = a.nrb / GR;
  bool dead = false;
  if (warp == NCW * 4) {  // producer warp: lane 0 drives the ring
    if (lane == 0) {
      int s = 0;
      uint32_t ph = 0;
      while (true) {
        int t = atomicAdd(a.ctr, 1);
        int j = 0, nch = 1;
        for (; j < na; j++) {
          nch = (a.plan[2 + 3 * j] + NTMAX - 1) / NTMAX;
          if (t < nch * tpe) break;
          t -= nch * tpe;
        }
        const bool end = j >= na;
        int e = 0, cn = 0, start = 0, rbg = 0, ntc = 16;
        if (!end) {
          rbg = t / nch;
          const int ci = t - rbg * nch;
          e = a.plan[1 + 3 * j];
          const int cnt = a.plan[2 + 3 * j];
          cn = min(cnt - ci * NTMAX, NTMAX);
          start = a.plan[3 + 3 * j] + ci * NTMAX;
          ntc = ntc_class(cn, NTMAX);
        }
        const CUtensorMap* m = ntc == 16 ? &m16 : ntc == 32 ? &m32 : ntc == 64 ? &m64 : ntc == 128 ? &m128 : &m256;
        const uint8_t* wq = a.wq + ((size_t)e * ngr + (size_t)rbg * (RBC / GR)) * (NK64 * GR * 512);
        const uint8_t* ws = a.wsf + ((size_t)e * ngr + (size_t)rbg * (RBC / GR)) * (NK64 * GR * 64);
        for (int k = 0; k < (end ? 1 : NK64); k++) {
          mb_wait(empty0 + 8 * s, ph ^ 1u, a.err, dead);
          meta[s] = end ? make_int4(-1, 0, 0, 0) : make_int4(e, cn, start, rbg * RBC);
          const uint32_t fb = full0 + 8 * s, dst = sbase + (uint32_t)(s * STB);
          if (end) {
            mb_arrive(fb);
          } else {
            mb_expect(fb, (uint32_t)(ntc * 128 + RBC * 576));
            tma2d(dst, m, fb, k * 64, start);
#pragma unroll
            for (int gq = 0; gq < RBC / GR; gq++) {
              bulk_g2s(dst + (uint32_t)(XB + gq * GR * 512), wq + ((size_t)gq * NK64 + k) * (GR * 512), GR * 512, fb);
              bulk_g2s(dst + (uint32_t)(XB + WB + gq * GR * 64), ws + ((size_t)gq * NK64 + k) * (GR * 64), GR * 64, fb);
            }
          }
          if (++s == S) { s = 0; ph ^= 1u; }
        }
        if (end) break;
      }
    }
    return;
  }
  int s = 0;
  uint32_t ph = 0;
  while (true) {
    mb_wait(full0 + 8 * s, ph, a.err, dead);
    const int4 mt = meta[s];
    if (mt.x < 0 || dead) break;
    const int e = mt.x, cn = mt.y, start = mt.z, rbt0 = mt.w;
    const int ntc = ntc_class(cn, NTMAX);
    if constexpr (NTMAX >= 256) {
      if (ntc == 256) { consume<NCW, RW, 256, NTMAX, S, GATED>(a, sbase, full0, empty0, s, ph, dead, e, cn, start, rbt0); continue; }
    }
    if constexpr (NTMAX >= 128) {
      if (ntc == 128) { consume<NCW, RW, 128, NTMAX, S, GATED>(a, sbase, full0, empty0, s, ph, dead, e, cn, start, rbt0); continue; }
    }
    if constexpr (NTMAX >= 64) {
      if (ntc == 64) { consume<NCW, RW, 64, NTMAX, S, GATED>(a, sbase, full0, empty0, s, ph, dead, e, cn, start, rbt0); continue; }
    }
    if (ntc == 32) consume<NCW, RW, 32, NTMAX, S, GATED>(a, sbase, full0, empty0, s, ph, dead, e, cn, start, rbt0);
    else consume<NCW, RW, 16, NTMAX, S, GATED>(a, sbase, full0, empty0, s, ph, dead, e, cn, start, rbt0);
  }
}

// K1 activations in position order: xg[pos] = x[xrow[pos]] for pos < total (= start + count of local expert 31)
__global__ void ckw2_gather(const int* __restrict__ xrow, const int* __restrict__ pe, const uint4* __restrict__ x,
                            uint4* __restrict__ xg, int P) {
  const int pos = blockIdx.x;
  const int total = pe[31] + pe[63];
  if (pos >= total || pos >= P) return;
  const uint4* src = x + (size_t)xrow[pos] * (HD / 8);
  uint4* dst = xg + (size_t)pos * (HD / 8);
  for (int i = threadIdx.x; i < HD / 8; i += blockDim.x) dst[i] = src[i];
}
}  // namespace ckw2

typedef void (*Ckw2Fn)(const CUtensorMap, const CUtensorMap, const CUtensorMap, const CUtensorMap, const CUtensorMap,
                       ckw2::Args2);
struct Ckw2Variant { Ckw2Fn fn; int ncw, rw, nt, s, gated; };
static const Ckw2Variant CKW2_VARIANTS[] = {
@@CKW2_VARIANTS@@
};
static const int CKW2_NVAR = sizeof(CKW2_VARIANTS) / sizeof(CKW2_VARIANTS[0]);

typedef CUresult (*Ckw2EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                 const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                 CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static Ckw2EncodeFn ckw2_encode_fn() {
  static Ckw2EncodeFn fn = nullptr;
  if (!fn) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) == cudaSuccess &&
        q == cudaDriverEntryPointSuccess)
      fn = (Ckw2EncodeFn)p;
    else
      cudaGetLastError();
  }
  return fn;
}
// bf16 [rows, 4096] row-major, box {64, box_rows}, 128B swizzle, rows past the end read as 0
static int ckw2_map(CUtensorMap* m, const void* ptr, uint64_t rows, uint32_t box_rows) {
  Ckw2EncodeFn enc = ckw2_encode_fn();
  if (!enc) return -1;
  cuuint64_t dims[2] = {(cuuint64_t)4096, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)(4096 * 2)};
  cuuint32_t box[2] = {(cuuint32_t)64, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {(cuuint32_t)1, (cuuint32_t)1};
  return (int)enc(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
static int ckw2_smem(int vi) {
  const Ckw2Variant& v = CKW2_VARIANTS[vi];
  const int rbc = v.ncw * v.rw * 4;
  const int stb = ((v.nt * 128 + rbc * 576 + 1023) / 1024) * 1024;
  return v.s * stb + 1024;
}
int ckw2_num_variants() { return CKW2_NVAR; }
std::vector<int64_t> ckw2_variant_info(int64_t vi) {
  const Ckw2Variant& v = CKW2_VARIANTS[vi];
  cudaFuncAttributes at;
  cudaFuncGetAttributes(&at, (const void*)v.fn);
  return {(int64_t)v.ncw, (int64_t)v.rw, (int64_t)v.nt, (int64_t)v.s, (int64_t)v.gated, (int64_t)ckw2_smem((int)vi),
          (int64_t)at.numRegs, (int64_t)at.localSizeBytes};
}
int ckw2_prepare_variant(int64_t vi) {
  const Ckw2Variant& v = CKW2_VARIANTS[vi];
  const int sm = ckw2_smem((int)vi);
  if (cudaFuncSetAttribute((const void*)v.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, sm) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  int nb = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)v.fn, v.ncw * 128 + 32, sm) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return nb;
}
void ckw2_gather(torch::Tensor xrow, torch::Tensor pe, torch::Tensor x, torch::Tensor xg) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int P = (int)xg.size(0);
  ckw2::ckw2_gather<<<P, 128, 0, st>>>(xrow.data_ptr<int>(), pe.data_ptr<int>(),
                                       reinterpret_cast<const uint4*>(x.data_ptr()), reinterpret_cast<uint4*>(xg.data_ptr()), P);
}
int64_t ckw2_gemm(int64_t vi, int64_t grid, torch::Tensor plan, torch::Tensor x, torch::Tensor wq, torch::Tensor wsf,
                  torch::Tensor gsc, torch::Tensor out, torch::Tensor ctr, torch::Tensor err, int64_t nrb) {
  const Ckw2Variant& v = CKW2_VARIANTS[vi];
  CUtensorMap mp[5];
  const int boxes[5] = {16, 32, 64, 128, 256};
  for (int i = 0; i < 5; i++) {
    const int r = ckw2_map(&mp[i], x.data_ptr(), (uint64_t)x.size(0), (uint32_t)(boxes[i] <= v.nt ? boxes[i] : 16));
    if (r) return 1000 + r;
  }
  ckw2::Args2 a;
  a.plan = plan.data_ptr<int>();
  a.wq = reinterpret_cast<const uint8_t*>(wq.data_ptr());
  a.wsf = reinterpret_cast<const uint8_t*>(wsf.data_ptr());
  a.gsc = gsc.data_ptr<float>();
  a.out = out.data_ptr();
  a.ctr = ctr.data_ptr<int>();
  a.err = err.data_ptr<int>();
  a.nrb = (int)nrb;
  auto st = at::cuda::getCurrentCUDAStream();
  v.fn<<<(int)grid, v.ncw * 128 + 32, ckw2_smem((int)vi), st>>>(mp[0], mp[1], mp[2], mp[3], mp[4], a);
  return 0;
}
"""
_CKW2_PYBIND = r"""
m.def("ckw2_num_variants", &ckw2_num_variants);
m.def("ckw2_variant_info", &ckw2_variant_info);
m.def("ckw2_prepare_variant", &ckw2_prepare_variant);
m.def("ckw2_gather", &ckw2_gather);
m.def("ckw2_gemm", &ckw2_gemm);
"""
# (ncw consumer warpgroups, rw 64-row blocks per warpgroup, ntmax tokens per task, stages, gated); ncw * rw even
CKW2_VARIANTS = [(2, 1, 128, 8, 1), (2, 1, 128, 8, 0), (1, 2, 128, 8, 1), (1, 2, 128, 8, 0), (2, 1, 256, 5, 1), (2, 1, 256, 5, 0), (2, 2, 64, 8, 1), (2, 2, 64, 8, 0)]


def _ckw2_source():
    lines = []
    for ncw, rw, nt, s, gated in CKW2_VARIANTS:
        lines.append(f"  {{(Ckw2Fn)ckw2::ckw2_gemm<{ncw},{rw},{nt},{s},{'true' if gated else 'false'}>, {ncw}, {rw}, "
                     f"{nt}, {s}, {gated}}},")
    return _CKW2_CUDA.replace("@@CKW2_VARIANTS@@", "\n".join(lines))


def _ckw2_layout(q, s):
    """natural repack (codes int32 [nrb, 64, 32, 4], scales uint8 [nrb, 64, 64]) -> bulk-group layout
    (codes [nrb / 8, 64, 8 * 512 B], scales [nrb / 8, 64, 8 * 64 B]): one contiguous chunk per (8 row blocks, k64)."""
    nrb = q.shape[0]
    qb = q.view(nrb // 8, 8, 64, 32, 4).permute(0, 2, 1, 3, 4).contiguous()
    sb = s.view(nrb // 8, 8, 64, 64).permute(0, 2, 1, 3).contiguous()
    return qb, sb


def _ckw2_y(x, lidc, state, thr, v1, v2, nsm=0):
    """_ckw_y on the warp-specialized pair: K1 reads a position-ordered gather of x (TMA), K2 reads inter (TMA)."""
    ext = _CK["ext"]
    T = x.shape[0]
    n_routes = T * TOPK
    dev = x.device
    P = min(n_routes, N_LOCAL * thr)
    plan = torch.empty(1 + 3 * N_LOCAL, dtype=torch.int32, device=dev)
    pe = torch.empty(2 * N_LOCAL, dtype=torch.int32, device=dev)
    cur = torch.empty(N_LOCAL, dtype=torch.int32, device=dev)
    ctr = torch.empty(2, dtype=torch.int32, device=dev)
    xrow = torch.empty(P, dtype=torch.int32, device=dev)
    posc = torch.empty(n_routes, dtype=torch.int32, device=dev)
    xg = torch.empty((P, D_EXPERT), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((P, D_EXPERT), dtype=torch.bfloat16, device=dev)
    y = torch.empty((P, D_EXPERT), dtype=torch.float32, device=dev)
    ext.setup(state["cnt"], thr, plan, pe, cur, ctr)
    ext.scatter(lidc, pe, cur, xrow, posc)
    ext.ckw2_gather(xrow, pe, x, xg)
    nsm = nsm or _num_sms(dev)
    occ = _CKW["occ2"]
    r1 = ext.ckw2_gemm(v1, nsm * max(1, occ[v1]), plan, xg, state["kw2_w13_q"], state["kw2_w13_s"],
                       state["fx_w13_gs"], inter, ctr[0:1], state["kw2_err"], state["kw_w13_nrb"])
    r2 = ext.ckw2_gemm(v2, nsm * max(1, occ[v2]), plan, inter, state["kw2_w2_q"], state["kw2_w2_s"],
                       state["fx_w2_gs"], y, ctr[1:2], state["kw2_err"], state["kw_w2_nrb"])
    if r1 or r2:
        raise RuntimeError(f"ckw2 launch: tensor map error {r1} {r2}")
    return y, posc

CKW2_SELFTEST = [(0, 1), (2, 3), (4, 5), (6, 7)]

CKW_SELFTEST = [(0, 1), (2, 3)]  # (K1, K2) ckw pairs the prepare self-test runs besides the tuned ones


def _ck_choice(state, T):
    """(K1 variant, K2 variant) of the ck cold path for this call's bucket, or None (fx cold path)."""
    if not state.get("ck_ok"):
        return None
    f = state.get("ck_force", "none")
    if f != "none":
        return f
    c = state["tuned"].get(("ck", _t_bucket(T)))
    if c is not None and c[0] in ("w", "w2") and tuple(c[:3]) not in state.get("ckw_good", ()):
        c = state["tuned"].get(("ck_nw", _t_bucket(T)))  # the bucket's path without ckw (r9_f2)
    return c


def _cky(x, lidc, state, thr, ckv, nsm=0):
    if ckv[0] == "w":
        return _ckw_y(x, lidc, state, thr, ckv[1], ckv[2], nsm=nsm)
    if ckv[0] == "w2":
        return _ckw2_y(x, lidc, state, thr, ckv[1], ckv[2], nsm=nsm)
    return _ck_y(x, lidc, state, thr, ckv[0], ckv[1], nsm=nsm)


def _moe_hybrid_ck(x, topk_w, lid, state, choice, ckv):
    """_moe_hybrid_fx with the cold experts through the ck pair (no compaction: ck has no token limit). ckv = (K1
    variant, K2 variant[, thr]): thr overrides the hot threshold; thr >= T (shape-only: no expert can have more
    routes than tokens) -> every local route through ck, no dequant / quack."""
    T = x.shape[0]
    n_routes = T * TOPK
    dev = x.device
    nv = 3 if ckv[0] in ("w", "w2") else 2
    thr = ckv[nv] if len(ckv) > nv else choice[1]
    out = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
    if thr >= T:
        yc, posc = _cky(x, lid, state, thr, ckv)
        _wsum_hc_kernel[(T,)](yc, yc, topk_w, lid, posc, posc, state["gs2"], state["post_expert_w"], out,
                              POST_NORM_EPS, H=D_EXPERT, TOPK_=TOPK, HOT=False, num_warps=_kwarps(state, T, "wsum", 8))
        return out
    lidc = torch.empty(n_routes, dtype=torch.int32, device=dev)
    lidh = torch.empty(n_routes, dtype=torch.int32, device=dev)
    cnth = torch.empty(N_LOCAL, dtype=torch.int32, device=dev)
    _hsplit_kernel[(triton.cdiv(n_routes, 1024),)](lid, state["cnt"], lidc, lidh, n_routes, thr, BLOCK=1024,
                                                   num_warps=4)
    _hcnt_kernel[(1,)](state["cnt"], cnth, thr, E=N_LOCAL, num_warps=1)
    ov = choice[6] if len(choice) > 6 else 0
    if ov:  # cold experts' ck pair on a second stream beside the hot dequant + quack path
        main = torch.cuda.current_stream()
        ss = state["fx_stream"]
        ss.wait_stream(main)
        with torch.cuda.stream(ss):
            yc, posc = _cky(x, lidc, state, thr, ckv, nsm=ov)
        yq, posmap = _quack_y(x, lidh, cnth, state, ("qk",) + tuple(choice[2:4]))
        main.wait_stream(ss)
        if not torch.cuda.is_current_stream_capturing():
            yc.record_stream(main)
            posc.record_stream(main)
            x.record_stream(ss)
            lidc.record_stream(ss)
    else:
        yq, posmap = _quack_y(x, lidh, cnth, state, ("qk",) + tuple(choice[2:4]))
        yc, posc = _cky(x, lidc, state, thr, ckv)
    _wsum_hc_kernel[(T,)](yq, yc, topk_w, lid, posmap, posc, state["gs2"], state["post_expert_w"], out, POST_NORM_EPS,
                          H=D_EXPERT, TOPK_=TOPK, HOT=True, num_warps=_kwarps(state, T, "wsum", 8))
    return out


def _ck_prepare(state):
    """Build the ck pair and self-test it against the fx cold path (same hybrid, same routing) at T=1100 / 3000."""
    _ck_build()
    dev = state["fx_zrow"].device
    gen = torch.Generator(device=dev).manual_seed(29)
    state["ck_ok"] = True
    worst = 0.0
    for T, counts in ((1100, (470, 206, 198, 84, 57, 36, 11, 8, 7, 6, 5, 5, 3, 2)),
                      (3000, (1819, 922, 762, 128, 127, 100, 72, 44, 36, 16, 15, 11, 8, 6, 2, 1))):
        lid, w, cnt = _lab_routing(T, counts, gen, dev)
        state["cnt"].zero_()
        state["cnt"][:N_LOCAL].copy_(cnt)
        x = (torch.randn((T, D_EXPERT), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
        ref = _moe_reference(x, w, lid, state)
        for vi in sorted({tuple(v) for k, v in state["tuned"].items() if k[0] in ("ck", "ck_nw") and not isinstance(v[0], str)}
                         | set(CK_SELFTEST)):
            if _CK["occ"][vi[0]] <= 0 or _CK["occ"][vi[1]] <= 0:
                raise RuntimeError(f"ck variant {vi} does not fit")
            out = _moe_hybrid_ck(x, w, lid, state, ("hf", 128, (128, 256, 2, 0), (128, 256, 1, 0), "b256"), vi)
            torch.cuda.synchronize()
            err = _rel(out, ref)
            worst = max(worst, err)
            if not (err < 2e-2) or not bool(torch.isfinite(out).all()):
                raise RuntimeError(f"ck self-test T={T} {vi}: rel err {err:.3e}")
        del x, ref, lid, w
    state["cnt"].zero_()
    print(f"[ck] self-test ok, worst rel err {worst:.2e}", flush=True)
    state["ckw_ok"] = False
    t_w = time.time()
    try:
        _ckw_prepare(state)
    except Exception as e:  # noqa: BLE001
        state["ckw_ok"] = False
        for k in ("kw_w13_q", "kw_w13_s", "kw_w2_q", "kw_w2_s"):
            state.pop(k, None)
        print(f"[ckw] unavailable ({type(e).__name__}): {str(e)[:400]}", flush=True)
    print(f"[ckw] prepare {time.time() - t_w:.1f}s ok={state['ckw_ok']}", flush=True)


def _ckw_prepare(state):
    """Lossless natural-k repack of the 32 local experts + self-test of every tuned / listed ckw pair against the
    torch reference (hybrid thr 128 and all-ckw), T=1100 / 3000."""
    rp = _ckw_repack(state["_weights"], 0, N_LOCAL)
    for k in ("w13_nrb", "w2_nrb"):
        state["kw_" + k] = rp[k]
    want1 = bool(CKW_SELFTEST) or any(k[0] == "ck" and v[0] == "w" for k, v in state["tuned"].items())
    want2 = bool(CKW2_SELFTEST) or any(k[0] == "ck" and v[0] == "w2" for k, v in state["tuned"].items())
    for nm in ("w13", "w2"):
        if want2:
            qb, sb = [], []
            for e in range(N_LOCAL):
                a_, b_ = _ckw2_layout(rp[nm + "_q"][e], rp[nm + "_s"][e])
                qb.append(a_)
                sb.append(b_)
            state["kw2_" + nm + "_q"] = torch.stack(qb).contiguous()
            state["kw2_" + nm + "_s"] = torch.stack(sb).contiguous()
            del qb, sb
        if want1:
            state["kw_" + nm + "_q"] = rp[nm + "_q"]
            state["kw_" + nm + "_s"] = rp[nm + "_s"]
    del rp
    torch.cuda.empty_cache()
    state["kw2_err"] = torch.zeros(4, dtype=torch.int32, device=state["fx_zrow"].device)
    dev = state["fx_zrow"].device
    gen = torch.Generator(device=dev).manual_seed(31)
    pairs = sorted({tuple(v[:3]) for k, v in state["tuned"].items() if k[0] == "ck" and v[0] in ("w", "w2")} |
                   {("w",) + tuple(p) for p in CKW_SELFTEST} | {("w2",) + tuple(p) for p in CKW2_SELFTEST})
    bad = {}
    worst = 0.0
    for T, counts in ((1100, (470, 206, 198, 84, 57, 36, 11, 8, 7, 6, 5, 5, 3, 2)),
                      (3000, (1819, 922, 762, 128, 127, 100, 72, 44, 36, 16, 15, 11, 8, 6, 2, 1))):
        lid, w, cnt = _lab_routing(T, counts, gen, dev)
        state["cnt"].zero_()
        state["cnt"][:N_LOCAL].copy_(cnt)
        x = (torch.randn((T, D_EXPERT), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
        ref = _moe_reference(x, w, lid, state)
        for p in pairs:
            occ = _CKW["occ"] if p[0] == "w" else _CKW["occ2"]
            if occ[p[1]] <= 0 or occ[p[2]] <= 0:
                bad[p] = "nofit"
                continue
            for thr in (128, 1 << 20):
                if p in bad:
                    break
                try:
                    out = _moe_hybrid_ck(x, w, lid, state, ("hf", 128, (128, 256, 2, 0), (128, 256, 1, 0), "b256"),
                                         p + (thr,))
                    torch.cuda.synchronize()
                    err = _rel(out, ref)
                    fin = bool(torch.isfinite(out).all())
                    if p[0] == "w2" and int(state["kw2_err"].max()) != 0:
                        bad[p] = f"pipeline timeout T={T} thr {thr}"
                        state["kw2_err"].zero_()
                    elif not (err < 2e-2) or not fin:
                        bad[p] = f"T={T} thr {thr} rel err {err:.3e} finite={fin}"
                    else:
                        worst = max(worst, err)
                except Exception as ex:  # noqa: BLE001
                    bad[p] = f"{type(ex).__name__}: {str(ex)[:120]}"
        del x, ref, lid, w
    state["cnt"].zero_()
    state["ckw_bad"] = bad
    good = [p for p in pairs if p not in bad]
    state["ckw_good"] = set(good)
    state["ckw_ok"] = any(p[0] == "w" for p in good) and not any(p[0] == "w" for p in bad)
    state["ckw2_ok"] = any(p[0] == "w2" for p in good) and not any(p[0] == "w2" for p in bad)
    for p, m in bad.items():
        print(f"[ckw] self-test FAIL {p}: {m}", flush=True)
    print(f"[ckw] self-test ok {good}, worst rel err {worst:.2e}; ckw_ok={state['ckw_ok']} ckw2_ok={state['ckw2_ok']}",
          flush=True)


def _moe_hybrid_fx(x, topk_w, lid, state, choice):
    """choice ("hf", thr, quack cfg1, quack cfg2, fx cfg name[, fu_max_t[, ov]]): experts with > thr routes this call via dequant +
    quack (as "hy"), the others via the fused K1/K2; one weighted sum. Shape-only fallbacks: T <= thr -> all fused
    with the MoE track's per-bs config, also for T <= fu_max_t;
    T > FX_MAX_T: the cold routes' tokens are compacted to min(T, 32 * thr) rows for K1/K2 (if no config fits:
    "hy", SGLang Marlin for the cold experts)."""
    T = x.shape[0]
    # T > FX_MAX_T: the cold routes' tokens are compacted into C = min(T, 32 * thr) rows first (a cold expert has
    # at most thr routes, so at most 32 * thr tokens have a cold route)
    C = min(T, N_LOCAL * choice[1]) if T > FX_MAX_T else T
    pick = _fx_pick(state, choice[4], C)
    if pick is None:  # shape-only
        return _moe_hybrid(x, topk_w, lid, state, ("hy",) + tuple(choice[1:4]))
    if T <= choice[1] or (len(choice) > 5 and T <= choice[5]):
        # no expert can be hot (at most one route per token and expert), or few tokens (H200: T=300 all-fused 257 us
        # vs hybrid 422): every route through the fused kernels with the MoE track's per-bs config
        return _fx_run(x, lid.view(T, TOPK), topk_w, state, "auto")
    ckv = _ck_choice(state, T)
    if ckv is not None:
        return _moe_hybrid_ck(x, topk_w, lid, state, choice, ckv)
    n_routes = T * TOPK
    dev = x.device
    lidc = torch.empty(n_routes, dtype=torch.int32, device=dev)
    lidh = torch.empty(n_routes, dtype=torch.int32, device=dev)
    cnth = torch.empty(N_LOCAL, dtype=torch.int32, device=dev)
    _hsplit_kernel[(triton.cdiv(n_routes, 1024),)](lid, state["cnt"], lidc, lidh, n_routes, choice[1], BLOCK=1024,
                                                   num_warps=4)
    _hcnt_kernel[(1,)](state["cnt"], cnth, choice[1], E=N_LOCAL, num_warps=1)
    if C < T:  # graph-safe compaction (fixed shapes): token -> compact row (cmap), compact row -> token (tok_of)
        lv = lidc.view(T, TOPK)
        has = (lv >= 0).any(1)
        csum = torch.cumsum(has.to(torch.int32), 0, dtype=torch.int32)
        cmap = torch.where(has, csum - 1, -1)
        tok_of = torch.zeros(C + 1, dtype=torch.int64, device=dev)
        tok_of.scatter_(0, torch.where(has, csum - 1, C).long(), torch.arange(T, device=dev))
        tok_of = tok_of[:C]
        used = torch.arange(C, device=dev, dtype=torch.int32) < csum[-1]
        ids_f = torch.where(used[:, None], lv.index_select(0, tok_of), -1).to(torch.int32).contiguous()
        x_f = x.index_select(0, tok_of)
    else:
        cmap = lidc
        ids_f = lidc.view(T, TOPK)
        x_f = x
    ov = choice[6] if len(choice) > 6 else 0
    if ov:  # cold experts' K1/K2 on a second stream (ov SMs' worth of CTAs) beside the hot dequant + quack path
        main = torch.cuda.current_stream()
        ss = state["fx_stream"]
        ss.wait_stream(main)
        with torch.cuda.stream(ss):
            yf = _fx_y(x_f, ids_f, state, pick, nsm=ov)
        yq, posmap = _quack_y(x, lidh, cnth, state, ("qk",) + tuple(choice[2:4]))
        main.wait_stream(ss)
        if not torch.cuda.is_current_stream_capturing():
            yf.record_stream(main)
            x_f.record_stream(ss)
            ids_f.record_stream(ss)
    else:
        yq, posmap = _quack_y(x, lidh, cnth, state, ("qk",) + tuple(choice[2:4]))
        yf = _fx_y(x_f, ids_f, state, pick)
    out = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
    _wsum_hf_kernel[(T,)](yq, yf, topk_w, lid, posmap, lidc, state["gs2"], state["post_expert_w"], out, cmap,
                          POST_NORM_EPS, H=D_EXPERT, TOPK_=TOPK, CMAP=C < T, num_warps=_kwarps(state, T, "wsum", 8))
    return out


def _lab_routing(T, counts, gen, dev):
    """lid [T * TOPK] with exactly counts[i] routes on local expert perm[i] (one route per token and expert at most,
    at most TOPK local routes per token), slots shuffled; topk_w random, normalized per token."""
    g = torch.Generator().manual_seed(int(T) * 7 + len(counts))
    perm = torch.randperm(N_LOCAL, generator=g)[: len(counts)]
    lid = torch.full((T, TOPK), -1, dtype=torch.int32)
    used = torch.zeros(T, dtype=torch.int64)
    for c, e in zip(counts, perm.tolist()):
        free = torch.nonzero(used < TOPK).squeeze(1)
        pick = free[torch.randperm(free.numel(), generator=g)[: min(c, free.numel())]]
        lid[pick, used[pick]] = e
        used[pick] += 1
    sl = torch.argsort(torch.rand((T, TOPK), generator=g), dim=1)
    lid = torch.gather(lid, 1, sl)
    w = torch.rand((T, TOPK), generator=g) + 0.05
    w = w / w.sum(1, keepdim=True)
    cnt = torch.bincount(lid[lid >= 0].long(), minlength=N_LOCAL).int()
    return lid.reshape(-1).contiguous().to(dev), w.contiguous().to(dev), cnt.to(dev)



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
                         ROPE=rope, NQ=HQ, NKV=HKV, D=HD, QKVW=qkv.shape[1], num_warps=_kwarps(state, T, "qkpost", 4))
    attn = _attention(q8, data, cfg, plan["attn"])
    o = torch.empty((T, HQ * HD), dtype=torch.bfloat16, device=dev)
    _onorm_kernel[(T,)](attn, qkv, o, RMS_EPS, NQ=HQ, D=HD, QKVW=qkv.shape[1], GOFF=HQ * HD + 2 * HKV * HD,
                        num_warps=_kwarps(state, T, "onorm", 4))
    a = F.linear(o, state["o"])
    h = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    s1 = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
    _boundary_kernel[(T,)](a, data["stream"], h, s1, state["alpha1"], state["beta1"], state["alpha1"],
                           state["pre_ffn_w"], POST_NORM_EPS, RMS_EPS, H=HIDDEN, POSTW=False, num_warps=16)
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
        predeq = side and plan.get("deqside", False) and plan["moe"][0] in ("deq", "qk")
        if predeq:  # the touched experts' dequant runs here, beside the pooler GEMM (cnt = this call's histogram)
            dc = state.get("deq_cfg", DEQ_DEFAULT)
            _dequant(state["w13r"], state["w13s"], state["scratch13"], dc, state["cnt"])
            _dequant(state["w2r"], state["w2s"], state["scratch2"], dc, state["cnt"])
    p = F.linear(h, state["pooler"])
    pn = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
    _rownorm_kernel[(T,)](p, state["pre_expert_w"], pn, RMS_EPS, H=D_EXPERT, num_warps=_kwarps(state, T, "rownorm", 8))
    if side:
        main_stream.wait_stream(ss)
        if not torch.cuda.is_current_stream_capturing():
            for tensor in (ids, topk_w, lid, l1, l2):
                tensor.record_stream(main_stream)
    mc = plan["moe"]
    if mc[0] == "marlin":
        # Marlin's path consumes lid as SGLang's expert_map[local ids]; our cnt histogram is unused there
        # (each call zeroes it before its routing kernel).
        moe = _moe_marlin(pn, topk_w, lid, state)
    else:
        moe = _moe_ours(pn, topk_w, lid, state, mc, predeq=predeq)
    if T <= SLICED_MAX_TOKENS:  # up to 8 tokens this GPU computes only its 1/8 of the unpooler output, rest zero
        f = torch.zeros((T, HIDDEN), dtype=torch.bfloat16, device=dev)
        f[:, :UNPOOL_SLICE] = F.linear(moe, state["unpooler"][:UNPOOL_SLICE])
    else:
        f = F.linear(moe, state["unpooler"])
    hidden = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    s2 = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
    _boundary_kernel[(T,)](f, s1, hidden, s2, state["alpha2"], state["beta2"], state["post_ffn_w"],
                           state["next_pre_w"], POST_NORM_EPS, RMS_EPS, H=HIDDEN, POSTW=True, num_warps=16)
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
                deqside=tuned.get(("deqside", tb), False))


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
    logits = _synth_logits(T, gen, dev, SWEEP_SKEW)  # the kernel multiplies by ROUTER_MULT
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
        y = ((inter @ w2.T).float() * state["gs2"][e]).to(torch.bfloat16).float() * (1.0 + state["post_expert_w"].float())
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
    if not isinstance(c, tuple) or len(c) not in (7, 8):
        return str(c)
    bm, bn, bk, sw, nw, ns, asm = c[:7]
    gm = c[7] if len(c) > 7 else 1
    return f"{bm}x{bn}x{bk}{'S' if sw else 'N'}w{nw}s{ns}{'' if asm else 'p'}{f'g{gm}' if gm != 1 else ''}"


def _fmt_choice(k):
    if k[0] in ("fu", "hf"):
        return "/".join(str(x) for x in k)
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
            return [(64, 128, 64, 0, 4, 3, 0), (64, 128, 64, 0, 4, 4, 0), (64, 64, 64, 0, 4, 4, 0),
                    (128, 128, 64, 0, 8, 3, 0)]
        return [(64, 128, 64, 0, 4, 3, 0), (64, 256, 64, 0, 8, 3, 0), (64, 128, 64, 0, 4, 4, 0),
                (128, 256, 64, 0, 8, 3, 0)]
    if which == 1:
        return [(128, 128, 64, 0, 8, 3, 0), (128, 128, 64, 0, 8, 3, 0, 8), (128, 128, 64, 0, 8, 4, 0),
                (128, 128, 64, 0, 8, 4, 0, 8), (128, 128, 64, 1, 8, 4, 0, 8)]
    return [(128, 256, 64, 0, 8, 3, 0), (128, 256, 64, 0, 8, 3, 0, 8), (128, 256, 64, 0, 8, 4, 0, 8),
            (128, 128, 64, 0, 8, 4, 0, 8), (128, 256, 64, 1, 8, 3, 0, 8)]


NPROG_SWEEP = 2  # programs per SM while sweeping configs (persistent tile loop)
REPLAY_TOL = 3e-2  # residual-update agreement of a tuned plan's graph replay with the eager default plan
REPLAYS = 3  # fresh inputs replayed per judge-like replay check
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
        if tb >= DEQ_MIN_T and hasattr(torch, "_grouped_mm") and "scratch13" in state and time.time() - t0 < budget:
            c = ("gmm", 128)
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
                    bad.append(f"BAD gmm T{T} err={err:.1e}")
            except Exception as e:  # noqa: BLE001
                bad.append(f"ERR gmm T{T} {type(e).__name__}: {str(e)[:80]}")
            state["cnt"].zero_()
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
    if not any(state["tuned"].get(("moe", b), ("",))[0] in ("deq", "gmm") for b in T_BUCKETS):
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
        tm["bound"] = _graph_time(lambda: _boundary_kernel[(T,)](
            h, s32, hb, s1, state["alpha2"], state["beta2"], state["post_ffn_w"], state["next_pre_w"],
            POST_NORM_EPS, RMS_EPS, H=HIDDEN, POSTW=True, num_warps=16), flush)
        pn = torch.empty_like(m)
        tm["prenorm"] = _graph_time(lambda: _rownorm_kernel[(T,)](m, state["pre_expert_w"], pn, RMS_EPS, H=D_EXPERT,
                                                                  num_warps=8), flush)
        lines.append(f"misc T{T}: " + " ".join(f"{k}={v:.0f}" for k, v in tm.items())
                     + " router " + " ".join(f"{k}={v:.0f}" for k, v in rt.items()))
        del h, o, m, s32, hb, s1, pn
    torch.cuda.empty_cache()


BOOST_SKEW = 0.43  # score-space Zipf skew of the e2e boost (~SWEEP_SKEW in logit space: router scores have std ~0.17)


def _router_boost(state, dev):
    """A selection-only bias boost on experts 0..31 (Zipf-skewed like real prefill routing: the first experts take most
    tokens) so random tokens put ~ROUTES_PER_TOKEN routes per token on this GPU during the synthetic e2e timing.
    Returns (boost [256], routes/token, top-expert share)."""
    gen = torch.Generator(device=dev).manual_seed(3)
    h = torch.randn((4096, HIDDEN), generator=gen, device=dev).to(torch.bfloat16)
    sc = torch.sigmoid((h.float() @ state["router"].T) * ROUTER_MULT) + state["router_bias"]
    sk = -BOOST_SKEW * torch.log1p(torch.arange(N_LOCAL, device=dev, dtype=torch.float32))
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
    boost, rpt, top_share = _router_boost(state, dev)
    state["router_bias"] = (real_bias + boost).contiguous()
    state["_boost"] = (real_bias, boost)
    lines.append(f"e2e routing: {rpt:.2f} local routes/token, top expert {top_share:.2f} of tokens")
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


def _tune(state):
    t0 = time.time()
    dev = state["qkv_gate"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    lines, bad = [], []
    lines.append(f"[env] torch {torch.__version__} triton {triton.__version__} {torch.cuda.get_device_name()} "
                 f"have={sorted(_HAVE)} grouped_mm={hasattr(torch, '_grouped_mm')}")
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
    print(f"[tune] {time.time() - t0:.1f}s", flush=True)
    print("\n".join(lines), flush=True)
    print(f"[tune] {len(bad)} rejected: " + " | ".join(bad[:12]), flush=True)


# ------------------------------------------------------------------ API

# per-bucket fallback if a TUNED MoE choice fails its prepare-time validation (the f1 Triton deq choices)
FALLBACK: dict = {('moe', 16384): ('qk', (128, 256, 2, 0), (128, 256, 1, 0)), ('moe', 3012): ('hy', 128, (128, 256, 2, 0), (128, 256, 1, 0))}
TUNED: dict = {('attn', 'full', 16384, 32768): ('fa3c', 0, True), ('attn', 'full', 16384, 65536): ('fa3c', 0, None), ('router', 16384): 'cat', ('router', 3012): 'cat', ('router', 753): 'cat', ('moe', 16384): ('hf', 128, (128, 256, 2, 0), (128, 256, 1, 0), 'b1024'), ('moe', 3012): ('hf', 128, (128, 192, 2, 1, 1, 1), (128, 208, 2, 1, 0, 1), 'b1024', 0, 132), ('deq_cfg',): (16, 512, 4, 16), ('attn', 'full', 3012, 80000): ('fa3c', 0, None), ('moe', 753): ('hf', 128, (128, 256, 2, 0, 1), (128, 192, 2, 0), 'b256', 512, 132), ('nw', 16384): {'rownorm': 4, 'qkpost': 2}, ('ck', 3012): ('w', 0, 1, 256), ('ck', 16384): (0, 1), ('ck', 753): ('w', 0, 1, 1048576), ('ck_nw', 3012): (0, 1, 256)}


VALIDATE_T = 16384  # tokens of the synthetic whole-layer replay check (a bucket's own T up to this)
VALIDATE_ROUNDS = 2  # MoE-only replay rounds (3 fresh routings each) per non-default bucket




def _validate_one(state, key, choice, dev, gen):
    try:
        res = [r_ for _ in range(VALIDATE_ROUNDS) for r_ in _moe_replay_check(state, choice, key[1], dev, gen)]
        if choice[0] == "hf" and len(choice) > 5 and choice[5] >= 300:
            res += _moe_replay_check(state, choice, 300, dev, gen)
        ok = all(e_ < 2e-2 and c_ for _, e_, c_, _ in res)
        msg = " ".join(f"{e_:.1e}{'' if c_ else '!cnt'}" for _, e_, c_, _ in res)
    except Exception as e:  # noqa: BLE001
        ok, msg = False, f"{type(e).__name__}: {str(e)[:160]}"
    if ok:
        try:
            tv = min(key[1], VALIDATE_T)
            data = _synth_case(1, 0, "full", tv, 1, dev, gen)
            plan = dict(_plan_for(data, state), moe=choice)
            base = dict(plan, moe=_default_moe(key[1]))
            data_bs = [_synth_case(1, 0, "full", tv, 1, dev, gen) for _ in range(3)]
            err, same_ids, errs = _replay_check(data, data_bs, plan, base, state)
            ok = err < REPLAY_TOL
            msg += f" | layer replay vs default {' '.join(f'{e_:.1e}' for e_ in errs)} ids_equal={same_ids}"
            del data, data_bs
        except Exception as e:  # noqa: BLE001
            ok, msg = False, msg + f" | layer replay {type(e).__name__}: {str(e)[:160]}"
    print(f"[validate] moe T{key[1]} {_fmt_choice(choice)}: {msg} -> {'ok' if ok else 'FAIL'}", flush=True)
    state["cnt"].zero_()
    torch.cuda.empty_cache()
    return ok


def _validate_frozen(state):
    """Frozen tables only (no timing): each non-default MoE choice is graph-captured and replayed on fresh synthetic
    routings (skewed like real prefill, moving local_start) and must match the torch reference with exact route
    counts, then whole-layer replays must match the default plan; a failing choice falls back to FALLBACK[key]
    (validated the same way), else to the default (SGLang Marlin) for that bucket."""
    dev = state["qkv_gate"].device
    gen = torch.Generator(device=dev).manual_seed(17)
    for key in sorted([k for k in state["tuned"] if k[0] == "moe"], key=str):
        choice = state["tuned"][key]
        if choice == _default_moe(key[1]):
            continue
        if choice[0] in ("fu", "hf") and not state.get("fx_ok"):
            print(f"[validate] moe T{key[1]} {_fmt_choice(choice)}: fused kernels unavailable", flush=True)
            fb = FALLBACK.get(key)
            if fb is not None and fb[0] not in ("fu", "hf") and _validate_one(state, key, fb, dev, gen):
                state["tuned"][key] = fb
                print(f"[validate] moe T{key[1]} -> FALLBACK {_fmt_choice(fb)}", flush=True)
            else:
                print(f"[validate] moe T{key[1]} -> default", flush=True)
                state["tuned"].pop(key)
            continue
        if _validate_one(state, key, choice, dev, gen):
            continue
        if _ck_choice(state, key[1]) is not None:
            state["tuned"].pop(("ck", key[1]), None)
            print(f"[validate] moe T{key[1]}: ck dropped, fx cold path", flush=True)
            if _validate_one(state, key, choice, dev, gen):
                continue
        fb = FALLBACK.get(key)
        if fb is not None and _validate_one(state, key, fb, dev, gen):
            state["tuned"][key] = fb
            print(f"[validate] moe T{key[1]} -> FALLBACK {_fmt_choice(fb)}", flush=True)
            continue
        print(f"[validate] moe T{key[1]} -> default", flush=True)
        state["tuned"].pop(key)
    state["cnt"].zero_()
    torch.cuda.synchronize()


LAB = False


def prepare(weights):
    _PREP_T0[0] = time.time()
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
    # norm weights stay BF16 exactly as given (BF16 weights stay BF16); the kernels form 1 + w in FP32
    state["pre_ffn_w"] = weights["pre_ffn_norm"].to(torch.bfloat16).contiguous()
    state["post_ffn_w"] = weights["post_ffn_norm"].to(torch.bfloat16).contiguous()
    state["next_pre_w"] = weights["next_pre_attn_norm"].to(torch.bfloat16).contiguous()
    state["pre_expert_w"] = weights["pre_expert_norm"].to(torch.bfloat16).contiguous()
    state["post_expert_w"] = weights["post_expert_norm"].to(torch.bfloat16).contiguous()
    # SGLang's own effective weight for its Marlin-path weighted sum (BF16(1 + w), as its modules store it)
    state["post_expert_w_bf16"] = (1.0 + weights["post_expert_norm"].float()).to(torch.bfloat16)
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
    if not TUNE and (LAB or any(k[0] == "moe" and v[0] in ("deq", "gmm", "qk", "hy", "hf")
                                for k, v in state["tuned"].items())):
        state["scratch13"] = torch.empty((N_LOCAL, 2 * D_EXPERT, D_EXPERT), dtype=torch.bfloat16, device=dev)
        state["scratch2"] = torch.empty((N_LOCAL, D_EXPERT, D_EXPERT), dtype=torch.bfloat16, device=dev)
        # quack's (L, K, N) torch-convention views of the same scratch (K-major B)
        state["q_b13"] = state["scratch13"].view(N_LOCAL, 2 * D_EXPERT, D_EXPERT).transpose(1, 2)
        state["q_b2"] = state["scratch2"].view(N_LOCAL, D_EXPERT, D_EXPERT).transpose(1, 2)
    if "import_error" in _Q:
        print(f"[prepare] quack unavailable: {_Q['import_error']}", flush=True)
    state["fx_ok"] = False
    if LAB or any(k[0] == "moe" and v[0] in ("fu", "hf") for k, v in list(state["tuned"].items()) + list(FALLBACK.items())):
        t_fx = time.time()
        try:
            _fx_prepare(state, weights)
        except Exception as e:  # noqa: BLE001
            state["fx_ok"] = False
            msg = str(e)
            i = msg.find("error")
            print(f"[fx] unavailable ({type(e).__name__}): {msg[:300]} ... {msg[max(0, i - 200):i + 800]}", flush=True)
        print(f"[fx] prepare {time.time() - t_fx:.1f}s ok={state['fx_ok']}", flush=True)
        torch.cuda.empty_cache()
    state["ck_ok"] = False
    state["_weights"] = weights
    if state.get("fx_ok") and state["fx_sf_fast"] and (LAB or any(k[0] == "ck" for k in state["tuned"])):
        t_ck = time.time()
        try:
            _ck_prepare(state)
        except Exception as e:  # noqa: BLE001
            state["ck_ok"] = False
            msg = str(e)
            i = msg.find("error")
            print(f"[ck] unavailable ({type(e).__name__}): {msg[:300]} ... {msg[max(0, i - 200):i + 800]}", flush=True)
        print(f"[ck] prepare {time.time() - t_ck:.1f}s ok={state['ck_ok']}", flush=True)
        torch.cuda.empty_cache()
    state.pop("_weights", None)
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
    if LAB:
        try:
            _lab(state)
        except Exception as e:  # noqa: BLE001
            print(f"LAB failed {type(e).__name__}: {str(e)[:300]}", flush=True)
    state["cnt"].zero_()
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    return _layer(data, state, _plan_for(data, state))


# ------------------------------------------------------------------ LAB 10a (prepare only; measurements, no choices)
LAB = True
LAB_BUDGET_S = 110.0
PREP_HARD_S = 262.0  # prepare may run 300 s: the LAB stops starting new work past this
LAB10_LISTS = (
    (753, (666, 381, 143, 127, 40, 25, 20, 11, 5, 4, 2, 1)),
    (753, (572, 215, 176, 104, 94, 60, 57, 45, 25, 24, 12, 12, 4, 4, 2, 2, 1, 1)),
    (3012, (2165, 1225, 720, 426, 410, 204, 152, 98, 80, 77, 48, 45, 42, 35, 9, 2)),
    (3012, (2255, 764, 734, 452, 353, 238, 193, 169, 160, 121, 93, 37, 33, 12, 12, 10, 3, 2, 1, 1, 1)),
)
LAB10_REPS = 7
LAB10_LAYER = ((1, 753, 753), (4, 753, 3012), (1, 16384, 16384))  # (batch, q_len, bucket)
LAB10_PAIRS = None  # ("w" | "w2", K1, K2) pairs timed by the LAB (None: every self-tested pair that passed)
LAB10_LAYER_PLANS = None  # in-layer plans (name, ck_force, thr, ov, buckets); None: built from the two best pairs


def _lab_print(*a):
    print("LAB", *a, flush=True)


def _lab10_diag(state, dev, gen):
    """ckw K1 vs the torch reference on one expert (40 routes): rel err by warp row block (rb % 4) and token % 8."""
    T, counts = 300, (40,)
    lid, w, cnt = _lab_routing(T, counts, gen, dev)
    state["cnt"].zero_()
    state["cnt"][:N_LOCAL].copy_(cnt)
    x = (torch.randn((T, D_EXPERT), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
    e = int(torch.nonzero(cnt).flatten()[0])
    n_routes = T * TOPK
    lidc = torch.empty(n_routes, dtype=torch.int32, device=dev)
    lidh = torch.empty(n_routes, dtype=torch.int32, device=dev)
    _hsplit_kernel[(triton.cdiv(n_routes, 1024),)](lid, state["cnt"], lidc, lidh, n_routes, 128, BLOCK=1024,
                                                   num_warps=4)
    ext = _CK["ext"]
    for v1 in (sorted({p[0] for p in CKW_SELFTEST}) if "kw_w13_q" in state else []):
        P = min(n_routes, N_LOCAL * 128)
        plan = torch.empty(1 + 3 * N_LOCAL, dtype=torch.int32, device=dev)
        pe = torch.empty(2 * N_LOCAL, dtype=torch.int32, device=dev)
        cur = torch.empty(N_LOCAL, dtype=torch.int32, device=dev)
        ctr = torch.empty(2, dtype=torch.int32, device=dev)
        xrow = torch.empty(P, dtype=torch.int32, device=dev)
        posc = torch.empty(n_routes, dtype=torch.int32, device=dev)
        inter = torch.zeros((P, D_EXPERT), dtype=torch.bfloat16, device=dev)
        ext.setup(state["cnt"], 128, plan, pe, cur, ctr)
        ext.scatter(lidc, pe, cur, xrow, posc)
        ext.ckw_gemm(v1, _num_sms(dev), plan, xrow, state["kw_w13_q"], state["kw_w13_s"], state["fx_w13_gs"], x,
                     inter, ctr[0:1], state["kw_w13_nrb"])
        torch.cuda.synchronize()
        c = int(cnt[e])
        xr = x[xrow[:c].long()]
        w13 = _torch_decode(state["w13r"][e], state["w13s"][e])
        h = (xr @ w13.T).float() * state["gs13"][e]
        ref = (F.silu(h[:, :D_EXPERT]) * h[:, D_EXPERT:])
        got = inter[:c].float()
        tot = _rel(got, ref)
        by_rb = []
        for m in range(4):  # output column o = rb * 8 + g: rb % 4 = the warp of the warpgroup
            cols = torch.arange(D_EXPERT, device=dev)
            sel = ((cols // 8) % 4) == m
            by_rb.append(_rel(got[:, sel], ref[:, sel]))
        by_tok = [_rel(got[i::8], ref[i::8]) for i in range(8)]
        _lab_print(f"diag ckw K1 v{v1} {CKW_VARIANTS[v1]} expert {e} routes {c}: rel {tot:.2e} | by warp "
                   + " ".join(f"{v:.1e}" for v in by_rb) + " | by token%8 " + " ".join(f"{v:.1e}" for v in by_tok)
                   + f" | ref norm {float(ref.norm()):.3e} got norm {float(got.norm()):.3e}")
    state["cnt"].zero_()


def _lab10_cold(state, flush, dev, gen, deadline):
    """cold path alone (thr 128): fx b256, ck (F2 pair), ckw pairs; then every expert (thr big): F2's MoE vs all-ckw"""
    pairs = _lab10_pairs(state)
    res = {}
    for li, (T, counts) in enumerate(LAB10_LISTS):
        if time.time() > deadline:
            _lab_print("cold budget hit")
            return
        lid, w, cnt = _lab_routing(T, counts, gen, dev)
        state["cnt"].zero_()
        state["cnt"][:N_LOCAL].copy_(cnt)
        n_routes = T * TOPK
        lidc = torch.empty(n_routes, dtype=torch.int32, device=dev)
        lidh = torch.empty(n_routes, dtype=torch.int32, device=dev)
        _hsplit_kernel[(triton.cdiv(n_routes, 1024),)](lid, state["cnt"], lidc, lidh, n_routes, 128, BLOCK=1024,
                                                       num_warps=4)
        x = (torch.randn((T, D_EXPERT), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
        torch.cuda.synchronize()
        cold = [c for c in counts if c <= 128]
        line = [f"T={T}#{li} cold {sum(cold)} routes on {len(cold)}"]
        rows = (lidc >= 0).nonzero().squeeze(1)
        yf_ref = None
        pick = _fx_pick(state, "b256", T)
        if pick is not None:
            yf_ref = _fx_y(x, lidc.view(T, TOPK), state, pick).clone()
            t = _graph_time(lambda: _fx_y(x, lidc.view(T, TOPK), state, pick), flush, reps=LAB10_REPS)
            line.append(f"fx b256 {t:.1f}")
        try:
            t = _graph_time(lambda: _ck_y(x, lidc, state, 128, 0, 1), flush, reps=LAB10_REPS)
            line.append(f"ck01 {t:.1f}")
        except Exception as ex:  # noqa: BLE001
            line.append(f"ck ERR {type(ex).__name__}")
        for p in pairs:
            if time.time() > deadline:
                break
            try:
                y, posc = _cky(x, lidc, state, 128, p)
                torch.cuda.synchronize()
                pc = posc.long()
                d = _rel(y[pc[rows]], yf_ref[rows]) if yf_ref is not None else -1.0
                t = _graph_time(lambda: _cky(x, lidc, state, 128, p), flush, reps=LAB10_REPS)
                res.setdefault(("cold",) + p, []).append(t if d < 1e-2 else float("inf"))
                line.append(f"{_lab10_pn(p)} {t:.1f} d{d:.0e}")
            except Exception as ex:  # noqa: BLE001
                res.setdefault(("cold",) + p, []).append(float("inf"))
                line.append(f"{_lab10_pn(p)} ERR {type(ex).__name__}: {str(ex)[:100]}")
        _lab_print("cold " + " | ".join(line))
        # the whole MoE of the bucket: F2's path vs all-ckw (and ckw cold beside the hot quack path)
        tb = _t_bucket(T)
        ch = state["tuned"][("moe", tb)]
        line = [f"T={T}#{li} MoE"]
        ref = _moe_reference(x, w, lid, state)
        state.pop("ck_force", None)
        try:
            out = _moe_ours(x, w, lid, state, ch)
            t = _graph_time(lambda: _moe_ours(x, w, lid, state, ch), flush, reps=LAB10_REPS)
            line.append(f"tbl {t:.1f} e{_rel(out, ref):.0e}")
        except Exception as ex:  # noqa: BLE001
            line.append(f"tbl ERR {type(ex).__name__}: {str(ex)[:100]}")
        try:
            state["ck_force"] = None  # the F2 path of the bucket's choice with the fx cold path
            out = _moe_ours(x, w, lid, state, ch)
            t = _graph_time(lambda: _moe_ours(x, w, lid, state, ch), flush, reps=LAB10_REPS)
            line.append(f"fx {t:.1f} e{_rel(out, ref):.0e}")
        except Exception as ex:  # noqa: BLE001
            line.append(f"fx ERR {type(ex).__name__}: {str(ex)[:100]}")
        finally:
            state.pop("ck_force", None)
        for p in pairs:
            for nm, thr in (("cold", 128), ("t256", 256), ("all", 1 << 20)):
                if time.time() > deadline:
                    break
                try:
                    state["ck_force"] = tuple(p) + (thr,)
                    out = _moe_ours(x, w, lid, state, ch)
                    e_ = _rel(out, ref)
                    t = _graph_time(lambda: _moe_ours(x, w, lid, state, ch), flush, reps=LAB10_REPS)
                    res.setdefault((nm,) + p, []).append(t if e_ < 2e-2 else float("inf"))
                    line.append(f"{_lab10_pn(p)} {nm} {t:.1f} e{e_:.0e}")
                except Exception as ex:  # noqa: BLE001
                    res.setdefault((nm,) + p, []).append(float("inf"))
                    line.append(f"{_lab10_pn(p)} {nm} ERR {type(ex).__name__}: {str(ex)[:100]}")
                finally:
                    state.pop("ck_force", None)
        _lab_print(" | ".join(line))
        del lid, w, cnt, lidc, lidh, x, yf_ref, ref
        state["cnt"].zero_()
        torch.cuda.empty_cache()
    return res


def _lab10_pn(p):
    v = CKW_VARIANTS if p[0] == "w" else CKW2_VARIANTS
    return f"{p[0]}{p[1]},{p[2]}{tuple(v[p[1]][:4])}"


def _lab10_pairs(state):
    if LAB10_PAIRS is not None:
        return [tuple(p) for p in LAB10_PAIRS if tuple(p) not in state.get("ckw_bad", {})]
    good = state.get("ckw_good", set())
    out = [("w",) + tuple(p) for p in CKW_SELFTEST] + [("w2",) + tuple(p) for p in CKW2_SELFTEST]
    return [p for p in out if p in good]


def _lab10_layer(state, flush, dev, gen, deadline, plans):
    """Paired in-layer A/B (router boost skew 0.2): the shipped table vs ckw plans."""
    global BOOST_SKEW
    real = state["router_bias"].clone()
    skew0 = BOOST_SKEW
    try:
        BOOST_SKEW = 0.2
        boost, rpt, top = _router_boost(state, dev)
        state["router_bias"].copy_(real + boost)
        for B, L, tb in LAB10_LAYER:
            bm = state["tuned"][("moe", tb)]
            pl_b = [p for p in plans if p[4] is None or tb in p[4]]
            for seed_i in range(3 if B * L == 753 else (2 if B * L <= 3012 else 1)):
                if time.time() > deadline:
                    _lab_print("layer budget hit")
                    return
                data = _synth_case(B, 4096, "sliding", L, 1, dev, gen)
                base = _plan_for(data, state)
                ts = {p[0]: [] for p in pl_b}
                outs = {}
                for rnd in range(4):
                    order = pl_b if rnd % 2 == 0 else pl_b[::-1]
                    for n, ckf, thr, ov, _b in order:
                        if time.time() > deadline:
                            break
                        try:
                            mc = bm if ov is None else tuple(bm[:5]) + (bm[5] if len(bm) > 5 else 0, ov)
                            if ckf == "tbl":
                                state.pop("ck_force", None)
                            else:
                                state["ck_force"] = None if ckf is None else (tuple(ckf) + ((thr,) if thr else ()))
                            pl = dict(base, moe=mc)
                            if rnd == 0:
                                outs[n] = [t_.clone() for t_ in _layer(data, state, pl)]
                            ts[n].append(_graph_time(lambda: _layer(data, state, pl), flush, reps=7))
                        except Exception as e:  # noqa: BLE001
                            ts[n].append(float("nan"))
                            _lab_print(f"layer B={B} {n} ERR {type(e).__name__}: {str(e)[:150]}")
                        finally:
                            state.pop("ck_force", None)
                c = sorted(state["cnt"][:N_LOCAL].tolist(), reverse=True)
                ref = outs.get(pl_b[0][0])
                line = [f"layer B={B} T={B * L} #{seed_i} counts {c[:12]} sum {sum(c)}"]
                for n, *_ in pl_b:
                    v = sorted(t for t in ts[n] if t == t)
                    med = v[len(v) // 2] if v else float("nan")
                    d = max(_rel(x_, y_) for x_, y_ in zip(outs[n][:2], ref[:2])) if (n in outs and ref) else -1.0
                    ids = bool(torch.equal(outs[n][2], ref[2])) if (n in outs and ref) else False
                    line.append(f"{n} {med:.0f}us [{' '.join(f'{t:.0f}' for t in ts[n])}] d{d:.0e}{'' if ids else ' IDS'}")
                _lab_print(" | ".join(line))
                del data, outs, ref
                state["cnt"].zero_()
                torch.cuda.empty_cache()
    finally:
        BOOST_SKEW = skew0
        state["router_bias"].copy_(real)


def _lab(state):
    t0 = time.time()
    dev = state["qkv_gate"].device
    gen = torch.Generator(device=dev).manual_seed(4253)
    _lab_print(f"start: prepare elapsed {t0 - _PREP_T0[0]:.1f}s ck_ok={state.get('ck_ok')} ckw_ok={state.get('ckw_ok')}")
    end = min(t0 + LAB_BUDGET_S, _PREP_T0[0] + PREP_HARD_S)
    if state.get("ck_ok") and "kw_w13_q" in state:
        try:
            _lab10_diag(state, dev, gen)
        except Exception as e:  # noqa: BLE001
            _lab_print(f"diag FAILED {type(e).__name__}: {str(e)[:300]}")
    if not _lab10_pairs(state):
        _lab_print("no ckw pair passed its self-test: no timing")
        return
    flush = torch.empty(512 << 18, dtype=torch.float32, device=dev)
    try:
        res = _lab10_cold(state, flush, dev, gen, min(end, time.time() + 0.45 * LAB_BUDGET_S)) or {}
    except Exception as e:  # noqa: BLE001
        res = {}
        _lab_print(f"cold FAILED {type(e).__name__}: {str(e)[:300]}")
    state["cnt"].zero_()
    try:
        pairs = _lab10_pairs(state)
        full = {k: sum(v) for k, v in res.items() if len(v) == len(LAB10_LISTS)}
        for kind in ("cold", "t256", "all"):
            tot = sorted(((v, k[1:]) for k, v in full.items() if k[0] == kind))
            _lab_print(f"ranking {kind}: " + " ".join(f"{_lab10_pn(p)}:{v:.0f}" for v, p in tot))
        def best(kind, n):
            tot = sorted(((v, k[1:]) for k, v in full.items() if k[0] == kind and v < float("inf")))
            return [p for _, p in tot[:n]] or pairs[:n]
        bc = best("cold", 1)[0]
        ba = best("all", 2)
        plans = LAB10_LAYER_PLANS or ([("tbl", "tbl", None, None, None), ("fx", None, None, None, (753,)),
                                       ("cold " + _lab10_pn(bc), bc, 128, None, (753, 3012, 16384)),
                                       ("t256 " + _lab10_pn(bc), bc, 256, None, (753, 3012))]
                                      + [("all " + _lab10_pn(p), p, 1 << 20, None, (753, 3012)) for p in ba])
        _lab10_layer(state, flush, dev, gen, end - 3.0, plans)
    except Exception as e:  # noqa: BLE001
        _lab_print(f"layer FAILED {type(e).__name__}: {str(e)[:300]}")
    state["cnt"].zero_()
    _lab_print(f"done {time.time() - t0:.1f}s")
    del flush
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
