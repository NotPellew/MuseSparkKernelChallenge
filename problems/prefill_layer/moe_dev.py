"""MoE kernels under development (pasted into the candidates once stable).

Fused NVFP4 grouped GEMM (in-kernel exact e2m1 -> bf16 decode with the e4m3 block scale folded in,
per-expert FP32 global scale in the epilogue), routing->align->scatter, post-expert norm weighted sum.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

TOPK = 8
N_LOCAL = 32
# decode(c) = e2m1 * 2^-126 (bf16 bit placement); block scale folded in as sf * 2^118, global scale * 2^8
SF_SHIFT = 118
GS_SHIFT = 2.0 ** 8


# ------------------------------------------------------------------ weight repack (prepare, lossless)

def repack_nibbles(packed: torch.Tensor) -> torch.Tensor:
    """[..., K/2] uint8 (byte j = e[2j] | e[2j+1] << 4) -> same bytes per 32-element chunk c laid out as
    byte 16c + i = e[32c + i] | e[32c + 16 + i] << 4. A lossless permutation of the nibbles."""
    p = packed.view(torch.uint8)
    lo = p & 0x0F
    hi = p >> 4
    codes = torch.stack((lo, hi), dim=-1).flatten(-2)  # [..., K]
    k = codes.shape[-1]
    c = codes.view(*codes.shape[:-1], k // 32, 2, 16)
    out = c[..., 0, :] | (c[..., 1, :] << 4)
    return out.reshape(*codes.shape[:-1], k // 2).contiguous()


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
    """Rows `rows` [BN] of one expert's repacked NVFP4 weight at K offset k0 -> (w_lo, w_hi) bf16
    [BN, BK/2]: w_lo holds k0 + 32c + i, w_hi k0 + 32c + 16 + i, for column 16c + i.
    sf_base points at the block scales viewed as int16 (two adjacent e4m3 scales = one 32-chunk)."""
    BN: tl.constexpr = rows.shape[0]
    NC: tl.constexpr = BK // 32
    c3 = tl.arange(0, NC)[None, :, None]
    i3 = tl.arange(0, 16)[None, None, :]
    r3 = rows[:, None, None]
    p = tl.load(w_base + r3 * stride_wn + (k0 // 2 + c3 * 16 + i3))  # [BN, NC, 16] uint8
    sp = tl.load(sf_base + rows[:, None] * stride_sn + (k0 // 32 + tl.arange(0, NC))[None, :])  # [BN, NC] i16
    s_lo = (sp & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True)
    s_hi = ((sp >> 8) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True)
    s_lo = (s_lo.to(tl.float32) * (2.0 ** 118)).to(tl.bfloat16)
    s_hi = (s_hi.to(tl.float32) * (2.0 ** 118)).to(tl.bfloat16)
    s_lo = tl.broadcast_to(s_lo[:, :, None], (BN, NC, 16))
    s_hi = tl.broadcast_to(s_hi[:, :, None], (BN, NC, 16))
    w_lo, w_hi = _decode(p, s_lo, s_hi, ASM)
    return tl.reshape(w_lo, (BN, BK // 2)), tl.reshape(w_hi, (BN, BK // 2))


@triton.jit
def _moe_gemm_kernel(
    a_ptr, w_ptr, sf_ptr, gs_ptr, out_ptr,
    sorted_ptr, bexp_ptr, total_ptr,
    N, K, n_routes, up_off,
    stride_am, stride_we, stride_wn, stride_se, stride_sn, stride_om,
    GATED: tl.constexpr, GATHER: tl.constexpr, SCATTER: tl.constexpr, SWAP: tl.constexpr,
    WBF16: tl.constexpr, ASM: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """[BM routes x BN cols] tiles of a grouped GEMM over sorted, per-expert-padded routes; the program
    count may be below the tile count (persistent) or at the static maximum (one tile each).

    GEMM1 (GATED, GATHER): out[pos, n] = silu(x[tok] . Wg[n]) * (x[tok] . Wu[n]), Wu rows at up_off + n.
    GEMM2 (SCATTER):       out[route, n] = inter[pos] . W2[n].
    Weights: NVFP4 (repacked nibbles, e4m3 block scales as int16 pairs) decoded in-kernel, or (WBF16)
    bf16 holding e2m1 * sf * 2^-8 (the dequant-scratch path); global scale * 2^8 in the epilogue."""
    n_tiles = N // BN
    total = tl.load(total_ptr)
    num_tiles = (total // BM) * n_tiles
    for tile in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        pid_m = tile // n_tiles
        pid_n = tile % n_tiles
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
            jj = tl.arange(0, BK // 2)
            klo = (jj // 16) * 32 + (jj % 16)
            for k0 in range(0, K, BK):
                a_lo = tl.load(a_rows + (k0 + klo)[None, :], mask=amask, other=0.0)
                a_hi = tl.load(a_rows + (k0 + 16 + klo)[None, :], mask=amask, other=0.0)
                w_lo, w_hi = _load_w(w_base, sf_base, rows, k0, stride_wn, stride_sn, BK, ASM)
                if SWAP:
                    acc = tl.dot(w_lo, tl.trans(a_lo), acc)
                    acc = tl.dot(w_hi, tl.trans(a_hi), acc)
                else:
                    acc = tl.dot(a_lo, tl.trans(w_lo), acc)
                    acc = tl.dot(a_hi, tl.trans(w_hi), acc)
                if GATED:
                    u_lo, u_hi = _load_w(w_base, sf_base, up_off + rows, k0, stride_wn, stride_sn, BK, ASM)
                    if SWAP:
                        acc2 = tl.dot(u_lo, tl.trans(a_lo), acc2)
                        acc2 = tl.dot(u_hi, tl.trans(a_hi), acc2)
                    else:
                        acc2 = tl.dot(a_lo, tl.trans(u_lo), acc2)
                        acc2 = tl.dot(a_hi, tl.trans(u_hi), acc2)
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
    """cfg = (BM, BN, BK, swap, warps, stages, asm); nprog = 0: one tile per program."""
    bm, bn, bk, swap, nw, ns, asm = cfg
    if max_blocks is None:
        max_blocks = bexp.shape[0]
    tiles = max_blocks * (n_out // bn)
    grid = (min(tiles, nprog) if nprog else tiles,)
    sfv = sf.view(torch.int16) if sf is not None else None
    _moe_gemm_kernel[grid](
        a, w, sfv if sfv is not None else w, gs, out, sorted_ids, bexp, total,
        n_out, k, n_routes, n_out,
        a.stride(0), w.stride(0), w.stride(1), sfv.stride(0) if sfv is not None else 0,
        sfv.stride(1) if sfv is not None else 0, out.stride(0),
        GATED=gated, GATHER=gather, SCATTER=scatter, SWAP=bool(swap), WBF16=wbf16, ASM=bool(asm),
        BM=bm, BN=bn, BK=bk, num_warps=nw, num_stages=ns)
    return out


# ------------------------------------------------------------------ align (graph safe, no host sync)

@triton.jit
def _align_kernel(cnt_ptr, base_ptr, sorted_ptr, bexp_ptr, total_ptr, n_routes, max_blocks,
                  E: tl.constexpr, BM: tl.constexpr, PADW: tl.constexpr):
    """One CTA: padded per-expert offsets from the counts, block -> expert map, sentinel fill of each
    expert's padding tail. cnt is left as is (the scatter counts it back down to zero)."""
    ee = tl.arange(0, E)
    c = tl.load(cnt_ptr + ee)
    padded = (c + BM - 1) // BM * BM
    end = tl.cumsum(padded, 0)
    start = end - padded
    tl.store(base_ptr + ee, start)
    total = tl.sum(padded, 0)
    tl.store(total_ptr, total)
    # block -> expert: blocks [start/BM, end/BM) belong to expert e
    nb = total // BM
    for b0 in range(0, max_blocks, 1024):
        b = b0 + tl.arange(0, 1024)
        pos = b * BM
        ex = tl.sum((pos[:, None] >= end[None, :]).to(tl.int32), 1)
        ex = tl.minimum(ex, E - 1)
        tl.store(bexp_ptr + b, ex, mask=b < max_blocks)
    # sentinel fill of padding tails: positions start[e] + c[e] .. end[e]
    pp = tl.arange(0, PADW)
    for e in range(E):
        s_e = tl.sum(tl.where(ee == e, start + c, 0), 0)
        e_e = tl.sum(tl.where(ee == e, end, 0), 0)
        tl.store(sorted_ptr + s_e + pp, n_routes, mask=(s_e + pp) < e_e)


@triton.jit
def _scatter_kernel(lid_ptr, cnt_ptr, base_ptr, sorted_ptr, n_routes, BLOCK: tl.constexpr):
    """Each local route takes a slot in its expert's segment (counting cnt back down to zero)."""
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = r < n_routes
    e = tl.load(lid_ptr + r, mask=m, other=-1)
    live = m & (e >= 0)
    es = tl.where(live, e, 0)
    old = tl.atomic_add(cnt_ptr + es, tl.where(live, -1, 0), mask=live, sem="relaxed")
    base = tl.load(base_ptr + es, mask=live, other=0)
    tl.store(sorted_ptr + base + old - 1, r, mask=live)


# ------------------------------------------------------------------ routing

@triton.jit
def _routing_kernel(logits_ptr, logits2_ptr, bias_ptr, ids_ptr, w_ptr, lid_ptr, cnt_ptr, local_start_ptr, T,
                    mult, eps, TWO: tl.constexpr, NE: tl.constexpr, TOPK_: tl.constexpr, BT: tl.constexpr,
                    NL: tl.constexpr):
    """sigmoid(logits * mult) (+ bias to choose), iterative top-8, renormalized weights, local ids
    ((id - local_start) mod 256 if < 32 else -1) and the per-expert local route counts."""
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    tm = t < T
    ee = tl.arange(0, NE)
    lg = tl.load(logits_ptr + t[:, None] * NE + ee[None, :], mask=tm[:, None], other=0.0)
    if TWO:
        lg += tl.load(logits2_ptr + t[:, None] * NE + ee[None, :], mask=tm[:, None], other=0.0)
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
def _wsum_kernel(y_ptr, w_ptr, lid_ptr, nw_ptr, out_ptr, eps, H: tl.constexpr, TOPK_: tl.constexpr):
    tok = tl.program_id(0)
    offs = tl.arange(0, H)
    nw = tl.load(nw_ptr + offs).to(tl.float32)
    acc = tl.zeros((H,), dtype=tl.float32)
    for k in tl.static_range(TOPK_):
        r = tok * TOPK_ + k
        if tl.load(lid_ptr + r) >= 0:
            x = tl.load(y_ptr + r.to(tl.int64) * H + offs).to(tl.float32) * nw
            rs = tl.rsqrt(tl.sum(x * x, 0) / H + eps)
            acc += x * (rs * tl.load(w_ptr + r))
    tl.store(out_ptr + tok.to(tl.int64) * H + offs, acc.to(tl.bfloat16))
