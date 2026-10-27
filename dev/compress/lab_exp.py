"""Lossless BF16 weight compression for muse_bf16_proj: H200 lab module. MEASUREMENT ONLY (never in a submission).

Format (12 bits/weight + a sparse exception list), per matrix W [N, K] bf16:
  base  = start of the best 15-wide contiguous exponent window (codes 1..15 -> exponent base..base+14).
  s     [N, K]   uint8: sign<<7 | mantissa (0 for exceptions).
  c     [N, K/2] uint8: 4-bit codes, two per byte. Within each K block of BK: byte j of the block holds
                 lo nibble = code of k = j, hi nibble = code of k = j + BK/2 (so no interleave in the kernel:
                 the block is two [BN, BK/2] half tiles, each decoded with one nibble and fed to its own tl.dot).
  code 0 = escape: decodes to +0. Every weight outside the window except +0 (zeros' sign, subnormals, tiny,
                 huge, inf/nan) goes to an exact COO list (row, col, bf16 value).
  GEMM: out = x @ W_dec^T + x @ P^T where P holds the exceptions: patch = one extra small tl.dot per CTA
        (P tile [BN, ECAP] built from the CTA's fixed-capacity segment, gathered x columns [ECAP, BM]), so the
        products are exact and a probe row (one power-of-two input) reproduces the weight column exactly.
Decode (inline PTX, 4 weights per 32-bit lane, 11-12 integer ops per 4 weights): nibble extract, escape mask via
prmt sign-replicate, exponent byte = code + base - 1, two lop3 to build the bf16 high/low bytes, two prmt to
interleave.

Experiments (all print compact lines; timing = labutil judge-like graph replays with a cold L2):
  cz_exact   bit-exact decode of the 4 BF16 layers on the GPU (asm + pure-Triton decoders) + GEMM error/probe check
  cz_main    compressed vs incumbent (frozen TUNED config of dev/cand_v2_fixed.py) at m in {1, 8, 16, 32}
  cz_decode  in-situ decode cost (trivial / asm / pure-Triton decoder) and patch cost (none / fused / separate)
  cz_stream  raw streaming of bf16 vs the two planes (no MMA), same tiling
"""
import math
import statistics
import time

import torch
import triton
import triton.language as tl

import labutil as LU

LAYERS = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096)}
SLICE_ROWS = 1024  # unpooler at m <= 8
SEED = 777  # synthetic weights, same distribution as the generator (randn / sqrt(k) -> bf16), different seed
WIN = 15  # in-window exponents (codes 1..15); code 0 = escape
WS_FLOATS = 16 << 20
N_COUNTERS = 1 << 16
MS = (1, 8, 16, 32)
OPT = dict(max_stages=8, cap=dict(cz_exact=30, cz_main=130, cz_decode=45, cz_stream=15, cz_dthru=15))  # local: max_stages=2

# incumbent frozen table (dev/cand_v2_fixed.py TUNED, H200 check 7832c6defd054f50):
# cfg = (BLOCK_N, BLOCK_M, BLOCK_K, split, num_warps, num_stages, evict_first, atomic)
INC = {
    ("o", 1): (64, 16, 256, 1, 4, 4, 1, 0), ("o", 8): (64, 16, 256, 1, 4, 4, 1, 0),
    ("o", 16): (64, 16, 256, 1, 4, 4, 0, 0), ("o", 32): (64, 32, 128, 1, 4, 4, 0, 0),
    ("pooler", 1): (64, 16, 256, 2, 4, 4, 1, 0), ("pooler", 8): (64, 16, 256, 2, 4, 4, 0, 0),
    ("pooler", 16): (64, 16, 128, 4, 4, 3, 0, 0), ("pooler", 32): (64, 32, 256, 2, 4, 4, 1, 0),
    ("qkv_gate", 1): (64, 16, 256, 2, 4, 4, 0, 0), ("qkv_gate", 8): (64, 16, 256, 2, 4, 4, 0, 0),
    ("qkv_gate", 16): (64, 16, 256, 2, 4, 4, 0, 0), ("qkv_gate", 32): (64, 32, 256, 2, 4, 4, 1, 0),
    ("unpooler", 1): (64, 16, 256, 4, 4, 4, 0, 0), ("unpooler", 8): (64, 16, 256, 8, 4, 4, 0, 0),
    ("unpooler", 16): (64, 16, 256, 1, 4, 4, 0, 0), ("unpooler", 32): (64, 32, 256, 1, 4, 4, 0, 0),
}

# ------------------------------------------------------------------------------------------------ decode (PTX)
# $0,$1: 4 bf16 out; $2: 4 s bytes; $3: 4 code bytes (raw, both nibbles); $4..$7: (base-1)*0x01010101.
# lop3 0xD8 = (a & ~c) | (b & c); 0xE4 = (a & c) | (b & ~c).
_DEC_LO = tl.constexpr("""{
.reg .b32 rc, re, rm, rt, rh, rl;
and.b32 rc, $3, 0x0F0F0F0F;
add.u32 rt, rc, 0x7F7F7F7F;
prmt.b32 rm, rt, 0, 0xBA98;
add.u32 re, rc, $4;
and.b32 re, re, rm;
shr.b32 rt, re, 1;
lop3.b32 rh, rt, $2, 0x80808080, 0xD8;
shl.b32 rt, re, 7;
lop3.b32 rl, rt, $2, 0x80808080, 0xE4;
prmt.b32 $0, rl, rh, 0x5140;
prmt.b32 $1, rl, rh, 0x7362;
}""")
_DEC_HI = tl.constexpr("""{
.reg .b32 rc, re, rm, rt, rh, rl;
shr.b32 rt, $3, 4;
and.b32 rc, rt, 0x0F0F0F0F;
add.u32 rt, rc, 0x7F7F7F7F;
prmt.b32 rm, rt, 0, 0xBA98;
add.u32 re, rc, $4;
and.b32 re, re, rm;
shr.b32 rt, re, 1;
lop3.b32 rh, rt, $2, 0x80808080, 0xD8;
shl.b32 rt, re, 7;
lop3.b32 rl, rt, $2, 0x80808080, 0xE4;
prmt.b32 $0, rl, rh, 0x5140;
prmt.b32 $1, rl, rh, 0x7362;
}""")
_DEC_CONS = tl.constexpr("=r,=r,r,r,r,r,r,r")
# DEC 0: cost floor (2 prmt per 4 weights, wrong values); DEC 3: 16-wide window, no escape mask (wrong for
# exceptions; isolates the escape's cost)
_DEC_TRIV = tl.constexpr("""{
prmt.b32 $0, $2, $3, 0x5140;
prmt.b32 $1, $2, $3, 0x7362;
}""")
_DEC3_LO = tl.constexpr("""{
.reg .b32 rc, re, rt, rh, rl;
and.b32 rc, $3, 0x0F0F0F0F;
add.u32 re, rc, $4;
shr.b32 rt, re, 1;
lop3.b32 rh, rt, $2, 0x80808080, 0xD8;
shl.b32 rt, re, 7;
lop3.b32 rl, rt, $2, 0x80808080, 0xE4;
prmt.b32 $0, rl, rh, 0x5140;
prmt.b32 $1, rl, rh, 0x7362;
}""")
_DEC3_HI = tl.constexpr("""{
.reg .b32 rc, re, rt, rh, rl;
shr.b32 rt, $3, 4;
and.b32 rc, rt, 0x0F0F0F0F;
add.u32 re, rc, $4;
shr.b32 rt, re, 1;
lop3.b32 rh, rt, $2, 0x80808080, 0xD8;
shl.b32 rt, re, 7;
lop3.b32 rl, rt, $2, 0x80808080, 0xE4;
prmt.b32 $0, rl, rh, 0x5140;
prmt.b32 $1, rl, rh, 0x7362;
}""")
# DEC 4: "low-byte" format timing (s = exact bf16 low byte, code = sign<<3 | (exp>>1) - Q): 6 ops / 4 weights.
# Values are only right for planes encoded that way (timing-only here).
_DEC4_LO = tl.constexpr("""{
.reg .b32 rj, rq, rt, rh;
and.b32 rj, $3, 0x07070707;
add.u32 rq, rj, $4;
shl.b32 rt, $3, 4;
lop3.b32 rh, rt, rq, 0x80808080, 0xE4;
prmt.b32 $0, $2, rh, 0x5140;
prmt.b32 $1, $2, rh, 0x7362;
}""")
_DEC4_HI = tl.constexpr("""{
.reg .b32 rj, rq, rt, rh;
shr.b32 rt, $3, 4;
and.b32 rj, rt, 0x07070707;
add.u32 rq, rj, $4;
lop3.b32 rh, $3, rq, 0x80808080, 0xE4;
prmt.b32 $0, $2, rh, 0x5140;
prmt.b32 $1, $2, rh, 0x7362;
}""")


@triton.jit
def _dec(s, c, b4t, bm1, HI: tl.constexpr, DEC: tl.constexpr):
    """s, c: uint8 tiles (same shape) -> bf16 tile. DEC 1 = PTX (exact), 2 = pure Triton (exact),
    0 = 2-prmt glue (wrong values; same bytes, minimal ALU: the cost floor), 3 = PTX without escape mask."""
    if DEC == 1:
        if HI:
            w = tl.inline_asm_elementwise(_DEC_HI, _DEC_CONS, [s, c, b4t], dtype=tl.bfloat16, is_pure=True, pack=4)
        else:
            w = tl.inline_asm_elementwise(_DEC_LO, _DEC_CONS, [s, c, b4t], dtype=tl.bfloat16, is_pure=True, pack=4)
    elif DEC == 2:
        if HI:
            ci = (c >> 4).to(tl.int32)
        else:
            ci = (c & 15).to(tl.int32)
        si = s.to(tl.int32)
        e = tl.where(ci == 0, 0, ci + bm1)
        bits = ((si & 0x80) << 8) | (e << 7) | (si & 0x7F)
        w = bits.to(tl.int16).to(tl.bfloat16, bitcast=True)
    elif DEC == 4:
        if HI:
            w = tl.inline_asm_elementwise(_DEC4_HI, _DEC_CONS, [s, c, b4t], dtype=tl.bfloat16, is_pure=True, pack=4)
        else:
            w = tl.inline_asm_elementwise(_DEC4_LO, _DEC_CONS, [s, c, b4t], dtype=tl.bfloat16, is_pure=True, pack=4)
    elif DEC == 3:
        if HI:
            w = tl.inline_asm_elementwise(_DEC3_HI, _DEC_CONS, [s, c, b4t], dtype=tl.bfloat16, is_pure=True, pack=4)
        else:
            w = tl.inline_asm_elementwise(_DEC3_LO, _DEC_CONS, [s, c, b4t], dtype=tl.bfloat16, is_pure=True, pack=4)
    else:
        w = tl.inline_asm_elementwise(_DEC_TRIV, _DEC_CONS, [s, c, b4t], dtype=tl.bfloat16, is_pure=True, pack=4)
    return w


@triton.jit
def _cgemm_kernel(
    x_ptr, s_ptr, c_ptr, out_ptr, ws_ptr, cnt_ptr, pr_ptr, pc_ptr, pv_ptr,
    M, K, nkb, split, b4, bm1, stride_xm, stride_om,
    BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, ECAP: tl.constexpr,
    PATCH: tl.constexpr, DEC: tl.constexpr, EVICT: tl.constexpr,
):
    """Swap-AB split-K skinny GEMM on the compressed planes (incumbent structure + decode + fused patch)."""
    BKH: tl.constexpr = BLOCK_K // 2
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    offs_nl = tl.arange(0, BLOCK_N)
    offs_ml = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + offs_nl
    offs_m = pid_m * BLOCK_M + offs_ml
    offs_h = tl.arange(0, BKH)
    kb0 = pid_k * nkb // split
    kb1 = (pid_k + 1) * nkb // split
    s_ptrs = s_ptr + offs_n[:, None] * K + (kb0 * BLOCK_K + offs_h)[None, :]
    c_ptrs = c_ptr + offs_n[:, None] * (K // 2) + (kb0 * BKH + offs_h)[None, :]
    x_ptrs = x_ptr + offs_m[None, :] * stride_xm + (kb0 * BLOCK_K + offs_h)[:, None]
    m_mask = offs_m[None, :] < M
    b4t = tl.full([BLOCK_N, BKH], b4, tl.int32)
    if PATCH == 1:
        offs_e = tl.arange(0, ECAP)
        seg = (pid_n * split + pid_k) * ECAP
        pr = tl.load(pr_ptr + seg + offs_e)
        pc = tl.load(pc_ptr + seg + offs_e)
        pv = tl.load(pv_ptr + seg + offs_e)
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for _ in range(kb0, kb1):
        if EVICT:
            c = tl.load(c_ptrs, eviction_policy="evict_first")
            s1 = tl.load(s_ptrs, eviction_policy="evict_first")
            s2 = tl.load(s_ptrs + BKH, eviction_policy="evict_first")
        else:
            c = tl.load(c_ptrs)
            s1 = tl.load(s_ptrs)
            s2 = tl.load(s_ptrs + BKH)
        x1 = tl.load(x_ptrs, mask=m_mask, other=0.0)
        x2 = tl.load(x_ptrs + BKH, mask=m_mask, other=0.0)
        w1 = _dec(s1, c, b4t, bm1, False, DEC)
        acc = tl.dot(w1, x1, acc)
        w2 = _dec(s2, c, b4t, bm1, True, DEC)
        acc = tl.dot(w2, x2, acc)
        s_ptrs += BLOCK_K
        c_ptrs += BKH
        x_ptrs += BLOCK_K
    if PATCH == 1:
        p = tl.where(pr[None, :] == offs_nl[:, None], pv[None, :], 0.0).to(tl.bfloat16)
        xe = tl.load(x_ptr + offs_m[None, :] * stride_xm + pc[:, None], mask=m_mask, other=0.0)
        acc = tl.dot(p, xe, acc)

    out_ptrs = out_ptr + offs_m[None, :] * stride_om + offs_n[:, None]
    if split == 1:
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask)
    else:
        tile = pid_m * tl.num_programs(0) + pid_n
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
            tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")


@triton.jit
def _patch_kernel(x_ptr, out_ptr, pr_ptr, pc_ptr, pv_ptr, M, stride_xm, stride_om,
                  BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, ECAP: tl.constexpr):
    """Separate patch launch: out[m, rows of tile] += x[m, cols] * v (read-modify-write, tile-owned rows)."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_nl = tl.arange(0, BLOCK_N)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_e = tl.arange(0, ECAP)
    m_mask = offs_m[None, :] < M
    pr = tl.load(pr_ptr + pid_n * ECAP + offs_e)
    pc = tl.load(pc_ptr + pid_n * ECAP + offs_e)
    pv = tl.load(pv_ptr + pid_n * ECAP + offs_e)
    p = tl.where(pr[None, :] == offs_nl[:, None], pv[None, :], 0.0).to(tl.bfloat16)
    xe = tl.load(x_ptr + offs_m[None, :] * stride_xm + pc[:, None], mask=m_mask, other=0.0)
    acc = tl.dot(p, xe)
    out_ptrs = out_ptr + offs_m[None, :] * stride_om + (pid_n * BLOCK_N + offs_nl)[:, None]
    o = tl.load(out_ptrs, mask=m_mask, other=0.0).to(tl.float32)
    tl.store(out_ptrs, (o + acc).to(out_ptr.dtype.element_ty), mask=m_mask)


@triton.jit
def _decode_kernel(s_ptr, c_ptr, o_ptr, K, b4, bm1, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                   DEC: tl.constexpr):
    """Planes -> bf16 matrix (exceptions decode to +0; the COO list is scattered afterwards)."""
    BKH: tl.constexpr = BLOCK_K // 2
    pid_n = tl.program_id(0)
    kb = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_h = tl.arange(0, BKH)
    rowk = offs_n[:, None] * K
    c = tl.load(c_ptr + offs_n[:, None] * (K // 2) + (kb * BKH + offs_h)[None, :])
    s1 = tl.load(s_ptr + rowk + (kb * BLOCK_K + offs_h)[None, :])
    s2 = tl.load(s_ptr + rowk + (kb * BLOCK_K + BKH + offs_h)[None, :])
    b4t = tl.full([BLOCK_N, BKH], b4, tl.int32)
    w1 = _dec(s1, c, b4t, bm1, False, DEC)
    w2 = _dec(s2, c, b4t, bm1, True, DEC)
    tl.store(o_ptr + rowk + (kb * BLOCK_K + offs_h)[None, :], w1)
    tl.store(o_ptr + rowk + (kb * BLOCK_K + BKH + offs_h)[None, :], w2)


@triton.jit
def _stream_kernel(a_ptr, b_ptr, sink_ptr, ROW_A, ROW_B, nkb, split,
                   BLOCK_N: tl.constexpr, TA: tl.constexpr, TB: tl.constexpr, EVICT: tl.constexpr):
    """Stream [BLOCK_N, TA] int32 tiles of plane a (+ [BLOCK_N, TB] of plane b if TB > 0), XOR-reduce; same
    tiling/split as the GEMMs. Bytes only, no MMA."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    kb0 = pid_k * nkb // split
    kb1 = (pid_k + 1) * nkb // split
    pa = a_ptr + offs_n[:, None] * ROW_A + (kb0 * TA + tl.arange(0, TA))[None, :]
    acc = tl.zeros((BLOCK_N, TA), dtype=tl.int32)
    if TB > 0:
        pb = b_ptr + offs_n[:, None] * ROW_B + (kb0 * TB + tl.arange(0, TB))[None, :]
        accb = tl.zeros((BLOCK_N, TB), dtype=tl.int32)
    for _ in range(kb0, kb1):
        if EVICT:
            acc ^= tl.load(pa, eviction_policy="evict_first")
        else:
            acc ^= tl.load(pa)
        pa += TA
        if TB > 0:
            accb ^= tl.load(pb)
            pb += TB
    r = tl.xor_sum(acc, axis=1)
    if TB > 0:
        r = r ^ tl.xor_sum(accb, axis=1)
    tl.store(sink_ptr + pid_k * tl.num_programs(0) * BLOCK_N + offs_n, r)


@triton.jit
def _dthru_kernel(s_ptr, c_ptr, sink_ptr, K, nkb, split, b4, bm1, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                  DEC: tl.constexpr):
    """Decode throughput without MMA: stream both planes at the GEMM tiling, decode (DEC -1 = no decode, xor the
    raw bytes; 0..3 as _dec), xor-reduce the bf16 bits. Same bytes for every DEC, so the difference is decode ALU."""
    BKH: tl.constexpr = BLOCK_K // 2
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_h = tl.arange(0, BKH)
    kb0 = pid_k * nkb // split
    kb1 = (pid_k + 1) * nkb // split
    s_ptrs = s_ptr + offs_n[:, None] * K + (kb0 * BLOCK_K + offs_h)[None, :]
    c_ptrs = c_ptr + offs_n[:, None] * (K // 2) + (kb0 * BKH + offs_h)[None, :]
    b4t = tl.full([BLOCK_N, BKH], b4, tl.int32)
    acc = tl.zeros((BLOCK_N, BKH), dtype=tl.int16)
    acc8 = tl.zeros((BLOCK_N, BKH), dtype=tl.uint8)
    for _ in range(kb0, kb1):
        c = tl.load(c_ptrs)
        s1 = tl.load(s_ptrs)
        s2 = tl.load(s_ptrs + BKH)
        if DEC < 0:
            acc8 ^= c ^ s1 ^ s2
        else:
            w1 = _dec(s1, c, b4t, bm1, False, DEC)
            w2 = _dec(s2, c, b4t, bm1, True, DEC)
            acc ^= w1.to(tl.int16, bitcast=True) ^ w2.to(tl.int16, bitcast=True)
        s_ptrs += BLOCK_K
        c_ptrs += BKH
    r = tl.xor_sum(acc.to(tl.int32), axis=1) ^ tl.xor_sum(acc8.to(tl.int32), axis=1)
    tl.store(sink_ptr + pid_k * tl.num_programs(0) * BLOCK_N + offs_n, r)


# ------------------------------------------------------------------------------------------- incumbent (copy)
@triton.jit
def _skinny_kernel(
    x_ptr, w_ptr, w2_ptr, out_ptr, ws_ptr, cnt_ptr,
    M, N, nkb, split,
    stride_xm, stride_wn, stride_om,
    BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, HILO: tl.constexpr,
    EVICT: tl.constexpr, ATOMIC: tl.constexpr,
):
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

    out_ptrs = out_ptr + offs_m[None, :] * stride_om + offs_n[:, None]
    if ATOMIC:
        tl.atomic_add(out_ptrs, acc, mask=m_mask, sem="relaxed", scope="gpu")
    elif split == 1:
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask)
    else:
        tile = pid_m * tl.num_programs(0) + pid_n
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
            tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")


# ------------------------------------------------------------------------------------------------------ codec
def synth_weights(seed=SEED, device="cuda", layers=None):
    gen = torch.Generator(device=device).manual_seed(seed)
    return {name: (torch.randn((n, k), generator=gen, device=device) / math.sqrt(k)).to(torch.bfloat16)
            for name, (n, k) in (layers or LAYERS).items()}


def exp_hist(w):
    e = (w.view(torch.int16).to(torch.int32) >> 7) & 0xFF
    return torch.bincount(e.flatten(), minlength=256).cpu()


def best_window(hist, width=WIN):
    """Start of the contiguous exponent window [b, b+width) with most weights; b >= 1, b + width <= 255."""
    cs = torch.cat([torch.zeros(1, dtype=torch.int64), hist.to(torch.int64).cumsum(0)])
    sums = cs[width:256] - cs[:256 - width]  # sums[b] = hist[b:b+width]
    sums[0] = -1  # exponent 0 (zeros/subnormals) never in the window
    sums[256 - width:] = -1
    return int(sums[: 256 - width].argmax())


def entropy_bits(hist):
    p = hist.double() / hist.sum()
    p = p[p > 0]
    return float(-(p * p.log2()).sum())


def encode(w, bk=256, base=None):
    """w bf16 [N, K] -> dict(s, c, base, bk, rows, cols, vals, ...). K % bk == 0."""
    n, k = w.shape
    b = w.view(torch.int16).to(torch.int32)
    e = (b >> 7) & 0xFF
    if base is None:
        base = best_window(exp_hist(w))
    inw = (e >= base) & (e < base + WIN)
    code = torch.where(inw, e - base + 1, torch.zeros_like(e))
    s = torch.where(inw, ((b >> 8) & 0x80) | (b & 0x7F), torch.zeros_like(b)).to(torch.uint8).contiguous()
    c4 = code.view(n, k // bk, 2, bk // 2)
    cpl = (c4[:, :, 0, :] | (c4[:, :, 1, :] << 4)).to(torch.uint8).reshape(n, k // 2).contiguous()
    exc = (~inw) & (b != 0)  # +0 decodes exactly from code 0; everything else outside the window is patched
    rows, cols = exc.nonzero(as_tuple=True)
    del b, e, code, c4, exc
    bm1 = base - 1
    b4 = bm1 * 0x01010101
    if b4 >= 1 << 31:
        b4 -= 1 << 32
    return dict(s=s, c=cpl, base=base, bm1=bm1, b4=b4, bk=bk, n=n, k=k, rows=rows.to(torch.int32),
                cols=cols.to(torch.int32), vals=w[rows, cols].contiguous(), n_out=int((~inw).sum()))


def _next_pow2(v):
    p = 16
    while p < v:
        p *= 2
    return p


def segments(enc, n_rows, bn, split, bk):
    """Fixed-capacity exception segments, one per (n tile, k split) CTA: rows (-1 = pad), cols, vals."""
    nkb = enc["k"] // bk
    dev = enc["s"].device
    keep = enc["rows"] < n_rows
    rows, cols, vals = enc["rows"][keep].long(), enc["cols"][keep].long(), enc["vals"][keep]
    bounds = torch.tensor([p * nkb // split for p in range(1, split + 1)], device=dev, dtype=torch.int64)
    tile = rows // bn
    pidk = torch.searchsorted(bounds, cols // bk, right=True)
    seg = tile * split + pidk
    nseg = (n_rows // bn) * split
    counts = torch.bincount(seg, minlength=nseg)
    mx = int(counts.max()) if seg.numel() else 0
    cap = _next_pow2(max(16, mx))
    order = torch.argsort(seg, stable=True)
    seg_s = seg[order]
    starts = torch.cumsum(counts, 0) - counts
    pos = torch.arange(seg_s.numel(), device=dev) - starts[seg_s]
    flat = seg_s * cap + pos
    pr = torch.full((nseg * cap,), -1, dtype=torch.int32, device=dev)
    pc = torch.zeros(nseg * cap, dtype=torch.int32, device=dev)
    pv = torch.zeros(nseg * cap, dtype=torch.bfloat16, device=dev)
    pr[flat] = (rows[order] - tile[order] * bn).to(torch.int32)
    pc[flat] = cols[order].to(torch.int32)
    pv[flat] = vals[order]
    return dict(pr=pr, pc=pc, pv=pv, cap=cap, max=mx, mean=float(counts.float().mean()) if nseg else 0.0)


def decode_matrix(enc, dec=1, bn=64):
    n, k, bk = enc["n"], enc["k"], enc["bk"]
    out = torch.empty((n, k), dtype=torch.bfloat16, device=enc["s"].device)
    _decode_kernel[(n // bn, k // bk)](enc["s"], enc["c"], out, k, enc["b4"], enc["bm1"], BLOCK_N=bn, BLOCK_K=bk,
                                       DEC=dec, num_warps=4)
    out[enc["rows"].long(), enc["cols"].long()] = enc["vals"]
    return out


# ---------------------------------------------------------------------------------------------------- launch
class Ctx:
    def __init__(self, dev):
        self.ws = torch.empty(WS_FLOATS, dtype=torch.float32, device=dev)
        self.cnt = torch.zeros(N_COUNTERS, dtype=torch.int32, device=dev)


def run_inc(x, w, cfg, ctx):
    bn, bm, bk, split, nw, ns, ev, at = cfg
    ns = min(ns, OPT["max_stages"])
    m, k = x.shape
    n = w.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _skinny_kernel[(n // bn, split, -(-m // bm))](
        x, w, w, out, ctx.ws, ctx.cnt, m, n, k // bk, split, x.stride(0), w.stride(0), out.stride(0),
        BLOCK_N=bn, BLOCK_M=bm, BLOCK_K=bk, HILO=False, EVICT=bool(ev), ATOMIC=False, num_warps=nw, num_stages=ns)
    return out


def run_comp(x, enc, n, cfg, seg, ctx, patch=1, dec=1, pseg=None):
    """cfg = (BLOCK_N, BLOCK_M, BLOCK_K, split, warps, stages, evict). patch 1 = fused (seg), 2 = separate launch
    (pseg = split-1 segments), 0 = none."""
    bn, bm, bk, split, nw, ns, ev = cfg
    ns = min(ns, OPT["max_stages"])
    m, k = x.shape
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    sg = seg if patch == 1 else pseg
    _cgemm_kernel[(n // bn, split, -(-m // bm))](
        x, enc["s"], enc["c"], out, ctx.ws, ctx.cnt, sg["pr"], sg["pc"], sg["pv"],
        m, k, k // bk, split, enc["b4"], enc["bm1"], x.stride(0), out.stride(0),
        BLOCK_N=bn, BLOCK_M=bm, BLOCK_K=bk, ECAP=sg["cap"], PATCH=1 if patch == 1 else 0, DEC=dec, EVICT=bool(ev),
        num_warps=nw, num_stages=ns)
    if patch == 2:
        _patch_kernel[(n // bn, -(-m // bm))](x, out, pseg["pr"], pseg["pc"], pseg["pv"], m, x.stride(0),
                                              out.stride(0), BLOCK_N=bn, BLOCK_M=bm, ECAP=pseg["cap"], num_warps=4)
    return out


def n_for(layer, m):
    return SLICE_ROWS if layer == "unpooler" and m <= 8 else LAYERS[layer][0]


def make_x(m, k, dev, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    return torch.randn((m, k), generator=g, device=dev).to(torch.bfloat16)


def rel_err(out, ref):
    return float((out.double() - ref).norm() / ref.norm().clamp(min=1e-30))


# ------------------------------------------------------------------------------------------------- timing
def _time_set(fns, rounds=3, reps=16):
    """Interleaved judge-like timing of several callables: capture each, then `rounds` x (each graph `reps` cold
    replays). Returns (list of median event us, list of CUPTI span us or None)."""
    graphs = [LU.capture(f) for f in fns]
    ts = [[] for _ in fns]
    for _ in range(rounds):
        for i, g in enumerate(graphs):
            r = LU.time_graph(g, reps=reps)
            ts[i].append(r["med"])
    med = [statistics.median(t) for t in ts]
    spans = [None] * len(fns)
    try:
        res = LU.cupti_batch(graphs, reps=10)
        spans = [r.get("span") for r in res]
    except Exception:
        pass
    del graphs
    return med, spans


def _cfg_str(c):
    return f"{c[0]}/{c[1]}/{c[2]}/s{c[3]}/w{c[4]}/st{c[5]}{'/ef' if c[6] else ''}"


def _comp_cands(layer, m, n, k, inc):
    """Compressed configs: the incumbent's tiling first, then a small sweep."""
    bn, bm, bk, split, nw, ns, ev, _ = inc
    out = [(bn, bm, bk, split, nw, ns, ev)]
    tiles = n // bn

    def add(c):
        cbn, cbm, cbk, csp, cnw, cns, cev = c
        if n % cbn or k % cbk or csp > k // cbk or csp < 1 or c in out:
            return
        if csp > 1 and (n // cbn) * (-(-m // cbm)) * csp * cbn * cbm > WS_FLOATS:
            return
        out.append(c)

    add((bn, bm, bk, split, nw, ns, 1 - ev))
    add((bn, bm, bk, split, 8, ns, ev))
    add((bn, bm, bk, split * 2, nw, ns, ev))
    add((bn, bm, bk, max(1, split // 2), nw, ns, ev))
    add((bn, bm, 128 if bk == 256 else 256, split, nw, ns, ev))
    add((bn, bm, bk, split, nw, 3 if ns >= 4 else 4, ev))
    sm_split = max(1, round(132 / tiles))
    add((bn, bm, bk, sm_split, nw, ns, ev))
    add((bn, bm, bk, max(1, round(264 / tiles)), nw, ns, ev))
    add((128, bm, bk, split, 8, ns, ev))
    if bn == 64 and bk == 256 and bm == 16:
        add((bn, bm, bk, split, nw, 6, ev))
    add((32, bm, bk, split, nw, ns, ev))
    return out


# ------------------------------------------------------------------------------------------------ experiments
def exp_exact(budget_s):
    """Bit-exact decode of the 4 BF16 layers (asm + pure Triton) + GEMM error and probe-row exactness."""
    budget_s = min(budget_s, OPT["cap"]["cz_exact"])
    dev = "cuda"
    t0 = time.time()
    W = synth_weights(device=dev)
    ctx = Ctx(dev)
    lines = []
    for layer, w in W.items():
        n, k = w.shape
        h = exp_hist(w)
        enc = encode(w, 256)
        ok1 = torch.equal(decode_matrix(enc, 1).view(torch.int16), w.view(torch.int16))
        ok2 = torch.equal(decode_matrix(enc, 2).view(torch.int16), w.view(torch.int16))
        enc128 = encode(w, 128)
        ok3 = torch.equal(decode_matrix(enc128, 1).view(torch.int16), w.view(torch.int16))
        nexc = int(enc["rows"].numel())
        top16 = best_window(h, 16)
        bits = 12 + nexc * 80 / (n * k)  # COO entry = row/col int32 + bf16 value (padded segments not counted)
        lines.append(f"{layer} H={entropy_bits(h):.2f}b win15={enc['base']}-{enc['base'] + WIN - 1} "
                     f"top16={top16}-{top16 + 15} out={enc['n_out']} patched={nexc} ({100 * nexc / (n * k):.4f}%) "
                     f"zeros={int(h[0])} bits/w={bits:.3f} exact asm256={ok1} tri256={ok2} asm128={ok3}")
        for m in MS:
            nn = n_for(layer, m)
            cfg = INC[(layer, m)][:7]
            x = make_x(m, k, dev, seed=m)
            col = int(enc["cols"][0]) if nexc else 0
            x[0].zero_()
            x[0, col] = 32.0  # probe row hitting an exception column
            seg = segments(enc if cfg[2] == 256 else enc128, nn, cfg[0], cfg[3], cfg[2])
            e_use = enc if cfg[2] == 256 else enc128
            out = run_comp(x, e_use, nn, cfg, seg, ctx, patch=1, dec=1)
            inc = run_inc(x, w[:nn], INC[(layer, m)], ctx)
            ref = x.double() @ w[:nn].double().T
            torch.cuda.synchronize()
            probe_ok = torch.equal(out[0].view(torch.int16), (x[0, col].float() * w[:nn, col].float()).to(
                torch.bfloat16).view(torch.int16))
            lines.append(f"  {layer} m{m} n{nn} relerr comp={rel_err(out, ref):.2e} inc={rel_err(inc, ref):.2e} "
                         f"probe_exact={probe_ok} ecap={seg['cap']} max={seg['max']}")
        del enc, enc128
        if time.time() - t0 > budget_s - 5:
            lines.append("budget stop")
            break
    del W, ctx
    torch.cuda.synchronize()
    return lines


def exp_main(budget_s):
    """Per (layer, m): incumbent (TUNED cfg) vs compressed (fused patch, asm decode), incumbent tiling + sweep."""
    budget_s = min(budget_s, OPT["cap"]["cz_main"])
    dev = "cuda"
    t0 = time.time()
    W = synth_weights(device=dev)
    ctx = Ctx(dev)
    e0 = LU.empty_us()
    LU.emit(f"empty_us={e0:.2f}")
    lines = []
    order = [("pooler", m) for m in MS] + [("qkv_gate", m) for m in MS] + [("unpooler", m) for m in MS] + \
            [("o", m) for m in MS]
    encs = {}
    for layer, m in order:
        if time.time() - t0 > budget_s - 8:
            LU.emit(f"budget stop before {layer} m{m}")
            break
        w = W[layer]
        n, k = w.shape
        nn = n_for(layer, m)
        x = make_x(m, k, dev, seed=100 + m)
        ref = x.double() @ w[:nn].double().T
        inc_cfg = INC[(layer, m)]
        cands = _comp_cands(layer, m, nn, k, inc_cfg)
        fns, names = [lambda: run_inc(x, w[:nn], inc_cfg, ctx)], ["inc"]
        for cfg in cands:
            bk = cfg[2]
            if (layer, bk) not in encs:
                encs[(layer, bk)] = encode(w, bk)
            enc = encs[(layer, bk)]
            seg = segments(enc, nn, cfg[0], cfg[3], bk)
            try:
                out = run_comp(x, enc, nn, cfg, seg, ctx)
                torch.cuda.synchronize()
                err = rel_err(out, ref)
                if not err < 5e-3:
                    LU.emit(f"{layer} m{m} BAD {_cfg_str(cfg)} err={err:.2e}")
                    continue
            except Exception as ex:  # noqa: BLE001
                LU.emit(f"{layer} m{m} ERR {_cfg_str(cfg)} {type(ex).__name__}: {str(ex)[:80]}")
                continue
            fns.append(lambda enc=enc, cfg=cfg, seg=seg: run_comp(x, enc, nn, cfg, seg, ctx))
            names.append(_cfg_str(cfg) + f"/e{seg['cap']}")
            if time.time() - t0 > budget_s - 10:
                break
        med, spans = _time_set(fns)
        inc_t, inc_s = med[0], spans[0]
        best = min(range(1, len(med)), key=lambda i: med[i]) if len(med) > 1 else None
        same = med[1] if len(med) > 1 else float("nan")
        parts = [f"{layer} m{m} n{nn} inc={inc_t:.2f}/{LU.f1(inc_s)}"]
        if best is not None:
            parts.append(f"same={same:.2f}/{LU.f1(spans[1])} best={med[best]:.2f}/{LU.f1(spans[best])} "
                         f"d={inc_t - med[best]:+.2f} [{names[best]}]")
            others = sorted(range(1, len(med)), key=lambda i: med[i])[:4]
            parts.append("| " + " ".join(f"{med[i]:.2f}:{names[i]}" for i in others))
        LU.emit(" ".join(parts))
        lines.append(f"sum {layer} m{m} inc={inc_t:.2f} best={med[best] if best else float('nan'):.2f}")
    del W, ctx, encs
    torch.cuda.synchronize()
    return [f"total {time.time() - t0:.0f}s"]


def exp_decode(budget_s):
    """In-situ cost split: decoder (0 trivial / 1 asm / 2 pure Triton) and patch (0 none / 1 fused / 2 separate)."""
    budget_s = min(budget_s, OPT["cap"]["cz_decode"])
    dev = "cuda"
    t0 = time.time()
    W = synth_weights(device=dev, layers={k: LAYERS[k] for k in ("pooler", "qkv_gate", "unpooler", "o")})
    ctx = Ctx(dev)
    shapes = [("pooler", 1), ("pooler", 16), ("qkv_gate", 1), ("unpooler", 1), ("unpooler", 16), ("o", 16)]
    for layer, m in shapes:
        if time.time() - t0 > budget_s - 8:
            LU.emit("budget stop")
            break
        w = W[layer]
        n, k = w.shape
        nn = n_for(layer, m)
        x = make_x(m, k, dev, seed=7)
        cfg = INC[(layer, m)][:7]
        enc = encode(w, cfg[2])
        seg = segments(enc, nn, cfg[0], cfg[3], cfg[2])
        pseg = segments(enc, nn, cfg[0], 1, cfg[2])
        variants = [("inc", lambda: run_inc(x, w[:nn], INC[(layer, m)], ctx)),
                    ("d1p1", lambda: run_comp(x, enc, nn, cfg, seg, ctx, 1, 1)),
                    ("d0p0", lambda: run_comp(x, enc, nn, cfg, seg, ctx, 0, 0, seg)),
                    ("d1p0", lambda: run_comp(x, enc, nn, cfg, seg, ctx, 0, 1, seg)),
                    ("d2p1", lambda: run_comp(x, enc, nn, cfg, seg, ctx, 1, 2)),
                    ("d3p1", lambda: run_comp(x, enc, nn, cfg, seg, ctx, 1, 3)),
                    ("d4p1", lambda: run_comp(x, enc, nn, cfg, seg, ctx, 1, 4)),
                    ("d1p2", lambda: run_comp(x, enc, nn, cfg, seg, ctx, 2, 1, pseg))]
        fns, names = [], []
        for nm, f in variants:
            try:
                f()
                torch.cuda.synchronize()
                fns.append(f)
                names.append(nm)
            except Exception as ex:  # noqa: BLE001
                LU.emit(f"{layer} m{m} {nm} ERR {type(ex).__name__}: {str(ex)[:80]}")
        med, spans = _time_set(fns)
        LU.emit(f"{layer} m{m} {_cfg_str(cfg)} ecap={seg['cap']}/{pseg['cap']} " +
                " ".join(f"{nm}={t:.2f}/{LU.f1(sp)}" for nm, t, sp in zip(names, med, spans)))
        del enc, seg, pseg
    del W, ctx
    torch.cuda.synchronize()
    return [f"total {time.time() - t0:.0f}s"]


def exp_stream(budget_s):
    """Raw streaming (no MMA, XOR-reduce) of bf16 vs s+c planes at the GEMM tiling; TB/s from CUPTI span."""
    budget_s = min(budget_s, OPT["cap"]["cz_stream"])
    dev = "cuda"
    t0 = time.time()
    out = []
    sink = torch.empty(1 << 22, dtype=torch.int32, device=dev)
    for layer, (n, k), split in (("pooler", LAYERS["pooler"], 2), ("qkv_gate", LAYERS["qkv_gate"], 2),
                                 ("pooler", LAYERS["pooler"], 4)):
        if time.time() - t0 > budget_s - 5:
            break
        wb = torch.randint(-2**31, 2**31 - 1, (n, k // 2), dtype=torch.int32, device=dev)  # bf16 bytes
        sp = torch.randint(-2**31, 2**31 - 1, (n, k // 4), dtype=torch.int32, device=dev)  # s plane
        cp = torch.randint(-2**31, 2**31 - 1, (n, k // 8), dtype=torch.int32, device=dev)  # c plane
        bn, bk = 64, 256
        nkb = k // bk
        grid = (n // bn, split)
        fns = [lambda: _stream_kernel[grid](wb, wb, sink, k // 2, 0, nkb, split, BLOCK_N=bn, TA=bk // 2, TB=0,
                                            EVICT=False, num_warps=4, num_stages=4),
               lambda: _stream_kernel[grid](sp, cp, sink, k // 4, k // 8, nkb, split, BLOCK_N=bn, TA=bk // 4,
                                            TB=bk // 8, EVICT=False, num_warps=4, num_stages=4)]
        med, spans = _time_set(fns, rounds=2, reps=10)
        bb, bc = n * k * 2, n * k * 3 // 2

        def tbs(nb, sp_us):
            return nb / (sp_us * 1e-6) / 1e12 if sp_us else 0.0

        out.append(f"{layer} split{split} grid={grid[0] * grid[1]} bf16 ev={med[0]:.2f} span={LU.f1(spans[0])} "
                   f"({bb / 1e6:.1f}MB {tbs(bb, spans[0]):.2f}TB/s) | planes ev={med[1]:.2f} "
                   f"span={LU.f1(spans[1])} ({bc / 1e6:.1f}MB {tbs(bc, spans[1]):.2f}TB/s)")
        del wb, sp, cp
    del sink
    torch.cuda.synchronize()
    return out


def exp_dthru(budget_s):
    """Decode throughput (no MMA): planes streamed at the GEMM tiling, cold and warm L2, decoder variants; plus the
    plain bf16 stream at the same tiling. GW/s = decoded weights per second (span-based)."""
    budget_s = min(budget_s, OPT["cap"]["cz_dthru"])
    dev = "cuda"
    t0 = time.time()
    out = []
    sink = torch.empty(1 << 22, dtype=torch.int32, device=dev)
    for layer, split, bn, nw in (("qkv_gate", 2, 64, 4), ("qkv_gate", 8, 64, 4), ("pooler", 2, 64, 4)):
        if time.time() - t0 > budget_s - 4:
            break
        n, k = LAYERS[layer]
        sp = torch.randint(0, 255, (n, k), dtype=torch.uint8, device=dev)
        cp = torch.randint(0, 255, (n, k // 2), dtype=torch.uint8, device=dev)
        wb = torch.randint(-2**31, 2**31 - 1, (n, k // 2), dtype=torch.int32, device=dev)
        bk = 256
        nkb = k // bk
        grid = (n // bn, split)
        fns = [lambda: _stream_kernel[grid](wb, wb, sink, k // 2, 0, nkb, split, BLOCK_N=bn, TA=bk // 2, TB=0,
                                            EVICT=False, num_warps=nw, num_stages=min(4, OPT["max_stages"]))]
        names = ["bf16"]
        for d in (-1, 0, 4, 3, 1):
            fns.append(lambda d=d: _dthru_kernel[grid](sp, cp, sink, k, nkb, split, 107 * 0x01010101, 107,
                                                       BLOCK_N=bn, BLOCK_K=bk, DEC=d, num_warps=nw,
                                                       num_stages=min(4, OPT["max_stages"])))
            names.append(f"d{d}")
        graphs = [LU.capture(f) for f in fns]
        res_c = LU.cupti_batch(graphs, reps=8, flush=True)
        warm = []
        for g in graphs:  # warm L2: no flush; CUDA events over 20 back-to-back replays
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            g.replay()
            a.record()
            for _ in range(20):
                g.replay()
            b.record()
            torch.cuda.synchronize()
            warm.append(a.elapsed_time(b) * 1e3 / 20)
        nw_ = n * k
        parts = [f"{layer} grid={grid[0] * grid[1]} bn{bn} w{nw}"]
        for nm, rc, wu in zip(names, res_c, warm):
            spn = rc.get("span")
            parts.append(f"{nm}:cold={LU.f1(spn)}us({nw_ / (spn * 1e3) if spn else 0:.0f}GW/s) "
                         f"warm={wu:.2f}us({nw_ / (wu * 1e3):.0f}GW/s)")
        out.append(" ".join(parts))
        del graphs, sp, cp, wb
    del sink
    torch.cuda.synchronize()
    return out


EXPERIMENTS = [
    dict(name="cz_exact", fn=exp_exact, est_s=25, risky=True,
         doc="bit-exact decode of 4 BF16 layers (asm/Triton) + GEMM err + probe exactness"),
    dict(name="cz_main", fn=exp_main, est_s=120, risky=True,
         doc="compressed vs incumbent per (layer, m<=32), incumbent tiling + small sweep"),
    dict(name="cz_decode", fn=exp_decode, est_s=40, risky=True,
         doc="decoder trivial/asm/Triton and patch none/fused/separate cost split"),
    dict(name="cz_stream", fn=exp_stream, est_s=15, risky=False,
         doc="raw bf16 vs planes streaming at GEMM tiling (no MMA)"),
    dict(name="cz_dthru", fn=exp_dthru, est_s=15, risky=True,
         doc="decode throughput without MMA (cold/warm L2, decoder variants) vs bf16 stream"),
]
