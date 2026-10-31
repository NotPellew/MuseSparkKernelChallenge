"""Bit-level device-op emulation + independent oracle for the NVFP4 -> bf16 WGS decode (exact_scaled_decode_2026-10-31).

CPU only.  Nothing here imports or executes a candidate module.  The device statements it emulates are pinned to the
CUDA raw string of the candidate by extract_arith.py (unique anchors + hashes); this file is the hand transcription.

Independent pieces (deliberately NOT derived from each other):
  * ORACLE: exact rational value  e2m1(code) * e4m3(scale byte) * 2^-62  ->  bf16 bits, from the format definitions only
    (Fraction arithmetic and a from-scratch bf16 encoder).  It never calls the emulated device ops.
  * EMULATION: u32 wrap-around IMAD / LOP / PRMT / funnel-shift and a bf16x2 multiply (float64-exact product + own RNE
    rounding with gradual underflow); cross-checked against torch-CPU bfloat16 multiply (check_bf16_mul).
"""
from fractions import Fraction
import numpy as np

U32 = np.uint32
M32 = 0xFFFFFFFF

# ------------------------------------------------------------------ formats (definitions only)
def e2m1_value(code):
    """nibble = s e1 e0 m (bit3 = sign).  e=0: m * 0.5 (subnormal); e>=1: 2^(e-1) * (1 + m/2)."""
    s, e, m = (code >> 3) & 1, (code >> 1) & 3, code & 1
    mag = Fraction(m, 2) if e == 0 else Fraction(2) ** (e - 1) * (1 + Fraction(m, 2))
    return mag, s          # (magnitude as Fraction, sign bit)


def e4m3_value(b):
    """E4M3FN byte: S EEEE MMM, bias 7, subnormal at E=0, NaN only at S.1111.111.  Returns (Fraction|None, sign)."""
    s, e, m = (b >> 7) & 1, (b >> 3) & 15, b & 7
    if e == 15 and m == 7:
        return None, s
    mag = Fraction(m, 8) * Fraction(1, 64) if e == 0 else Fraction(2) ** (e - 7) * (1 + Fraction(m, 8))
    return mag, s


def bf16_encode_exact(val, sign):
    """Exact bf16 bits of a non-negative Fraction (sign given separately); raises if not exactly representable."""
    if val == 0:
        return (sign << 15)
    # val = 2^x * (1 + f), 1 <= 1+f < 2
    x = 0
    v = Fraction(val)
    while v >= 2:
        v /= 2; x += 1
    while v < 1:
        v *= 2; x -= 1
    if x < -126:                       # subnormal: val = m * 2^-133
        mm = val / Fraction(2) ** -133
        if mm.denominator != 1 or mm >= 128:
            raise ValueError("not exactly representable (subnormal)")
        return (sign << 15) | int(mm)
    if x > 127:
        raise ValueError("overflow")
    mant = (v - 1) * 128
    if mant.denominator != 1:
        raise ValueError("not exactly representable")
    return (sign << 15) | ((x + 127) << 7) | int(mant)


NEG62 = Fraction(1, 2 ** 62)


def oracle_bits(code, sbyte):
    """bf16 bits of e2m1(code) * e4m3(sbyte) * 2^-62, signed zero from the sign bits (product of signs).  None for NaN."""
    mag, s1 = e2m1_value(code)
    sc, s2 = e4m3_value(sbyte)
    if sc is None:
        return None
    return bf16_encode_exact(mag * sc * NEG62, s1 ^ s2)


def oracle_scale_bits(sbyte):
    """bf16 bits of e4m3(sbyte) * 2^64 (the inflated scale the kernel builds)."""
    sc, s = e4m3_value(sbyte)
    if sc is None:
        return None
    return bf16_encode_exact(sc * Fraction(2) ** 64, s)


ORACLE = np.zeros((16, 256), dtype=np.int32)       # -1 = NaN scale
ORACLE_SCALE = np.zeros(256, dtype=np.int32)
for _b in range(256):
    _o = oracle_scale_bits(_b)
    ORACLE_SCALE[_b] = -1 if _o is None else _o
    for _c in range(16):
        _v = oracle_bits(_c, _b)
        ORACLE[_c, _b] = -1 if _v is None else _v

# ------------------------------------------------------------------ device-op emulation (numpy uint32 arrays)
def u32(x):
    return np.asarray(x, dtype=np.uint64).astype(np.uint32) if not isinstance(x, np.ndarray) or x.dtype != np.uint32 else x


def imad(a, b, c):
    """32-bit wrap-around a*b+c (IMAD / IMAD.SHL)."""
    return ((a.astype(np.uint64) * np.uint64(b) + np.uint64(c)) & np.uint64(M32)).astype(np.uint32) \
        if np.isscalar(b) or np.isscalar(c) else \
        ((a.astype(np.uint64) * b.astype(np.uint64) + c.astype(np.uint64)) & np.uint64(M32)).astype(np.uint32)


def rotl(x, n):
    x = x.astype(np.uint32)
    return ((x << np.uint32(n)) | (x >> np.uint32(32 - n))).astype(np.uint32)


def funnelshift_l(lo, hi, n):
    """__funnelshift_l(lo, hi, n): upper 32 bits of ((hi:lo) << n), n in 1..31."""
    return ((hi.astype(np.uint64) << np.uint64(32) | lo.astype(np.uint64)) << np.uint64(n) >> np.uint64(32)).astype(np.uint32)


def byte_perm(x, y, sel):
    """__byte_perm(x, y, s): s = 4 selector nibbles; nibble bit3 = replicate the selected byte's msb (default mode)."""
    x = np.asarray(x, dtype=np.uint32); y = np.asarray(y, dtype=np.uint32)
    x, y = np.broadcast_arrays(x, y)
    sel = np.asarray(sel, dtype=np.uint32)
    x, sel = np.broadcast_arrays(x, sel)
    y = np.broadcast_to(y, x.shape)
    xs = x.astype(np.uint64) | (y.astype(np.uint64) << np.uint64(32))
    out = np.zeros(x.shape, dtype=np.uint64)
    for i in range(4):
        nib = (sel >> np.uint32(4 * i)) & np.uint32(0xF)
        idx = (nib & np.uint32(7)).astype(np.uint64)
        byte = (xs >> (idx * np.uint64(8))) & np.uint64(0xFF)
        rep = (nib >> np.uint32(3)) & np.uint32(1)
        byte = np.where(rep == 1, np.where((byte >> np.uint64(7)) & np.uint64(1) == 1, np.uint64(0xFF), np.uint64(0)), byte)
        out |= byte << np.uint64(8 * i)
    return out.astype(np.uint32)


# ---- bf16 arithmetic (own implementation; float64 products of two bf16 values are exact)
def bf16_to_f64(bits):
    bits = np.asarray(bits, dtype=np.uint32)
    s = (bits >> 15) & 1
    e = ((bits >> 7) & 0xFF).astype(np.int64)
    m = (bits & 0x7F).astype(np.float64)
    val = np.where(e == 0, np.ldexp(m, -133), np.ldexp(128.0 + m, (e - 134).astype(np.int32)))
    val = np.where(e == 255, np.where(m == 0, np.inf, np.nan), val)
    return np.where(s == 1, -val, val)


def f64_to_bf16_rne(x):
    x = np.asarray(x, dtype=np.float64)
    sign = np.signbit(x).astype(np.uint32)
    a = np.abs(x)
    out = np.zeros(x.shape, dtype=np.uint32)
    isnan = np.isnan(x)
    isinf = np.isinf(x)
    f, ex = np.frexp(np.where(np.isfinite(a) & (a > 0), a, 1.0))      # a = f * 2^ex, f in [0.5, 1)
    Sg = np.rint(f * 256.0).astype(np.int64)                          # RNE on the 8-bit significand
    ex = ex.astype(np.int64)
    carry = Sg == 256
    Sg = np.where(carry, 128, Sg)
    ex = np.where(carry, ex + 1, ex)
    efield = ex + 126
    normal = a >= np.ldexp(1.0, -126)
    mant = (Sg - 128).astype(np.uint32)
    nbits = np.where(efield >= 255, 0x7F80, (efield.clip(0, 254).astype(np.uint32) << 7) | mant).astype(np.uint32)
    sub = np.rint(np.ldexp(np.where(np.isfinite(a), a, 0.0), 133)).astype(np.int64).clip(0, 128).astype(np.uint32)   # 128 -> smallest normal
    out = np.where(normal, nbits, sub)
    out = np.where(a == 0, 0, out)
    out = np.where(isinf, 0x7F80, out)
    out = np.where(isnan, 0x7FFF, out)
    return (out | (sign << 15)).astype(np.uint32)


def bf16_mul(a, b):
    return f64_to_bf16_rne(bf16_to_f64(a) * bf16_to_f64(b))


def bmul2l(a, bpair):
    """HMUL2.BF16 a x (b.lo, b.lo)"""
    blo = bpair & np.uint32(0xFFFF)
    return (bf16_mul(a & np.uint32(0xFFFF), blo) | (bf16_mul(a >> np.uint32(16), blo) << np.uint32(16))).astype(np.uint32)


def bmul2h(a, bpair):
    bhi = bpair >> np.uint32(16)
    return (bf16_mul(a & np.uint32(0xFFFF), bhi) | (bf16_mul(a >> np.uint32(16), bhi) << np.uint32(16))).astype(np.uint32)


def check_bf16_mul():
    """Cross-check the emulated bf16 multiply against torch-CPU bfloat16 multiply (fp32 product + RNE).  Returns counts."""
    import torch
    rng = np.random.default_rng(1)
    a = rng.integers(0, 65536, size=4_000_000, dtype=np.uint32)
    b = rng.integers(0, 65536, size=4_000_000, dtype=np.uint32)
    # add structured operands: every denormal / small-exponent pattern of the decode (r in 2^-126 domain) x inflated scales
    r = np.array([0, 0x40, 0x80, 0xC0, 0x100, 0x140, 0x180, 0x1C0], dtype=np.uint32)
    r = np.concatenate([r, r | 0x8000])
    sc = np.array([int(ORACLE_SCALE[x]) for x in range(8, 127)], dtype=np.uint32)
    A, B = np.meshgrid(r, sc)
    a = np.concatenate([a, A.ravel()]); b = np.concatenate([b, B.ravel()])
    ta = torch.from_numpy(a.astype(np.uint16).view(np.int16)).view(torch.bfloat16)
    tb = torch.from_numpy(b.astype(np.uint16).view(np.int16)).view(torch.bfloat16)
    ref = (ta * tb).view(torch.int16).numpy().view(np.uint16).astype(np.uint32)
    mine = bf16_mul(a, b)
    nan_ref = ((ref & 0x7F80) == 0x7F80) & ((ref & 0x7F) != 0)
    nan_mine = ((mine & 0x7F80) == 0x7F80) & ((mine & 0x7F) != 0)
    both_nan = nan_ref & nan_mine
    bad = (ref != mine) & ~both_nan
    return {"n": int(a.size), "mismatch": int(bad.sum()), "nan_class_mismatch": int((nan_ref != nan_mine).sum())}


# ------------------------------------------------------------------ the pinned device statements (transcribed)
DQ_M = U32(0x81C081C0)


def dq4_dq7(q):
    """dq4() with OKC_DQ7=1 (DQ7 = True in the candidate; -DOKC_DQ7=1 is appended by _ma_ext):
         r0 = q & M;  r1 = (q*16) & M;  r2 = __funnelshift_l(q,q,10) & M;
         r3 = ((q*64) & 0x80C080C0) | (__funnelshift_l(q,q,14) & 0x01000100)"""
    q = q.astype(np.uint32)
    r0 = q & DQ_M
    r1 = imad(q, 16, 0) & DQ_M
    r2 = funnelshift_l(q, q, 10) & DQ_M
    r3 = (imad(q, 64, 0) & U32(0x80C080C0)) | (funnelshift_l(q, q, 14) & U32(0x01000100))
    return r0, r1, r2, r3


def scale_pair(sw, js, k16c=16, const=0x5C005C00, selmask=None):
    """sb = (js&1)*2;  sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb+1u)<<8)) * k16c + 0x5C005C00u"""
    sb = (js & 1) * 2
    sel = 0x4040 | sb | ((sb + 1) << 8)
    return imad(byte_perm(sw, 0, sel), k16c, const)


def decode_regs(q, sgp, mods=None):
    """af[0..3] = bmul2l(r0,sgp), bmul2h(r1,sgp), bmul2l(r2,sgp), bmul2h(r3,sgp)"""
    r0, r1, r2, r3 = dq4_dq7(q)
    return bmul2l(r0, sgp), bmul2h(r1, sgp), bmul2l(r2, sgp), bmul2h(r3, sgp)
