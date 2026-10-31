#!/usr/bin/env python3
"""XP1 reference math: a Python mirror of xp1_kernels.cu step()/chain(), in numpy (uint32, CPU) and torch (int64, any device).

Both are written from the DOCUMENTED CUDA semantics of __byte_perm / __funnelshift_l and plain C integer ops, not from the
compiled kernel. The GPU opcheck kernel + torch reference are compared against the numpy version inside the job BEFORE any
timing (`xp1_run.py --mode warm`), so a wrong emulation fails in seconds, not after a long run.
"""
from __future__ import annotations

import numpy as np

M32 = 0xFFFFFFFF
SEL = [0x6420, 0x7531, 0x5274, 0x4163]          # must equal kSel in xp1_kernels.cu
MULT_SQ_MIX = 2
BF_C = [0x3F813F81, 0x3F7F3F7F, 0x3F823F82, 0x3F7E3F7E]   # == kBf in xp1_kernels.cu


def kC(i: int) -> int:
    return (0x9E3779B1 * (2 * i + 1) + 0x7F4A7C15) & M32


def kRot(i: int) -> int:
    return 1 + (i * 5) % 31


def op_name(mix: int, i: int) -> str:
    if mix == 2:
        return "imad"
    if mix == 3:
        return "bf16x2_mul"
    return {0: "prmt", 1: "xor", 2: ("rot" if mix == 0 else "add"), 3: ("mul" if mix == 0 else "rot")}[i & 3]


# ---- numpy (uint32) ----
def _np_byte_perm(x: np.ndarray, k: int, sel: int) -> np.ndarray:
    xb = [(x >> np.uint32(8 * b)) & np.uint32(0xFF) for b in range(4)]
    kb = [np.uint32((k >> (8 * b)) & 0xFF) for b in range(4)]
    bytes8 = xb + [np.full_like(x, v) for v in kb]
    out = np.zeros_like(x)
    for i in range(4):
        s = (sel >> (4 * i)) & 7
        out |= bytes8[s] << np.uint32(8 * i)
    return out


def _np_rot(x, s):
    return ((x << np.uint32(s)) | (x >> np.uint32(32 - s))).astype(np.uint32)


def np_sanitize(x: np.ndarray) -> np.ndarray:
    return ((x & np.uint32(0x007F007F)) | np.uint32(0x3F803F80)).astype(np.uint32)


def _np_bf2mul(x: np.ndarray, c: int) -> np.ndarray:
    """packed bf16x2 multiply, round-to-nearest-even; valid for the finite positive normal values the chain keeps."""
    cf = (np.array([c & 0xFFFF], dtype=np.uint32) << np.uint32(16)).view(np.float32)[0]

    def one(h):
        f = (h.astype(np.uint32) << np.uint32(16)).view(np.float32)
        b = (f * cf).astype(np.float32).view(np.uint32)
        return ((b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)) & np.uint32(0xFFFF)

    return (one(x & np.uint32(0xFFFF)) | (one(x >> np.uint32(16)) << np.uint32(16))).astype(np.uint32)


def np_step(mix: int, i: int, x: np.ndarray) -> np.ndarray:
    k = kC(i)
    x = x.astype(np.uint32, copy=False)
    if mix == 3:
        return _np_bf2mul(x, BF_C[i & 3])
    if mix == 2:
        return (x * x + np.uint32(k)).astype(np.uint32)
    t = i & 3
    if t == 0:
        return _np_byte_perm(x, k, SEL[(i >> 2) & 3])
    if t == 1:
        return x ^ np.uint32(k)
    if mix == 0:
        if t == 2:
            return _np_rot(x, kRot(i))
        return (x * np.uint32(k | 1)).astype(np.uint32)
    if t == 2:
        return (x + np.uint32(k)).astype(np.uint32)
    return _np_rot(x, kRot(i))


def np_chain(mix: int, n: int, x: np.ndarray) -> np.ndarray:
    if mix == 3 and n > 0:
        x = np_sanitize(x)
    for i in range(n):
        x = np_step(mix, i, x)
    return x


def np_checksum(mix: int, n: int, words: np.ndarray) -> int:
    return int(np.bitwise_xor.reduce(np_chain(mix, n, words)))


# ---- torch (int64 holding uint32 values; wraps mod 2^64, masked to 32 bits after every op) ----
def t_sanitize(x):
    return (x & 0x007F007F) | 0x3F803F80


def _t_bf2mul(x, c):
    import torch
    cf = torch.tensor([(c & 0xFFFF) << 16], dtype=torch.int32).view(torch.float32).to(x.device)

    def one(h):
        f = (h << 16).to(torch.int32).view(torch.float32)
        b = (f * cf).view(torch.int32).to(torch.int64) & M32
        return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) & 0xFFFF

    return one(x & 0xFFFF) | (one(x >> 16) << 16)


def t_step(mix: int, i: int, x):
    import torch
    k = kC(i)
    if mix == 3:
        return _t_bf2mul(x, BF_C[i & 3])
    if mix == 2:
        return (x * x + k) & M32
    t = i & 3
    if t == 0:
        sel = SEL[(i >> 2) & 3]
        bytes8 = [(x >> (8 * b)) & 0xFF for b in range(4)] + [torch.full_like(x, (k >> (8 * b)) & 0xFF) for b in range(4)]
        out = torch.zeros_like(x)
        for j in range(4):
            out = out | (bytes8[(sel >> (4 * j)) & 7] << (8 * j))
        return out
    if t == 1:
        return x ^ k
    if mix == 0:
        if t == 2:
            s = kRot(i)
            return ((x << s) | (x >> (32 - s))) & M32
        return (x * (k | 1)) & M32
    if t == 2:
        return (x + k) & M32
    s = kRot(i)
    return ((x << s) | (x >> (32 - s))) & M32


def _fold(r):
    """XOR-reduce an int64 tensor (values < 2^32) to a python int, O(log n) device passes."""
    import torch
    while r.numel() > 1:
        if r.numel() % 2:
            r = torch.cat([r, torch.zeros(1, dtype=r.dtype, device=r.device)])
        r = torch.bitwise_xor(r[::2], r[1::2])
    return int(r.item()) & M32 if r.numel() else 0


def t_checksum(mix: int, n: int, words_u32):
    """words_u32: any-device int32 tensor (the raw words) -> python int XOR of chain() over all words."""
    import torch
    x = words_u32.view(torch.int32).to(torch.int64) & M32
    if mix == 3 and n > 0:
        x = t_sanitize(x)
    for i in range(n):
        x = t_step(mix, i, x)
    return _fold(x)


def xor_fold(parts_u32) -> int:
    """XOR of the per-CTA partials written by the kernel (int32 tensor on any device)."""
    import torch
    return _fold(parts_u32.view(torch.int32).to(torch.int64) & M32)
