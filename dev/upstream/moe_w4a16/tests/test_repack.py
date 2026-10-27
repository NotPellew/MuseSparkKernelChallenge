"""The load-time repack is a LOSSLESS permutation of the NVFP4 codes, and dequant13 decodes it exactly.

On uniformly random code bytes with random block scales (about 1/7 of them zero) for a gated (W13-like) and a plain (W2-like) matrix
of the real width (K = 4096):
  1. storage: codes int32 [nrb,64,32,4] = exactly the input bytes (4 bits per code, nothing widened); scales uint8, a permutation of the input
     scale bytes (sorted multisets equal);
  2. exact inversion: every code is read back out of its packed word through POS13 and the inverse of the fragment permutation (an independent
     numpy inverse written here, not the repack's code path) and equals the input nibble (codes of zero-scale groups read back as 0);
  3. decoder: dequant13 re-implemented in 32-bit integer arithmetic (the kernel's four expressions); every produced bf16 half, times 2^126,
     equals the E2M1 value of the code that step 2 found at that word / register / half  (incl. the subnormal codes 1 and 9, signed zero 8).

usage: dev/gpurun .venv-judge/bin/python -I dev/upstream/moe_w4a16/tests/test_repack.py
"""
from __future__ import annotations

import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import numpy as np
import torch

import common as C  # noqa: F401  (puts the package on sys.path)
from muse_moe import repack as rp

E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float64)


def bf16_to_f64(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def dequant13_np(q):
    q = q.astype(np.uint32)
    M = np.uint32(0x81C081C0)
    rotl = lambda x, r: ((x << np.uint32(r)) | (x >> np.uint32(32 - r))) & np.uint32(0xFFFFFFFF)
    a0 = (q << np.uint32(2)) & M
    a1 = (q << np.uint32(6)) & M
    a2 = rotl(q, 12) & M
    a3 = (q & np.uint32(0x81808180)) | (rotl(q, 8) & np.uint32(0x00400040))
    return a0, a1, a2, a3


bad = 0
g = torch.Generator(device="cuda").manual_seed(2024)
for gated in (True, False):
    R, K = (2048, 4096) if gated else (1024, 4096)   # 2048/1024 rows: same code paths as 8192/4096, 4x less memory
    w = torch.randint(0, 256, (R, K // 2), generator=g, device="cuda", dtype=torch.uint8)
    sf = torch.randint(1, 120, (R, K // 16), generator=g, device="cuda", dtype=torch.uint8)       # positive normal-ish E4M3 bytes
    sf[torch.rand(sf.shape, generator=g, device="cuda") < 1 / 7] = 0                               # zero-scale groups
    word, s = rp.repack_matrix(w, sf.view(torch.float8_e4m3fn), gated)
    # 1. storage
    nrb = R // 16
    ok1 = tuple(word.shape) == (nrb, 64, 32, 4) and word.numel() * 4 == w.numel() and s.numel() == sf.numel() \
        and torch.equal(torch.sort(s.flatten())[0], torch.sort(sf.flatten())[0])
    # 2. exact inversion with an independent numpy inverse of  codes.view(nrb,2,8,64,2,4,2,4).permute(0,3,2,5,4,6,1,7).reshape(nrb,64,32,4,8)
    wd = word.cpu().numpy().astype(np.uint32)
    code_of = np.zeros(wd.shape + (8,), dtype=np.uint8)      # [nrb,64,32,4,(h',i)]
    for hp in range(2):
        for i in range(4):
            o, half = 2 * (i >> 1) + hp, i & 1
            c = np.zeros(wd.shape, dtype=np.uint8)
            for b in range(4):
                c |= (((wd >> rp.POS[o][half][b]) & 1) << b).astype(np.uint8)
            code_of[..., hp * 4 + i] = c
    # inverse permutation: place code_of back at its original (rb, h', g, q, c', tig, j, i) position
    perm = (0, 3, 2, 5, 4, 6, 1, 7)
    inv = np.argsort(perm)
    # the repack flattens the permuted axes (rb, q, g, tig, c', j, h', i) as (nrb, 64, 32 = g*4 + tig, 4 = c'*2 + j, 8 = h'*4 + i)
    c8 = code_of.reshape(nrb, 64, 8, 4, 2, 2, 2, 4)            # (rb, q, g, tig, c', j, h', i)
    back = np.transpose(c8, inv).reshape(nrb, 2, 8, 64, 2, 4, 2, 4)   # undo permute(0,3,2,5,4,6,1,7)
    back = back.reshape(R, K)
    order = rp._row_order(R, gated, w.device).cpu().numpy()
    orig = torch.stack((w & 0xF, w >> 4), dim=-1).reshape(R, K).cpu().numpy()[order]
    sfb = sf.cpu().numpy()[order]
    want = orig * (np.repeat(sfb, 16, axis=1) != 0)
    ok2 = np.array_equal(back, want)
    # 3. decoder: values of the registers vs E2M1 of the recovered code at that (word, register, half)
    a = dequant13_np(wd)
    ok3 = True
    # recover which code feeds (o, half): o = 2*(i>>1) + h', half = i & 1  ->  (h', i) pairs
    for hp in range(2):
        for i in range(4):
            o, half = 2 * (i >> 1) + hp, i & 1
            u16 = ((a[o] >> np.uint32(16 * half)) & np.uint32(0xFFFF)).astype(np.uint16)
            val = bf16_to_f64(u16) * 2.0 ** 126
            exp = E2M1[code_of[..., hp * 4 + i]]
            # bf16 sign of a zero code 8 (-0.0) vs +0.0 compare equal numerically; compare values
            if not np.array_equal(val, exp):
                ok3 = False
    n_codes = word.numel() * 8
    print(f"{'gated (W13-like)' if gated else 'plain (W2-like)'} {R}x{K}: storage {'OK' if ok1 else 'FAIL'} ({word.numel() * 4} B codes in, {w.numel()} B in); "
          f"exact inversion {'OK' if ok2 else 'FAIL'} ({n_codes} codes); dequant13 decode == E2M1 {'OK' if ok3 else 'FAIL'}")
    bad += (not ok1) + (not ok2) + (not ok3)
print("test_repack:", "PASS" if not bad else f"FAIL ({bad})")
sys.exit(1 if bad else 0)
