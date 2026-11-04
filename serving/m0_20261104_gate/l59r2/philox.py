"""CPU emulation of PyTorch's CUDA RNG for the self-test's inputs (torch.randn / torch.rand on a CUDA generator), for the
L59.r2 analysis. Philox4x32-10 exactly as curand_philox4x32_x.h; PyTorch's grid-stride distribution kernel (block 256,
unroll 4, so for numel <= 256 x grid x 4 each element idx takes the FIRST output of thread idx's first curand4 call);
curand_init(seed, subsequence = idx, offset) with the generator's offset advanced by 4 per call. randn: Box-Muller on
(out.x, out.y) -> sin(v) * sqrt(-2 log u). The device uses __sincosf (approximate), so a normal's FP32 value is only known
to about 2^-20 absolute: callers get the high-precision value plus an error bound and must treat BF16 roundings inside
the bound as ambiguous. Uniforms (torch.rand) are exact."""
import numpy as np

MASK = np.uint64(0xFFFFFFFF)
M0, M1 = np.uint64(0xD2511F53), np.uint64(0xCD9E8D57)
W0, W1 = np.uint64(0x9E3779B9), np.uint64(0xBB67AE85)


def philox(c, k):
    c = [np.asarray(v, dtype=np.uint64) & MASK for v in c]
    k0, k1 = (np.asarray(v, dtype=np.uint64) & MASK for v in k)
    for r in range(10):
        p0, p1 = M0 * c[0], M1 * c[2]
        hi0, lo0, hi1, lo1 = p0 >> np.uint64(32), p0 & MASK, p1 >> np.uint64(32), p1 & MASK
        c = [hi1 ^ c[1] ^ k0, lo1, hi0 ^ c[3] ^ k1, lo0]
        if r < 9:
            k0, k1 = (k0 + W0) & MASK, (k1 + W1) & MASK
    return c


def kat() -> bool:
    """Random123 known-answer vectors for philox4x32-10."""
    v = [((0, 0, 0, 0), (0, 0), (0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8)),
         ((0xffffffff,) * 4, (0xffffffff,) * 2, (0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd)),
         ((0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344), (0xa4093822, 0x299f31d0), (0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1))]
    return all([int(x) for x in philox(c, k)] == list(want) for c, k, want in v)


def first_output(seed: int, idx: np.ndarray, offset: int):
    """curand_init(seed, idx, offset) then curand4: the 4 words (offset a multiple of 4 here)."""
    assert offset % 4 == 0
    n = np.uint64(offset // 4)
    idx = idx.astype(np.uint64)
    c = (np.full_like(idx, n & MASK), np.full_like(idx, n >> np.uint64(32)), idx & MASK, idx >> np.uint64(32))
    return philox(c, (seed & 0xFFFFFFFF, seed >> 32))


def uniform(seed: int, numel: int, offset: int) -> np.ndarray:
    """torch.rand (float32) on CUDA: x * 2^-32 + 2^-33 in FP32 (x converted to float RNE), 1.0 -> 0."""
    o = first_output(seed, np.arange(numel), offset)[0]
    xf = o.astype(np.float64).astype(np.float32)
    u = (xf * np.float32(2.0 ** -32)).astype(np.float32) + np.float32(2.0 ** -33)
    return np.where(u == np.float32(1.0), np.float32(0.0), u).astype(np.float32)


def normal(seed: int, numel: int, offset: int, idx=None):
    """torch.randn (float32) on CUDA, as (value in FP64 from the exact FP32 u / v, error bound). v has an FMA and a
    non-FMA variant; the bound covers both, logf's 1 ulp, sqrtf, the final multiply and __sincosf (2^-21.41 absolute on
    [-pi, pi], taken as 2^-19 beyond pi)."""
    idx = np.arange(numel) if idx is None else np.asarray(idx)
    o = first_output(seed, idx, offset)
    xf = o[0].astype(np.float64).astype(np.float32)
    yf = o[1].astype(np.float64).astype(np.float32)
    u = (xf * np.float32(2.0 ** -32)).astype(np.float32) + np.float32(2.0 ** -33)
    C = np.float32(np.float32(2.0 ** -32) * np.float32(6.2831855))
    v_nofma = ((yf * C).astype(np.float32) + np.float32(C / np.float32(2))).astype(np.float32)
    v_fma = (yf.astype(np.longdouble) * np.longdouble(C) + np.longdouble(C / np.float32(2))).astype(np.float32)
    s = np.sqrt((np.float32(-2.0) * np.log(u.astype(np.float64)).astype(np.float32)).astype(np.float32)).astype(np.float32)
    val = np.sin(v_fma.astype(np.float64)) * s.astype(np.float64)
    alt = np.sin(v_nofma.astype(np.float64)) * s.astype(np.float64)
    sin_err = np.where(v_fma <= np.pi, 2.0 ** -21.41, 2.0 ** -19)
    err = np.abs(val - alt) + s.astype(np.float64) * sin_err + np.abs(val) * 4 * 2.0 ** -24
    return val, err
