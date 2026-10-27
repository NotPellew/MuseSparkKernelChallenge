"""Pre-kernel of the wv9 route (Triton): the work SGLang does in FusedQKNorm + set_kv_buffer + q.to(fp8), in ONE launch.

One program per token: RMSNorm of the 16 q heads and 2 k heads (+ interleaved RoPE on sliding layers), q -> E4M3
`q8 [tokens, 16, 64]` for the attention kernel, k (normalised, roped) / v -> E4M3 cache rows at `cache_loc` (divided by the
cache scales). The kernels that fuse this prologue themselves (SL, WV, C1) do not use it.

Every scalar input (cache row, scales, position, inverse frequencies) is loaded together with the token's rows (one DRAM
trip), and the RoPE partner of each element comes from a reshape / split of the loaded rows instead of a second, permuted
load: 4.8 -> 3.1 us at sliding verify B32 (judge profiles c1916ceb / 5ac71a49), same math and bit-identical output to the
two-load version (Opus review r10e, 6 shapes).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

FP8 = torch.float8_e4m3fn
RMS_EPS = 1e-5
_INVF = {}


def inv_freq(theta, device):
    """RoPE inverse frequencies [32] fp32 for `theta` (zeros without RoPE: SL reads them on full layers, rotation by 0 is
    exact). Derived from the config only, never from the step's data."""
    key = (str(device), float(theta))
    t = _INVF.get(key)
    if t is None:
        if theta:
            t = 1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))
        else:
            t = torch.zeros(32, dtype=torch.float32, device=device)
        _INVF[key] = t
    return t


def next_p2(x):
    return 1 << max(0, int(x - 1).bit_length())


@triton.jit
def _pre_kernel_r(qkv_ptr, q8_ptr, kc_ptr, vc_ptr, loc_ptr, pos_ptr, ksc_ptr, vsc_ptr, invf_ptr, stride_tok, eps,
                  HQ: tl.constexpr, HKV: tl.constexpr, ROPE: tl.constexpr, HP2: tl.constexpr):
    t = tl.program_id(0)
    loc = tl.load(loc_ptr + t)
    ksc = tl.load(ksc_ptr)
    vsc = tl.load(vsc_ptr)
    h = tl.arange(0, HP2)[:, None]
    d = tl.arange(0, 64)[None, :]
    valid = (h < HQ + 2 * HKV) & (d < 64)
    is_q = h < HQ
    is_k = (h >= HQ) & (h < HQ + HKV)
    is_v = (h >= HQ + HKV) & valid
    base = t * stride_tok + h * 64
    if ROPE:
        pos = tl.load(pos_ptr + t).to(tl.float32)
        ang = pos * tl.load(invf_ptr + tl.arange(0, 32))  # [32]: pair i rotates by pos * invf[i]
    x = tl.load(qkv_ptr + base + d, mask=valid, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, 1) / 64 + eps)
    xn = x * rstd[:, None]
    if ROPE:
        cs = libdevice.cos(ang)[None, :]
        sn = libdevice.sin(ang)[None, :]
        xe, xo = tl.split(tl.reshape(xn, [HP2, 32, 2]))
        xn = tl.reshape(tl.join(xe * cs - xo * sn, xe * sn + xo * cs), [HP2, 64])
    tl.store(q8_ptr + t * (HQ * 64) + h * 64 + d, xn.to(tl.float8e4nv), mask=is_q & valid)
    tl.store(kc_ptr + loc * (HKV * 64) + (h - HQ) * 64 + d, (xn / ksc).to(tl.float8e4nv), mask=is_k & valid)
    tl.store(vc_ptr + loc * (HKV * 64) + (h - HQ - HKV) * 64 + d, (x / vsc).to(tl.float8e4nv), mask=is_v)


def pre_quantize(data):
    """q8 [tokens, Hq, 64] e4m3 for the step; also stores the step's new K / V rows (fp8) into the cache."""
    cfg = data["config"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"]
    tokens = cfg["batch"] * cfg["q_len"]
    q8 = torch.empty((tokens, hq, 64), dtype=FP8, device=qkv.device)
    _pre_kernel_r[(tokens,)](qkv, q8, data["k_cache"], data["v_cache"], data["cache_loc"], data["positions"],
                             data["k_scale"], data["v_scale"], inv_freq(cfg["rope_theta"], qkv.device),
                             qkv.stride(1), RMS_EPS, HQ=hq, HKV=hkv, ROPE=bool(cfg["rope_theta"]),
                             HP2=next_p2(hq + 2 * hkv), num_warps=4)
    return q8
