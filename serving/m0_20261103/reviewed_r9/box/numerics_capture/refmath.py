"""Independent reference arithmetic for the 8-GPU numerics capture (report only; T3 round 7 item 6).

Written without the candidate module: its own E2M1 table, its own E4M3 decode, its own dequant and its own BF16
rounding (integer round-to-nearest-even on the FP32 bit pattern, subnormals kept). Used by capture_hook.py (checksums
only) and analyze.py (everything). Two models of one Muse Spark routed-experts layer on one EP rank, with stock's BF16
points (GEMM1 -> BF16, SiLU product -> BF16, GEMM2 -> BF16, FP32 weight-first post-expert norm, weighted sum -> BF16):
  O   exact model: every completed GEMM output bf16(bf16(acc) * gs) (stock's double rounding at full scale)
  Os  stock-scale model: the first rounding as stock Marlin's write() does it at its 2^-119 accumulator scale:
      below |acc| = 2^-7 (true units, block scales applied, global scale excluded) the BF16 value is subnormal there,
      i.e. round-half-even(acc * 2^14) * 2^-14; elsewhere bf16(acc); then * gs -> BF16
gs is stock's global scale: the gate column of w13's [E, 2] scale_2 for gate AND up (Marlin's collapse), BF16; w2's
scale_2 as BF16. FP64 between the rounding points.
"""
from __future__ import annotations

import torch

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
SUB_ACC = 2.0 ** -7      # |acc| below this: stock's first BF16 rounding is subnormal (2^-126 / 2^-119)
SUB_Q = 2.0 ** -14       # that rounding's quantum in true units (2^-133 x 2^119)
CHUNK = 1 << 24


def e2m1_table(device=None, dtype=torch.float64) -> torch.Tensor:
    """code n (4 bits): sign n >> 3, magnitude E2M1[n & 7]; code 8 is -0.0."""
    mag = torch.tensor(E2M1, dtype=dtype, device=device)
    return torch.cat((mag, -mag))


def e4m3_decode(raw: torch.Tensor, dtype=torch.float64) -> torch.Tensor:
    """E4M3FN bytes (uint8, or any 1-byte dtype viewed as uint8) -> values: bias 7, subnormal m * 2^-9, 0x7F / 0xFF NaN."""
    b = raw.contiguous().view(torch.uint8).to(torch.int64)
    s, e, m = (b >> 7) & 1, (b >> 3) & 15, b & 7
    md = m.to(dtype)
    mag = torch.where(e == 0, md * 2.0 ** -9, (1.0 + md / 8.0) * torch.exp2((e - 7).to(dtype)))
    v = torch.where(s == 1, -mag, mag)
    return torch.where((e == 15) & (m == 7), torch.full_like(v, float("nan")), v)


def dequant(codes: torch.Tensor, scales: torch.Tensor, dtype=torch.float64) -> torch.Tensor:
    """codes [R, K/2] uint8 (low nibble first), scales [R, K/16] E4M3 -> [R, K]: e2m1 x block scale (true units, no
    global scale)."""
    t = e2m1_table(codes.device, dtype)
    c = codes.contiguous().view(torch.uint8).to(torch.int64)
    v = torch.stack((t[c & 15], t[c >> 4]), -1).reshape(codes.shape[0], -1)
    return v * e4m3_decode(scales, dtype).repeat_interleave(16, dim=1)


def bf16_round(x: torch.Tensor) -> torch.Tensor:
    """FP32(x), then BF16 round-to-nearest-even on the bit pattern (subnormals kept, overflow to inf); FP64 result."""
    f = x.to(torch.float32).contiguous()
    u = f.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    r = torch.where(r >= 2 ** 31, r - 2 ** 32, r).to(torch.int32)
    out = r.view(torch.float32).to(torch.float64)
    return torch.where(torch.isnan(f), f.to(torch.float64), out)


def stock_first(acc: torch.Tensor) -> torch.Tensor:
    """Stock Marlin's first rounding of a completed GEMM accumulator (true units)."""
    return torch.where(acc.abs() < SUB_ACC, torch.round(acc / SUB_Q) * SUB_Q, bf16_round(acc))


def stock_global_scales(gs13_raw: torch.Tensor, gs2_raw: torch.Tensor) -> tuple:
    """Stock's BF16 global scales per local expert: w13 -> its gate column, w2 as is."""
    g13 = gs13_raw[:, 0] if gs13_raw.dim() == 2 else gs13_raw
    return bf16_round(g13.double()), bf16_round(gs2_raw.reshape(-1).double())


def gemm(a: torch.Tensor, w: torch.Tensor, gs, mode: str) -> tuple:
    """A completed expert GEMM on the BF16 grid: (output, accumulator). mode 'exact' (O) or 'stock' (Os)."""
    acc = a @ w.T
    first = stock_first(acc) if mode == "stock" else bf16_round(acc)
    return bf16_round(first * gs), acc


def expert_forward(x, w13, w2, gs13, gs2, eff, eps: float, mode: str) -> tuple:
    """One expert's normalized output rows (FP64) plus (acc1, acc2) for the mechanism statistics."""
    h, acc1 = gemm(x, w13, gs13, mode)
    inter = h.shape[1] // 2
    g, u = h[:, :inter], h[:, inter:]
    a = bf16_round(g / (1.0 + torch.exp(-g)) * u)
    y, acc2 = gemm(a, w2, gs2, mode)
    z = y * eff
    return z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + eps), acc1, acc2


def layer_forward(x, ids, tw, weights: dict, eff, eps: float, offset: int, mode: str, *, collect=None,
                  device=None) -> torch.Tensor:
    """One EP rank's local weighted sum, BF16. weights: per local expert e -> (w13 [2I, H], w2 [H, I]) dequantized
    (FP64) via a callable or dict, plus 'gs13' / 'gs2' [E] BF16 global scales. collect(e, acc1, acc2) receives the
    accumulators of every (row, local expert) pair."""
    dev = device or x.device
    xd = x.to(dev, torch.float64)
    effd = eff.to(dev, torch.float64)
    out = torch.zeros((x.shape[0], xd.shape[1]), dtype=torch.float64, device=dev)
    ids = ids.to(dev).long()
    n_local = weights["gs13"].numel()
    for e in torch.unique(ids).tolist():
        if not offset <= e < offset + n_local:
            continue
        le = e - offset
        tok, slot = (ids == e).nonzero(as_tuple=True)
        w13, w2 = weights["get"](le)
        z, acc1, acc2 = expert_forward(xd[tok], w13, w2, weights["gs13"][le].item(), weights["gs2"][le].item(), effd, eps, mode)
        if collect is not None:
            collect(le, acc1, acc2)
        out.index_add_(0, tok, z * tw.to(dev)[tok, slot].double().unsqueeze(1))
    return bf16_round(out).to(torch.bfloat16)


def tensor_checksum(t: torch.Tensor) -> list:
    """[byte sum, position-weighted byte sum (weights 1..251), byte count] over the raw bytes: the server records it
    at weight-processing time, the analysis recomputes it from the checkpoint slice it reads (mapping check)."""
    b = t.detach().contiguous().view(torch.uint8).reshape(-1)
    s = ws = 0
    for i in range(0, b.numel(), CHUNK):
        c = b[i:i + CHUNK].to(torch.int64)
        w = torch.arange(i, i + c.numel(), device=c.device, dtype=torch.int64) % 251 + 1
        s += int(c.sum())
        ws += int((c * w).sum())
    return [s, ws, int(b.numel())]


def bit_share(a: torch.Tensor, b: torch.Tensor) -> float:
    """Bit-identical share of two BF16 tensors of one shape (fail-closed: NaN for a contract violation)."""
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16 or a.shape != b.shape or a.numel() == 0:
        return float("nan")
    return float((a.contiguous().view(torch.int16) == b.contiguous().view(torch.int16)).double().mean())


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    """rel L2 of a vs b (b the reference); absolute when b is zero."""
    d = float(b.double().norm())
    e = float((a.double() - b.double()).norm())
    return e / d if d > 0 else e


def worst_row(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.numel() == 0:
        return 0.0
    d = (a.double() - b.double()).norm(dim=1)
    n = b.double().norm(dim=1)
    r = torch.where(n > 0, d / n.clamp_min(1e-300), torch.where(d > 0, torch.full_like(d, float("inf")), d))
    return float(r.max())
