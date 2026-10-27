"""Load-time repack of NVFP4 expert weights into the kernels' fragment-ordered layout (POS13).

Lossless: the 4-bit E2M1 codes are permuted into 32-bit words (eight codes each; 4 bits per code, nothing is widened), the E4M3
block scales are permuted (same bytes), the FP32 tensor scale is multiplied by 256 (exact). The result is the same NVFP4 data in
a different order, readable by one instruction sequence per MMA fragment (csrc/moe_w4a16.cuh, dequant13). Codes of 16-element
groups whose scale byte is 0 are zeroed (their value is 0 either way).

Input layout (what the checkpoint / the problem's Weights hold, per local expert):
  w13     uint8  [E, 2I, H/2]   two E2M1 codes per byte, low nibble first; rows [0, I) gate, [I, 2I) up
  w13_sf  e4m3   [E, 2I, H/16]  one block scale per 16 values
  w13_gs  fp32   [E]            tensor scale (one per expert for gate and up, as SGLang's Marlin path)
  w2, w2_sf, w2_gs likewise for [H, I]
with H = I = 4096 (the kernels' HD).

Output per matrix: codes int32 [E, nrb, 64, 32, 4] (nrb = rows / 16), scales uint8 [E, nrb, 16, 16, 16], gs fp32 [E] (x 256).
For w13 the rows are interleaved so that one 16-row block holds 8 gate rows and the 8 matching up rows (the SwiGLU of
a pair is then computed by the thread that owns both accumulators).
"""
from __future__ import annotations

import torch

HD = 4096

# --- POS13: where code bit b of (output register o in 0..3 = a0..a3, half h = lo/hi bf16) sits in the 32-bit word.
# dequant13: a0 = (q << 2) & M, a1 = (q << 6) & M, a2 = rotl(q, 12) & M, a3 = (q & 0x81808180) | (rotl(q, 8) & 0x00400040),
# M = 0x81C081C0 (bf16 sign bit 15, exponent bits 8..7, mantissa bit 6 of each half). Code bit b: 0 = mantissa, 1 = e0, 2 = e1, 3 = sign.
_TGT = (6, 7, 8, 15)     # bf16 bit positions of (m, e0, e1, sign) in the low half
POS = [[[0] * 4 for _ in range(2)] for _ in range(4)]
for _h in range(2):
    for _b in range(4):
        _t = _TGT[_b] + 16 * _h
        POS[0][_h][_b] = _t - 2
        POS[1][_h][_b] = _t - 6
        POS[2][_h][_b] = (_t - 12) % 32
        POS[3][_h][_b] = (_t - 8) % 32 if _b == 0 else _t
assert sorted(p for o in POS for h in o for p in h) == list(range(32))   # a permutation of the 32 word bits


def _row_order(rows, gated, device):
    if not gated:
        return torch.arange(rows, device=device)
    i = rows // 2
    rb = torch.arange(rows // 16, device=device).view(-1, 1)
    m = torch.arange(16, device=device).view(1, -1)
    return torch.where(m < 8, rb * 8 + m, i + rb * 8 + (m - 8)).reshape(-1)


def repack_matrix(w, sf, gated):
    """w uint8 [R, K/2], sf e4m3 [R, K/16] -> (codes int32 [nrb,64,32,4], scales uint8 [nrb,16,16,16]). Lossless."""
    R, K2 = w.shape
    K = K2 * 2
    assert K == HD, f"K must be {HD}"
    assert R % 16 == 0
    dev = w.device
    order = _row_order(R, gated, dev)
    w = w[order]
    sfb = sf.view(torch.uint8)[order]
    codes = torch.stack((w & 0xF, w >> 4), dim=-1).reshape(R, K)
    codes = codes * (sfb != 0).repeat_interleave(16, dim=1).to(torch.uint8)
    nrb = R // 16
    c = codes.view(nrb, 2, 8, 64, 2, 4, 2, 4)                # rb, h', g, q, c', tig, j, i
    c = c.permute(0, 3, 2, 5, 4, 6, 1, 7).reshape(nrb, 64, 32, 4, 8).to(torch.int64)   # (..., (h', i))
    word = torch.zeros((nrb, 64, 32, 4), dtype=torch.int64, device=dev)
    for hp in range(2):
        for i in range(4):
            o = 2 * (i >> 1) + hp
            half = i & 1
            code = c[..., hp * 4 + i]
            for b in range(4):
                word |= ((code >> b) & 1) << POS[o][half][b]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32).contiguous()
    s = sfb.view(nrb, 2, 8, 16, 8, 2).permute(0, 3, 2, 5, 4, 1).contiguous()   # rb, qq, g, t2, c'', h'
    return word, s


def scales_are_fast(*sf_tensors):
    """True iff every block-scale byte is 0 or a positive normal E4M3 (exponent field 1..15, not NaN): the condition of the
    kernels' fast scale path. Else the generic-scale (LUT) kernels must run."""
    for sf in sf_tensors:
        b = sf.view(torch.uint8).flatten()
        exp = (b >> 3) & 0xF
        if not bool(((b == 0) | ((b < 0x80) & (exp > 0) & (b != 0x7F))).all()):
            return False
    return True


def repack_bank(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs):
    """The local experts' tensors (leading dim E <= 32) -> dict with w13_q, w13_s, w13_gs, w2_q, w2_s, w2_gs, nrb13, nrb2, sf_fast."""
    out = {}
    for name, (w, sf, gs, gated) in (("w13", (w13, w13_sf, w13_gs, True)), ("w2", (w2, w2_sf, w2_gs, False))):
        q_l, s_l = [], []
        for e in range(w.shape[0]):
            q, s = repack_matrix(w[e], sf[e], gated)
            q_l.append(q)
            s_l.append(s)
        out[name + "_q"] = torch.stack(q_l).contiguous()
        out[name + "_s"] = torch.stack(s_l).contiguous()
        out[name + "_nrb"] = q_l[0].shape[0]
        out[name + "_gs"] = (gs.float() * 256.0).contiguous()
        del q_l, s_l
    out["sf_fast"] = scales_are_fast(w13_sf, w2_sf)
    return out
