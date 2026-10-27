"""Lossless 24-bit router hi/lo codec.

hi = bf16(W), lo = bf16(W - hi). Each pair that sits in an 8-wide window of
hi's top exponent bits and whose lo exponent gap j is in 0..15 becomes 3 bytes.
Anything else is an escape record. A (16-row, 64-K) chunk may hold 8 escapes;
more than that and the encode returns None so the caller keeps the plain path.

Bit layout of the 24-bit code, low bit first:
  0        b0, the low bit of hi's exponent
  1..3     hi7 - Q, hi7 = exp_hi >> 1, Q chosen per matrix
  4..10    hi mantissa
  11       hi sign
  12       lo sign
  13..16   j = exp_hi - exp_lo - 8
  17..23   lo mantissa

Planes follow the lsk fragment order: uint8 [N/16, K/64, 4, 3, 32, 8], the 3
being the little-endian bytes of the code and the last axis the 8 elements of
one lane. Records are two int32s per escape, w0 = key | (hi_bits << 16),
w1 = lo_bits, key = (i << 8) | (lane << 3) | elem, packed into [chunks, 8, 2].
"""
import torch


CAP = 8


def _window_q(hi7):
    """Q = argmax of an 8-wide window on hi7 (0..127)."""
    hist = torch.bincount(hi7.reshape(-1), minlength=128)
    cum = torch.cat([hist.new_zeros(1), hist.cumsum(0)])
    qs = torch.arange(0, 121, device=hi7.device)
    cover = cum[qs + 8] - cum[qs]
    return int(qs[int(cover.argmax())])


def _to_packed(v):
    """[N, K] -> [N/16, K/64, 4, 32, 8] in the lsk fragment order."""
    n, k = v.shape
    x = v.reshape(n // 16, 2, 8, k // 64, 4, 4, 2, 2)  # rb, h, g, c, t, i, p, e
    return x.permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous().reshape(n // 16, k // 64, 4, 32, 8)


def _from_packed(p):
    """Inverse of _to_packed."""
    rb, ch = p.shape[0], p.shape[1]
    x = p.reshape(rb, ch, 4, 8, 4, 2, 2, 2)  # rb, c, i, g, t, p, h, e
    x = x.permute(0, 6, 3, 1, 4, 2, 5, 7).contiguous()  # rb, h, g, c, t, i, p, e
    return x.reshape(rb * 16, ch * 64)


def _bits(t):
    return t.view(torch.int16).to(torch.int32) & 0xFFFF


def encode_router24(w, q=None):
    """FP32 W [N, K] -> blob, or None when a chunk exceeds CAP escapes.

    N must be a multiple of 16 and K of 64. q=None selects the window.
    """
    if w.dtype != torch.float32 or w.dim() != 2:
        return None
    n, k = w.shape
    if n % 16 or k % 64 or n == 0 or k == 0:
        return None
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    hb, lb = _bits(hi), _bits(lo)
    exp_h = (hb >> 7) & 0xFF
    exp_l = (lb >> 7) & 0xFF
    hi7 = exp_h >> 1
    if q is None:
        q = _window_q(hi7)
    if not 0 <= q <= 120:
        return None
    j = exp_h.to(torch.int32) - exp_l.to(torch.int32) - 8
    ok = (hi7 >= q) & (hi7 < q + 8) & (j >= 0) & (j <= 15)
    code = (
        (exp_h & 1)
        | ((hi7 - q) << 1)
        | ((hb & 0x7F) << 4)
        | (((hb >> 15) & 1) << 11)
        | (((lb >> 15) & 1) << 12)
        | ((j & 0xF) << 13)
        | ((lb & 0x7F) << 17)
    )
    code = torch.where(ok, code, torch.zeros_like(code))
    pc = _to_packed(code)
    planes = torch.stack([(pc & 0xFF), ((pc >> 8) & 0xFF), ((pc >> 16) & 0xFF)], dim=3).to(torch.uint8).contiguous()
    esc = ~_to_packed(ok)
    cnt = esc.sum(dim=(2, 3, 4))
    if int(cnt.max()) > CAP:
        return None
    rb_n, ch_n = cnt.shape
    ng = rb_n * ch_n
    rec = torch.zeros((ng, CAP, 2), dtype=torch.int32, device=w.device)
    counts = cnt.reshape(ng).to(torch.int32).contiguous()
    idx = esc.nonzero(as_tuple=False)
    if idx.numel():
        ph, pl = _to_packed(hb), _to_packed(lb)
        ii = idx[:, 0] * ch_n + idx[:, 1]
        key = (idx[:, 2] << 8) | (idx[:, 3] << 3) | idx[:, 4]
        hi_e = ph[idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3], idx[:, 4]]
        lo_e = pl[idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3], idx[:, 4]]
        order = torch.argsort(ii.to(torch.int64) * 2048 + key.to(torch.int64))
        ii, key, hi_e, lo_e = ii[order], key[order], hi_e[order], lo_e[order]
        start = torch.cumsum(counts, 0) - counts
        pos = torch.arange(ii.shape[0], device=ii.device) - start[ii]
        rec[ii, pos, 0] = (key.to(torch.int32) | (hi_e.to(torch.int32) << 16))
        rec[ii, pos, 1] = lo_e.to(torch.int32)
    return {"planes": planes, "q": q, "rec": rec, "count": counts, "n": n, "k": k,
            "nexc": int((~ok).sum())}


def _decode_codes(planes, q):
    c = (planes[:, :, :, 0].to(torch.int32)
         | (planes[:, :, :, 1].to(torch.int32) << 8)
         | (planes[:, :, :, 2].to(torch.int32) << 16))
    b0 = c & 1
    e1 = ((c >> 1) & 7) + q
    e_hi = (e1 << 1) | b0
    hi = (((c >> 11) & 1) << 15) | (e_hi << 7) | ((c >> 4) & 0x7F)
    j = (c >> 13) & 0xF
    e_lo = e_hi - 8 - j
    lo = (((c >> 12) & 1) << 15) | (e_lo << 7) | ((c >> 17) & 0x7F)
    return hi.to(torch.int32), lo.to(torch.int32)


def decode_router24(blob):
    """Blob -> (hi, lo) int32 bit patterns [N, K], with escapes patched back."""
    q = blob["q"]
    planes = blob["planes"]
    hi, lo = _decode_codes(planes, q)
    counts = blob["count"]
    rec = blob["rec"]
    rb_n, ch_n = planes.shape[0], planes.shape[1]
    if int(counts.sum()):
        # Patch in chunk order. Escape counts are tiny (cap 8).
        for g in range(rb_n * ch_n):
            c = int(counts[g])
            if c == 0:
                continue
            rb, ch = divmod(g, ch_n)
            for e in range(c):
                w0 = int(rec[g, e, 0])
                w1 = int(rec[g, e, 1]) & 0xFFFF
                key = w0 & 0xFFFF
                hv = (w0 >> 16) & 0xFFFF
                i, lane, elem = (key >> 8) & 3, (key >> 3) & 31, key & 7
                hi[rb, ch, i, lane, elem] = hv
                lo[rb, ch, i, lane, elem] = w1
    return _from_packed(hi), _from_packed(lo)


def _self_test():
    import os
    import sys
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sys.path.insert(0, root)
    import reference

    def check(w, label):
        blob = encode_router24(w)
        if blob is None:
            raise SystemExit(f"{label}: encode returned None")
        hi = _bits(w.to(torch.bfloat16))
        lo = _bits((w - w.to(torch.bfloat16).float()).to(torch.bfloat16))
        dh, dl = decode_router24(blob)
        if not torch.equal(dh, hi) or not torch.equal(dl, lo):
            raise SystemExit(f"{label}: round trip mismatch")
        rate = blob["nexc"] / w.numel()
        print(f"B5 {label} q={blob['q']} exc={blob['nexc']} rate={rate:.3e} "
              f"maxchunk={int(blob['count'].max())}", flush=True)

    gen_w = reference.generate_weights(5151, device="cpu")
    check(gen_w["router"], "seed5151")
    gen_w2 = reference.generate_weights(99, device="cpu")
    check(gen_w2["router"], "seed99")
    # One chunk, 9 values that bf16 cannot hold: the window cannot cover them.
    bad = torch.zeros(16, 64)
    bad.view(-1)[:9] = 1e20
    if encode_router24(bad) is not None:
        raise SystemExit("cap: 9 overflows encoded")
    print("B5 cap-9 returns None", flush=True)
    print("B5 GREEN", flush=True)


if __name__ == "__main__":
    _self_test()
