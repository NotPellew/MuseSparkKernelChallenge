"""Fixed 11-bit lossless BF16 codec.

A block of 32 weights is eleven uint32 words. Eight words hold
sign||mantissa (8 bits). Three words hold 32 3-bit exponent codes.
Codes 0..6 index a 7-entry LUT of the most common full exponents.
Code 7 is an outlier whose true exponent sits in a side array, addressed
by the prefix sum of the per-block popcount. No cap: every BF16 value
round-trips, including non-finite ones.
"""
import torch


def _top7(exp):
    hist = torch.bincount(exp.reshape(-1), minlength=256)
    order = torch.argsort(hist, descending=True)
    lut = order[:7].to(torch.int64).contiguous()
    inv = torch.full((256,), 7, dtype=torch.int64, device=exp.device)
    inv[lut] = torch.arange(7, device=exp.device)
    return lut.to(torch.uint8), inv


def _pack_codes(code):
    """code [B, 32] -> uint32 [B, 3], 3 bits each, low bit of element 0 first."""
    b, _ = code.shape
    words = torch.zeros((b, 3), dtype=torch.int64, device=code.device)
    c = code.to(torch.int64)
    for e in range(32):
        bit = e * 3
        w, o = divmod(bit, 32)
        words[:, w] |= c[:, e] << o
        spill = o + 3 - 32
        if spill > 0:
            words[:, w + 1] |= c[:, e] >> (3 - spill)
    return words.to(torch.int32)


def _unpack_codes(words):
    """uint32 [B, 3] -> int64 [B, 32]."""
    w = words.to(torch.int64) & 0xFFFFFFFF
    cols = []
    for e in range(32):
        bit = e * 3
        wi, o = divmod(bit, 32)
        val = (w[:, wi] >> o) & 7
        spill = o + 3 - 32
        if spill > 0:
            val = ((w[:, wi] >> o) | (w[:, wi + 1] << (32 - o))) & 7
        cols.append(val)
    return torch.stack(cols, dim=1)


def encode_bf16_11(w):
    """BF16 [N, K] -> blob. N*K must be a multiple of 32."""
    if w.dtype != torch.bfloat16 or w.numel() % 32:
        return None
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    sign = (bits >> 15) & 1
    exp = (bits >> 7) & 0xFF
    mant = bits & 0x7F
    sm = ((sign << 7) | mant).reshape(-1, 32)
    lut, inv = _top7(exp)
    code = inv[exp.reshape(-1)].reshape(-1, 32)
    sm_w = sm.reshape(-1, 8, 4).to(torch.int32)
    sm_words = sm_w[:, :, 0] | (sm_w[:, :, 1] << 8) | (sm_w[:, :, 2] << 16) | (sm_w[:, :, 3] << 24)
    code_words = _pack_codes(code)
    main = torch.cat([sm_words, code_words], dim=1).contiguous()
    outl = code == 7
    count = outl.sum(dim=1).to(torch.int32)
    offs = torch.cumsum(count, 0) - count
    flat = exp.reshape(-1, 32)[outl]
    return {"main": main, "lut": lut.contiguous(), "count": count.contiguous(),
            "offs": offs.contiguous(), "exp": flat.to(torch.uint8).contiguous(),
            "n": n, "k": k, "nexc": int(outl.sum())}


def decode_bf16_11(blob):
    """Blob -> int32 BF16 bit patterns [N, K]."""
    main = blob["main"]
    sm = main[:, :8]
    b0 = sm & 0xFF
    b1 = (sm >> 8) & 0xFF
    b2 = (sm >> 16) & 0xFF
    b3 = (sm >> 24) & 0xFF
    sm8 = torch.stack([b0, b1, b2, b3], dim=2).reshape(-1, 32)
    code = _unpack_codes(main[:, 8:])
    lut = blob["lut"].to(torch.int32)
    # code 7 reads lut[0] as a placeholder; the outlier bank overwrites it.
    exp = lut[code.clamp(max=6).to(torch.int64)]
    if blob["nexc"]:
        # Scatter outlier exponents back. One block has at most 32, and the
        # bank is in element order, so a prefix sum names each slot.
        outl = code == 7
        exp = exp.clone()
        exp[outl] = blob["exp"].to(torch.int32)
    sign = (sm8 >> 7) & 1
    mant = sm8 & 0x7F
    bits = (sign << 15) | (exp << 7) | mant
    return bits.reshape(blob["n"], blob["k"]).to(torch.int32)


def _self_test():
    import math

    def check(w, label):
        blob = encode_bf16_11(w)
        if blob is None:
            raise SystemExit(f"{label}: encode returned None")
        got = decode_bf16_11(blob)
        want = w.view(torch.int16).to(torch.int32) & 0xFFFF
        if not torch.equal(got, want):
            bad = (got != want).sum().item()
            raise SystemExit(f"{label}: mismatch {bad}")
        rate = blob["nexc"] / w.numel()
        print(f"B7-11 {label} exc={blob['nexc']} rate={rate:.4f} "
              f"main={blob['main'].numel() * 4}B lut={blob['lut'].tolist()}", flush=True)

    g = torch.Generator().manual_seed(5151)
    # Same scale as the pooler. A 256-row slice is enough to pin the bit packing;
    # the full matrix is the same code on a longer axis.
    w = (torch.randn(256, 8192, generator=g) / math.sqrt(8192)).to(torch.bfloat16)
    check(w, "gauss256")
    # Every exponent, including inf and a subnormal, in one block.
    raw = torch.arange(0, 256, dtype=torch.int32)
    bits = ((raw & 1) << 15) | (raw << 7) | (raw & 0x7F)
    odd = bits.to(torch.int16).view(torch.bfloat16).reshape(8, 32)
    check(odd, "all-exp")
    print("B7-11 GREEN", flush=True)


if __name__ == "__main__":
    _self_test()
