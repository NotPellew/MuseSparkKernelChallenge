"""Opus pre-submit review (r7 lzk): adversarial weights.

A (must be ACCEPTED and bit-exact): CAP=64 exceptions in a block (+-0, subnormals, smallest normal, tiny, huge, just
  outside the window on both sides), blocks with 32 / 33 / 63 exceptions, exceptions at col 0/1/K-2/K-1, chunk edges,
  rows 0 and 15, same column in several rows, in-window extremes (exponent 2q and 2q+15, every mantissa, both signs).
  -> own decoder bit-exact + one-hot sweep through the real kernel over every column for every variant / S.
R (must be REJECTED -> plain BF16): 65 in a block, +inf, -inf, nan, o-shaped rate > 1e-3, window too low / too high
(window-position guard -100 <= 2q-127 <= 0), wide spread.
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exact_check as ec  # noqa: E402
import reference  # noqa: E402


def bf(v):
    return torch.tensor(v, dtype=torch.float32).to(torch.bfloat16).view(torch.int16).item() & 0xFFFF


def set_bits(w, r, c, bits):
    wi = w.view(torch.int16)
    wi[r, c] = torch.tensor(bits if bits < 32768 else bits - 65536, dtype=torch.int16)


def build_A(base, q):
    w = base.clone()
    n, k = w.shape
    wi = w.view(torch.int16)
    b = wi.to(torch.int32) & 0xFFFF
    hi7 = (b >> 8) & 0x7F
    inw = (hi7 >= q) & (hi7 < q + 8)
    filler = (q << 8) | 0x80 | 0x2A  # exponent 2q+1, in window
    blocks = [0, 1, 2, 3, n // 16 - 1]
    for rb in blocks:  # clear existing exceptions in the blocks we craft
        rows = slice(rb * 16, rb * 16 + 16)
        sub = wi[rows]
        sub[~inw[rows]] = filler
    specials = [0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x807F, 0x0080, 0x8080, bf(1e-30), bf(-1e-20),
                ((2 * q - 1) << 7) | 0x55, 0x8000 | ((2 * q - 1) << 7) | 0x7F,  # exponent just below the window
                ((2 * q + 16) << 7), 0x8000 | ((2 * q + 16) << 7) | 0x01,  # just above
                bf(4096.0), bf(-1.5e5), bf(1e30), bf(-1e30), bf(3.0e-39), bf(1e-38)]
    # block 0: exactly 64 exceptions
    pos = [(0, 0), (0, 1), (0, k - 1), (0, k - 2), (15, 0), (15, 1), (15, k - 1), (7, 63), (7, 64), (8, 63), (8, 64),
           (3, 5), (4, 5), (5, 5), (6, 5), (9, 127), (9, 128), (10, 16), (10, 17), (10, 18), (10, 19)]
    rng = torch.Generator().manual_seed(9)
    while len(pos) < 64:
        p = (int(torch.randint(16, (1,), generator=rng)), int(torch.randint(k, (1,), generator=rng)))
        if p not in pos:
            pos.append(p)
    for i, (r, c) in enumerate(pos):
        set_bits(w, r, c, specials[i % len(specials)])
    # blocks 1, 2, 3, last: 32, 33, 63, 64 exceptions at random places
    for rb, cnt in zip(blocks[1:], (32, 33, 63, 64)):
        pp = set()
        while len(pp) < cnt:
            pp.add((rb * 16 + int(torch.randint(16, (1,), generator=rng)), int(torch.randint(k, (1,), generator=rng))))
        for i, (r, c) in enumerate(sorted(pp)):
            set_bits(w, r, c, specials[(i * 7) % len(specials)])
    # in-window extremes in block 5: exponent 2q and 2q+15, every mantissa, both signs
    r0 = 5 * 16
    vals = []
    for e in (2 * q, 2 * q + 15):
        for mnt in range(128):
            for s in (0, 1):
                vals.append((s << 15) | (e << 7) | mnt)
    for i, v in enumerate(vals):
        set_bits(w, r0 + (i // k), i % k, v)
    return w


def main():
    mod = ec.load(sys.argv[1])
    mod._set_smem_caps()
    assert mod._lzk_build() is not None
    gen = torch.Generator(device="cuda").manual_seed(5)
    W = reference.generate_weights(31337)
    fails = 0
    # ---- A: accepted adversarial
    for layer in ("qkv_gate", "pooler", "unpooler", "o"):
        base = W[layer]
        enc0, _ = mod._lzk_encode(base)
        q = enc0["q"]
        wA = build_A(base, q)
        enc, why = mod._lzk_encode(wA)
        print(f"[A] {layer}: q {q} -> encode {'ACCEPTED q=' + str(enc['q']) if enc else 'REJECTED ' + why}", flush=True)
        if enc is None or enc["q"] != q:
            fails += 1
            continue
        cf = ec.all_cfgs(mod, layer) if layer in ("qkv_gate", "pooler", "unpooler") else [
            (16, (v, 1, 0, 0), "var") for v in mod.LZK_VARS if mod.LZK_VARS[v][0] <= 2]
        f = ec.check_weights(mod, f"A-{layer}", wA, layer, cf, gen)
        fails += 1 if f is None else f
    # ---- R: must be rejected
    q = mod._lzk_encode(W["qkv_gate"])[0]["q"]
    cases = []
    w = W["qkv_gate"].clone()
    wi = w.view(torch.int16)
    b = wi.to(torch.int32) & 0xFFFF
    hi7 = (b >> 8) & 0x7F
    blk0_exc = int((~((hi7[:16] >= q) & (hi7[:16] < q + 8))).sum())
    add = 65 - blk0_exc
    cnt = 0
    for c in range(w.shape[1]):
        if cnt >= add:
            break
        if q <= int(hi7[3, c]) < q + 8:
            set_bits(w, 3, c, 0x0000)
            cnt += 1
    cases.append(("65 in block 0", w, "exceptions in one 16-row block"))
    for nm, v in (("+inf", float("inf")), ("-inf", float("-inf")), ("nan", float("nan"))):
        w = W["pooler"].clone()
        w[1234, 777] = v
        cases.append((nm, w, "non-finite"))
    w = W["o"].clone()  # 8192 x 1024: 50 exceptions per block -> rate 3.05e-3
    for rb in range(w.shape[0] // 16):
        w[rb * 16 + (torch.arange(50) % 16), (torch.arange(50) * 19 + rb) % 1024] = 0.0
    cases.append(("o rate 3e-3", w, "exceptions"))
    w = (W["pooler"].float() * 1e-36).to(torch.bfloat16)
    cases.append(("window too low", w, "window position"))
    w = (W["pooler"].float() * 2.0 ** 40).to(torch.bfloat16)  # q = 74: 2q-127 = 21 > 0
    cases.append(("window too high", w, "window position"))
    w = (W["pooler"].float() * 2.0 ** 18).to(torch.bfloat16)  # q = 63: 2q-127 = -1 (edge, must still compress)
    enc_edge, why_edge = mod._lzk_encode(w)
    ok_edge = enc_edge is not None and enc_edge["q"] == 63
    fails += 0 if ok_edge else 1
    print(f"[A] window edge q=63: {'ACCEPTED q=%d' % enc_edge['q'] if enc_edge else 'REJECTED ' + why_edge} -> "
          f"{'OK' if ok_edge else 'FAIL'}", flush=True)
    w = (W["pooler"].float() * 2.0 ** 20).to(torch.bfloat16)  # q = 64: 2q-127 = +1 (just outside)
    cases.append(("window edge q=64", w, "window position"))
    gg = torch.Generator(device="cuda").manual_seed(3)
    e = torch.randint(-60, 60, W["qkv_gate"].shape, generator=gg, device="cuda").float()
    w = (torch.randn(W["qkv_gate"].shape, generator=gg, device="cuda") * torch.pow(2.0, e)).to(torch.bfloat16)
    cases.append(("wide spread", w, "exceptions"))
    for nm, w, expect in cases:
        enc, why = mod._lzk_encode(w)
        ok = enc is None and expect in why
        fails += 0 if ok else 1
        print(f"[R] {nm}: {'REJECTED: ' + why if enc is None else 'ACCEPTED (!)'} -> {'OK' if ok else 'FAIL'}",
              flush=True)
    print(f"ADV_CHECK {'ALL OK' if fails == 0 else f'{fails} FAILURES'}", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
